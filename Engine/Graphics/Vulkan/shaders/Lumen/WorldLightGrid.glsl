// Analytic source indices are stable within the snapshot. Mesh emitters are
// appended unfiltered. Every fallback traverses the complete original list.
#if defined(WORLD_GRID_AUDIT) || defined(PRIMAL_P4_LIGHT_AUDIT)
layout(set=0,binding=WORLD_GRID_BINDING,std430) buffer LightGrid { uint words[]; } worldGrid;
#else
layout(set=0,binding=WORLD_GRID_BINDING,std430) readonly buffer LightGrid { uint words[]; } worldGrid;
#endif
struct WorldLightCandidates {
    uint first, analytic, count;
    uint localEnd, globalFirst, globalEnd;
};

#ifdef PRIMAL_P8D_DENSE_POINTS
// WLD1 certifies one sun followed by calibrated, unshadowed points.
// Specialize only canonical full scans. Cell slices and meshes stay generic.
uint densePointTable(WorldLightCandidates list) {
    uint size = uint(worldGrid.words.length());
    if (list.first != 0u || list.count != list.analytic || size < 20u ||
        worldGrid.words[0] != 0x574c4731u || worldGrid.words[3] != list.analytic) return 0u;
    uint base = 20u + 2u * 512u + worldGrid.words[13];
    // Two exact indices (sun, hero), CDF pairs, then the six bounds.
    if (size != base + 3u + 2u + 2u * (list.analytic - 2u) + 6u ||
        worldGrid.words[base] != 0x574c4431u) return 0u;
    return base;
}
#endif

// WLG2 binds one metadata record beyond the authored lights in the main SSBO.
// It never participates in individual light queries or mesh ownership.
bool worldGridMetaBound() {
    return uint(worldLights.records.length()) == worldLights.header.y + 1u;
}

// All consumers visit ordinals in increasing order. Empty global lists and
// WLG1 keep the original direct indexing path.
uint worldCandidateIndex(inout WorldLightCandidates list, uint ordinal) {
    if (list.first == 0u) return ordinal;
    if (ordinal >= list.analytic) return worldAnalyticCount() + ordinal - list.analytic;
    if (list.globalEnd == 0u) return worldGrid.words[list.first + ordinal];
    if (list.globalFirst < list.globalEnd &&
        (list.first == list.localEnd || worldGrid.words[list.globalFirst] < worldGrid.words[list.first]))
        return worldGrid.words[list.globalFirst++];
    return worldGrid.words[list.first++];
}

#ifdef PRIMAL_P4_LIGHT_AUDIT
// WLA2. Only compiled for the explicit Vulkan capture variants. The first
// query in each consumer publishes its own shader-visible table. Histograms
// include every query. The UID probes use deterministic receiver coordinates.
uint auditBlock = 0u;
uint auditProbe = 0u;
uint auditEntry = 0u;
uint auditRoute = 0u; // full, in-grid, overflow, outside
uint auditReason = 0u;
uint auditLevel = 0u; // 1..4 for an actual WLG2 lookup

uint worldAuditWords(uint capacity) {
    return 272u + capacity + 16u * (13u + 2u * capacity);
}

void worldAuditQuery(WorldLightCandidates list, vec3 p, uvec2 xy, uint path, uint probe) {
    auditProbe = 0u;
    auditBlock = 0u;
    // The three capture blocks trail the bound range. A damaged or truncated
    // grid must never redirect diagnostic writes into a candidate slice.
    uint size = uint(worldGrid.words.length());
    uint visible = worldAnalyticCount();
    uint blockSize = worldAuditWords(visible);
    if (size < 3u * blockSize) return;
    uint block = size - (3u - PRIMAL_P4_LIGHT_AUDIT) * blockSize;
    if (worldGrid.words[block] != 0x574c4132u || worldGrid.words[block + 1u] != visible) return;
    uint capacity = visible;
    uint stride = 13u + 2u * capacity;
    auditBlock = block;
    if (auditReason != 0u) atomicOr(worldGrid.words[block + 13u], auditReason);
    if (atomicAdd(worldGrid.words[block + 2u], 1u) == 0u) {
        worldGrid.words[block + 3u] = visible;
        worldGrid.words[block + 4u] = uint(worldLights.records.length());
        for (uint i = 0u; i < visible; ++i)
            worldGrid.words[block + 272u + i] = worldLights.records[i].identity.x;
    }
    atomicAdd(worldGrid.words[block + 5u + auditRoute], 1u);
    atomicAdd(worldGrid.words[block + 14u + min(257u, list.analytic)], 1u);
    if (probe >= 16u) return;
    uint dst = block + 272u + capacity + probe * stride;
    if (atomicAdd(worldGrid.words[dst], 1u) != 0u) return;
    worldGrid.words[dst + 1u] = xy.x;
    worldGrid.words[dst + 2u] = xy.y;
    worldGrid.words[dst + 3u] = path;
    worldGrid.words[dst + 4u] = auditRoute;
    worldGrid.words[dst + 5u] = list.analytic;
    for (uint a = 0u; a < 3u; ++a) worldGrid.words[dst + 6u + a] = floatBitsToUint(p[a]);
    worldGrid.words[dst + 12u] = auditLevel;
    auditProbe = dst;
    auditEntry = dst + 11u;
}

void worldAuditLinear(vec3 value) {
    if (auditProbe == 0u) return;
    for (uint a = 0u; a < 3u; ++a) worldGrid.words[auditProbe + 9u + a] = floatBitsToUint(value[a]);
}

// 1080p with 2,501 shadow casters can exceed 2^32 visibility queries.
// Word 12 holds one carry byte per counter on devices without 64-bit atomics.
void worldAuditVisibility(uint counter) {
    if (auditBlock != 0u && atomicAdd(worldGrid.words[auditBlock + 9u + counter], 1u) == 0xffffffffu)
        atomicAdd(worldGrid.words[auditBlock + 12u], 1u << (8u * counter));
}

void worldAuditCandidate(uint index, uint uid) {
    if (auditProbe == 0u) return;
    auditEntry += 2u;
    worldGrid.words[auditEntry] = uid;
    worldGrid.words[auditEntry + 1u] = index;
}
#endif

// WLA2 reason bits distinguish a rejected chain from normal full traversal.
const uint wlgHeader = 1u, wlgLength = 2u, wlgGeneration = 4u, wlgLayout = 8u;
const uint wlgSlot = 16u, wlgIndex = 32u, wlgPrecision = 64u;
const uint wlgOverflow = 128u, wlgOutside = 256u;
WorldLightCandidates worldGridFallback(WorldLightCandidates allLights, uint reason) {
#ifdef PRIMAL_P4_LIGHT_AUDIT
    auditReason = reason;
    auditRoute = reason == wlgOverflow ? 2u : (reason == wlgOutside ? 3u : 0u);
#endif
    return allLights;
}

WorldLightCandidates worldGrid2Candidates(vec3 p, WorldLightCandidates allLights) {
    const uint levels = 4u, cells = 4096u, header = 52u;
    uint analytic = allLights.analytic;
    if (!worldGridMetaBound() || worldLights.header.y != analytic)
        return worldGridFallback(allLights, wlgHeader);
    WorldLightRecord meta = worldLights.records[analytic];
    uint size = uint(worldGrid.words.length());
#ifdef PRIMAL_P4_LIGHT_AUDIT
    uint suffix = 3u * worldAuditWords(analytic);
    // The audit shader also runs during warmup, when the host binds only
    // the production grid. A capture appends exactly three audit blocks.
    if (size != meta.identity.z) {
        if (size < suffix) return worldGridFallback(allLights, wlgLength);
        size -= suffix;
    }
#endif
    if (size < header || size != meta.identity.z || worldGrid.words[2] != size)
        return worldGridFallback(allLights, wlgLength);
    if (meta.identity.x != 0x574c4d32u || meta.identity.y != 1u || meta.identity.w != analytic ||
        worldGrid.words[0] != 0x574c4732u || worldGrid.words[1] != meta.identity.y ||
        worldGrid.words[3] != analytic || worldGrid.words[4] != levels || worldGrid.words[5] != 16u)
        return worldGridFallback(allLights, wlgHeader);
    if (uvec4(worldGrid.words[10], worldGrid.words[11], worldGrid.words[12], worldGrid.words[13]) !=
            floatBitsToUint(meta.positionRange) ||
        uvec2(worldGrid.words[14], worldGrid.words[15]) != floatBitsToUint(meta.colorIntensity.xy))
        return worldGridFallback(allLights, wlgGeneration);

    // Exact fixed strides bound every directory and slice before dereference.
    uint cap = worldGrid.words[6], globals = worldGrid.words[7], globalCount = worldGrid.words[8];
    if (cap == 0u || cap > 256u) return worldGridFallback(allLights, wlgLayout);
    uint layerWords = cells * (2u + cap);
    float width = uintBitsToFloat(worldGrid.words[9]);
    if (globals != header + levels * layerWords || globals > size || globalCount != size - globals ||
        globalCount > analytic || !(width > 0.0) || isinf(width))
        return worldGridFallback(allLights, wlgLayout);
    for (uint level = 0u; level < levels; ++level, width *= 2.0) {
        uint d = 16u + 9u * level;
        ivec3 origin = ivec3(worldGrid.words[d], worldGrid.words[d+1u], worldGrid.words[d+2u]);
        vec3 metres = uintBitsToFloat(uvec3(worldGrid.words[d+3u], worldGrid.words[d+4u], worldGrid.words[d+5u]));
        float inv = uintBitsToFloat(worldGrid.words[d+6u]);
        uint dir = worldGrid.words[d+7u], slots = worldGrid.words[d+8u];
        if (dir != header + level * layerWords || slots != dir + 2u * cells ||
            any(greaterThan(origin, ivec3(2147483631))) || metres != vec3(origin) * width ||
            !(inv > 0.0) || inv != 1.0 / width)
            return worldGridFallback(allLights, wlgLayout);
        vec3 q = p * inv;
        if (any(isnan(q)) || any(greaterThanEqual(abs(q), vec3(8388608.0))))
            return worldGridFallback(allLights, wlgPrecision);
        ivec3 c = ivec3(floor(q));
        if (any(lessThan(c, origin)) || any(greaterThanEqual(c, origin + 16))) continue;
#ifdef PRIMAL_P4_LIGHT_AUDIT
        auditLevel = level + 1u;
#endif
        uvec3 ring = uvec3(c) & 15u;
        uint slot = ring.x | (ring.y << 4u) | (ring.z << 8u);
        uint tag = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u;
        uint count = worldGrid.words[dir + 2u * slot];
        if (worldGrid.words[dir + 2u * slot + 1u] != tag) return worldGridFallback(allLights, wlgSlot);
        if (count == 0xffffffffu) return worldGridFallback(allLights, wlgOverflow);
        if (count > cap || count > analytic - globalCount) return worldGridFallback(allLights, wlgSlot);
        uint first = slots + slot * cap;
        uint n = count + globalCount;
        WorldLightCandidates list = WorldLightCandidates(first, n, n + (allLights.count - analytic),
                                                          first + count, globals, globalCount == 0u ? 0u : size);

        // Validate the entire selected chain before the first lighting sample.
        // Strictly increasing merged indices also exclude local/global duplicates.
        WorldLightCandidates checkList = list;
        uint previous = 0u;
        for (uint i = 0u; i < n; ++i) {
            uint index = worldCandidateIndex(checkList, i);
            if (index >= analytic || (i != 0u && index <= previous))
                return worldGridFallback(allLights, wlgIndex);
            previous = index;
        }
#ifdef PRIMAL_P4_LIGHT_AUDIT
        auditRoute = 1u;
#endif
        return list;
    }
    return worldGridFallback(allLights, wlgOutside);
}

WorldLightCandidates worldLightCandidates(vec3 p) {
#ifdef PRIMAL_P4_LIGHT_AUDIT
    auditRoute = 0u;
    auditReason = 0u;
    auditLevel = 0u;
#endif
    uint analytic=worldAnalyticCount(), total=worldLightCount();
    WorldLightCandidates allLights=WorldLightCandidates(0u,analytic,total,0u,0u,0u);
    if (worldGridMetaBound() || (worldGrid.words.length() > 0 && worldGrid.words[0] == 0x574c4732u))
        return worldGrid2Candidates(p, allLights);
    if (worldGrid.words.length()<20 || worldGrid.words[0]!=0x574c4731u || worldGrid.words[3]!=analytic) return allLights;
    uint side=worldGrid.words[1];
    vec3 origin=uintBitsToFloat(uvec3(worldGrid.words[4],worldGrid.words[5],worldGrid.words[6]));
    vec3 inv=uintBitsToFloat(uvec3(worldGrid.words[8],worldGrid.words[9],worldGrid.words[10]));
    vec3 q=floor((p-origin)*inv);
#ifdef PRIMAL_P4_LIGHT_AUDIT
    auditRoute = 3u;
#endif
    if (any(isnan(q)) || any(isinf(q)) || any(lessThan(q,vec3(0))) || any(greaterThanEqual(q,vec3(side)))) return allLights;
    uvec3 cell=uvec3(q);
    uint at=20u+2u*(cell.x+side*(cell.y+side*cell.z));
    uint first=worldGrid.words[at], count=worldGrid.words[at+1u];
#ifdef WORLD_GRID_AUDIT
    if (worldGrid.words[14]==1u) {
        atomicAdd(worldGrid.words[15],1u); // actual SC queries within the grid
        if (count==0xffffffffu) atomicAdd(worldGrid.words[16],1u); // actual full-scan fallbacks
        atomicAdd(worldGrid.words[17],count==0xffffffffu ? analytic : count);
    }
#endif
#ifdef PRIMAL_P4_LIGHT_AUDIT
    auditRoute = count == 0xffffffffu ? 2u : 1u;
#endif
    if (count==0xffffffffu) return allLights;
    return WorldLightCandidates(first,count,count+total-analytic,0u,0u,0u);
}

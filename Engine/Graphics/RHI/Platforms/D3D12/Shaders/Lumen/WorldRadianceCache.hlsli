// The host inserts a UAV barrier between stages. Addresses are uint offsets in
// the work UAV, after the original mask, ray counters and 16 audit words.
// Per request: full key[8], position[3], score, validity and assigned address.
// Per cell: full key[8], E2.rgb, sample weight, claim, representative, age.
#define RC_LOAD(i) workBuf.Load(4u * (i))
#define RC_STORE(i,v) workBuf.Store(4u * (i), (v))
#define RC_ADD(i,v) workBuf.InterlockedAdd(4u * (i), (v))

uint generation = revision.x;
bool previousValid = revision.y != 0u;
uint tileCount = grid.x * grid.y;
uint requestId = 64u * tileIndex + lane;
uint stats = 3u * tileCount;
uint requests = stats + 16u;
uint cells = requests + 16u * 64u * tileCount;
uint jobs = cells + 32u * rc.y;
uint nextTable = cells + 16u * rc.y * (rc.z & 1u);
uint prevTable = cells + 16u * rc.y * (1u - (rc.z & 1u));
uint req = requests + requestId * 16u;
const uint occupied = 0xffffffffu;
bool cacheHit = false;
float3 cachedE = 0.0f;

if (rc.x == 1u) {
    // Carry forward only a complete generation. Eviction never mutates the
    // previous publication. An empty probe inside a cluster is not a terminator.
    if (requestId < 16u) RC_STORE(stats + requestId, requestId == 15u ? generation : 0u);
    for (uint s = requestId; s < rc.y; s += tileCount * 64u) {
        uint dst = nextTable + s * 16u;
        uint src = prevTable + s * 16u;
        bool keep = false;
        if (previousValid && RC_LOAD(src + 12u) == occupied && RC_LOAD(src + 7u) == generation &&
            rc.z - RC_LOAD(src + 14u) <= 96u && RC_LOAD(src + 11u) >= 8192u)
            keep = true;
        if (keep) {
            for (uint j = 0u; j < 15u; ++j) RC_STORE(dst + j, RC_LOAD(src + j));
        } else {
            RC_STORE(dst + 12u, 0u);
            RC_STORE(dst + 13u, occupied);
            RC_STORE(dst + 11u, 0u);
        }
    }
    RC_STORE(req + 12u, 0u);
    RC_STORE(req + 13u, 0u);
    RC_STORE(req + 14u, 0u);
    if (phase == 0u) return;
    uint age = phase - 1u;
    int2 fine = int2(grid) * 8;
    int2 xy = tile * 8 + int2(int(lane & 7u), int(lane >> 3u));
    float2 off = float2((float(age) + 0.5) / 16.0, frac(wbUnitPhase(age) + 1.0 / 32.0));
    int2 pixel = clamp(int2((float2(xy) + off) / float2(fine) * float2(full)), int2(0, 0), full - 1);
    float depth = receiverDepth.Load(int3(pixel, 0)).r;
    if (!(depth < 1.0) || counts.z == 0u || !wlSceneAvailable(wlTableHeader().z == 1u)) return;
    float3 p = wbWorldAt(float2(pixel), depth, float2(full));
    float3 raw = receiverNormal.Load(int3(pixel, 0)).xyz;
    float3 n = normalize(raw * 2.0 - 1.0);
    // A short reverse ray certifies the owner of this GBuffer sample.
    WLHit surface;
    uint material;
    float2 uv;
    RC_STORE(req + 14u, 1u);
    int hit = wlGeometryFirstHit(p + n * 0.001f, -n, 0.00001f, 0.002f, surface);
    if (hit != 1 || !wlSurfaceUV(surface.owner, surface.primitive, surface.bary, material, uv)) return;
    // World-anchored levels are independent of the camera. Keep side and
    // material separate even when both surfaces occupy the very same cell.
    float radius = max(abs(p.x), max(abs(p.y), abs(p.z)));
    uint level = radius < 16.0 ? 0u : radius < 64.0 ? 1u : 2u;
    float3 scaled = p * (8.0 / float(1u << level));
    float3 rounded = floor(scaled + 0.5);
    float3 delta = scaled - rounded;
    for (uint j = 0u; j < 3u; ++j) {
        RC_STORE(req + j, uint(int(rounded[j])));
        RC_STORE(req + 8u + j, asuint(p[j]));
    }
    RC_STORE(req + 3u, level | (surface.front ? 4u : 0u));
    RC_STORE(req + 4u, surface.owner);
    // Card and GBuffer reads can differ by one ULP at an oct16 rounding tie.
    // Compare the original RGB8 in propagation mode. Keep the solver's oct16
    // in the spare request word, outside the eight-word key.
    uint solverNormal = wbPackUnorm2x16(wbOctEncode(n));
    RC_STORE(req + 5u, onlyThird ? wbPackUnorm4x8(float4(raw, 1.0f)) : solverNormal);
    if (onlyThird) RC_STORE(req + 15u, solverNormal);
    RC_STORE(req + 6u, material);
    RC_STORE(req + 7u, generation);
    RC_STORE(req + 11u, (uint(min(65535.0, dot(delta, delta) * 65535.0)) << 16u) | requestId);
    RC_STORE(req + 12u, 1u);
    return;
}
if (rc.x == 2u) {
    if (RC_LOAD(req + 14u) != 0u) { RC_ADD(stats + 11u, 1u); }
    if (RC_LOAD(req + 12u) == 0u) { RC_ADD(stats + 12u, 1u); return; }
    RC_ADD(stats, 1u);
    uint hashKey = 2166136261u;
    for (uint j = 0u; j < 8u; ++j) hashKey = (hashKey ^ RC_LOAD(req + j)) * 16777619u;
    hashKey ^= hashKey >> 16u;
    uint probes = min(rc.y, 8u);
    // Search retained cells first. New claims point at immutable requests,
    // so no lane waits for another workgroup to finish writing its payload.
    for (uint passId = 0u; passId < 2u; ++passId) {
        for (uint probe = 0u; probe < probes; ++probe) {
            uint slot = nextTable + ((hashKey + probe) & (rc.y - 1u)) * 16u;
            uint prior = 0u;
            if (passId == 0u) {
                workBuf.InterlockedAdd(4u * (slot + 12u), 0u, prior);
                if (prior != occupied) continue;
            } else {
                workBuf.InterlockedCompareExchange(4u * (slot + 12u), 0u, requestId + 1u, prior);
                if (prior == occupied) continue;
            }
            if (prior != 0u) {
                uint refKey = prior == occupied ? slot : requests + (prior - 1u) * 16u;
                bool same = true;
                for (uint j = 0u; j < 8u; ++j) same = same && RC_LOAD(refKey + j) == RC_LOAD(req + j);
                if (!same) { RC_ADD(stats + 3u, 1u); continue; }
                if (prior == occupied) {
                    RC_ADD(stats + 1u, 1u);
                    workBuf.InterlockedMax(4u * (slot + 14u), rc.z);
                } else {
                    RC_ADD(stats + 2u, 1u);
                }
            }
            if (prior != occupied) workBuf.InterlockedMin(4u * (slot + 13u), RC_LOAD(req + 11u));
            RC_STORE(req + 13u, slot);
            return;
        }
    }
    RC_ADD(stats + 5u, 1u);
    return;
}
if (rc.x == 3u) {
    for (uint s = requestId; s < rc.y; s += tileCount * 64u) {
        uint dst = nextTable + s * 16u;
        uint ticket = RC_LOAD(dst + 12u);
        if (ticket == occupied) { RC_ADD(stats + 14u, 1u); continue; }
        if (ticket == 0u) continue;
        uint job;
        workBuf.InterlockedAdd(4u * (stats + 4u), 1u, job);
        if (job >= rc.w) {
            RC_STORE(dst + 12u, 0u);
            RC_ADD(stats + 6u, 1u);
        } else {
            RC_STORE(jobs + job, dst);
        }
    }
    return;
}
const bool activeCache = rc.y != 0u;
const bool cacheFull = activeCache && RC_LOAD(stats + 5u) != 0u &&
                       RC_LOAD(stats + 4u) + RC_LOAD(stats + 14u) == rc.y;
if (rc.x == 4u) {
    // A group solves one distinct surface sample with the unmodified P5A
    // integral. A saturated table rejects the tail for the complete view.
    if (cacheFull || tileIndex >= min(rc.w, RC_LOAD(stats + 4u))) return;
    uint dst = RC_LOAD(jobs + tileIndex);
    uint rep = requests + (RC_LOAD(dst + 13u) & 65535u) * 16u;
    float3 p;
    for (uint j = 0u; j < 3u; ++j) p[j] = asfloat(RC_LOAD(rep + 8u + j));
    uint enc = RC_LOAD(rep + (onlyThird ? 15u : 5u));
    float3 n = wbOctDecode(float2(enc & 65535u, enc >> 16u) / 65535.0f);
    float3 origin = p + n * 0.0002;
    WLNode root = wlLoadTopNode(0u);
    float farT = length(max(abs(root.hi.xyz - origin), abs(root.lo.xyz - origin))) + 0.01;
    if (lane == 0u) g_guideCone = wbSpotHitSphere(p, root);
    GroupMemoryBarrierWithGroupSync();
    float3 e = 0.0f;
    for (uint i = lane; i < 256u; i += 64u)
        e += wbSecondOrder(origin, n, farT, root, g_guideCone, i, 256u, primaryRays, secondaryRays);
    g_sums[lane] = float4(e, float(secondaryRays));
    g_sharedCounts[lane] = primaryRays;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            g_sums[lane] += g_sums[lane + stride];
            g_sharedCounts[lane] += g_sharedCounts[lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u) {
        RC_ADD(stats + 9u, g_sharedCounts[0]);
        RC_ADD(stats + 10u, uint(g_sums[0].w));
        float3 irradiance = g_sums[0].xyz * (BOUNCE_PI / 256.0);
        if (any(isnan(irradiance)) || any(isinf(irradiance))) {
            RC_STORE(dst + 12u, 0u);
            return;
        }
        for (uint j = 0u; j < 8u; ++j) RC_STORE(dst + j, RC_LOAD(rep + j));
        for (uint j = 0u; j < 3u; ++j) RC_STORE(dst + 8u + j, asuint(irradiance[j]));
        RC_STORE(dst + 11u, g_sharedCounts[0]);
        RC_STORE(dst + 12u, occupied);
        RC_STORE(dst + 14u, rc.z);
        RC_ADD(stats + 7u, 1u);
    }
    return;
}
if (activeCache) {
    uint addr = RC_LOAD(req + 13u);
    if (addr != 0u && !cacheFull) {
        cacheHit = RC_LOAD(addr + 12u) == occupied && RC_LOAD(addr + 11u) >= 8192u;
        if (cacheHit) {
            for (uint j = 0u; j < 3u; ++j) cachedE[j] = asfloat(RC_LOAD(addr + 8u + j));
            RC_ADD(stats + 13u, 1u);
        }
    }
    if (!cacheHit) { RC_ADD(stats + 8u, 1u); }
}

#undef RC_LOAD
#undef RC_STORE
#undef RC_ADD

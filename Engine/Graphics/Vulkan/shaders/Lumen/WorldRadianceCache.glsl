// Each dispatch ends at a host compute barrier. Addresses are uint offsets in
// the work UAV, after the original mask, ray counters and 16 audit words.
// Per request: full key[8], position[3], score, validity and assigned address.
// Per cell: full key[8], E2.rgb, sample weight, claim, representative, age.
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
vec3 cachedE = vec3(0.0);

if (rc.x == 1u) {
    // Carry forward only a complete generation. Eviction never mutates the
    // previous publication. An empty probe inside a cluster is not a terminator.
    if (requestId < 16u) STORE(stats + requestId, requestId == 15u ? generation : 0u);
    for (uint s = requestId; s < rc.y; s += tileCount * 64u) {
        uint dst = nextTable + s * 16u;
        uint src = prevTable + s * 16u;
        bool keep = false;
        if (previousValid && LOAD(src + 12u) == occupied && LOAD(src + 7u) == generation &&
            rc.z - LOAD(src + 14u) <= 96u && LOAD(src + 11u) >= 8192u)
            keep = true;
        if (keep) {
            for (uint j = 0u; j < 15u; ++j) STORE(dst + j, LOAD(src + j));
        } else {
            STORE(dst + 12u, 0u);
            STORE(dst + 13u, occupied);
            STORE(dst + 11u, 0u);
        }
    }
    STORE(req + 12u, 0u);
    STORE(req + 13u, 0u);
    STORE(req + 14u, 0u);
    if (phase == 0u) return;
    uint age = phase - 1u;
    ivec2 fine = ivec2(grid) * 8;
    ivec2 xy = tile * 8 + ivec2(int(lane & 7u), int(lane >> 3u));
    vec2 off = vec2((float(age) + 0.5) / 16.0, fract(unitPhase(age) + 1.0 / 32.0));
    ivec2 pixel = clamp(ivec2((vec2(xy) + off) / vec2(fine) * vec2(full)), ivec2(0), full - 1);
    float depth = texelFetch(receiverDepth, pixel, 0).r;
    if (!(depth < 1.0) || frame.counts.z == 0u || !lightSceneAvailable(worldLights.header.z == 1u)) return;
    vec3 p = worldAt(vec2(pixel), depth, vec2(full));
    vec3 raw = texelFetch(receiverNormal, pixel, 0).xyz;
    vec3 n = normalize(raw * 2.0 - 1.0);
    // A short reverse ray certifies the owner of this GBuffer sample.
    float t;
    uint owner, primitive, material;
    vec2 uv;
    STORE(req + 14u, 1u);
    int hit = geometryFirstHit(p + n * 0.001, -n, 0.00001, 0.002, t, owner, primitive);
    if (hit != 1 || !worldSurfaceUV(owner, primitive, worldClosestBary, material, uv)) return;
    // World-anchored levels are independent of the camera. Keep side and
    // material separate even when both surfaces occupy the very same cell.
    vec3 delta;
    uvec4 coord = cellAddress(p, worldClosestFront ? 4u : 0u, delta);
    for (uint j = 0u; j < 4u; ++j) STORE(req + j, coord[j]);
    for (uint j = 0u; j < 3u; ++j) STORE(req + 8u + j, floatBitsToUint(p[j]));
    STORE(req + 4u, owner);
    // Card and GBuffer reads can differ by one ULP at an oct16 rounding tie.
    // Compare the original RGB8 in propagation mode. Keep the solver's oct16
    // in the spare request word, outside the eight-word key.
    uint solverNormal = packUnorm2x16(octEncode(n));
    STORE(req + 5u, onlyThird ? packUnorm4x8(vec4(raw, 1.0)) : solverNormal);
    if (onlyThird) STORE(req + 15u, solverNormal);
    STORE(req + 6u, material);
    STORE(req + 7u, generation);
    STORE(req + 11u, (uint(min(65535.0, dot(delta, delta) * 65535.0)) << 16u) | requestId);
    STORE(req + 12u, 1u);
    return;
}
if (rc.x == 2u) {
    if (LOAD(req + 14u) != 0u) { ADD(stats + 11u, 1u); }
    if (LOAD(req + 12u) == 0u) { ADD(stats + 12u, 1u); return; }
    ADD(stats, 1u);
    uint hashKey = keyHash(loadKey(req), loadKey(req + 4u));
    uint probes = min(rc.y, 8u);
    // Search retained cells first. New claims point at immutable requests,
    // so no lane waits for another workgroup to finish writing its payload.
    for (uint passId = 0u; passId < 2u; ++passId) {
        for (uint probe = 0u; probe < probes; ++probe) {
            uint slot = nextTable + ((hashKey + probe) & (rc.y - 1u)) * 16u;
            uint prior = 0u;
            if (passId == 0u) {
                prior = ATOMIC_READ(slot + 12u);
                if (prior != occupied) continue;
            } else {
                CLAIM(slot + 12u, requestId + 1u, prior);
                if (prior == occupied) continue;
            }
            if (prior != 0u) {
                uint refKey = prior == occupied ? slot : requests + (prior - 1u) * 16u;
                bool same = true;
                for (uint j = 0u; j < 8u; ++j) same = same && LOAD(refKey + j) == LOAD(req + j);
                if (!same) { ADD(stats + 3u, 1u); continue; }
                if (prior == occupied) { ADD(stats + 1u, 1u); STAMP(slot + 14u, rc.z); }
                else { ADD(stats + 2u, 1u); }
            }
            if (prior != occupied) MINIMUM(slot + 13u, LOAD(req + 11u));
            STORE(req + 13u, slot);
            return;
        }
    }
    ADD(stats + 5u, 1u);
    return;
}
if (rc.x == 3u) {
    for (uint s = requestId; s < rc.y; s += tileCount * 64u) {
        uint dst = nextTable + s * 16u;
        uint ticket = LOAD(dst + 12u);
        if (ticket == occupied) { ADD(stats + 14u, 1u); continue; }
        if (ticket == 0u) continue;
        uint job;
        RESERVE(stats + 4u, job);
        if (job >= rc.w) {
            STORE(dst + 12u, 0u);
            ADD(stats + 6u, 1u);
        } else {
            STORE(jobs + job, dst);
        }
    }
    return;
}
if (rc.x == 4u) {
    // A group solves one distinct surface sample with the unmodified P5A
    // integral. A saturated table rejects the tail for the complete view.
    if (tileIndex >= min(rc.w, LOAD(stats + 4u)) ||
        (LOAD(stats + 5u) != 0u && LOAD(stats + 4u) + LOAD(stats + 14u) == rc.y)) return;
    uint dst = LOAD(jobs + tileIndex);
    uint rep = requests + (LOAD(dst + 13u) & 65535u) * 16u;
    vec3 p;
    for (uint j = 0u; j < 3u; ++j) p[j] = uintBitsToFloat(LOAD(rep + 8u + j));
    vec3 n = octDecode(unpackUnorm2x16(LOAD(rep + (onlyThird ? 15u : 5u))));
    vec3 origin = p + n * 0.0002;
    GeometryNode root = geometryTop.data[0];
    float farT = length(max(abs(root.hi.xyz - origin), abs(root.lo.xyz - origin))) + 0.01;
    if (lane == 0u) guideCone = spotHitSphere(p, root);
    barrier();
    vec3 e = vec3(0.0);
    for (uint i = lane; i < 256u; i += 64u)
        e += secondOrder(origin, n, farT, root, guideCone, i, 256u, primaryRays, secondaryRays);
    sums[lane] = vec4(e, float(secondaryRays));
    sharedCounts[lane] = primaryRays;
    barrier();
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            sums[lane] += sums[lane + stride];
            sharedCounts[lane] += sharedCounts[lane + stride];
        }
        barrier();
    }
    if (lane == 0u) {
        ADD(stats + 9u, sharedCounts[0]);
        ADD(stats + 10u, uint(sums[0].w));
        vec3 irradiance = sums[0].xyz * (bouncePi / 256.0);
        if (any(isnan(irradiance)) || any(isinf(irradiance))) {
            STORE(dst + 12u, 0u);
            return;
        }
        for (uint j = 0u; j < 8u; ++j) STORE(dst + j, LOAD(rep + j));
        for (uint j = 0u; j < 3u; ++j) STORE(dst + 8u + j, floatBitsToUint(irradiance[j]));
        STORE(dst + 11u, sharedCounts[0]);
        STORE(dst + 12u, occupied);
        STORE(dst + 14u, rc.z);
        ADD(stats + 7u, 1u);
    }
    return;
}
bool cacheFull = rc.y != 0u && LOAD(stats + 5u) != 0u && LOAD(stats + 4u) + LOAD(stats + 14u) == rc.y;
if (rc.y != 0u) {
    uint addr = LOAD(req + 13u);
    if (addr != 0u && !cacheFull) {
        cacheHit = LOAD(addr + 12u) == occupied && LOAD(addr + 11u) >= 8192u;
        if (cacheHit) {
            for (uint j = 0u; j < 3u; ++j) cachedE[j] = uintBitsToFloat(LOAD(addr + 8u + j));
            ADD(stats + 13u, 1u);
        }
    }
    if (!cacheHit) { ADD(stats + 8u, 1u); }
}

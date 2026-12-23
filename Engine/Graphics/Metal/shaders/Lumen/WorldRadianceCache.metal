// Included inside worldBounceReference, after resource bindings and shared scratch.
#ifdef PRIMAL_WORLD_RADIANCE_CACHE
uint4 rc = frame.rc;
uint generation = frame.revision.x;
bool previousValid = frame.revision.y != 0u;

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
device atomic_uint* words = reinterpret_cast<device atomic_uint*>(work);

if (rc.x == 1u) {
    // Carry forward only a complete generation. Eviction never mutates the
    // previous publication. An empty probe inside a cluster is not a terminator.
    if (requestId < 16u) work[stats + requestId] = requestId == 15u ? generation : 0u;
    for (uint s = requestId; s < rc.y; s += tileCount * 64u) {
        uint dst = nextTable + s * 16u;
        uint src = prevTable + s * 16u;
        bool keep = false;
        if (previousValid && work[src + 12u] == occupied && work[src + 7u] == generation &&
            rc.z - work[src + 14u] <= 96u && work[src + 11u] >= 8192u)
            keep = true;
        if (keep) {
            for (uint j = 0u; j < 15u; ++j) work[dst + j] = work[src + j];
        } else {
            work[dst + 12u] = 0u;
            work[dst + 13u] = occupied;
            work[dst + 11u] = 0u;
        }
    }
    work[req + 12u] = 0u;
    work[req + 13u] = 0u;
    work[req + 14u] = 0u;
    if (phase == 0u) return;
    uint age = phase - 1u;
    int2 fine = int2(grid) * 8;
    int2 xy = tile * 8 + int2(int(lane & 7u), int(lane >> 3u));
    float2 off = float2((float(age) + 0.5f) / 16.0f, fract(unitPhase(age) + 1.0f / 32.0f));
    int2 pixel = clamp(int2((float2(xy) + off) / float2(fine) * float2(full)), int2(0), full - 1);
    float depth = receiverDepth.read(uint2(pixel), 0);
    if (!(depth < 1.0f) || frame.counts.z == 0u || !wlSceneAvailable(ctx, worldLights->header.z == 1u)) return;
    float3 p = worldAt(frame, float2(pixel), depth, float2(full));
    float3 raw = receiverNormal.read(uint2(pixel), 0).xyz;
    float3 n = normalize(raw * 2.0f - 1.0f);
    // A short reverse ray certifies the owner of this GBuffer sample.
    float t;
    uint owner, primitive, material;
    float2 uv;
    work[req + 14u] = 1u;
    int hit = wlGeometryFirstHit(ctx, p + n * 0.001f, -n, 0.00001f, 0.002f, t, owner, primitive);
    if (hit != 1 || !wlSurfaceUV(ctx, owner, primitive, ctx.closestBary, material, uv)) return;
    // World-anchored levels are independent of the camera. Keep side and
    // material separate even when both surfaces occupy the very same cell.
    float3 delta;
    uint4 coord = cellAddress(p, ctx.closestFront ? 4u : 0u, delta);
    for (uint j = 0u; j < 4u; ++j) work[req + j] = coord[j];
    for (uint j = 0u; j < 3u; ++j) work[req + 8u + j] = as_type<uint>(p[j]);
    work[req + 4u] = owner;
    // Card and GBuffer reads can differ by one ULP at an oct16 rounding tie.
    // Compare the original RGB8 in propagation mode. Keep the solver's oct16
    // in the spare request word, outside the eight-word key.
    uint solverNormal = pack_float_to_unorm2x16(octEncode(n));
    work[req + 5u] = onlyThird ? pack_float_to_unorm4x8(float4(raw, 1.0f)) : solverNormal;
    if (onlyThird) work[req + 15u] = solverNormal;
    work[req + 6u] = material;
    work[req + 7u] = generation;
    work[req + 11u] = (uint(min(65535.0f, dot(delta, delta) * 65535.0f)) << 16u) | requestId;
    work[req + 12u] = 1u;
    return;
}
if (rc.x == 2u) {
    if (work[req + 14u] != 0u) { atomic_fetch_add_explicit(words + stats + 11u, 1u, memory_order_relaxed); }
    if (work[req + 12u] == 0u) { atomic_fetch_add_explicit(words + stats + 12u, 1u, memory_order_relaxed); return; }
    atomic_fetch_add_explicit(words + stats, 1u, memory_order_relaxed);
    uint hashKey = keyHash(loadKey(work + req), loadKey(work + req + 4u));
    uint probes = min(rc.y, 8u);
    // Search retained cells first. New claims point at immutable requests,
    // so no lane waits for another workgroup to finish writing its payload.
    for (uint passId = 0u; passId < 2u; ++passId) {
        for (uint probe = 0u; probe < probes; ++probe) {
            uint slot = nextTable + ((hashKey + probe) & (rc.y - 1u)) * 16u;
            uint prior = 0u;
            if (passId == 0u) {
                prior = atomic_load_explicit(words + slot + 12u, memory_order_relaxed);
                if (prior != occupied) continue;
            } else {
                // Metal only offers weak CAS. A zero observed on failure is
                // spurious. No lane waits for another group to publish a key.
                while (prior == 0u && !atomic_compare_exchange_weak_explicit(
                    words + slot + 12u, &prior, requestId + 1u, memory_order_relaxed, memory_order_relaxed)) {}
                if (prior == occupied) continue;
            }
            if (prior != 0u) {
                uint refKey = prior == occupied ? slot : requests + (prior - 1u) * 16u;
                bool same = true;
                for (uint j = 0u; j < 8u; ++j) same = same && work[refKey + j] == work[req + j];
                if (!same) { atomic_fetch_add_explicit(words + stats + 3u, 1u, memory_order_relaxed); continue; }
                if (prior == occupied) {
                    atomic_fetch_add_explicit(words + stats + 1u, 1u, memory_order_relaxed);
                    atomic_fetch_max_explicit(words + slot + 14u, rc.z, memory_order_relaxed);
                }
                else { atomic_fetch_add_explicit(words + stats + 2u, 1u, memory_order_relaxed); }
            }
            if (prior != occupied) atomic_fetch_min_explicit(words + slot + 13u, work[req + 11u], memory_order_relaxed);
            work[req + 13u] = slot;
            return;
        }
    }
    atomic_fetch_add_explicit(words + stats + 5u, 1u, memory_order_relaxed);
    return;
}
if (rc.x == 3u) {
    for (uint s = requestId; s < rc.y; s += tileCount * 64u) {
        uint dst = nextTable + s * 16u;
        uint ticket = work[dst + 12u];
        if (ticket == occupied) { atomic_fetch_add_explicit(words + stats + 14u, 1u, memory_order_relaxed); continue; }
        if (ticket == 0u) continue;
        uint job;
        job = atomic_fetch_add_explicit(words + stats + 4u, 1u, memory_order_relaxed);
        if (job >= rc.w) {
            work[dst + 12u] = 0u;
            atomic_fetch_add_explicit(words + stats + 6u, 1u, memory_order_relaxed);
        } else {
            work[jobs + job] = dst;
        }
    }
    return;
}
cacheFull = work[stats + 5u] != 0u && work[stats + 4u] + work[stats + 14u] == rc.y;
if (rc.x == 4u) {
    // A group solves one distinct surface sample with the unmodified P5A
    // integral. A saturated table rejects the tail for the complete view.
    if (tileIndex >= min(rc.w, work[stats + 4u]) || cacheFull) return;
    uint dst = work[jobs + tileIndex];
    uint rep = requests + (work[dst + 13u] & 65535u) * 16u;
    float3 p;
    for (uint j = 0u; j < 3u; ++j) p[j] = as_type<float>(work[rep + 8u + j]);
    float3 n = octDecode(unpack_unorm2x16_to_float(work[rep + (onlyThird ? 15u : 5u)]));
    float3 origin = p + n * 0.0002f;
    GeometryNode root = geometryTop[0];
    float farT = length(max(abs(root.hi.xyz - origin), abs(root.lo.xyz - origin))) + 0.01f;
    if (lane == 0u) guideCone = spotHitSphere(ctx, p, root);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 e = float3(0.0f);
    for (uint i = lane; i < 256u; i += 64u)
        e += secondOrder(ctx, frame, cards, owners, cardDepth, cardAlbedo, cardNormal,
                         diffuseSky, skySampler, origin, n, farT, root, guideCone,
                         i, 256u, primaryRays, secondaryRays);
    sums[lane] = float4(e, float(secondaryRays));
    sharedCounts[lane] = primaryRays;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            sums[lane] += sums[lane + stride];
            sharedCounts[lane] += sharedCounts[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        atomic_fetch_add_explicit(words + stats + 9u, sharedCounts[0], memory_order_relaxed);
        atomic_fetch_add_explicit(words + stats + 10u, uint(sums[0].w), memory_order_relaxed);
        float3 irradiance = sums[0].xyz * (kBouncePi / 256.0f);
        if (any(isnan(irradiance)) || any(isinf(irradiance))) {
            work[dst + 12u] = 0u;
            return;
        }
        for (uint j = 0u; j < 8u; ++j) work[dst + j] = work[rep + j];
        for (uint j = 0u; j < 3u; ++j) work[dst + 8u + j] = as_type<uint>(irradiance[j]);
        work[dst + 11u] = sharedCounts[0];
        work[dst + 12u] = occupied;
        work[dst + 14u] = rc.z;
        atomic_fetch_add_explicit(words + stats + 7u, 1u, memory_order_relaxed);
    }
    return;
}
if (onlyThird && previousValid) previous = work + prevTable;
uint addr = work[req + 13u];
if (addr != 0u && !cacheFull) {
    cacheHit = work[addr + 12u] == occupied && work[addr + 11u] >= 8192u;
    if (cacheHit) {
        for (uint j = 0u; j < 3u; ++j) cachedE[j] = as_type<float>(work[addr + 8u + j]);
        atomic_fetch_add_explicit(words + stats + 13u, 1u, memory_order_relaxed);
    }
}
if (!cacheHit) atomic_fetch_add_explicit(words + stats + 8u, 1u, memory_order_relaxed);

#endif

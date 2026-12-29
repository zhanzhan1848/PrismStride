#include <metal_stdlib>
using namespace metal;
#include "../CommonTypes.metal"
#include "SurfaceCacheData.metal"

struct ProbeRayHit {
    float3 hit_position;
    float  hit_distance;
    uint   hit_type;
    float  _pad;
};

struct IndirectResolveParams {
    SurfaceCacheParams sc_params;
    uint tile_size;
    uint rays_per_probe;
    float temporal_weight;
    uint frame_index;
    uint lookup_count;
    // B (plan §三.B): mirrors the trace refresh amortization — C++
    // IndirectResolveParamsGPU fields at offsets 68/72.
    uint refresh_stride;
    uint refresh_phase;
    // C (plan §三.C): the trace's SDF hit band — along-axis tolerance floor.
    float hit_band;
    // Vulkan-twin ABI parity（共享 C++ IndirectResolveParamsGPU 一直在此写入，
    // 旧 Metal struct 缺这三个字段读取错位——2026-09-20 F0 顺带补齐）。
    uint recon_enabled;
    uint card_count;
    uint page_table_enabled;
    // [F0 2026-09-20 能量不对称修复 A1]: tile 天空反弹源——CPU 填
    // GIDebug().sky_color_intensity × 基色梯度。回滚
    // PRIMAL_SC_TILE_SKY_OVERRIDE（旧值 = 1.1,1.152,1.2）。
    float4 tile_sky_color;
};

kernel void surfaceCacheIndirectResolve(
    uint2 global_id [[thread_position_in_grid]],
    texture2d<float, access::sample> prev_lighting [[texture(0)]],
    texture2d<float, access::read>   albedo_atlas   [[texture(1)]],
    texture2d<float, access::sample> sky_cubemap    [[texture(2)]],
    texture2d<float, access::write>  indirect_out   [[texture(3)]],
    texture2d<float, access::read>   prev_indirect_out [[texture(6)]],  // T3.3 temporal EMA
    device GlobalShaderData&           gd           [[buffer(0)]],
    constant IndirectResolveParams&    params       [[buffer(1)]],
    constant SurfaceCacheCardLookup*   lookups      [[buffer(2)]],
    constant SurfaceCacheCard*         cards        [[buffer(3)]],
    device const ProbeRayHit*          ray_hits     [[buffer(4)]],
    device atomic_uint*                tile_valid   [[buffer(5)]],   // B: per-tile validity bitmask
    device const uint*                 sc_grid_offsets [[buffer(6)]],
    device const uint*                 sc_grid_cards   [[buffer(7)]],
    texture2d<float, access::read>     depth_atlas  [[texture(7)]],  // C: capture validation
    texture2d<float, access::read>     normal_atlas [[texture(8)]])  // C: orientation
{
    uint probe_x = global_id.x;
    uint probe_y = global_id.y;
    uint tiles_x = params.sc_params.atlas_size / params.tile_size;
    uint probe_idx = probe_y * tiles_x + probe_x;

    uint rays = params.rays_per_probe;
    uint tile_size = params.tile_size;
    uint2 tile_origin = uint2(probe_x * tile_size, probe_y * tile_size);

    if (tile_origin.x >= params.sc_params.atlas_size || tile_origin.y >= params.sc_params.atlas_size) return;

    // C (plan §三.C): the tile receiver normal for the contract's orientation
    // test — the captured card face must face the same side as the querying
    // surface (two-sided walls have one card per side).
    const uint2 centerTexel = tile_origin + uint2(tile_size / 2u);
    const float3 tileNormal = octDecode(normal_atlas.read(centerTexel).rg);

    // B (plan §三.B): per-tile validity — tiles outside this frame's refresh
    // phase carry history (if valid) or explicit zeros (A=0); their stale
    // ray_hits are never consumed. hit_type >= 3 is the INVALID sentinel.
    const bool refreshed = params.refresh_stride <= 1u ||
                           (probe_idx % params.refresh_stride) == params.refresh_phase;
    const uint tvWord = probe_idx >> 5u;
    const uint tvBit = 1u << (probe_idx & 31u);
    // One uint is shared by 32 tile invocations.  Atomic access prevents
    // sibling invocations from losing each other's validity bits.
    const uint validityWord = atomic_load_explicit(&tile_valid[tvWord], memory_order_relaxed);
    const bool tileWasValid = (validityWord & tvBit) != 0u;

    float3 indirect = float3(0.0);
    uint currentRayCount = 0u;
    uint measurementCount = 0u;
    const SCGridParams scGrid = refreshed
        ? scGridDecode(
            uint4(sc_grid_offsets[0], sc_grid_offsets[1], sc_grid_offsets[2], sc_grid_offsets[3]),
            uint4(sc_grid_offsets[4], sc_grid_offsets[5], sc_grid_offsets[6], sc_grid_offsets[7]),
            uint4(sc_grid_offsets[8], sc_grid_offsets[9], sc_grid_offsets[10], sc_grid_offsets[11]))
        : SCGridParams{float3(0.0f), float3(0.0f), uint3(0u), 1.0f, 0u};

    for (uint r = 0; r < rays && refreshed; ++r) {
        uint hit_idx = probe_idx * rays + r;
        float3 hit_pos = ray_hits[hit_idx].hit_position;
        uint hit_type = ray_hits[hit_idx].hit_type;
        float3 radiance = float3(0.0);

        // D (plan §三.D): 3 = cone-occluded — occluder proven, position
        // unknown. Count with ZERO radiance (no sky through the occluder, no
        // exact SC fetch at a fabricated position). ≥4 = INVALID sentinel.
        if (hit_type >= 4u) continue;
        ++currentRayCount;
        if (hit_type == 3u) {
            ++measurementCount;  // proven occluder = valid zero-radiance sample
            continue;
        }

        // 2026-09-11 Metal sync (C3.5 slice 1 parity): near AND far hits both
        // resolve through the atlas — the card lookup is position-based and
        // works at any distance. The old split sent every t≥0.25 m hit to a
        // Phase-A 0.02 placeholder, which made the whole tile path
        // transport-inert (with the trace stub fixed, virtually all legit
        // hits are "far").
        // C (plan §三.C): unified query contract over ALL bucket candidates —
        // capture validity, side orientation, decomposed along/perp error,
        // min-key selection (Vulkan twin parity). Valid black accepted.
        if (hit_type == 0u || hit_type == 1u) {
            bool found = false;
            float bestKey = 1e30f;
            if (scGrid.card_count > 0u) {
                uint cell = scGridCellIndex(scGrid, hit_pos);
                if (cell != 0xFFFFFFFFu) {
                    uint gBegin = sc_grid_offsets[16u + cell];
                    uint gEnd   = sc_grid_offsets[17u + cell];
                    for (uint gi = gBegin; gi < gEnd; ++gi) {
                        uint ci = sc_grid_cards[gi];
                        if (ci >= params.card_count) continue;
                        float3 cand; float key;
                        if (scQueryCardCandidate(cards[ci], hit_pos, tileNormal,
                                                 max(params.hit_band, 0.15f),
                                                 depth_atlas, prev_lighting,
                                                 float3(0.0f), cand, key)) {
                            if (key < bestKey) { bestKey = key; radiance = cand; found = true; }
                        }
                    }
                }
            } else
            for (uint li = 0; li < params.lookup_count && !found; ++li) {
                float3 mn = lookups[li].aabb_min.xyz;
                float3 mx = lookups[li].aabb_max.xyz;
                if (hit_pos.x < mn.x || hit_pos.x > mx.x ||
                    hit_pos.y < mn.y || hit_pos.y > mx.y ||
                    hit_pos.z < mn.z || hit_pos.z > mx.z) continue;
                for (uint ci = lookups[li].card_start;
                     ci < lookups[li].card_start + lookups[li].card_count; ++ci) {
                    float3 cand; float key;
                    if (scQueryCardCandidate(cards[ci], hit_pos, tileNormal,
                                             max(params.hit_band, 0.15f),
                                             depth_atlas, prev_lighting,
                                             float3(0.0f), cand, key)) {
                        if (key < bestKey) { bestKey = key; radiance = cand; found = true; }
                    }
                }
            }
            if (!found) continue;   // WRC 计划 Stream B3: 查询失败 = 无测量（0.02 灰占位符删除）
        } else {
            // Sky — [F0] 天空单一事实源收口：档位由 tile_sky_color 驱动
            //（与探针路径同旋钮）；旧硬编码 float3(2.75,2.88,3.00)*0.4 删除。
            radiance = params.tile_sky_color.rgb;
        }

        indirect += radiance;
        ++measurementCount;
    }

    // Fixed-budget estimator: failed SC queries contribute zero instead of
    // shrinking the denominator and amplifying a few bright hits. A partially
    // published trace is unavailable data, so carry valid history instead.
    const uint minMeasurements = min(rays, 4u);
    const bool currentEstimateValid = refreshed && currentRayCount == rays &&
                                      measurementCount >= minMeasurements;
    if (currentEstimateValid) indirect /= float(max(rays, 1u));
    else indirect = float3(0.0);

    // B: consumed current hits — the tile's history is legitimate carry data.
    if (currentEstimateValid) {
        atomic_fetch_or_explicit(&tile_valid[tvWord], tvBit, memory_order_relaxed);
    } else if (tileWasValid && params.temporal_weight <= 0.0f) {
        atomic_fetch_and_explicit(&tile_valid[tvWord], ~tvBit, memory_order_relaxed);
    }

    // A zero weight also disables carry after a late start or slot reset.
    const float tw = clamp(params.temporal_weight, 0.0f, 0.95f);
    const bool hasHistory = params.frame_index >= 2u && tw > 0.0f;

    for (uint dy = 0; dy < tile_size; ++dy) {
        for (uint dx = 0; dx < tile_size; ++dx) {
            uint2 texel = tile_origin + uint2(dx, dy);
            if (texel.x >= params.sc_params.atlas_size || texel.y >= params.sc_params.atlas_size) continue;
            if (!currentEstimateValid) {
                // No complete, sufficiently supported estimate this frame:
                // carry valid history verbatim, otherwise explicit A=0.
                if (tileWasValid && hasHistory) {
                    float3 prev = prev_indirect_out.read(texel).rgb;
                    indirect_out.write(float4(prev, 1.0), texel);
                } else {
                    indirect_out.write(float4(0.0), texel);
                }
                continue;
            }
            float3 albedo = albedo_atlas.read(texel).rgb;
            float3 current = indirect * albedo;
            if (hasHistory) {
                float3 prev = prev_indirect_out.read(texel).rgb;
                current = mix(current, prev, tw);
            }
            indirect_out.write(float4(current, 1.0f), texel);
        }
    }
}

// ============================================================================
// Ray-parallel (32, 2, 1) IndirectResolve helper for Metal:
// 32 ray lanes cooperate on each active tile (2 tiles per 64-thread group),
// reduce radiance & measurement counts in threadgroup memory, and cooperatively
// write all tile_size x tile_size texels directly into indirect_out.
// ============================================================================
static void scResolveRayParallelCore(
    uint lane,
    uint sub,
    bool inRange,
    uint probe_idx,
    uint rayHitBase,
    texture2d<float, access::sample> prev_lighting,
    texture2d<float, access::read>   albedo_atlas,
    texture2d<float, access::write>  indirect_out,
    texture2d<float, access::read>   prev_indirect_out,
    constant IndirectResolveParams&  params,
    constant SurfaceCacheCardLookup* lookups,
    constant SurfaceCacheCard*       cards,
    device const ProbeRayHit*        ray_hits,
    device atomic_uint*              tile_valid,
    device const uint*               sc_grid_offsets,
    device const uint*               sc_grid_cards,
    texture2d<float, access::read>   depth_atlas,
    texture2d<float, access::read>   normal_atlas,
    threadgroup uint*                s_hdr,
    threadgroup float3*              s_tileNormal,
    threadgroup uint*                s_tileWasValid,
    threadgroup float3*              s_rad,
    threadgroup uint*                s_cnt)
{
    const uint resTid = sub * 32u + lane;
    if (resTid < 12u) {
        s_hdr[resTid] = sc_grid_offsets[resTid];
    }

    const uint tile_size = params.tile_size;
    const uint atlas_size = params.sc_params.atlas_size;
    const uint tiles_x = (tile_size > 0u) ? (atlas_size / tile_size) : 0u;
    const uint rays = params.rays_per_probe;

    if (lane == 0u) {
        if (inRange) {
            const uint px = probe_idx % tiles_x;
            const uint py = probe_idx / tiles_x;
            const uint2 centerTexel = uint2(px * tile_size + tile_size / 2u,
                                            py * tile_size + tile_size / 2u);
            s_tileNormal[sub] = octDecode(normal_atlas.read(centerTexel).rg);
            const uint tvW = probe_idx >> 5u;
            const uint tvB = 1u << (probe_idx & 31u);
            s_tileWasValid[sub] = ((atomic_load_explicit(&tile_valid[tvW], memory_order_relaxed) & tvB) != 0u) ? 1u : 0u;
        } else {
            s_tileNormal[sub] = float3(0.0f, 1.0f, 0.0f);
            s_tileWasValid[sub] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 laneRad = float3(0.0f);
    uint laneRayCount = 0u;
    uint laneMeasCount = 0u;

    if (inRange) {
        const SCGridParams scGrid = scGridDecode(
            uint4(s_hdr[0], s_hdr[1], s_hdr[2], s_hdr[3]),
            uint4(s_hdr[4], s_hdr[5], s_hdr[6], s_hdr[7]),
            uint4(s_hdr[8], s_hdr[9], s_hdr[10], s_hdr[11]));
        const float3 tileNormal = s_tileNormal[sub];
        const float hitBand = max(params.hit_band, 0.15f);

        for (uint r = lane; r < rays; r += 32u) {
            const uint hit_idx = rayHitBase + r;
            const float3 hit_pos = ray_hits[hit_idx].hit_position;
            const uint hit_type = ray_hits[hit_idx].hit_type;
            if (hit_type >= 4u) continue;
            ++laneRayCount;
            if (hit_type == 3u) {
                ++laneMeasCount;
                continue;
            }
            float3 radiance = float3(0.0f);
            if (hit_type == 0u || hit_type == 1u) {
                bool found = false;
                float bestKey = 1e30f;
                if (scGrid.card_count > 0u) {
                    uint cell = scGridCellIndex(scGrid, hit_pos);
                    if (cell != 0xFFFFFFFFu) {
                        uint gBegin = sc_grid_offsets[16u + cell];
                        uint gEnd   = sc_grid_offsets[17u + cell];
                        for (uint gi = gBegin; gi < gEnd; ++gi) {
                            uint ci = sc_grid_cards[gi];
                            if (ci >= params.card_count) continue;
                            float3 cand; float key;
                            if (scQueryCardCandidate(cards[ci], hit_pos, tileNormal, hitBand,
                                                     depth_atlas, prev_lighting,
                                                     float3(0.0f), cand, key)) {
                                if (key < bestKey) { bestKey = key; radiance = cand; found = true; }
                            }
                        }
                    }
                } else {
                    for (uint li = 0u; li < params.lookup_count && !found; ++li) {
                        float3 mn = lookups[li].aabb_min.xyz;
                        float3 mx = lookups[li].aabb_max.xyz;
                        if (hit_pos.x < mn.x || hit_pos.x > mx.x ||
                            hit_pos.y < mn.y || hit_pos.y > mx.y ||
                            hit_pos.z < mn.z || hit_pos.z > mx.z) continue;
                        for (uint ci = lookups[li].card_start;
                             ci < lookups[li].card_start + lookups[li].card_count; ++ci) {
                            float3 cand; float key;
                            if (scQueryCardCandidate(cards[ci], hit_pos, tileNormal, hitBand,
                                                     depth_atlas, prev_lighting,
                                                     float3(0.0f), cand, key)) {
                                if (key < bestKey) { bestKey = key; radiance = cand; found = true; }
                            }
                        }
                    }
                }
                if (!found) continue;
            } else {
                radiance = params.tile_sky_color.rgb;
            }
            laneRad += radiance;
            ++laneMeasCount;
        }
    }

    const uint baseSlot = sub * 32u;
    s_rad[baseSlot + lane] = laneRad;
    s_cnt[baseSlot + lane] = (laneRayCount << 16u) | (laneMeasCount & 0xFFFFu);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 16u; off > 0u; off >>= 1u) {
        if (lane < off) {
            s_rad[baseSlot + lane] += s_rad[baseSlot + lane + off];
            s_cnt[baseSlot + lane] += s_cnt[baseSlot + lane + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!inRange) return;

    const uint packedCnt = s_cnt[baseSlot];
    const uint currentRayCount = packedCnt >> 16u;
    const uint measurementCount = packedCnt & 0xFFFFu;
    const uint minMeasurements = min(rays, 4u);
    const bool currentEstimateValid = (currentRayCount == rays) && (measurementCount >= minMeasurements);
    const float3 indirect = currentEstimateValid ? (s_rad[baseSlot] / float(max(rays, 1u))) : float3(0.0f);
    const bool tileWasValid = (s_tileWasValid[sub] != 0u);

    if (lane == 0u) {
        const uint tvW = probe_idx >> 5u;
        const uint tvB = 1u << (probe_idx & 31u);
        if (currentEstimateValid) {
            atomic_fetch_or_explicit(&tile_valid[tvW], tvB, memory_order_relaxed);
        } else if (tileWasValid && params.temporal_weight <= 0.0f) {
            atomic_fetch_and_explicit(&tile_valid[tvW], ~tvB, memory_order_relaxed);
        }
    }

    const float tw = clamp(params.temporal_weight, 0.0f, 0.95f);
    const bool hasHistory = params.frame_index >= 2u && tw > 0.0f;
    const uint px = probe_idx % tiles_x;
    const uint py = probe_idx / tiles_x;
    const uint2 tileOrigin = uint2(px * tile_size, py * tile_size);
    const uint tilePixels = tile_size * tile_size;

    // Cooperative tile write: 32 lanes write 64 texels (2 texels/lane for 8x8 tiles).
    for (uint p = lane; p < tilePixels; p += 32u) {
        const uint dx = p % tile_size;
        const uint dy = p / tile_size;
        const uint2 texel = tileOrigin + uint2(dx, dy);
        if (texel.x >= atlas_size || texel.y >= atlas_size) continue;
        if (!currentEstimateValid) {
            if (tileWasValid && hasHistory) {
                float3 prev = prev_indirect_out.read(texel).rgb;
                indirect_out.write(float4(prev, 1.0f), texel);
            } else {
                indirect_out.write(float4(0.0f), texel);
            }
            continue;
        }
        float3 albedo = albedo_atlas.read(texel).rgb;
        float3 current = indirect * albedo;
        if (hasHistory) {
            float3 prev = prev_indirect_out.read(texel).rgb;
            current = mix(current, prev, tw);
        }
        indirect_out.write(float4(current, 1.0f), texel);
    }
}

kernel void surfaceCacheIndirectResolveFastRP(
    uint2 lid  [[thread_position_in_threadgroup]],
    uint2 wgid [[threadgroup_position_in_grid]],
    texture2d<float, access::sample> prev_lighting [[texture(0)]],
    texture2d<float, access::read>   albedo_atlas   [[texture(1)]],
    texture2d<float, access::sample> sky_cubemap    [[texture(2)]],
    texture2d<float, access::write>  indirect_out   [[texture(3)]],
    texture2d<float, access::read>   prev_indirect_out [[texture(6)]],
    device GlobalShaderData&           gd           [[buffer(0)]],
    constant IndirectResolveParams&    params       [[buffer(1)]],
    constant SurfaceCacheCardLookup*   lookups      [[buffer(2)]],
    constant SurfaceCacheCard*         cards        [[buffer(3)]],
    device const ProbeRayHit*          ray_hits     [[buffer(4)]],
    device atomic_uint*                tile_valid   [[buffer(5)]],
    device const uint*                 sc_grid_offsets [[buffer(6)]],
    device const uint*                 sc_grid_cards   [[buffer(7)]],
    texture2d<float, access::read>     depth_atlas  [[texture(7)]],
    texture2d<float, access::read>     normal_atlas [[texture(8)]])
{
    (void)sky_cubemap; (void)gd;
    threadgroup uint   s_hdr[12];
    threadgroup float3 s_tileNormal[2];
    threadgroup uint   s_tileWasValid[2];
    threadgroup float3 s_rad[64];
    threadgroup uint   s_cnt[64];

    const uint tile_size = params.tile_size;
    const uint atlas_size = params.sc_params.atlas_size;
    const uint tiles_x = (tile_size > 0u) ? (atlas_size / tile_size) : 0u;
    const uint totalTiles = tiles_x * tiles_x;
    const uint stride = max(params.refresh_stride, 1u);
    const uint phase = (stride > 1u) ? params.refresh_phase : 0u;
    const uint wgLinear = wgid.y * 1024u + wgid.x;
    const uint groupIdx = wgLinear * 2u + lid.y;
    const uint baseTile = groupIdx * stride;
    const uint probe_idx = baseTile + phase;
    const bool inRange = (tiles_x > 0u) && (probe_idx < totalTiles);

    scResolveRayParallelCore(lid.x, lid.y, inRange, probe_idx, probe_idx * params.rays_per_probe,
                             prev_lighting, albedo_atlas, indirect_out, prev_indirect_out,
                             params, lookups, cards, ray_hits, tile_valid,
                             sc_grid_offsets, sc_grid_cards, depth_atlas, normal_atlas,
                             s_hdr, s_tileNormal, s_tileWasValid, s_rad, s_cnt);

    // Bijective carry for the (stride - 1) non-refreshed sibling tiles in this group.
    if (stride > 1u && lid.x >= 1u && lid.x < stride) {
        const uint carryOffset = (lid.x <= phase) ? (lid.x - 1u) : lid.x;
        const uint c_idx = baseTile + carryOffset;
        if (tiles_x > 0u && c_idx < totalTiles) {
            const uint tvW = c_idx >> 5u;
            const uint tvB = 1u << (c_idx & 31u);
            const float tw = clamp(params.temporal_weight, 0.0f, 0.95f);
            const bool hasHistory = params.frame_index >= 2u && tw > 0.0f;
            const bool wasV = (atomic_load_explicit(&tile_valid[tvW], memory_order_relaxed) & tvB) != 0u;
            if (wasV && params.temporal_weight <= 0.0f) {
                atomic_fetch_and_explicit(&tile_valid[tvW], ~tvB, memory_order_relaxed);
            }
            const uint2 tileOrigin = uint2((c_idx % tiles_x) * tile_size, (c_idx / tiles_x) * tile_size);
            const bool copyHistory = wasV && hasHistory;
            for (uint dy = 0u; dy < tile_size; ++dy) {
                for (uint dx = 0u; dx < tile_size; ++dx) {
                    uint2 texel = tileOrigin + uint2(dx, dy);
                    if (texel.x >= atlas_size || texel.y >= atlas_size) continue;
                    if (copyHistory) {
                        indirect_out.write(float4(prev_indirect_out.read(texel).rgb, 1.0f), texel);
                    } else {
                        indirect_out.write(float4(0.0f), texel);
                    }
                }
            }
        }
    }
}

kernel void surfaceCacheIndirectResolveInd(
    uint2 lid  [[thread_position_in_threadgroup]],
    uint2 wgid [[threadgroup_position_in_grid]],
    texture2d<float, access::sample> prev_lighting [[texture(0)]],
    texture2d<float, access::read>   albedo_atlas   [[texture(1)]],
    texture2d<float, access::sample> sky_cubemap    [[texture(2)]],
    texture2d<float, access::write>  indirect_out   [[texture(3)]],
    texture2d<float, access::read>   prev_indirect_out [[texture(6)]],
    device GlobalShaderData&           gd           [[buffer(0)]],
    constant IndirectResolveParams&    params       [[buffer(1)]],
    constant SurfaceCacheCardLookup*   lookups      [[buffer(2)]],
    constant SurfaceCacheCard*         cards        [[buffer(3)]],
    device const ProbeRayHit*          ray_hits     [[buffer(4)]],
    device atomic_uint*                tile_valid   [[buffer(5)]],
    device const uint*                 sc_grid_offsets [[buffer(6)]],
    device const uint*                 sc_grid_cards   [[buffer(7)]],
    device const uint*                 active_trace_tiles [[buffer(8)]],
    device const uint4*                active_counts      [[buffer(9)]],
    texture2d<float, access::read>     depth_atlas  [[texture(7)]],
    texture2d<float, access::read>     normal_atlas [[texture(8)]])
{
    (void)sky_cubemap; (void)gd;
    threadgroup uint   s_hdr[12];
    threadgroup float3 s_tileNormal[2];
    threadgroup uint   s_tileWasValid[2];
    threadgroup float3 s_rad[64];
    threadgroup uint   s_cnt[64];

    const uint tiles_x = (params.tile_size > 0u) ? (params.sc_params.atlas_size / params.tile_size) : 0u;
    const uint wgLinear = wgid.y * 1024u + wgid.x;
    const uint groupIdx = wgLinear * 2u + lid.y;
    const uint traceCount = active_counts[0].x;
    const bool inRange = (tiles_x > 0u) && (groupIdx < traceCount);
    const uint probe_idx = inRange ? active_trace_tiles[groupIdx] : 0u;

    scResolveRayParallelCore(lid.x, lid.y, inRange, probe_idx, groupIdx * params.rays_per_probe,
                             prev_lighting, albedo_atlas, indirect_out, prev_indirect_out,
                             params, lookups, cards, ray_hits, tile_valid,
                             sc_grid_offsets, sc_grid_cards, depth_atlas, normal_atlas,
                             s_hdr, s_tileNormal, s_tileWasValid, s_rad, s_cnt);
}

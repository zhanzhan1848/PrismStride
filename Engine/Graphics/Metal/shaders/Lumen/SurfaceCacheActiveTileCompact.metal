#include <metal_stdlib>
using namespace metal;
#include "../CommonTypes.metal"
#include "SurfaceCacheData.metal"

// SurfaceCacheActiveTileCompact.metal — Metal twin of
// SurfaceCacheActiveTileCompact.comp (reset, compact + local dirty invalidation,
// indirect dispatch args synthesis for MTLDispatchThreadgroupsIndirectArguments,
// and flat 1D indirect carry-tile propagation writing indirect_out directly).

struct CompactParams {
    uint owned_tile_count;
    uint atlas_size;
    uint tile_size;
    uint refresh_stride;
    uint refresh_phase;
    uint has_dirty_mask;
    uint clear_all_valid;
    uint _pad;
};

struct ActiveCountsBuffer {
    uint4 counts;      // x=traceCount, y=carryCount, z=ownedCount, w=invalidatedDirtyCount
};

struct ActiveIndirectArgsBuffer {
    uint4 trace_args;  // offset 0:  {gx, gy, 1, 0} for Trace & Resolve (32,2,1)
    uint4 carry_args;  // offset 16: {gx, 1, 1, 0}  for IndirectCarry (64,1,1)
    uint4 recon_args;  // offset 32: {gx, gy, 1, 0} for optional Reconstruct (8,8,1)
};

kernel void surfaceCacheActiveTileReset(
    constant CompactParams& p [[buffer(0)]],
    device ActiveCountsBuffer* active_counts [[buffer(6)]],
    device ActiveIndirectArgsBuffer* indirect_args [[buffer(7)]])
{
    active_counts->counts = uint4(0u, 0u, p.owned_tile_count, 0u);
    indirect_args->trace_args = uint4(1u, 1u, 1u, 0u);
    indirect_args->carry_args = uint4(1u, 1u, 1u, 0u);
    indirect_args->recon_args = uint4(1u, 1u, 1u, 0u);
}

kernel void surfaceCacheActiveTileCompact(
    constant CompactParams& p [[buffer(0)]],
    texture2d<float, access::read> depth_atlas [[texture(0)]],
    device const uint* owned_tiles [[buffer(1)]],
    device const uint* dirty_mask [[buffer(2)]],
    device atomic_uint* tile_valid [[buffer(3)]],
    device uint* active_trace_tiles [[buffer(4)]],
    device uint* active_carry_tiles [[buffer(5)]],
    device atomic_uint* active_counts [[buffer(6)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.owned_tile_count) return;
    const uint tileSize = p.tile_size;
    const uint tilesX = (tileSize > 0u) ? (p.atlas_size / tileSize) : 0u;
    if (tilesX == 0u) return;

    const uint tileIdx = owned_tiles[idx];
    const uint wordIdx = tileIdx >> 5u;
    const uint bitMask = 1u << (tileIdx & 31u);

    const bool isDirty = (p.has_dirty_mask != 0u) && ((dirty_mask[wordIdx] & bitMask) != 0u);
    if (isDirty || p.clear_all_valid != 0u) {
        atomic_fetch_and_explicit(&tile_valid[wordIdx], ~bitMask, memory_order_relaxed);
        if (isDirty) {
            atomic_fetch_add_explicit(&active_counts[3], 1u, memory_order_relaxed);
        }
    }

    const uint tx = tileIdx % tilesX;
    const uint ty = tileIdx / tilesX;
    const uint2 centerTexel = uint2(tx * tileSize + tileSize / 2u,
                                    ty * tileSize + tileSize / 2u);
    const float depth = depth_atlas.read(centerTexel).r;
    const bool validSurf = (depth > 0.0f) && !isinf(depth) && !isnan(depth);

    const uint stride = max(p.refresh_stride, 1u);
    const uint phase = (stride > 1u) ? p.refresh_phase : 0u;
    const bool inPhase = (stride <= 1u) || ((tileIdx % stride) == phase);

    // Dirty valid tiles bypass refresh_stride wait for 0-frame latency GI response.
    if (validSurf && (inPhase || isDirty)) {
        const uint slot = atomic_fetch_add_explicit(&active_counts[0], 1u, memory_order_relaxed);
        active_trace_tiles[slot] = tileIdx;
    } else {
        const uint slot = atomic_fetch_add_explicit(&active_counts[1], 1u, memory_order_relaxed);
        active_carry_tiles[slot] = tileIdx;
    }
}

kernel void surfaceCacheActiveTileArgs(
    constant CompactParams& p [[buffer(0)]],
    device ActiveCountsBuffer* active_counts [[buffer(6)]],
    device ActiveIndirectArgsBuffer* indirect_args [[buffer(7)]])
{
    const uint tc = active_counts->counts.x;
    const uint tWGs = (tc + 1u) / 2u;
    const uint tGx = (tWGs > 0u) ? min(tWGs, 1024u) : 1u;
    const uint tGy = (tWGs > 0u) ? ((tWGs + tGx - 1u) / tGx) : 1u;
    indirect_args->trace_args = uint4(tGx, tGy, 1u, 0u);

    const uint cc = active_counts->counts.y;
    const uint cWGs = (cc + 63u) / 64u;
    indirect_args->carry_args = uint4(max(cWGs, 1u), 1u, 1u, 0u);

    const uint oc = p.owned_tile_count;
    active_counts->counts.z = oc;
    const uint rGx = (oc > 0u) ? min(oc, 1024u) : 1u;
    const uint rGy = (oc > 0u) ? ((oc + rGx - 1u) / rGx) : 1u;
    indirect_args->recon_args = uint4(rGx, rGy, 1u, 0u);
}

struct IndirectResolveParamsCarry {
    SurfaceCacheParams sc_params;
    uint tile_size;
    uint rays_per_probe;
    float temporal_weight;
    uint frame_index;
    uint lookup_count;
    uint refresh_stride;
    uint refresh_phase;
    float hit_band;
    uint recon_enabled;
    uint card_count;
    uint page_table_enabled;
    float4 tile_sky_color;
};

// Flat 1D indirect carry-tile propagation for Metal: copies valid temporal
// history directly into indirect_out for non-traced owned tiles (zero ray-lane
// waste, matching Metal's direct-write SurfaceCacheIndirectResolve contract).
kernel void surfaceCacheIndirectCarry(
    constant IndirectResolveParamsCarry& params [[buffer(0)]],
    texture2d<float, access::read>  prev_indirect_out [[texture(0)]],
    texture2d<float, access::write> indirect_out      [[texture(1)]],
    device atomic_uint*             tile_valid        [[buffer(1)]],
    device const uint*              active_carry_tiles [[buffer(2)]],
    device const ActiveCountsBuffer* active_counts    [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= active_counts->counts.y) return;
    const uint tileSize = params.tile_size;
    const uint atlasSize = params.sc_params.atlas_size;
    const uint tilesX = (tileSize > 0u) ? (atlasSize / tileSize) : 0u;
    if (tilesX == 0u) return;

    const uint c_idx = active_carry_tiles[idx];
    const uint cx = c_idx % tilesX;
    const uint cy = c_idx / tilesX;
    const uint tvW = c_idx >> 5u;
    const uint tvB = 1u << (c_idx & 31u);

    const float tw = clamp(params.temporal_weight, 0.0f, 0.95f);
    const bool hasHistory = params.frame_index >= 2u && tw > 0.0f;
    const bool wasV = (atomic_load_explicit(&tile_valid[tvW], memory_order_relaxed) & tvB) != 0u;
    if (wasV && params.temporal_weight <= 0.0f) {
        atomic_fetch_and_explicit(&tile_valid[tvW], ~tvB, memory_order_relaxed);
    }

    const uint2 tileOrigin = uint2(cx * tileSize, cy * tileSize);
    const bool copyHistory = wasV && hasHistory;
    for (uint dy = 0u; dy < tileSize; ++dy) {
        for (uint dx = 0u; dx < tileSize; ++dx) {
            uint2 texel = tileOrigin + uint2(dx, dy);
            if (texel.x >= atlasSize || texel.y >= atlasSize) continue;
            if (copyHistory) {
                float3 prev = prev_indirect_out.read(texel).rgb;
                indirect_out.write(float4(prev, 1.0f), texel);
            } else {
                indirect_out.write(float4(0.0f), texel);
            }
        }
    }
}

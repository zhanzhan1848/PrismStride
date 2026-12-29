#include <metal_stdlib>
using namespace metal;

// SurfaceCacheActiveTileCompact.metal — Metal twin of
// SurfaceCacheActiveTileCompact.comp (reset, compact + dirty invalidation,
// indirect dispatch args synthesis for MTLDispatchThreadgroupsIndirectArguments).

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

struct ActiveArgsBuffer {
    uint4 counts;      // x=traceCount, y=carryCount, z=ownedCount, w=invalidatedDirtyCount
    uint4 trace_args;  // offset 16: {gx, gy, 1, 0}
    uint4 carry_args;  // offset 32: {gx, 1, 1, 0}
    uint4 recon_args;  // offset 48: {gx, gy, 1, 0}
};

kernel void surfaceCacheActiveTileReset(
    constant CompactParams& p [[buffer(0)]],
    device ActiveArgsBuffer* active_args [[buffer(7)]])
{
    active_args->counts = uint4(0u, 0u, p.owned_tile_count, 0u);
    active_args->trace_args = uint4(1u, 1u, 1u, 0u);
    active_args->carry_args = uint4(1u, 1u, 1u, 0u);
    active_args->recon_args = uint4(1u, 1u, 1u, 0u);
}

kernel void surfaceCacheActiveTileCompact(
    constant CompactParams& p [[buffer(0)]],
    texture2d<float, access::read> depth_atlas [[texture(0)]],
    device const uint* owned_tiles [[buffer(2)]],
    device const uint* dirty_mask [[buffer(3)]],
    device atomic_uint* tile_valid [[buffer(4)]],
    device uint* active_trace_tiles [[buffer(5)]],
    device uint* active_carry_tiles [[buffer(6)]],
    device atomic_uint* active_counts [[buffer(7)]],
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
    device ActiveArgsBuffer* active_args [[buffer(7)]])
{
    const uint tc = active_args->counts.x;
    const uint tWGs = (tc + 1u) / 2u;
    const uint tGx = (tWGs > 0u) ? min(tWGs, 1024u) : 1u;
    const uint tGy = (tWGs > 0u) ? ((tWGs + tGx - 1u) / tGx) : 1u;
    active_args->trace_args = uint4(tGx, tGy, 1u, 0u);

    const uint cc = active_args->counts.y;
    const uint cWGs = (cc + 63u) / 64u;
    active_args->carry_args = uint4(max(cWGs, 1u), 1u, 1u, 0u);

    const uint oc = p.owned_tile_count;
    active_args->counts.z = oc;
    const uint rGx = (oc > 0u) ? min(oc, 1024u) : 1u;
    const uint rGy = (oc > 0u) ? ((oc + rGx - 1u) / rGx) : 1u;
    active_args->recon_args = uint4(rGx, rGy, 1u, 0u);
}

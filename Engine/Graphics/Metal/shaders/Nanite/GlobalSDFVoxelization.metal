/**
 * @file GlobalSDFVoxelization.metal
 * @brief Compute shader to voxelize scene geometry into GlobalSDF cascade textures.
 *
 * Each thread processes one voxel. For each visible instance:
 *   1. Bounding sphere cull
 *   2. Per-meshlet bounds cull
 *   3. Per-triangle point-to-triangle distance
 * Tracks minimum distance across all triangles → writes to cascade SDF texture.
 *
 * Dispatch: (resolution, resolution, resolution), threadGroupSize = (4, 4, 4)
 */

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Struct definitions matching C++ GPU buffer layouts
// ============================================================================

struct InstanceData {
    float4x4 world_matrix;
    float4x4 inverse_world_matrix;
    uint geometry_id;
    uint material_id;
    uint cluster_start;
    uint cluster_count;
    uint cluster_map_base;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    packed_float3 bounds_center;   // offset 160
    uint _pad_center;              // offset 172 — math::v3 (simd::float3) is 16 B on arm64; lane 4 is padding
    float bounds_radius;           // offset 176 — verified via offsetof(InstanceData, bounds_radius)
    uint _pad_br[3];               // offsets 180-191 (total 192)
};

struct MeshletData {
    uint vertex_offset;
    uint triangle_offset;
    uint vertex_count;
    uint triangle_count;
    float cone_apex[3];
    float cone_axis[3];
    float cone_cutoff;
    float center[3];
    float radius;
    uint _pad;
};

struct ClusterMap {
    uint globalMeshletIndex;
    uint instanceIndex;
    uint materialID;
    uint _pad;
};

struct CascadeUniforms {
    float4   origin;           // xyz = cascade origin, w = voxel_size — offset 0, 16 bytes
    uint     res_x;            // offset 16
    uint     res_y;            // offset 20
    uint     res_z;            // offset 24
    uint     num_instances;    // offset 28
    uint     tile_axis;        // offset 32, zero for full walk
    uint     tile_offset;      // offset 36: compact workgroup list, or zero
    uint     pair_mode;        // offset 40: 0 normal, 1 build pair, 2 single, 3 multiple
    uint     moving_instance;  // offset 44: single ID or offset of moved bitset
};

// ============================================================================
// Point-to-triangle distance
// ============================================================================

static float pointToTriangleDistance(
    float3 p,
    float3 a, float3 b, float3 c)
{
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;

    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return length(ap);

    float3 bp = p - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return length(bp);

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3);
        return length(ap - v * ab);
    }

    float3 cp = p - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return length(cp);

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6);
        return length(ap - w * ac);
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return length(b + w * (c - b) - p);
    }

    float denom = 1.0f / (va + vb + vc);
    float v = vb * denom;
    float w = vc * denom;
    return length(ap - ab * v - ac * w);
}

// ============================================================================
// Main Kernel
// ============================================================================

kernel void voxelize_sdf(
    uint3 local_tid [[thread_position_in_grid]],
    uint3 groups [[threadgroups_per_grid]],
    uint lane [[thread_index_in_threadgroup]],

    // Output: cascade SDF texture (R16_Float)
    texture3d<float, access::write> sdf_output [[texture(0)]],

    // Cascade uniforms (48 bytes)
    constant CascadeUniforms& cascade [[buffer(0)]],

    // GPU buffers — use 'device const' (NOT 'constant') because Metal constant
    // address space has a ~64KB limit. With 393+ instances × 192 bytes each,
    // these buffers far exceed that limit and would return garbage data.
    device const packed_float3* vertex_positions  [[buffer(1)]],
    device const MeshletData* meshlets            [[buffer(2)]],
    device const uint* meshlet_vertex_indices     [[buffer(3)]],
    device const uchar* meshlet_triangle_indices  [[buffer(4)]],
    device const ClusterMap* cluster_map          [[buffer(5)]],
    device const InstanceData* instance_data      [[buffer(6)]],
    device const uint* voxel_tiles                [[buffer(7)]],
    device uint* voxel_pairs                      [[buffer(8)]]
)
{
    threadgroup float distances[64];
    const bool splitMotion = cascade.tile_offset && groups.y == 64u;
    uint3 tid = local_tid;
    const uint axis = cascade.tile_axis;
    const uint prefix = axis * axis * axis + 1u;
    const uint volume = cascade.res_x * cascade.res_y * cascade.res_z;
    // Two rows of groups build world bounds from the same GPU-skinned
    // positions as the subsequent distance queries. No pose readback.
    if (cascade.tile_offset && groups.y == 2u) {
        const uint i = (local_tid.x / 4u * 2u + local_tid.y / 4u) * 64u + lane;
        const uint entry = prefix + 2u * i;
        if (entry >= voxel_tiles[0]) return;
        const float4x4 world = instance_data[voxel_tiles[entry]].world_matrix;
        const MeshletData mesh = meshlets[voxel_tiles[entry + 1u]];
        float3 lo(1e30f), hi(-1e30f);
        for (uint j = 0; j < mesh.vertex_count; ++j) {
            const uint v = meshlet_vertex_indices[mesh.vertex_offset + j];
            const float3 p = (world * float4(float3(vertex_positions[v]), 1.0f)).xyz;
            lo = min(lo, p);
            hi = max(hi, p);
        }
        const float3 pad = 0.000008f * max(float3(1.0f), max(abs(lo), abs(hi)));
        const uint offset = 6u * (volume + i);
        for (uint k = 0; k < 3; ++k) {
            voxel_pairs[offset+k] = as_type<uint>(lo[k] - pad[k]);
            voxel_pairs[offset+3u+k] = as_type<uint>(hi[k] + pad[k]);
        }
        return;
    }
    if (cascade.tile_offset) {
        const uint cell = voxel_tiles[cascade.tile_offset + local_tid.x / 4u];
        const uint voxel = local_tid.y / 4u;
        const uint3 offset = splitMotion ? uint3(voxel % 4, voxel / 4 % 4, voxel / 16) : local_tid % 4u;
        tid = 4u * uint3(cell % axis, (cell / axis) % axis, cell / (axis * axis)) + offset;
    }
    uint3 resolution = uint3(cascade.res_x, cascade.res_y, cascade.res_z);
    if (any(tid >= resolution)) return;

    float3 origin = cascade.origin.xyz;
    float voxelSize = cascade.origin.w;
    uint numInstances = cascade.num_instances;

    // World position of this voxel center
    float3 voxelPos = origin + (float3(tid) + 0.5f) * voxelSize;

    // B14: far constant must stay BELOW the tracer's out-of-cascade
    // sentinel (1e9) — 1e10 aliased with it and sparse regions read as miss.
    float minDist = 1e6f;
    float secondDist = 1e6f, thirdDist = 1e6f;
    uint winner = 0xffffffffu, runnerUp = 0xffffffffu, third = 0xffffffffu;
    bool buildPair = cascade.pair_mode == 1u;
    uint staticStart = 0xffffffffu;
    float movingDist = 1e6f;
    const uint base = 6u * (tid.x + resolution.x * (tid.y + resolution.y * tid.z));

    uint cursor = 0, end = numInstances;
    if (axis) {
        const uint3 tile = tid / 4u;
        const uint cell = tile.x + axis * (tile.y + axis * tile.z);
        cursor = voxel_tiles[cell];
        end = voxel_tiles[cell + 1];
        if (cascade.pair_mode == 2u) {
            // Remove the moving instance's old contribution, even for an empty tile.
            const uint other = voxel_pairs[base + 3u] == cascade.moving_instance ? 1u : 0u;
            minDist = as_type<float>(voxel_pairs[base + other]);
        } else if (cascade.pair_mode == 3u) {
            const uint movingEnd = voxel_tiles[cursor++];
            staticStart = movingEnd;
            // The first unchanged contributor is the exact static minimum.
            // If all moved, the complete run list is still needed.
            for (uint k = 0; k < 3; ++k) {
                const uint owner = voxel_pairs[base + 3u + k];
                if (owner < numInstances && (voxel_tiles[cascade.moving_instance + owner / 32u] & (1u << (owner % 32u)))) continue;
                minDist = as_type<float>(voxel_pairs[base + k]);
                end = movingEnd;
                break;
            }
        }
    }
    while (cursor < end) {
        if (cursor == staticStart) {
            if (splitMotion && lane != 0) break;
            // All cached owners moved. Repair this voxel from only the
            // static suffix. The mover set cannot shrink until a full build.
            movingDist = minDist;
            minDist = 1e6f;
            buildPair = true;
        }
        if ((buildPair ? thirdDist : minDist) <= 0.0f) break;
        // Advance past the complete run before the per-voxel instance cull.
        uint instIdx = cursor++, first = 0, count = 0;
        if (axis) {
            instIdx = voxel_tiles[instIdx];
            count = voxel_tiles[cursor++];
            first = cursor;
            cursor += count;
        }
        // CRITICAL: Use thread-local copy, NOT 'constant' reference.
        InstanceData inst = instance_data[instIdx];

        // Instance bounding sphere cull
        float3 toCenter = voxelPos - float3(inst.bounds_center);
        float distToBounds = length(toCenter) - inst.bounds_radius;
        // Skip if voxel is more than 4 voxels outside the instance bounds
        if (distToBounds > voxelSize * 4.0f) continue;

        // B12: meshlet radius is local-space; scale by the instance's max axis
        // scale so uniformly-scaled instances are not over-culled.
        float instMaxScale = max(max(length(float3(inst.world_matrix.columns[0].xyz)),
                                    length(float3(inst.world_matrix.columns[1].xyz))),
                                    length(float3(inst.world_matrix.columns[2].xyz)));

        // Iterate clusters (meshlets) for this instance
        uint clusterStart = inst.cluster_start;
        uint clusterCount = axis ? count : inst.cluster_count;
        float instanceDist = buildPair ? 1e6f : minDist;

        // Leave the ordered static repair (including ties) to lane zero.
        const bool share = splitMotion && !buildPair;
        for (uint c = share ? lane : 0; c < clusterCount; c += share ? 64u : 1u) {
            uint meshletIdx = axis ? voxel_tiles[first + c] : cluster_map[clusterStart + c].globalMeshletIndex;
            if (share && voxel_tiles[0] > prefix) {
                const uint offset = 6u * (volume + meshletIdx);
                const float3 lo = as_type<float3>(uint3(voxel_pairs[offset], voxel_pairs[offset+1], voxel_pairs[offset+2]));
                const float3 hi = as_type<float3>(uint3(voxel_pairs[offset+3], voxel_pairs[offset+4], voxel_pairs[offset+5]));
                const float3 delta = max(max(lo - voxelPos, voxelPos - hi), float3(0.0f));
                if (dot(delta, delta) > instanceDist * instanceDist) continue;
                meshletIdx = voxel_tiles[prefix + 2u * meshletIdx + 1u];
            }

            MeshletData meshlet = meshlets[meshletIdx];

            // Meshlet bounding sphere cull
            float3 meshletCenter = float3(meshlet.center[0], meshlet.center[1], meshlet.center[2]);
            float meshletRadius = meshlet.radius * instMaxScale;

            // Transform meshlet center to world space
            float4 worldCenter = inst.world_matrix * float4(meshletCenter, 1.0f);
            float distToMeshlet = length(voxelPos - worldCenter.xyz) - meshletRadius;
            if (distToMeshlet > voxelSize * 2.0f) continue;

            // Iterate triangles in this meshlet
            uint triOffset = meshlet.triangle_offset;
            uint triCount = meshlet.triangle_count;
            uint vertOffset = meshlet.vertex_offset;

            for (uint t = 0; t < triCount; ++t) {
                // Get 3 local vertex indices for this triangle
                uint i0 = meshlet_triangle_indices[triOffset + t * 3 + 0];
                uint i1 = meshlet_triangle_indices[triOffset + t * 3 + 1];
                uint i2 = meshlet_triangle_indices[triOffset + t * 3 + 2];

                // Map local → global vertex indices
                uint gi0 = meshlet_vertex_indices[vertOffset + i0];
                uint gi1 = meshlet_vertex_indices[vertOffset + i1];
                uint gi2 = meshlet_vertex_indices[vertOffset + i2];

                // Get local-space positions
                float3 lp0 = float3(vertex_positions[gi0]);
                float3 lp1 = float3(vertex_positions[gi1]);
                float3 lp2 = float3(vertex_positions[gi2]);

                // Transform to world space
                float3 wp0 = (inst.world_matrix * float4(lp0, 1.0f)).xyz;
                float3 wp1 = (inst.world_matrix * float4(lp1, 1.0f)).xyz;
                float3 wp2 = (inst.world_matrix * float4(lp2, 1.0f)).xyz;

                float d = pointToTriangleDistance(voxelPos, wp0, wp1, wp2);
                instanceDist = min(instanceDist, d);
            }
        }
        // Each instance contributes one run. Ties must survive removal of the winner.
        if (buildPair && instanceDist < thirdDist) {
            thirdDist = max(secondDist, instanceDist);
            third = instanceDist < secondDist ? runnerUp : instIdx;
            if (instanceDist < secondDist) {
                const bool first = instanceDist < minDist;
                secondDist = first ? minDist : instanceDist;
                runnerUp = first ? winner : instIdx;
                if (first) winner = instIdx;
            }
        }
        minDist = min(minDist, instanceDist);
    }
    if (splitMotion) {
        distances[lane] = min(minDist, movingDist);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (lane != 0) return;
        for (uint i = 1; i < 64; ++i) movingDist = min(movingDist, distances[i]);
    }
    if (buildPair) {
        voxel_pairs[base] = as_type<uint>(minDist);
        voxel_pairs[base + 1u] = as_type<uint>(secondDist);
        voxel_pairs[base + 2u] = as_type<uint>(thirdDist);
        voxel_pairs[base + 3u] = winner;
        voxel_pairs[base + 4u] = runnerUp;
        voxel_pairs[base + 5u] = third;
    }

    sdf_output.write(float4(min(minDist, movingDist), 0.0f, 0.0f, 0.0f), tid);
}

// ============================================================================
// T3.2 (D7) first slice: conservative min-downsample mip chain.
// One dispatch per mip level: each destination texel takes the MIN of the
// 2x2x2 source block — conservative for SDF (a coarse distance never
// over-estimates, so cone stepping cannot tunnel through thin walls).
// src/dst are standalone textures per level (no per-mip image views needed).
// ============================================================================
kernel void global_sdf_mipmap(
    uint3 tid [[thread_position_in_grid]],
    texture3d<float, access::read>  src [[texture(0)]],
    texture3d<float, access::write> dst [[texture(1)]]
)
{
    uint3 dstDims = uint3(dst.get_width(), dst.get_height(), dst.get_depth());
    if (any(tid >= dstDims)) return;

    uint3 srcDims = uint3(src.get_width(), src.get_height(), src.get_depth());
    uint3 c = tid * 2u;

    float best = 3.4e38f;
    for (uint z = 0u; z < 2u; ++z)
    for (uint y = 0u; y < 2u; ++y)
    for (uint x = 0u; x < 2u; ++x) {
        uint3 sc = min(c + uint3(x, y, z), srcDims - 1u);
        best = min(best, src.read(sc).r);
    }
    dst.write(float4(best, 0.0f, 0.0f, 0.0f), tid);
}

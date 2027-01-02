#include <metal_stdlib>
using namespace metal;

// Runtime ClusterGroup DAG + 4-way BVH GPU Traversal (Metal MSL mirror of ClusterDagTraversal.wgsl).

struct DagTraversalUniforms {
    float4x4 view_matrix;
    float4x4 projection_matrix;
    float4x4 view_projection_matrix;
    float4   camera_position;       // .xyz = world cam pos, .w = proj_y = |proj[1][1]|
    float    near_plane;
    float    far_plane;
    float    error_threshold;
    float    view_forward_sign;
    uint     instance_count;
    uint     max_clusters;
    uint     max_nodes_queue;
    uint     max_leaf_batches;
    uint     frame_index;
    uint     force_pass_all;
    uint     total_meshlet_count;
    uint     pass_index;
    uint     nodes_word_offset;
    uint     groups_word_offset;
    uint     clusters_word_offset;
    uint     queue_b_word_offset;
    uint     leaf_queue_word_offset;
    uint     enable_frustum_cull;
    uint     enable_backface_cull;
    float    ortho_world_units_per_texel; // >0: ortho ComputeOrthoProjectedError; 0: perspective
    float4x4 prev_view_matrix;
    float4x4 prev_projection_matrix;
};

constant uint INSTANCE_SKIP_HZB = 0x2u;

struct InstanceData {
    float4x4 world_matrix;
    float4x4 inverse_world_matrix;
    uint     geometry_id;
    uint     material_id;
    uint     cluster_start;
    uint     cluster_count;
    uint     cluster_map_base;
    uint     meshlet_base;
    uint     entity_id;
    uint     padding2;
    float3   bounds_center;
    float    bounds_radius;
    uint     culling_flags;
    uint     bounds_padding;
    uint     bounds_padding2;
};

struct MeshletData {
    uint  vertex_offset;
    uint  triangle_offset;
    uint  vertex_count;
    uint  triangle_count;
    packed_float3 cone_apex;
    packed_float3 cone_axis;
    float cone_cutoff;
    packed_float3 center;
    float radius;
    uint  padding;
};

constant uint K_INVALID_REF               = 0xFFFFFFFFu;
constant uint K_CLUSTER_FLAG_LEAF         = 1u;
constant uint K_PASS_FLAG_SHADOW_EXCLUDE = 64u;
constant uint K_PASS_FLAG_SHADOW_PAIRS    = 1u;
constant uint K_PASS_FLAG_FORCE_LOD0      = 2u;
constant uint K_PASS_FLAG_SHADOW_BUCKETS  = 4u;
constant uint K_PASS_FLAG_HZB_OCCLUSION   = 8u;
constant uint K_PASS_FLAG_TWO_PASS_RECORD = 16u;
constant uint K_PASS_FLAG_TWO_PASS_RETEST = 32u;

static inline float4 normalize_plane(float4 plane) {
    float3 n = plane.xyz;
    float len = length(n);
    if (len > 1e-6f) {
        return float4(n / len, plane.w / len);
    }
    return float4(0.0f, 0.0f, 0.0f, 1.0f);
}

static inline void extract_frustum_planes(float4x4 vp, thread float4 planes[6]) {
    float4 r0 = float4(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
    float4 r1 = float4(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
    float4 r2 = float4(vp[0].z, vp[1].z, vp[2].z, vp[3].z);
    float4 r3 = float4(vp[0].w, vp[1].w, vp[2].w, vp[3].w);
    planes[0] = normalize_plane(r3 + r0);
    planes[1] = normalize_plane(r3 - r0);
    planes[2] = normalize_plane(r3 + r1);
    planes[3] = normalize_plane(r3 - r1);
    planes[4] = normalize_plane(r2);
    planes[5] = normalize_plane(r3 - r2);
}

static inline bool sphere_in_frustum(float3 center, float radius, thread const float4 planes[6]) {
    for (uint i = 0; i < 6; ++i) {
        float4 p = planes[i];
        if (dot(p.xyz, p.xyz) > 0.25f) {
            if (dot(p.xyz, center) + p.w < -radius) return false;
        }
    }
    return true;
}

static inline bool aabb_in_frustum(float3 world_center, float3 world_extent, thread const float4 planes[6]) {
    for (uint i = 0; i < 6; ++i) {
        float4 p = planes[i];
        if (dot(p.xyz, p.xyz) > 0.25f) {
            float r = dot(abs(p.xyz), world_extent);
            if (dot(p.xyz, world_center) + p.w < -r) return false;
        }
    }
    return true;
}

static inline bool dag_group_resident(device const uint* dag_data, constant DagTraversalUniforms& uniforms, uint global_gid) {
    uint off = uniforms.clusters_word_offset + uniforms.total_meshlet_count * 4u + global_gid;
    return dag_data[off] != 0u;
}

static inline float compute_instance_max_scale(float4x4 w) {
    return max(max(length(w[0].xyz), length(w[1].xyz)), length(w[2].xyz));
}

static inline float compute_projected_error_world(
    float3 local_center, float local_radius, float local_error,
    float4x4 world_mat, float max_scale,
    constant DagTraversalUniforms& uniforms)
{
    if (local_error >= 1.0e30f) return 1.0e38f;
    if (local_error <= 0.0f || max_scale <= 0.0f) return 0.0f;
    float world_error = local_error * max_scale;
    if (uniforms.ortho_world_units_per_texel > 0.0f) {
        float denom = max(uniforms.ortho_world_units_per_texel, 1.0e-7f);
        return world_error / denom;
    }
    float3 world_center = (world_mat * float4(local_center, 1.0f)).xyz;
    float world_radius = local_radius * max_scale;
    float dist = length(world_center - uniforms.camera_position.xyz) - world_radius;
    float denom = max(dist, uniforms.near_plane);
    return (world_error / denom) * (uniforms.camera_position.w * 0.5f);
}

static inline uint compute_tri_bucket(uint tri_count) {
    if (tri_count <= 8u)  return 0u;
    if (tri_count <= 16u) return 1u;
    if (tri_count <= 32u) return 2u;
    if (tri_count <= 64u) return 3u;
    return 4u;
}

static inline bool hzb_occluded_ndc_rect(
    texture2d<float> hzb_texture,
    float2 ndc_min, float2 ndc_max, float min_depth, uint dilation_px)
{
    // Metal framebuffer has top-left origin: NDC +Y -> UV 0, NDC -Y -> UV 1.
    float2 uv_min = float2(ndc_min.x * 0.5f + 0.5f, 0.5f - ndc_max.y * 0.5f);
    float2 uv_max = float2(ndc_max.x * 0.5f + 0.5f, 0.5f - ndc_min.y * 0.5f);
    if (uv_max.x < 0.0f || uv_min.x > 1.0f || uv_max.y < 0.0f || uv_min.y > 1.0f) {
        return false;
    }
    uv_min = clamp(uv_min, float2(0.0f), float2(1.0f));
    uv_max = clamp(uv_max, float2(0.0f), float2(1.0f));

    const uint num_mips = hzb_texture.get_num_mip_levels();
    if (num_mips == 0u) return false;
    const uint max_mip = num_mips - 1u;
    const float2 hzb0_dims = float2(hzb_texture.get_width(0), hzb_texture.get_height(0));
    const float dil = float(dilation_px);
    const float2 px_min = max(float2(0.0f), floor(uv_min * hzb0_dims) - float2(dil));
    const float2 px_max = min(hzb0_dims - float2(1.0f), floor(uv_max * hzb0_dims) + float2(dil));
    uv_min = px_min / hzb0_dims;
    uv_max = (px_max + float2(0.999f)) / hzb0_dims;

    const float span = max(px_max.x - px_min.x + 1.0f, px_max.y - px_min.y + 1.0f);
    uint mip = (span > 1.0f) ? uint(floor(log2(span - 1.0f))) : 0u;
    mip = min(mip, max_mip);

    uint2 mip_dims = uint2(hzb_texture.get_width(mip), hzb_texture.get_height(mip));
    uint2 t_max_lim = uint2(mip_dims.x > 0u ? mip_dims.x - 1u : 0u,
                            mip_dims.y > 0u ? mip_dims.y - 1u : 0u);
    uint2 t_min = min(uint2(floor(uv_min * float2(mip_dims))), t_max_lim);
    uint2 t_max = min(uint2(floor(uv_max * float2(mip_dims))), t_max_lim);

    if ((t_max.x - t_min.x > 1u || t_max.y - t_min.y > 1u) && mip < max_mip) {
        mip += 1u;
        mip_dims = uint2(hzb_texture.get_width(mip), hzb_texture.get_height(mip));
        t_max_lim = uint2(mip_dims.x > 0u ? mip_dims.x - 1u : 0u,
                          mip_dims.y > 0u ? mip_dims.y - 1u : 0u);
        t_min = min(uint2(floor(uv_min * float2(mip_dims))), t_max_lim);
        t_max = min(uint2(floor(uv_max * float2(mip_dims))), t_max_lim);
    }
    if (t_max.x - t_min.x > 1u || t_max.y - t_min.y > 1u) {
        return false;
    }

    const float d00 = hzb_texture.read(uint2(t_min.x, t_min.y), mip).r;
    const float d10 = hzb_texture.read(uint2(t_max.x, t_min.y), mip).r;
    const float d01 = hzb_texture.read(uint2(t_min.x, t_max.y), mip).r;
    const float d11 = hzb_texture.read(uint2(t_max.x, t_max.y), mip).r;
    const float max_hzb = max(max(d00, d10), max(d01, d11));
    return min_depth > max_hzb + 1e-5f;
}

static inline bool hzb_use_prev_camera(constant DagTraversalUniforms& uniforms) {
    return (uniforms.pass_index & K_PASS_FLAG_TWO_PASS_RECORD) != 0u;
}

static inline float4x4 hzb_view_matrix(constant DagTraversalUniforms& uniforms) {
    return hzb_use_prev_camera(uniforms) ? uniforms.prev_view_matrix : uniforms.view_matrix;
}

static inline float4x4 hzb_projection_matrix(constant DagTraversalUniforms& uniforms) {
    return hzb_use_prev_camera(uniforms) ? uniforms.prev_projection_matrix : uniforms.projection_matrix;
}

static inline bool hzb_occluded_obb(
    texture2d<float> hzb_texture,
    float3 box_center, float3 box_extent, float4x4 world_mat,
    constant DagTraversalUniforms& uniforms, uint dilation_px)
{
    const float near_lim = max(uniforms.near_plane, 1e-4f);
    float2 ndc_min = float2(1e30f);
    float2 ndc_max = float2(-1e30f);
    float min_depth = 1.0f;
    const float4x4 view_m = hzb_view_matrix(uniforms);
    const float4x4 proj_m = hzb_projection_matrix(uniforms);

    for (uint corner = 0u; corner < 8u; ++corner) {
        const float sx = (corner & 1u) ? box_extent.x : -box_extent.x;
        const float sy = (corner & 2u) ? box_extent.y : -box_extent.y;
        const float sz = (corner & 4u) ? box_extent.z : -box_extent.z;
        const float3 world_c = (world_mat * float4(box_center + float3(sx, sy, sz), 1.0f)).xyz;
        const float3 view_c = (view_m * float4(world_c, 1.0f)).xyz;
        if (view_c.z * uniforms.view_forward_sign <= near_lim) {
            return false;
        }
        const float4 clip_c = proj_m * float4(view_c, 1.0f);
        if (clip_c.w <= 1e-5f) {
            return false;
        }
        const float3 ndc_c = clip_c.xyz / clip_c.w;
        ndc_min = min(ndc_min, ndc_c.xy);
        ndc_max = max(ndc_max, ndc_c.xy);
        min_depth = min(min_depth, ndc_c.z);
    }
    return hzb_occluded_ndc_rect(hzb_texture, ndc_min, ndc_max, min_depth, dilation_px);
}

static inline bool hzb_occluded_sphere(
    texture2d<float> hzb_texture,
    float3 world_center, float world_radius,
    constant DagTraversalUniforms& uniforms, uint dilation_px)
{
    const float4x4 view_m = hzb_view_matrix(uniforms);
    const float4x4 proj_m = hzb_projection_matrix(uniforms);
    const float3 view_center = (view_m * float4(world_center, 1.0f)).xyz;
    const float z_fwd = view_center.z * uniforms.view_forward_sign;
    if (z_fwd - world_radius <= max(uniforms.near_plane, 1e-4f)) {
        return false;
    }
    float2 ndc_min = float2(1e30f);
    float2 ndc_max = float2(-1e30f);
    float min_depth = 1.0f;

    for (uint corner = 0u; corner < 8u; ++corner) {
        const float sx = (corner & 1u) ? world_radius : -world_radius;
        const float sy = (corner & 2u) ? world_radius : -world_radius;
        const float sz = (corner & 4u) ? world_radius : -world_radius;
        const float4 clip_c = proj_m * float4(view_center + float3(sx, sy, sz), 1.0f);
        if (clip_c.w <= 1e-5f) {
            return false;
        }
        const float3 ndc_c = clip_c.xyz / clip_c.w;
        ndc_min = min(ndc_min, ndc_c.xy);
        ndc_max = max(ndc_max, ndc_c.xy);
        min_depth = min(min_depth, ndc_c.z);
    }
    return hzb_occluded_ndc_rect(hzb_texture, ndc_min, ndc_max, min_depth, dilation_px);
}

static inline void store_cluster_vis(device uint* cluster_visibility, uint slot,
                                     uint is_vis, uint meshlet_id, uint inst_id,
                                     uint lod_lvl, uint frame_idx, float3 center,
                                     float radius, uint tri_bucket) {
    uint base = slot * 12u;
    cluster_visibility[base + 0u] = is_vis;
    cluster_visibility[base + 1u] = meshlet_id;
    cluster_visibility[base + 2u] = inst_id;
    cluster_visibility[base + 3u] = lod_lvl;
    cluster_visibility[base + 4u] = frame_idx;
    cluster_visibility[base + 5u] = as_type<uint>(center.x);
    cluster_visibility[base + 6u] = as_type<uint>(center.y);
    cluster_visibility[base + 7u] = as_type<uint>(center.z);
    cluster_visibility[base + 8u] = as_type<uint>(radius);
    cluster_visibility[base + 10u] = tri_bucket;
}

// ---- Pass 0 (Layout B): Reset counters & indirect dispatch args -------------

kernel void dag_reset(
    constant DagTraversalUniforms& uniforms [[buffer(2)]],
    device atomic_uint* dag_counters [[buffer(5)]],
    device uint* dag_dispatch_args [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    (void)uniforms;
    if (gid == 0u) {
        bool two_pass_retest = (uniforms.pass_index & K_PASS_FLAG_TWO_PASS_RETEST) != 0u;
        if (two_pass_retest) {
            uint occ_nodes = min(atomic_load_explicit(&dag_counters[13], memory_order_relaxed), uniforms.max_nodes_queue);
            uint occ_clusters = min(atomic_load_explicit(&dag_counters[14], memory_order_relaxed), uniforms.max_nodes_queue);
            for (uint i = 0u; i < 8u; ++i) {
                atomic_store_explicit(&dag_counters[i], 0u, memory_order_relaxed);
            }
            atomic_store_explicit(&dag_counters[8], occ_nodes, memory_order_relaxed);
            atomic_store_explicit(&dag_counters[9], occ_clusters, memory_order_relaxed);
            for (uint i = 10u; i < 16u; ++i) {
                atomic_store_explicit(&dag_counters[i], 0u, memory_order_relaxed);
            }
            uint work_items = max(occ_nodes, occ_clusters);
            dag_dispatch_args[0] = (work_items + 63u) / 64u;
            dag_dispatch_args[1] = 1u;
            dag_dispatch_args[2] = 1u;
            dag_dispatch_args[3] = 0u;
            dag_dispatch_args[4] = 0u;
            dag_dispatch_args[5] = 1u;
            dag_dispatch_args[6] = 1u;
            dag_dispatch_args[7] = 0u;
        } else {
            for (uint i = 0u; i < 16u; ++i) {
                atomic_store_explicit(&dag_counters[i], 0u, memory_order_relaxed);
            }
            dag_dispatch_args[0] = 0u;
            dag_dispatch_args[1] = 1u;
            dag_dispatch_args[2] = 1u;
            dag_dispatch_args[3] = 0u;
            dag_dispatch_args[4] = 0u;
            dag_dispatch_args[5] = 1u;
            dag_dispatch_args[6] = 1u;
            dag_dispatch_args[7] = 0u;
        }
    }
}

// ---- Pass 1 (Layout A): Seed visible DAG roots + non-DAG fallback batches ---

kernel void dag_seed_roots(
    device const InstanceData* instances [[buffer(0)]],
    device const uint* instance_visibility [[buffer(1)]],
    constant DagTraversalUniforms& uniforms [[buffer(2)]],
    device const uint* dag_data [[buffer(3)]],
    device const MeshletData* meshlets [[buffer(4)]],
    device atomic_uint* dag_counters [[buffer(5)]],
    device uint* dag_queues [[buffer(6)]],
    device uint* cluster_visibility [[buffer(7)]],
    device atomic_uint* cluster_visibility_counter [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    (void)meshlets; (void)cluster_visibility; (void)cluster_visibility_counter;
    uint inst_id = gid;
    if (inst_id >= uniforms.instance_count) return;

    bool force_pass = uniforms.force_pass_all != 0u;
    bool shadow_mode = (uniforms.pass_index & K_PASS_FLAG_SHADOW_PAIRS) != 0u;
    if (shadow_mode) {
        if ((uniforms.pass_index & K_PASS_FLAG_SHADOW_EXCLUDE) != 0u) {
            if (instance_visibility[inst_id * 4u] == 0u) { return; }
        }
        if (!force_pass && uniforms.enable_frustum_cull != 0u) {
            InstanceData inst = instances[inst_id];
            float4 planes[6];
            extract_frustum_planes(uniforms.view_projection_matrix, planes);
            if (!sphere_in_frustum(inst.bounds_center, inst.bounds_radius, planes)) return;
        }
    } else if (!force_pass && instance_visibility[inst_id * 4u + 0u] == 0u) {
        return;
    }

    uint mbase = inst_id * 8u;
    uint root_node     = dag_data[mbase + 0u];
    uint cluster_base  = dag_data[mbase + 3u];
    uint cluster_count = dag_data[mbase + 4u];
    uint flags         = dag_data[mbase + 7u];

    if ((flags & 1u) != 0u && root_node != K_INVALID_REF) {
        uint pos = atomic_fetch_add_explicit(&dag_counters[0], 1u, memory_order_relaxed);
        if (pos < uniforms.max_nodes_queue) {
            dag_queues[pos * 2u + 0u] = inst_id;
            dag_queues[pos * 2u + 1u] = root_node;
        }
    } else if (cluster_count > 0u) {
        uint off = 0u;
        while (off < cluster_count) {
            uint cnt = min(64u, cluster_count - off);
            uint bpos = atomic_fetch_add_explicit(&dag_counters[2], 1u, memory_order_relaxed);
            if (bpos < uniforms.max_leaf_batches) {
                uint qbase = uniforms.leaf_queue_word_offset + bpos * 4u;
                dag_queues[qbase + 0u] = inst_id;
                dag_queues[qbase + 1u] = cluster_base + off;
                dag_queues[qbase + 2u] = cnt;
                dag_queues[qbase + 3u] = 0u;
            }
            off += cnt;
        }
    }
}

// ---- Pass 2a (Layout B): Prepare indirect dispatch for next BVH4 level ------

kernel void dag_prepare_nodes(
    constant DagTraversalUniforms& uniforms [[buffer(2)]],
    device atomic_uint* dag_counters [[buffer(5)]],
    device uint* dag_dispatch_args [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u) {
        uint step = atomic_load_explicit(&dag_counters[5], memory_order_relaxed);
        uint parity = step & 1u;
        atomic_store_explicit(&dag_counters[4], parity, memory_order_relaxed);
        atomic_store_explicit(&dag_counters[5], step + 1u, memory_order_relaxed);

        uint raw_in = atomic_load_explicit(&dag_counters[parity], memory_order_relaxed);
        uint clamped_in = min(raw_in, uniforms.max_nodes_queue);
        uint out_idx = 1u - parity;
        atomic_store_explicit(&dag_counters[out_idx], 0u, memory_order_relaxed);

        uint groups = (clamped_in * 4u + 63u) / 64u;
        dag_dispatch_args[0] = groups;
        dag_dispatch_args[1] = 1u;
        dag_dispatch_args[2] = 1u;
    }
}

// ---- Pass 2b (Layout A): Traverse one level of 4-way BVH (4 threads / node) -

kernel void dag_traverse_bvh4(
    device const InstanceData* instances [[buffer(0)]],
    device const uint* instance_visibility [[buffer(1)]],
    constant DagTraversalUniforms& uniforms [[buffer(2)]],
    device const uint* dag_data [[buffer(3)]],
    device const MeshletData* meshlets [[buffer(4)]],
    device atomic_uint* dag_counters [[buffer(5)]],
    device uint* dag_queues [[buffer(6)]],
    device uint* cluster_visibility [[buffer(7)]],
    device atomic_uint* cluster_visibility_counter [[buffer(8)]],
    texture2d<float> hzb_texture [[texture(10)]],
    uint gid [[thread_position_in_grid]])
{
    (void)instance_visibility; (void)meshlets; (void)cluster_visibility; (void)cluster_visibility_counter;
    uint parity = atomic_load_explicit(&dag_counters[4], memory_order_relaxed);
    uint in_count = min(atomic_load_explicit(&dag_counters[parity], memory_order_relaxed), uniforms.max_nodes_queue);

    uint node_slot = gid >> 2u;
    uint child_k   = gid & 3u;
    if (node_slot >= in_count) return;

    uint in_base = (parity != 0u) ? uniforms.queue_b_word_offset : 0u;
    uint inst_id = dag_queues[in_base + node_slot * 2u + 0u];
    uint node_id = dag_queues[in_base + node_slot * 2u + 1u];

    if (child_k == 0u) {
        atomic_fetch_add_explicit(&dag_counters[3], 1u, memory_order_relaxed);
    }

    uint cbase = uniforms.nodes_word_offset + node_id * 48u + child_k * 12u;
    uint child_ref = dag_data[cbase + 11u];
    if (child_ref == K_INVALID_REF) return;

    InstanceData inst = instances[inst_id];
    float max_scale = compute_instance_max_scale(inst.world_matrix);
    bool force_pass = uniforms.force_pass_all != 0u;
    bool force_lod0 = (uniforms.pass_index & K_PASS_FLAG_FORCE_LOD0) != 0u;

    if (!force_pass && !force_lod0) {
        float3 lod_center = float3(
            as_type<float>(dag_data[cbase + 0u]),
            as_type<float>(dag_data[cbase + 1u]),
            as_type<float>(dag_data[cbase + 2u]));
        float lod_radius = as_type<float>(dag_data[cbase + 3u]);
        float max_parent_err = as_type<float>(dag_data[cbase + 7u]);
        float proj_err = compute_projected_error_world(
            lod_center, lod_radius, max_parent_err, inst.world_matrix, max_scale, uniforms);
        if (proj_err <= uniforms.error_threshold) return;
    }

    bool hzb_enabled = (uniforms.pass_index & K_PASS_FLAG_HZB_OCCLUSION) != 0u && (inst.culling_flags & INSTANCE_SKIP_HZB) == 0u;
    if (!force_pass && (uniforms.enable_frustum_cull != 0u || hzb_enabled)) {
        float3 box_center = float3(
            as_type<float>(dag_data[cbase + 4u]),
            as_type<float>(dag_data[cbase + 5u]),
            as_type<float>(dag_data[cbase + 6u]));
        float3 box_extent = float3(
            as_type<float>(dag_data[cbase + 8u]),
            as_type<float>(dag_data[cbase + 9u]),
            as_type<float>(dag_data[cbase + 10u]));
        if (uniforms.enable_frustum_cull != 0u) {
            float3 world_c = (inst.world_matrix * float4(box_center, 1.0f)).xyz;
            float3 world_e = abs(inst.world_matrix[0].xyz) * box_extent.x
                           + abs(inst.world_matrix[1].xyz) * box_extent.y
                           + abs(inst.world_matrix[2].xyz) * box_extent.z;
            float4 planes[6];
            extract_frustum_planes(uniforms.view_projection_matrix, planes);
            if (!aabb_in_frustum(world_c, world_e, planes)) return;
        }
        if (hzb_enabled) {
            uint dilation_px = (uniforms.pass_index >> 8u) & 0xFFu;
            if (hzb_occluded_obb(hzb_texture, box_center, box_extent, inst.world_matrix, uniforms, dilation_px)) {
                uint opos = atomic_fetch_add_explicit(&dag_counters[13], 1u, memory_order_relaxed);
                if ((uniforms.pass_index & K_PASS_FLAG_TWO_PASS_RECORD) != 0u && opos < uniforms.max_nodes_queue) {
                    uint occ_nodes_off = uniforms.leaf_queue_word_offset + uniforms.max_leaf_batches * 4u;
                    dag_queues[occ_nodes_off + opos * 2u + 0u] = inst_id;
                    dag_queues[occ_nodes_off + opos * 2u + 1u] = child_ref;
                }
                return;
            }
        }
    }

    uint mbase = inst_id * 8u;
    bool is_leaf = (child_ref & 0x80000000u) != 0u;
    if (is_leaf) {
        uint cluster_base = dag_data[mbase + 3u];
        uint local_first  = child_ref & 0x00FFFFFFu;
        uint leaf_count   = (child_ref >> 24u) & 0x7Fu;
        if (leaf_count == 0u) return;
        uint bpos = atomic_fetch_add_explicit(&dag_counters[2], 1u, memory_order_relaxed);
        if (bpos < uniforms.max_leaf_batches) {
            uint qbase = uniforms.leaf_queue_word_offset + bpos * 4u;
            dag_queues[qbase + 0u] = inst_id;
            dag_queues[qbase + 1u] = cluster_base + local_first;
            dag_queues[qbase + 2u] = leaf_count;
            dag_queues[qbase + 3u] = 1u;
        }
    } else {
        uint node_base = dag_data[mbase + 1u];
        uint local_child_node = child_ref & 0x00FFFFFFu;
        uint out_idx = 1u - parity;
        uint pos = atomic_fetch_add_explicit(&dag_counters[out_idx], 1u, memory_order_relaxed);
        if (pos < uniforms.max_nodes_queue) {
            uint out_base = (out_idx != 0u) ? uniforms.queue_b_word_offset : 0u;
            dag_queues[out_base + pos * 2u + 0u] = inst_id;
            dag_queues[out_base + pos * 2u + 1u] = node_base + local_child_node;
        }
    }
}

// ---- Pass 3a (Layout B): Prepare indirect dispatch for leaf cluster eval ----

kernel void dag_prepare_leaves(
    constant DagTraversalUniforms& uniforms [[buffer(2)]],
    device atomic_uint* dag_counters [[buffer(5)]],
    device uint* dag_dispatch_args [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u) {
        uint batches = min(atomic_load_explicit(&dag_counters[2], memory_order_relaxed), uniforms.max_leaf_batches);
        dag_dispatch_args[4] = batches;
        dag_dispatch_args[5] = 1u;
        dag_dispatch_args[6] = 1u;
    }
}

// ---- Pass 3b (Layout A): Exact watertight DAG cut + cluster culling ---------

kernel void dag_eval_clusters(
    device const InstanceData* instances [[buffer(0)]],
    device const uint* instance_visibility [[buffer(1)]],
    constant DagTraversalUniforms& uniforms [[buffer(2)]],
    device const uint* dag_data [[buffer(3)]],
    device const MeshletData* meshlets [[buffer(4)]],
    device atomic_uint* dag_counters [[buffer(5)]],
    device uint* dag_queues [[buffer(6)]],
    device uint* cluster_visibility [[buffer(7)]],
    device atomic_uint* cluster_visibility_counter [[buffer(8)]],
    texture2d<float> hzb_texture [[texture(10)]],
    uint wgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)instance_visibility;
    uint total_batches = min(atomic_load_explicit(&dag_counters[2], memory_order_relaxed), uniforms.max_leaf_batches);
    if (wgid >= total_batches) return;

    uint qbase = uniforms.leaf_queue_word_offset + wgid * 4u;
    uint inst_id       = dag_queues[qbase + 0u];
    uint first_cluster = dag_queues[qbase + 1u];
    uint count         = dag_queues[qbase + 2u];
    uint is_dag        = dag_queues[qbase + 3u];

    InstanceData inst = instances[inst_id];
    float max_scale = compute_instance_max_scale(inst.world_matrix);
    bool force_pass = uniforms.force_pass_all != 0u;
    bool shadow_mode = (uniforms.pass_index & K_PASS_FLAG_SHADOW_PAIRS) != 0u;
    bool force_lod0 = (uniforms.pass_index & K_PASS_FLAG_FORCE_LOD0) != 0u;
    bool shadow_buckets = (uniforms.pass_index & K_PASS_FLAG_SHADOW_BUCKETS) != 0u;
    bool hzb_enabled = (uniforms.pass_index & K_PASS_FLAG_HZB_OCCLUSION) != 0u && (inst.culling_flags & INSTANCE_SKIP_HZB) == 0u;
    uint hzb_dilation_px = (uniforms.pass_index >> 8u) & 0xFFu;
    uint mbase = inst_id * 8u;
    uint group_base = dag_data[mbase + 2u];
    float4 planes[6];
    extract_frustum_planes(uniforms.view_projection_matrix, planes);

    for (uint off = lane; off < count; off += 64u) {
        uint meshlet_idx = first_cluster + off;
        if (meshlet_idx >= uniforms.total_meshlet_count) continue;

        bool keep = true;
        uint lod_depth = 0u;

        if (is_dag != 0u) {
            uint cmbase = uniforms.clusters_word_offset + meshlet_idx * 4u;
            uint self_gid    = dag_data[cmbase + 0u];
            uint refined_gid = dag_data[cmbase + 1u];
            uint cflags      = dag_data[cmbase + 2u];

            bool self_resident = dag_group_resident(dag_data, uniforms, group_base + self_gid);
            bool refined_resident = refined_gid == K_INVALID_REF || dag_group_resident(dag_data, uniforms, group_base + refined_gid);
            if (!self_resident) {
                keep = false;
            } else if (force_pass) {
                keep = true;
            } else if (force_lod0) {
                keep = ((cflags & K_CLUSTER_FLAG_LEAF) != 0u) || (refined_gid != K_INVALID_REF && !refined_resident);
            } else {
                uint gbase = uniforms.groups_word_offset + (group_base + self_gid) * 8u;
                float3 g_center = float3(
                    as_type<float>(dag_data[gbase + 0u]),
                    as_type<float>(dag_data[gbase + 1u]),
                    as_type<float>(dag_data[gbase + 2u]));
                float g_radius = as_type<float>(dag_data[gbase + 3u]);
                float g_error  = as_type<float>(dag_data[gbase + 4u]);
                lod_depth      = dag_data[gbase + 5u];

                float parent_err = compute_projected_error_world(
                    g_center, g_radius, g_error, inst.world_matrix, max_scale, uniforms);
                if (parent_err <= uniforms.error_threshold) {
                    keep = false;
                } else if (refined_gid != K_INVALID_REF && refined_resident) {
                    uint rbase = uniforms.groups_word_offset + (group_base + refined_gid) * 8u;
                    float3 r_center = float3(
                        as_type<float>(dag_data[rbase + 0u]),
                        as_type<float>(dag_data[rbase + 1u]),
                        as_type<float>(dag_data[rbase + 2u]));
                    float r_radius = as_type<float>(dag_data[rbase + 3u]);
                    float r_error  = as_type<float>(dag_data[rbase + 4u]);
                    float self_err = compute_projected_error_world(
                        r_center, r_radius, r_error, inst.world_matrix, max_scale, uniforms);
                    if (self_err > uniforms.error_threshold) {
                        keep = false;
                    }
                }
            }
        }

        if (!keep) continue;

        MeshletData m = meshlets[meshlet_idx];
        float3 local_center = float3(m.center[0], m.center[1], m.center[2]);
        float3 world_center = (inst.world_matrix * float4(local_center, 1.0f)).xyz;
        float world_radius  = m.radius * max_scale;
        uint tri_bucket     = compute_tri_bucket(m.triangle_count);

        if (!force_pass && uniforms.enable_frustum_cull != 0u) {
            if (!sphere_in_frustum(world_center, world_radius, planes)) {
                keep = false;
            }
        }

        if (keep && !force_pass && uniforms.enable_backface_cull != 0u) {
            float cutoff = m.cone_cutoff;
            if (cutoff < 0.999f) {
                float3 local_apex = float3(m.cone_apex[0], m.cone_apex[1], m.cone_apex[2]);
                float3 local_axis = float3(m.cone_axis[0], m.cone_axis[1], m.cone_axis[2]);
                if (length(local_axis) > 1e-4f) {
                    float3 world_apex = (inst.world_matrix * float4(local_apex, 1.0f)).xyz;
                    float3 world_axis_raw = (inst.world_matrix * float4(local_axis, 0.0f)).xyz;
                    float world_axis_len = length(world_axis_raw);
                    if (world_axis_len > 1e-5f) {
                        float3 world_axis = world_axis_raw / world_axis_len;
                        float3 to_apex = world_apex - uniforms.camera_position.xyz;
                        float to_apex_len = length(to_apex);
                        if (to_apex_len > 1e-4f) {
                            float3 view_dir = to_apex / to_apex_len;
                            if (dot(view_dir, world_axis) >= cutoff) {
                                keep = false;
                            }
                        }
                    }
                }
            }
        }

        if (keep && !force_pass && !shadow_mode && hzb_enabled) {
            if (hzb_occluded_sphere(hzb_texture, world_center, world_radius, uniforms, hzb_dilation_px)) {
                uint opos = atomic_fetch_add_explicit(&dag_counters[14], 1u, memory_order_relaxed);
                if ((uniforms.pass_index & K_PASS_FLAG_TWO_PASS_RECORD) != 0u && opos < uniforms.max_nodes_queue) {
                    uint occ_clusters_off = uniforms.leaf_queue_word_offset
                                          + uniforms.max_leaf_batches * 4u
                                          + uniforms.max_nodes_queue * 2u;
                    dag_queues[occ_clusters_off + opos * 2u + 0u] = inst_id;
                    dag_queues[occ_clusters_off + opos * 2u + 1u] = meshlet_idx;
                }
                keep = false;
            }
        }

        if (keep) {
            if (shadow_mode) {
                if (shadow_buckets) {
                    uint stage_cap = min(uniforms.max_clusters, uniforms.leaf_queue_word_offset >> 1u);
                    uint dst = atomic_fetch_add_explicit(&dag_counters[6], 1u, memory_order_relaxed);
                    if (dst < stage_cap) {
                        atomic_fetch_add_explicit(&dag_counters[8u + tri_bucket], 1u, memory_order_relaxed);
                        dag_queues[dst * 2u + 0u] = inst_id;
                        dag_queues[dst * 2u + 1u] = meshlet_idx;
                    }
                } else {
                    uint dst = atomic_fetch_add_explicit(&dag_counters[6], 1u, memory_order_relaxed);
                    if (dst < uniforms.max_clusters) {
                        cluster_visibility[dst * 2u + 0u] = inst_id;
                        cluster_visibility[dst * 2u + 1u] = meshlet_idx;
                    }
                }
            } else {
                uint dst = atomic_fetch_add_explicit(cluster_visibility_counter, 1u, memory_order_relaxed);
                if (dst < uniforms.max_clusters) {
                    store_cluster_vis(cluster_visibility, dst, 1u, meshlet_idx, inst_id,
                                      lod_depth, uniforms.frame_index,
                                      world_center, world_radius, tri_bucket);
                }
            }
        }
    }
}

// ---- Pass 4a (Layout B): Finalize shadow DrawIndirect args from dag_counters ---

kernel void dag_finalize_shadow_draw(
    constant DagTraversalUniforms& uniforms [[buffer(2)]],
    device atomic_uint* dag_counters [[buffer(5)]],
    device uint* dag_dispatch_args [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u) {
        bool shadow_buckets = (uniforms.pass_index & K_PASS_FLAG_SHADOW_BUCKETS) != 0u;
        if (shadow_buckets) {
            uint c0 = atomic_load_explicit(&dag_counters[8],  memory_order_relaxed);
            uint c1 = atomic_load_explicit(&dag_counters[9],  memory_order_relaxed);
            uint c2 = atomic_load_explicit(&dag_counters[10], memory_order_relaxed);
            uint c3 = atomic_load_explicit(&dag_counters[11], memory_order_relaxed);
            uint c4 = atomic_load_explicit(&dag_counters[12], memory_order_relaxed);

            uint o0 = 0u;
            uint o1 = o0 + c0;
            uint o2 = o1 + c1;
            uint o3 = o2 + c2;
            uint o4 = o3 + c3;

            atomic_store_explicit(&dag_counters[8],  o0, memory_order_relaxed);
            atomic_store_explicit(&dag_counters[9],  o1, memory_order_relaxed);
            atomic_store_explicit(&dag_counters[10], o2, memory_order_relaxed);
            atomic_store_explicit(&dag_counters[11], o3, memory_order_relaxed);
            atomic_store_explicit(&dag_counters[12], o4, memory_order_relaxed);

            dag_dispatch_args[0]  = 24u;  dag_dispatch_args[1]  = c0; dag_dispatch_args[2]  = 0u; dag_dispatch_args[3]  = o0;
            dag_dispatch_args[4]  = 48u;  dag_dispatch_args[5]  = c1; dag_dispatch_args[6]  = 0u; dag_dispatch_args[7]  = o1;
            dag_dispatch_args[8]  = 96u;  dag_dispatch_args[9]  = c2; dag_dispatch_args[10] = 0u; dag_dispatch_args[11] = o2;
            dag_dispatch_args[12] = 192u; dag_dispatch_args[13] = c3; dag_dispatch_args[14] = 0u; dag_dispatch_args[15] = o3;
            dag_dispatch_args[16] = 384u; dag_dispatch_args[17] = c4; dag_dispatch_args[18] = 0u; dag_dispatch_args[19] = o4;
        } else {
            uint count = min(atomic_load_explicit(&dag_counters[6], memory_order_relaxed), uniforms.max_clusters);
            dag_dispatch_args[0] = 384u; // kMeshletMaxTriangles * 3 (128 * 3)
            dag_dispatch_args[1] = count;
            dag_dispatch_args[2] = 0u;
            dag_dispatch_args[3] = 0u;
        }
    }
}

// ---- Pass 4b (Layout B): Prepare indirect dispatch for 5-bucket scatter -----

kernel void dag_prepare_shadow_scatter(
    constant DagTraversalUniforms& uniforms [[buffer(2)]],
    device atomic_uint* dag_counters [[buffer(5)]],
    device uint* dag_dispatch_args [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u) {
        uint stage_cap = min(uniforms.max_clusters, uniforms.leaf_queue_word_offset >> 1u);
        uint total = min(atomic_load_explicit(&dag_counters[6], memory_order_relaxed), stage_cap);
        dag_dispatch_args[4] = (total + 63u) / 64u;
        dag_dispatch_args[5] = 1u;
        dag_dispatch_args[6] = 1u;
    }
}

// ---- Pass 5 (Layout A): Scatter staged shadow pairs into 5 tri buckets ------

kernel void dag_scatter_shadow_buckets(
    device const InstanceData* instances [[buffer(0)]],
    device const uint* instance_visibility [[buffer(1)]],
    constant DagTraversalUniforms& uniforms [[buffer(2)]],
    device const uint* dag_data [[buffer(3)]],
    device const MeshletData* meshlets [[buffer(4)]],
    device atomic_uint* dag_counters [[buffer(5)]],
    device uint* dag_queues [[buffer(6)]],
    device uint* cluster_visibility [[buffer(7)]],
    device atomic_uint* cluster_visibility_counter [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    (void)instances; (void)instance_visibility; (void)dag_data; (void)cluster_visibility_counter;
    uint stage_cap = min(uniforms.max_clusters, uniforms.leaf_queue_word_offset >> 1u);
    uint total = min(atomic_load_explicit(&dag_counters[6], memory_order_relaxed), stage_cap);
    if (gid >= total) return;
    uint inst_id = dag_queues[gid * 2u + 0u];
    uint meshlet_idx = dag_queues[gid * 2u + 1u];
    if (meshlet_idx >= uniforms.total_meshlet_count) return;
    uint b = compute_tri_bucket(meshlets[meshlet_idx].triangle_count);
    uint dst = atomic_fetch_add_explicit(&dag_counters[8u + b], 1u, memory_order_relaxed);
    if (dst < uniforms.max_clusters) {
        cluster_visibility[dst * 2u + 0u] = inst_id;
        cluster_visibility[dst * 2u + 1u] = meshlet_idx;
    }
}

// ---- Pass 6 (Layout A): 2-Pass HZB Pass 2 reseed occluded nodes & retest occluded clusters ----

kernel void dag_reseed_occluded(
    device const InstanceData* instances [[buffer(0)]],
    device const uint* instance_visibility [[buffer(1)]],
    constant DagTraversalUniforms& uniforms [[buffer(2)]],
    device const uint* dag_data [[buffer(3)]],
    device const MeshletData* meshlets [[buffer(4)]],
    device atomic_uint* dag_counters [[buffer(5)]],
    device uint* dag_queues [[buffer(6)]],
    device uint* cluster_visibility [[buffer(7)]],
    device atomic_uint* cluster_visibility_counter [[buffer(8)]],
    texture2d<float> hzb_texture [[texture(10)]],
    uint gid [[thread_position_in_grid]])
{
    (void)instance_visibility;
    uint occ_nodes = atomic_load_explicit(&dag_counters[8], memory_order_relaxed);
    uint occ_clusters = atomic_load_explicit(&dag_counters[9], memory_order_relaxed);
    uint occ_nodes_off = uniforms.leaf_queue_word_offset + uniforms.max_leaf_batches * 4u;
    uint occ_clusters_off = occ_nodes_off + uniforms.max_nodes_queue * 2u;

    if (gid < occ_nodes) {
        uint inst_id = dag_queues[occ_nodes_off + gid * 2u + 0u];
        uint child_ref = dag_queues[occ_nodes_off + gid * 2u + 1u];
        if (inst_id < uniforms.instance_count && child_ref != K_INVALID_REF) {
            uint mbase = inst_id * 8u;
            bool is_leaf = (child_ref & 0x80000000u) != 0u;
            if (is_leaf) {
                uint cluster_base = dag_data[mbase + 3u];
                uint local_first  = child_ref & 0x00FFFFFFu;
                uint leaf_count   = (child_ref >> 24u) & 0x7Fu;
                if (leaf_count > 0u) {
                    uint bpos = atomic_fetch_add_explicit(&dag_counters[2], 1u, memory_order_relaxed);
                    if (bpos < uniforms.max_leaf_batches) {
                        uint qbase = uniforms.leaf_queue_word_offset + bpos * 4u;
                        dag_queues[qbase + 0u] = inst_id;
                        dag_queues[qbase + 1u] = cluster_base + local_first;
                        dag_queues[qbase + 2u] = leaf_count;
                        dag_queues[qbase + 3u] = 1u;
                    }
                }
            } else {
                uint node_base = dag_data[mbase + 1u];
                uint local_child_node = child_ref & 0x00FFFFFFu;
                uint pos = atomic_fetch_add_explicit(&dag_counters[0], 1u, memory_order_relaxed);
                if (pos < uniforms.max_nodes_queue) {
                    dag_queues[pos * 2u + 0u] = inst_id;
                    dag_queues[pos * 2u + 1u] = node_base + local_child_node;
                }
            }
        }
    }

    if (gid < occ_clusters) {
        uint inst_id = dag_queues[occ_clusters_off + gid * 2u + 0u];
        uint meshlet_idx = dag_queues[occ_clusters_off + gid * 2u + 1u];
        if (inst_id < uniforms.instance_count && meshlet_idx < uniforms.total_meshlet_count) {
            InstanceData inst = instances[inst_id];
            float max_scale = compute_instance_max_scale(inst.world_matrix);
            MeshletData m = meshlets[meshlet_idx];
            float3 local_center = float3(m.center[0], m.center[1], m.center[2]);
            float3 world_center = (inst.world_matrix * float4(local_center, 1.0f)).xyz;
            float world_radius  = m.radius * max_scale;
            bool hzb_enabled = (uniforms.pass_index & K_PASS_FLAG_HZB_OCCLUSION) != 0u && (inst.culling_flags & INSTANCE_SKIP_HZB) == 0u;
            uint hzb_dilation_px = (uniforms.pass_index >> 8u) & 0xFFu;

            if (hzb_enabled && hzb_occluded_sphere(hzb_texture, world_center, world_radius, uniforms, hzb_dilation_px)) {
                atomic_fetch_add_explicit(&dag_counters[14], 1u, memory_order_relaxed);
            } else {
                uint lod_depth = 0u;
                uint mbase = inst_id * 8u;
                uint flags = dag_data[mbase + 7u];
                bool resident = true;
                if ((flags & 1u) != 0u) {
                    uint group_base = dag_data[mbase + 2u];
                    uint cmbase = uniforms.clusters_word_offset + meshlet_idx * 4u;
                    uint self_gid = dag_data[cmbase + 0u];
                    resident = dag_group_resident(dag_data, uniforms, group_base + self_gid);
                    uint gbase = uniforms.groups_word_offset + (group_base + self_gid) * 8u;
                    lod_depth = dag_data[gbase + 5u];
                }
                if (resident) {
                    uint tri_bucket = compute_tri_bucket(m.triangle_count);
                    uint dst = atomic_fetch_add_explicit(cluster_visibility_counter, 1u, memory_order_relaxed);
                    if (dst < uniforms.max_clusters) {
                        store_cluster_vis(cluster_visibility, dst, 1u, meshlet_idx, inst_id,
                                          lod_depth, uniforms.frame_index,
                                          world_center, world_radius, tri_bucket);
                    }
                }
            }
        }
    }
}

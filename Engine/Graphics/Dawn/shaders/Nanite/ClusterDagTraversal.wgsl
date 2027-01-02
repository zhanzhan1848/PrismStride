// Runtime ClusterGroup DAG + 4-way BVH GPU Traversal (UE 5.9-style ping-pong BVH4).
// Shared by Dawn (WebGPU), Vulkan (SPIR-V via naga), and D3D12 (HLSL via SPIRV-Cross).
//
// Strict <= 8 storage buffers per stage (WebGPU limit compliant) & split Layout A / B
// so dag_dispatch_args is never simultaneously UAV and IndirectArgument on D3D12:
//   Layout A (dag_seed_roots, dag_traverse_bvh4, dag_eval_clusters, dag_scatter_shadow_buckets):
//     binding 0 (RO)  : instances (InstanceData[], 192 B)
//     binding 1 (RO)  : instance_visibility (u32[], 4 u32 / instance from Stage 1)
//     binding 2 (UBO) : dag_uniforms (DagTraversalUniforms, 416 B)
//     binding 3 (RO)  : dag_data (packed u32[]: instance_meta | nodes | groups | cluster_meta | group_resident)
//     binding 4 (RO)  : meshlets (MeshletData[], 64 B)
//     binding 5 (RW)  : dag_counters (atomic<u32>[16])
//     binding 6 (RW)  : dag_queues (u32[]: queue_A | queue_B | leaf_batch_queue | occ_nodes | occ_clusters)
//     binding 7 (RW)  : cluster_visibility (u32[], 48 B / row — GPUCullingPipeline binding 4)
//     binding 8 (RW)  : cluster_visibility_counter (atomic<u32> — GPUCullingPipeline binding 9)
//     binding 10 (RO) : hzb_texture (texture_2d<f32>, conservative MAX-HZB; sampled texture, does not count against 8-SSBO limit)
//   Layout B (dag_reset, dag_prepare_nodes, dag_prepare_leaves):
//     binding 2 (UBO) : dag_uniforms
//     binding 5 (RW)  : dag_counters
//     binding 9 (RW)  : dag_dispatch_args (u32[8]: [0..2]=node dispatch, [4..6]=leaf dispatch)

struct DagTraversalUniforms {
    view_matrix: mat4x4<f32>,
    projection_matrix: mat4x4<f32>,
    view_projection_matrix: mat4x4<f32>,
    camera_position: vec4<f32>,   // .xyz = world cam pos, .w = proj_y = |proj[1][1]|
    near_plane: f32,
    far_plane: f32,
    error_threshold: f32,         // normalized screen-height error (pixel_error / viewport_height)
    view_forward_sign: f32,
    instance_count: u32,
    max_clusters: u32,
    max_nodes_queue: u32,
    max_leaf_batches: u32,
    frame_index: u32,
    force_pass_all: u32,
    total_meshlet_count: u32,
    pass_index: u32,
    nodes_word_offset: u32,
    groups_word_offset: u32,
    clusters_word_offset: u32,
    queue_b_word_offset: u32,
    leaf_queue_word_offset: u32,
    enable_frustum_cull: u32,
    enable_backface_cull: u32,
    ortho_world_units_per_texel: f32, // >0: orthographic ComputeOrthoProjectedError mode; 0: perspective
    prev_view_matrix: mat4x4<f32>,
    prev_projection_matrix: mat4x4<f32>,
};

const INSTANCE_SKIP_HZB: u32 = 0x2u;

// Matches RenderSceneSnapshot.h::InstanceData (192 bytes).
struct InstanceData {
    world_matrix: mat4x4<f32>,
    inverse_world_matrix: mat4x4<f32>,
    meta0: vec4<u32>,             // geometry_id, material_id, cluster_start, cluster_count
    meta1: vec4<u32>,             // cluster_map_base, meshlet_base, entity_id, padding2
    bounds_center_x: f32,
    bounds_center_y: f32,
    bounds_center_z: f32,
    _bounds_pad_v3: f32,
    bounds_radius: f32,
    culling_flags: u32,
    _pad_b1: u32,
    _pad_b2: u32,
};

// Matches RHIMeshlet (64 bytes).
struct MeshletData {
    header: vec4<u32>,            // vertex_offset, triangle_offset, vertex_count, triangle_count
    cone0: vec4<f32>,             // cone_apex.xyz, cone_axis.x
    cone1: vec4<f32>,             // cone_axis.yz, cone_cutoff, center.x
    cone2: vec4<f32>,             // center.yz, radius, padding
};

@group(0) @binding(0) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(1) var<storage, read> instance_visibility: array<u32>;
@group(0) @binding(2) var<uniform> uniforms: DagTraversalUniforms;
@group(0) @binding(3) var<storage, read> dag_data: array<u32>;
@group(0) @binding(4) var<storage, read> meshlets: array<MeshletData>;
@group(0) @binding(5) var<storage, read_write> dag_counters: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> dag_queues: array<u32>;
@group(0) @binding(7) var<storage, read_write> cluster_visibility: array<u32>;
@group(0) @binding(8) var<storage, read_write> cluster_visibility_counter: atomic<u32>;
@group(0) @binding(9) var<storage, read_write> dag_dispatch_args: array<u32>;
@group(0) @binding(10) var hzb_texture: texture_2d<f32>;

const K_INVALID_REF: u32               = 0xFFFFFFFFu;
const K_CLUSTER_FLAG_LEAF: u32         = 1u;
const K_PASS_FLAG_SHADOW_EXCLUDE: u32 = 64u;
const K_PASS_FLAG_SHADOW_PAIRS: u32    = 1u;  // pass_index bit 0: self-cull instances & emit (inst_id, meshlet_idx) pairs using dag_counters[6]
const K_PASS_FLAG_FORCE_LOD0: u32      = 2u;  // pass_index bit 1: force watertight LOD0 leaves while preserving frustum culling
const K_PASS_FLAG_SHADOW_BUCKETS: u32  = 4u;  // pass_index bit 2: stage shadow pairs in dag_queues & bucket-scatter into 5 DrawIndirect ranges
const K_PASS_FLAG_HZB_OCCLUSION: u32   = 8u;  // pass_index bit 3: conservative MAX-HZB subtree pruning in dag_traverse_bvh4 + cluster HZB in dag_eval_clusters (bits 8..15 = hzb_dilation_px)
const K_PASS_FLAG_TWO_PASS_RECORD: u32 = 16u; // pass_index bit 4: Pass 1 appends HZB-occluded BVH4 children & clusters to dag_queues tail for Pass 2 retest
const K_PASS_FLAG_TWO_PASS_RETEST: u32 = 32u; // pass_index bit 5: Pass 2 dag_reset snapshots dag_counters[13..14] -> [8..9] and writes dag_reseed_occluded dispatch args

// dag_counters layout:
//   [0] = queue_a_count
//   [1] = queue_b_count
//   [2] = leaf_batch_count
//   [3] = nodes_visited
//   [4] = active_parity (0 = read A write B, 1 = read B write A)
//   [5] = pass_step
//   [6] = shadow_visible_count (when K_PASS_FLAG_SHADOW_PAIRS is set)
//   [8..12] = shadow 5-bucket counts/cursors; in Pass 2 retest: [8]=occ_nodes_count, [9]=occ_clusters_count
//   [13] = hzb_nodes_pruned (BVH4 child subtrees rejected by conservative MAX-HZB)
//   [14] = hzb_clusters_pruned (leaf clusters rejected by conservative MAX-HZB)

fn dag_group_resident(global_gid: u32) -> bool {
    // Residency words sit immediately after cluster_meta. Missing words mean
    // fully resident so older packed buffers keep the original cut.
    let off = uniforms.clusters_word_offset + uniforms.total_meshlet_count * 4u + global_gid;
    if (off >= arrayLength(&dag_data)) {
        return true;
    }
    return dag_data[off] != 0u;
}

fn normalize_plane(plane: vec4<f32>) -> vec4<f32> {
    let n = plane.xyz;
    let len = sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    if (len > 1e-6) {
        return vec4<f32>(n / len, plane.w / len);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

fn extract_frustum_planes(vp: mat4x4<f32>) -> array<vec4<f32>, 6> {
    let r0 = vec4<f32>(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
    let r1 = vec4<f32>(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
    let r2 = vec4<f32>(vp[0].z, vp[1].z, vp[2].z, vp[3].z);
    let r3 = vec4<f32>(vp[0].w, vp[1].w, vp[2].w, vp[3].w);
    var f: array<vec4<f32>, 6>;
    f[0] = normalize_plane(r3 + r0);
    f[1] = normalize_plane(r3 - r0);
    f[2] = normalize_plane(r3 + r1);
    f[3] = normalize_plane(r3 - r1);
    f[4] = normalize_plane(r2);
    f[5] = normalize_plane(r3 - r2);
    return f;
}

fn sphere_in_frustum(center: vec3<f32>, radius: f32, planes: array<vec4<f32>, 6>) -> bool {
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let p = planes[i];
        if (dot(p.xyz, p.xyz) > 0.25) {
            if (dot(p.xyz, center) + p.w < -radius) {
                return false;
            }
        }
    }
    return true;
}

fn aabb_in_frustum(world_center: vec3<f32>, world_extent: vec3<f32>, planes: array<vec4<f32>, 6>) -> bool {
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let p = planes[i];
        if (dot(p.xyz, p.xyz) > 0.25) {
            let r = dot(abs(p.xyz), world_extent);
            if (dot(p.xyz, world_center) + p.w < -r) {
                return false;
            }
        }
    }
    return true;
}

fn compute_instance_max_scale(world_mat: mat4x4<f32>) -> f32 {
    let c0 = length(world_mat[0].xyz);
    let c1 = length(world_mat[1].xyz);
    let c2 = length(world_mat[2].xyz);
    return max(max(c0, c1), c2);
}

// Conservative projected error (perspective: ClusterDag.cpp::ComputeProjectedError;
// orthographic when ortho_world_units_per_texel > 0: ComputeOrthoProjectedError).
fn compute_projected_error_world(
    local_center: vec3<f32>, local_radius: f32, local_error: f32,
    world_mat: mat4x4<f32>, max_scale: f32) -> f32
{
    if (local_error >= 1.0e30) {
        return 1.0e38;
    }
    if (local_error <= 0.0 || max_scale <= 0.0) {
        return 0.0;
    }
    let world_error = local_error * max_scale;
    if (uniforms.ortho_world_units_per_texel > 0.0) {
        let denom = max(uniforms.ortho_world_units_per_texel, 1.0e-7);
        return world_error / denom;
    }
    let world_center = (world_mat * vec4<f32>(local_center, 1.0)).xyz;
    let world_radius = local_radius * max_scale;
    let dist = length(world_center - uniforms.camera_position.xyz) - world_radius;
    let denom = max(dist, uniforms.near_plane);
    return (world_error / denom) * (uniforms.camera_position.w * 0.5);
}

fn compute_tri_bucket(tri_count: u32) -> u32 {
    if (tri_count <= 8u)  { return 0u; }
    if (tri_count <= 16u) { return 1u; }
    if (tri_count <= 32u) { return 2u; }
    if (tri_count <= 64u) { return 3u; }
    return 4u;
}

// Conservative 2x2 MAX-HZB depth test for a projected NDC bounding rect + min_depth.
// Standard-Z (0 = near, 1 = far): occluded iff min_depth > max(4 HZB texels) + 1e-5.
fn hzb_occluded_ndc_rect(ndc_min: vec2<f32>, ndc_max: vec2<f32>, min_depth: f32, dilation_px: u32) -> bool {
    // Framebuffer top-left origin: NDC +Y -> UV 0, NDC -Y -> UV 1.
    var uv_min = vec2<f32>(ndc_min.x * 0.5 + 0.5, 0.5 - ndc_max.y * 0.5);
    var uv_max = vec2<f32>(ndc_max.x * 0.5 + 0.5, 0.5 - ndc_min.y * 0.5);
    if (uv_max.x < 0.0 || uv_min.x > 1.0 || uv_max.y < 0.0 || uv_min.y > 1.0) {
        return false;
    }
    uv_min = clamp(uv_min, vec2<f32>(0.0), vec2<f32>(1.0));
    uv_max = clamp(uv_max, vec2<f32>(0.0), vec2<f32>(1.0));

    let num_mips = textureNumLevels(hzb_texture);
    if (num_mips == 0u) {
        return false;
    }
    let max_mip = num_mips - 1u;
    let hzb0_dims = vec2<f32>(textureDimensions(hzb_texture, 0));
    let dil = f32(dilation_px);
    let px_min = max(vec2<f32>(0.0), floor(uv_min * hzb0_dims) - vec2<f32>(dil));
    let px_max = min(hzb0_dims - vec2<f32>(1.0), floor(uv_max * hzb0_dims) + vec2<f32>(dil));
    uv_min = px_min / hzb0_dims;
    uv_max = (px_max + vec2<f32>(0.999)) / hzb0_dims;

    let span = max(px_max.x - px_min.x + 1.0, px_max.y - px_min.y + 1.0);
    var mip: u32 = select(0u, u32(floor(log2(span - 1.0))), span > 1.0);
    mip = min(mip, max_mip);

    var mip_dims = textureDimensions(hzb_texture, i32(mip));
    var t_max_lim = vec2<u32>(
        select(0u, mip_dims.x - 1u, mip_dims.x > 0u),
        select(0u, mip_dims.y - 1u, mip_dims.y > 0u)
    );
    var t_min = min(vec2<u32>(floor(uv_min * vec2<f32>(mip_dims))), t_max_lim);
    var t_max = min(vec2<u32>(floor(uv_max * vec2<f32>(mip_dims))), t_max_lim);

    if ((t_max.x - t_min.x > 1u || t_max.y - t_min.y > 1u) && mip < max_mip) {
        mip = mip + 1u;
        mip_dims = textureDimensions(hzb_texture, i32(mip));
        t_max_lim = vec2<u32>(
            select(0u, mip_dims.x - 1u, mip_dims.x > 0u),
            select(0u, mip_dims.y - 1u, mip_dims.y > 0u)
        );
        t_min = min(vec2<u32>(floor(uv_min * vec2<f32>(mip_dims))), t_max_lim);
        t_max = min(vec2<u32>(floor(uv_max * vec2<f32>(mip_dims))), t_max_lim);
    }
    if (t_max.x - t_min.x > 1u || t_max.y - t_min.y > 1u) {
        return false; // Spans > 2x2 even at coarsest mip — conservatively keep.
    }

    let d00 = textureLoad(hzb_texture, vec2<i32>(i32(t_min.x), i32(t_min.y)), i32(mip)).r;
    let d10 = textureLoad(hzb_texture, vec2<i32>(i32(t_max.x), i32(t_min.y)), i32(mip)).r;
    let d01 = textureLoad(hzb_texture, vec2<i32>(i32(t_min.x), i32(t_max.y)), i32(mip)).r;
    let d11 = textureLoad(hzb_texture, vec2<i32>(i32(t_max.x), i32(t_max.y)), i32(mip)).r;
    let max_hzb = max(max(d00, d10), max(d01, d11));
    return min_depth > max_hzb + 1e-5;
}

fn hzb_use_prev_camera() -> bool {
    return (uniforms.pass_index & K_PASS_FLAG_TWO_PASS_RECORD) != 0u;
}

fn hzb_view_matrix() -> mat4x4<f32> {
    if (hzb_use_prev_camera()) {
        return uniforms.prev_view_matrix;
    }
    return uniforms.view_matrix;
}

fn hzb_projection_matrix() -> mat4x4<f32> {
    if (hzb_use_prev_camera()) {
        return uniforms.prev_projection_matrix;
    }
    return uniforms.projection_matrix;
}

// Conservative 8-corner local OBB -> MAX-HZB occlusion test for BVH4 internal/leaf nodes.
// Pass 1 (TWO_PASS_RECORD) reprojects world bounds with the previous camera so the
// previous-frame MAX-HZB stays in its own screen space during camera motion.
fn hzb_occluded_obb(box_center: vec3<f32>, box_extent: vec3<f32>, world_mat: mat4x4<f32>, dilation_px: u32) -> bool {
    let near_lim = max(uniforms.near_plane, 1e-4);
    var ndc_min = vec2<f32>(1e30, 1e30);
    var ndc_max = vec2<f32>(-1e30, -1e30);
    var min_depth: f32 = 1.0;
    let view_m = hzb_view_matrix();
    let proj_m = hzb_projection_matrix();

    for (var corner: u32 = 0u; corner < 8u; corner = corner + 1u) {
        let sx = select(-box_extent.x, box_extent.x, (corner & 1u) != 0u);
        let sy = select(-box_extent.y, box_extent.y, (corner & 2u) != 0u);
        let sz = select(-box_extent.z, box_extent.z, (corner & 4u) != 0u);
        let world_c = (world_mat * vec4<f32>(box_center + vec3<f32>(sx, sy, sz), 1.0)).xyz;
        let view_c = (view_m * vec4<f32>(world_c, 1.0)).xyz;
        if (view_c.z * uniforms.view_forward_sign <= near_lim) {
            return false; // Intersects or behind near plane — conservatively keep.
        }
        let clip_c = proj_m * vec4<f32>(view_c, 1.0);
        if (clip_c.w <= 1e-5) {
            return false;
        }
        let ndc_c = clip_c.xyz / clip_c.w;
        ndc_min = min(ndc_min, ndc_c.xy);
        ndc_max = max(ndc_max, ndc_c.xy);
        min_depth = min(min_depth, ndc_c.z);
    }
    return hzb_occluded_ndc_rect(ndc_min, ndc_max, min_depth, dilation_px);
}

// Conservative 8-corner view-space sphere-AABB -> MAX-HZB occlusion test for leaf clusters.
fn hzb_occluded_sphere(world_center: vec3<f32>, world_radius: f32, dilation_px: u32) -> bool {
    let view_m = hzb_view_matrix();
    let proj_m = hzb_projection_matrix();
    let view_center = (view_m * vec4<f32>(world_center, 1.0)).xyz;
    let z_fwd = view_center.z * uniforms.view_forward_sign;
    if (z_fwd - world_radius <= max(uniforms.near_plane, 1e-4)) {
        return false;
    }
    var ndc_min = vec2<f32>(1e30, 1e30);
    var ndc_max = vec2<f32>(-1e30, -1e30);
    var min_depth: f32 = 1.0;

    for (var corner: u32 = 0u; corner < 8u; corner = corner + 1u) {
        let sx = select(-world_radius, world_radius, (corner & 1u) != 0u);
        let sy = select(-world_radius, world_radius, (corner & 2u) != 0u);
        let sz = select(-world_radius, world_radius, (corner & 4u) != 0u);
        let clip_c = proj_m * vec4<f32>(view_center + vec3<f32>(sx, sy, sz), 1.0);
        if (clip_c.w <= 1e-5) {
            return false;
        }
        let ndc_c = clip_c.xyz / clip_c.w;
        ndc_min = min(ndc_min, ndc_c.xy);
        ndc_max = max(ndc_max, ndc_c.xy);
        min_depth = min(min_depth, ndc_c.z);
    }
    return hzb_occluded_ndc_rect(ndc_min, ndc_max, min_depth, dilation_px);
}

fn store_cluster_vis(slot: u32, is_vis: u32, meshlet_id: u32, inst_id: u32,
                     lod_lvl: u32, frame_idx: u32, center: vec3<f32>, radius: f32,
                     tri_bucket: u32) {
    let base = slot * 12u;
    cluster_visibility[base + 0u] = is_vis;
    cluster_visibility[base + 1u] = meshlet_id;
    cluster_visibility[base + 2u] = inst_id;
    cluster_visibility[base + 3u] = lod_lvl;
    cluster_visibility[base + 4u] = frame_idx;
    cluster_visibility[base + 5u] = bitcast<u32>(center.x);
    cluster_visibility[base + 6u] = bitcast<u32>(center.y);
    cluster_visibility[base + 7u] = bitcast<u32>(center.z);
    cluster_visibility[base + 8u] = bitcast<u32>(radius);
    cluster_visibility[base + 10u] = tri_bucket;
}

// ---- Pass 0 (Layout B): Reset counters & indirect dispatch args -------------

@compute @workgroup_size(64, 1, 1)
fn dag_reset(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x == 0u) {
        let two_pass_retest = (uniforms.pass_index & K_PASS_FLAG_TWO_PASS_RETEST) != 0u;
        if (two_pass_retest) {
            let occ_nodes = min(atomicLoad(&dag_counters[13]), uniforms.max_nodes_queue);
            let occ_clusters = min(atomicLoad(&dag_counters[14]), uniforms.max_nodes_queue);
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {
                atomicStore(&dag_counters[i], 0u);
            }
            atomicStore(&dag_counters[8], occ_nodes);
            atomicStore(&dag_counters[9], occ_clusters);
            for (var i: u32 = 10u; i < 16u; i = i + 1u) {
                atomicStore(&dag_counters[i], 0u);
            }
            let work_items = max(occ_nodes, occ_clusters);
            dag_dispatch_args[0] = (work_items + 63u) / 64u;
            dag_dispatch_args[1] = 1u;
            dag_dispatch_args[2] = 1u;
            dag_dispatch_args[3] = 0u;
            dag_dispatch_args[4] = 0u;
            dag_dispatch_args[5] = 1u;
            dag_dispatch_args[6] = 1u;
            dag_dispatch_args[7] = 0u;
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                atomicStore(&dag_counters[i], 0u);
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

@compute @workgroup_size(64, 1, 1)
fn dag_seed_roots(@builtin(global_invocation_id) gid: vec3<u32>) {
    let inst_id = gid.x;
    if (inst_id >= uniforms.instance_count) {
        return;
    }

    let force_pass = uniforms.force_pass_all != 0u;
    let shadow_mode = (uniforms.pass_index & K_PASS_FLAG_SHADOW_PAIRS) != 0u;
    if (shadow_mode) {
        if ((uniforms.pass_index & K_PASS_FLAG_SHADOW_EXCLUDE) != 0u) {
            if (instance_visibility[inst_id * 4u] == 0u) { return; }
        }
        if (!force_pass && uniforms.enable_frustum_cull != 0u) {
            let inst = instances[inst_id];
            let center = vec3<f32>(inst.bounds_center_x, inst.bounds_center_y, inst.bounds_center_z);
            let planes = extract_frustum_planes(uniforms.view_projection_matrix);
            if (!sphere_in_frustum(center, inst.bounds_radius, planes)) {
                return;
            }
        }
    } else if (!force_pass && instance_visibility[inst_id * 4u + 0u] == 0u) {
        return;
    }

    // Read RHIDagInstanceMeta (8 u32 per instance starting at word 0 of dag_data).
    let mbase = inst_id * 8u;
    let root_node     = dag_data[mbase + 0u];
    let cluster_base  = dag_data[mbase + 3u];
    let cluster_count = dag_data[mbase + 4u];
    let flags         = dag_data[mbase + 7u];

    if ((flags & 1u) != 0u && root_node != K_INVALID_REF) {
        let pos = atomicAdd(&dag_counters[0], 1u);
        if (pos < uniforms.max_nodes_queue) {
            dag_queues[pos * 2u + 0u] = inst_id;
            dag_queues[pos * 2u + 1u] = root_node;
        }
    } else if (cluster_count > 0u) {
        // Non-DAG instance in mixed scene: chunk flat clusters into <=64-wide batches.
        var off: u32 = 0u;
        while (off < cluster_count) {
            let cnt = min(64u, cluster_count - off);
            let bpos = atomicAdd(&dag_counters[2], 1u);
            if (bpos < uniforms.max_leaf_batches) {
                let qbase = uniforms.leaf_queue_word_offset + bpos * 4u;
                dag_queues[qbase + 0u] = inst_id;
                dag_queues[qbase + 1u] = cluster_base + off;
                dag_queues[qbase + 2u] = cnt;
                dag_queues[qbase + 3u] = 0u; // is_dag = 0 (flat MSHL fallback)
            }
            off = off + cnt;
        }
    }
}

// ---- Pass 2a (Layout B): Prepare indirect dispatch for next BVH4 level ------

@compute @workgroup_size(64, 1, 1)
fn dag_prepare_nodes(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x == 0u) {
        let step = atomicLoad(&dag_counters[5]);
        let parity = step & 1u;
        atomicStore(&dag_counters[4], parity);
        atomicStore(&dag_counters[5], step + 1u);

        let raw_in = atomicLoad(&dag_counters[parity]);
        let clamped_in = min(raw_in, uniforms.max_nodes_queue);
        let out_idx = 1u - parity;
        atomicStore(&dag_counters[out_idx], 0u);

        // 4 threads per queued node (1 per BVH4 child), 64 threads per WG.
        let groups = (clamped_in * 4u + 63u) / 64u;
        dag_dispatch_args[0] = groups;
        dag_dispatch_args[1] = 1u;
        dag_dispatch_args[2] = 1u;
    }
}

// ---- Pass 2b (Layout A): Traverse one level of 4-way BVH (4 threads / node) -

@compute @workgroup_size(64, 1, 1)
fn dag_traverse_bvh4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let parity = atomicLoad(&dag_counters[4]);
    let in_count = min(atomicLoad(&dag_counters[parity]), uniforms.max_nodes_queue);

    let node_slot = gid.x >> 2u;
    let child_k   = gid.x & 3u;
    if (node_slot >= in_count) {
        return;
    }

    let in_base = select(0u, uniforms.queue_b_word_offset, parity != 0u);
    let inst_id = dag_queues[in_base + node_slot * 2u + 0u];
    let node_id = dag_queues[in_base + node_slot * 2u + 1u];

    if (child_k == 0u) {
        atomicAdd(&dag_counters[3], 1u);
    }

    // Read RHIDagHierarchyChild (12 u32 per child, 48 u32 per node).
    let cbase = uniforms.nodes_word_offset + node_id * 48u + child_k * 12u;
    let child_ref = dag_data[cbase + 11u];
    if (child_ref == K_INVALID_REF) {
        return;
    }

    let inst = instances[inst_id];
    let max_scale = compute_instance_max_scale(inst.world_matrix);
    let force_pass = uniforms.force_pass_all != 0u;
    let force_lod0 = (uniforms.pass_index & K_PASS_FLAG_FORCE_LOD0) != 0u;

    // 1. Conservative top-down LOD error prune.
    if (!force_pass && !force_lod0) {
        let lod_center = vec3<f32>(
            bitcast<f32>(dag_data[cbase + 0u]),
            bitcast<f32>(dag_data[cbase + 1u]),
            bitcast<f32>(dag_data[cbase + 2u]),
        );
        let lod_radius = bitcast<f32>(dag_data[cbase + 3u]);
        let max_parent_err = bitcast<f32>(dag_data[cbase + 7u]);
        let proj_err = compute_projected_error_world(
            lod_center, lod_radius, max_parent_err, inst.world_matrix, max_scale);
        if (proj_err <= uniforms.error_threshold) {
            return;
        }
    }

    // 2. Conservative 6-plane world AABB-of-OBB frustum cull + 3. Hierarchical MAX-HZB subtree prune.
    let hzb_enabled = (uniforms.pass_index & K_PASS_FLAG_HZB_OCCLUSION) != 0u && (inst.culling_flags & INSTANCE_SKIP_HZB) == 0u;
    if (!force_pass && (uniforms.enable_frustum_cull != 0u || hzb_enabled)) {
        let box_center = vec3<f32>(
            bitcast<f32>(dag_data[cbase + 4u]),
            bitcast<f32>(dag_data[cbase + 5u]),
            bitcast<f32>(dag_data[cbase + 6u]),
        );
        let box_extent = vec3<f32>(
            bitcast<f32>(dag_data[cbase + 8u]),
            bitcast<f32>(dag_data[cbase + 9u]),
            bitcast<f32>(dag_data[cbase + 10u]),
        );
        if (uniforms.enable_frustum_cull != 0u) {
            let world_c = (inst.world_matrix * vec4<f32>(box_center, 1.0)).xyz;
            let world_e = abs(inst.world_matrix[0].xyz) * box_extent.x
                        + abs(inst.world_matrix[1].xyz) * box_extent.y
                        + abs(inst.world_matrix[2].xyz) * box_extent.z;
            let planes = extract_frustum_planes(uniforms.view_projection_matrix);
            if (!aabb_in_frustum(world_c, world_e, planes)) {
                return;
            }
        }
        if (hzb_enabled) {
            let dilation_px = (uniforms.pass_index >> 8u) & 0xFFu;
            if (hzb_occluded_obb(box_center, box_extent, inst.world_matrix, dilation_px)) {
                let opos = atomicAdd(&dag_counters[13], 1u);
                if ((uniforms.pass_index & K_PASS_FLAG_TWO_PASS_RECORD) != 0u && opos < uniforms.max_nodes_queue) {
                    let occ_nodes_off = uniforms.leaf_queue_word_offset + uniforms.max_leaf_batches * 4u;
                    dag_queues[occ_nodes_off + opos * 2u + 0u] = inst_id;
                    dag_queues[occ_nodes_off + opos * 2u + 1u] = child_ref;
                }
                return;
            }
        }
    }

    let mbase = inst_id * 8u;
    let is_leaf = (child_ref & 0x80000000u) != 0u;
    if (is_leaf) {
        let cluster_base = dag_data[mbase + 3u];
        let local_first  = child_ref & 0x00FFFFFFu;
        let leaf_count   = (child_ref >> 24u) & 0x7Fu;
        if (leaf_count == 0u) {
            return;
        }
        let bpos = atomicAdd(&dag_counters[2], 1u);
        if (bpos < uniforms.max_leaf_batches) {
            let qbase = uniforms.leaf_queue_word_offset + bpos * 4u;
            dag_queues[qbase + 0u] = inst_id;
            dag_queues[qbase + 1u] = cluster_base + local_first;
            dag_queues[qbase + 2u] = leaf_count;
            dag_queues[qbase + 3u] = 1u; // is_dag = 1
        }
    } else {
        let node_base = dag_data[mbase + 1u];
        let local_child_node = child_ref & 0x00FFFFFFu;
        let out_idx = 1u - parity;
        let pos = atomicAdd(&dag_counters[out_idx], 1u);
        if (pos < uniforms.max_nodes_queue) {
            let out_base = select(0u, uniforms.queue_b_word_offset, out_idx != 0u);
            dag_queues[out_base + pos * 2u + 0u] = inst_id;
            dag_queues[out_base + pos * 2u + 1u] = node_base + local_child_node;
        }
    }
}

// ---- Pass 3a (Layout B): Prepare indirect dispatch for leaf cluster eval ----

@compute @workgroup_size(64, 1, 1)
fn dag_prepare_leaves(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x == 0u) {
        let batches = min(atomicLoad(&dag_counters[2]), uniforms.max_leaf_batches);
        dag_dispatch_args[4] = batches;
        dag_dispatch_args[5] = 1u;
        dag_dispatch_args[6] = 1u;
    }
}

// ---- Pass 3b (Layout A): Exact watertight DAG cut + cluster culling ---------
// 1 workgroup (64 threads) per leaf batch (typical leaf slot <= 32 clusters).

@compute @workgroup_size(64, 1, 1)
fn dag_eval_clusters(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32)
{
    let total_batches = min(atomicLoad(&dag_counters[2]), uniforms.max_leaf_batches);
    let batch_idx = wgid.x;
    if (batch_idx >= total_batches) {
        return;
    }

    let qbase = uniforms.leaf_queue_word_offset + batch_idx * 4u;
    let inst_id       = dag_queues[qbase + 0u];
    let first_cluster = dag_queues[qbase + 1u];
    let count         = dag_queues[qbase + 2u];
    let is_dag        = dag_queues[qbase + 3u];

    let inst = instances[inst_id];
    let max_scale = compute_instance_max_scale(inst.world_matrix);
    let force_pass = uniforms.force_pass_all != 0u;
    let shadow_mode = (uniforms.pass_index & K_PASS_FLAG_SHADOW_PAIRS) != 0u;
    let force_lod0 = (uniforms.pass_index & K_PASS_FLAG_FORCE_LOD0) != 0u;
    let shadow_buckets = (uniforms.pass_index & K_PASS_FLAG_SHADOW_BUCKETS) != 0u;
    let hzb_enabled = (uniforms.pass_index & K_PASS_FLAG_HZB_OCCLUSION) != 0u && (inst.culling_flags & INSTANCE_SKIP_HZB) == 0u;
    let hzb_dilation_px = (uniforms.pass_index >> 8u) & 0xFFu;
    let mbase = inst_id * 8u;
    let group_base = dag_data[mbase + 2u];
    let planes = extract_frustum_planes(uniforms.view_projection_matrix);

    var off: u32 = lane;
    while (off < count) {
        let meshlet_idx = first_cluster + off;
        off = off + 64u;
        if (meshlet_idx >= uniforms.total_meshlet_count) {
            continue;
        }

        var keep = true;
        var lod_depth: u32 = 0u;

        if (is_dag != 0u) {
            // Read RHIDagClusterMeta (4 u32 per global meshlet).
            let cmbase = uniforms.clusters_word_offset + meshlet_idx * 4u;
            let self_gid    = dag_data[cmbase + 0u];
            let refined_gid = dag_data[cmbase + 1u];
            let cflags      = dag_data[cmbase + 2u];

            let self_resident = dag_group_resident(group_base + self_gid);
            let refined_resident = refined_gid == K_INVALID_REF || dag_group_resident(group_base + refined_gid);
            if (!self_resident) {
                keep = false;
            } else if (force_pass) {
                keep = true;
            } else if (force_lod0) {
                // LOD0 leaves, or the finest resident ancestor when the leaf group is missing.
                keep = ((cflags & K_CLUSTER_FLAG_LEAF) != 0u) || (refined_gid != K_INVALID_REF && !refined_resident);
            } else {
                // Exact watertight DAG cut, with missing finer groups treated as
                // "cannot refine" so a resident coarse ancestor still covers the surface:
                //   G_self resident AND parent_error(G_self) > threshold  AND
                //   (G_refined == INVALID  OR  G_refined missing  OR  refined_error <= threshold)
                let gbase = uniforms.groups_word_offset + (group_base + self_gid) * 8u;
                let g_center = vec3<f32>(
                    bitcast<f32>(dag_data[gbase + 0u]),
                    bitcast<f32>(dag_data[gbase + 1u]),
                    bitcast<f32>(dag_data[gbase + 2u]),
                );
                let g_radius = bitcast<f32>(dag_data[gbase + 3u]);
                let g_error  = bitcast<f32>(dag_data[gbase + 4u]);
                lod_depth    = dag_data[gbase + 5u];

                let parent_err = compute_projected_error_world(
                    g_center, g_radius, g_error, inst.world_matrix, max_scale);
                if (parent_err <= uniforms.error_threshold) {
                    keep = false;
                } else if (refined_gid != K_INVALID_REF && refined_resident) {
                    let rbase = uniforms.groups_word_offset + (group_base + refined_gid) * 8u;
                    let r_center = vec3<f32>(
                        bitcast<f32>(dag_data[rbase + 0u]),
                        bitcast<f32>(dag_data[rbase + 1u]),
                        bitcast<f32>(dag_data[rbase + 2u]),
                    );
                    let r_radius = bitcast<f32>(dag_data[rbase + 3u]);
                    let r_error  = bitcast<f32>(dag_data[rbase + 4u]);
                    let self_err = compute_projected_error_world(
                        r_center, r_radius, r_error, inst.world_matrix, max_scale);
                    if (self_err > uniforms.error_threshold) {
                        keep = false;
                    }
                }
            }
        }

        if (!keep) {
            continue;
        }

        let m = meshlets[meshlet_idx];
        let local_center = vec3<f32>(m.cone1.w, m.cone2.x, m.cone2.y);
        let world_center = (inst.world_matrix * vec4<f32>(local_center, 1.0)).xyz;
        let world_radius = m.cone2.z * max_scale;
        let tri_bucket = compute_tri_bucket(m.header.w);

        if (!force_pass && uniforms.enable_frustum_cull != 0u) {
            if (!sphere_in_frustum(world_center, world_radius, planes)) {
                keep = false;
            }
        }

        if (keep && !force_pass && uniforms.enable_backface_cull != 0u) {
            let cutoff = m.cone1.z;
            if (cutoff < 0.999) {
                let local_apex = m.cone0.xyz;
                let local_axis = vec3<f32>(m.cone0.w, m.cone1.x, m.cone1.y);
                let axis_len = length(local_axis);
                if (axis_len > 1e-4) {
                    let world_apex = (inst.world_matrix * vec4<f32>(local_apex, 1.0)).xyz;
                    let world_axis_raw = (inst.world_matrix * vec4<f32>(local_axis, 0.0)).xyz;
                    let world_axis_len = length(world_axis_raw);
                    if (world_axis_len > 1e-5) {
                        let world_axis = world_axis_raw / world_axis_len;
                        let to_apex = world_apex - uniforms.camera_position.xyz;
                        let to_apex_len = length(to_apex);
                        if (to_apex_len > 1e-4) {
                            let view_dir = to_apex / to_apex_len;
                            if (dot(view_dir, world_axis) >= cutoff) {
                                keep = false;
                            }
                        }
                    }
                }
            }
        }

        if (keep && !force_pass && !shadow_mode && hzb_enabled) {
            if (hzb_occluded_sphere(world_center, world_radius, hzb_dilation_px)) {
                let opos = atomicAdd(&dag_counters[14], 1u);
                if ((uniforms.pass_index & K_PASS_FLAG_TWO_PASS_RECORD) != 0u && opos < uniforms.max_nodes_queue) {
                    let occ_clusters_off = uniforms.leaf_queue_word_offset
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
                    let stage_cap = min(uniforms.max_clusters, uniforms.leaf_queue_word_offset >> 1u);
                    let dst = atomicAdd(&dag_counters[6], 1u);
                    if (dst < stage_cap) {
                        atomicAdd(&dag_counters[8u + tri_bucket], 1u);
                        dag_queues[dst * 2u + 0u] = inst_id;
                        dag_queues[dst * 2u + 1u] = meshlet_idx;
                    }
                } else {
                    let dst = atomicAdd(&dag_counters[6], 1u);
                    if (dst < uniforms.max_clusters) {
                        cluster_visibility[dst * 2u + 0u] = inst_id;
                        cluster_visibility[dst * 2u + 1u] = meshlet_idx;
                    }
                }
            } else {
                let dst = atomicAdd(&cluster_visibility_counter, 1u);
                if (dst < uniforms.max_clusters) {
                    store_cluster_vis(dst, 1u, meshlet_idx, inst_id,
                                      lod_depth, uniforms.frame_index,
                                      world_center, world_radius, tri_bucket);
                }
            }
        }
    }
}

// ---- Pass 4a (Layout B): Finalize shadow DrawIndirect args from dag_counters ---

@compute @workgroup_size(64, 1, 1)
fn dag_finalize_shadow_draw(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x == 0u) {
        let shadow_buckets = (uniforms.pass_index & K_PASS_FLAG_SHADOW_BUCKETS) != 0u;
        if (shadow_buckets) {
            let c0 = atomicLoad(&dag_counters[8]);
            let c1 = atomicLoad(&dag_counters[9]);
            let c2 = atomicLoad(&dag_counters[10]);
            let c3 = atomicLoad(&dag_counters[11]);
            let c4 = atomicLoad(&dag_counters[12]);

            let o0 = 0u;
            let o1 = o0 + c0;
            let o2 = o1 + c1;
            let o3 = o2 + c2;
            let o4 = o3 + c3;

            atomicStore(&dag_counters[8],  o0);
            atomicStore(&dag_counters[9],  o1);
            atomicStore(&dag_counters[10], o2);
            atomicStore(&dag_counters[11], o3);
            atomicStore(&dag_counters[12], o4);

            dag_dispatch_args[0]  = 24u;  dag_dispatch_args[1]  = c0; dag_dispatch_args[2]  = 0u; dag_dispatch_args[3]  = o0;
            dag_dispatch_args[4]  = 48u;  dag_dispatch_args[5]  = c1; dag_dispatch_args[6]  = 0u; dag_dispatch_args[7]  = o1;
            dag_dispatch_args[8]  = 96u;  dag_dispatch_args[9]  = c2; dag_dispatch_args[10] = 0u; dag_dispatch_args[11] = o2;
            dag_dispatch_args[12] = 192u; dag_dispatch_args[13] = c3; dag_dispatch_args[14] = 0u; dag_dispatch_args[15] = o3;
            dag_dispatch_args[16] = 384u; dag_dispatch_args[17] = c4; dag_dispatch_args[18] = 0u; dag_dispatch_args[19] = o4;
        } else {
            let count = min(atomicLoad(&dag_counters[6]), uniforms.max_clusters);
            dag_dispatch_args[0] = 384u; // kMeshletMaxTriangles * 3 (128 * 3)
            dag_dispatch_args[1] = count;
            dag_dispatch_args[2] = 0u;
            dag_dispatch_args[3] = 0u;
        }
    }
}

// ---- Pass 4b (Layout B): Prepare indirect dispatch for 5-bucket scatter -----

@compute @workgroup_size(64, 1, 1)
fn dag_prepare_shadow_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x == 0u) {
        let stage_cap = min(uniforms.max_clusters, uniforms.leaf_queue_word_offset >> 1u);
        let total = min(atomicLoad(&dag_counters[6]), stage_cap);
        dag_dispatch_args[4] = (total + 63u) / 64u;
        dag_dispatch_args[5] = 1u;
        dag_dispatch_args[6] = 1u;
    }
}

// ---- Pass 5 (Layout A): Scatter staged shadow pairs into 5 tri buckets ------

@compute @workgroup_size(64, 1, 1)
fn dag_scatter_shadow_buckets(@builtin(global_invocation_id) gid: vec3<u32>) {
    let stage_cap = min(uniforms.max_clusters, uniforms.leaf_queue_word_offset >> 1u);
    let total = min(atomicLoad(&dag_counters[6]), stage_cap);
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let inst_id = dag_queues[idx * 2u + 0u];
    let meshlet_idx = dag_queues[idx * 2u + 1u];
    if (meshlet_idx >= uniforms.total_meshlet_count) {
        return;
    }
    let b = compute_tri_bucket(meshlets[meshlet_idx].header.w);
    let dst = atomicAdd(&dag_counters[8u + b], 1u);
    if (dst < uniforms.max_clusters) {
        cluster_visibility[dst * 2u + 0u] = inst_id;
        cluster_visibility[dst * 2u + 1u] = meshlet_idx;
    }
}

// ---- Pass 6 (Layout A): 2-Pass HZB Pass 2 reseed occluded nodes & retest occluded clusters ----

@compute @workgroup_size(64, 1, 1)
fn dag_reseed_occluded(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let occ_nodes = atomicLoad(&dag_counters[8]);
    let occ_clusters = atomicLoad(&dag_counters[9]);
    let occ_nodes_off = uniforms.leaf_queue_word_offset + uniforms.max_leaf_batches * 4u;
    let occ_clusters_off = occ_nodes_off + uniforms.max_nodes_queue * 2u;

    // 1. Re-seed HZB-occluded BVH4 children into queue_a (internal) or leaf_batch_queue (leaf).
    if (idx < occ_nodes) {
        let inst_id = dag_queues[occ_nodes_off + idx * 2u + 0u];
        let child_ref = dag_queues[occ_nodes_off + idx * 2u + 1u];
        if (inst_id < uniforms.instance_count && child_ref != K_INVALID_REF) {
            let mbase = inst_id * 8u;
            let is_leaf = (child_ref & 0x80000000u) != 0u;
            if (is_leaf) {
                let cluster_base = dag_data[mbase + 3u];
                let local_first  = child_ref & 0x00FFFFFFu;
                let leaf_count   = (child_ref >> 24u) & 0x7Fu;
                if (leaf_count > 0u) {
                    let bpos = atomicAdd(&dag_counters[2], 1u);
                    if (bpos < uniforms.max_leaf_batches) {
                        let qbase = uniforms.leaf_queue_word_offset + bpos * 4u;
                        dag_queues[qbase + 0u] = inst_id;
                        dag_queues[qbase + 1u] = cluster_base + local_first;
                        dag_queues[qbase + 2u] = leaf_count;
                        dag_queues[qbase + 3u] = 1u;
                    }
                }
            } else {
                let node_base = dag_data[mbase + 1u];
                let local_child_node = child_ref & 0x00FFFFFFu;
                let pos = atomicAdd(&dag_counters[0], 1u);
                if (pos < uniforms.max_nodes_queue) {
                    dag_queues[pos * 2u + 0u] = inst_id;
                    dag_queues[pos * 2u + 1u] = node_base + local_child_node;
                }
            }
        }
    }

    // 2. Re-test Pass 1 HZB-occluded leaf clusters directly against fresh Pass-1 MAX-HZB.
    if (idx < occ_clusters) {
        let inst_id = dag_queues[occ_clusters_off + idx * 2u + 0u];
        let meshlet_idx = dag_queues[occ_clusters_off + idx * 2u + 1u];
        if (inst_id < uniforms.instance_count && meshlet_idx < uniforms.total_meshlet_count) {
            let inst = instances[inst_id];
            let max_scale = compute_instance_max_scale(inst.world_matrix);
            let m = meshlets[meshlet_idx];
            let local_center = vec3<f32>(m.cone1.w, m.cone2.x, m.cone2.y);
            let world_center = (inst.world_matrix * vec4<f32>(local_center, 1.0)).xyz;
            let world_radius = m.cone2.z * max_scale;
            let hzb_enabled = (uniforms.pass_index & K_PASS_FLAG_HZB_OCCLUSION) != 0u && (inst.culling_flags & INSTANCE_SKIP_HZB) == 0u;
            let hzb_dilation_px = (uniforms.pass_index >> 8u) & 0xFFu;

            if (hzb_enabled && hzb_occluded_sphere(world_center, world_radius, hzb_dilation_px)) {
                atomicAdd(&dag_counters[14], 1u);
            } else {
                var lod_depth: u32 = 0u;
                let mbase = inst_id * 8u;
                let flags = dag_data[mbase + 7u];
                var resident = true;
                if ((flags & 1u) != 0u) {
                    let group_base = dag_data[mbase + 2u];
                    let cmbase = uniforms.clusters_word_offset + meshlet_idx * 4u;
                    let self_gid = dag_data[cmbase + 0u];
                    resident = dag_group_resident(group_base + self_gid);
                    let gbase = uniforms.groups_word_offset + (group_base + self_gid) * 8u;
                    lod_depth = dag_data[gbase + 5u];
                }
                if (resident) {
                    let tri_bucket = compute_tri_bucket(m.header.w);
                    let dst = atomicAdd(&cluster_visibility_counter, 1u);
                    if (dst < uniforms.max_clusters) {
                        store_cluster_vis(dst, 1u, meshlet_idx, inst_id,
                                          lod_depth, uniforms.frame_index,
                                          world_center, world_radius, tri_bucket);
                    }
                }
            }
        }
    }
}

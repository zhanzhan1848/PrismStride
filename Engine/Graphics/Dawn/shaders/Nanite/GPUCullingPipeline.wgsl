// GPUCullingPipeline.wgsl — Dawn port of EngineTest/shaders/GPUCullingPipeline.metal.
//
// 8-stage GPU-driven culling pipeline. Each entry point is its own compute
// pipeline; C++ dispatches them in order with memory barriers between.
//
// Stages:
//   stage0_reset_all_buffers         — clear counters/visibility buffers
//   stage1_instance_frustum_culling  — per-instance frustum + near/far cull
//   stage2_distance_small_object_culling — (disabled in Metal — kept for parity)
//   stage3_lod_selection             — per-instance LOD pick
//   stage4_cluster_expansion         — single-threaded deterministic expand
//   stage5_occlusion_culling         — HZB-based occlusion (gated by uniform)
//   stage6_compact_visible_list      — atomic compaction
//   stage6_compact_stable            — optional stable compaction (one workgroup)
//   stage7_build_indirect_commands   — single-thread indirect args build
//
// Bindings (single WebGPU namespace; mirrors C++ culling_descriptor_layout_):
//   0: array<InstanceData, read>          — instances
//   1: array<u32, read_write>             — instance_visibility (4 u32s/entry)
//   2: uniform CullingUniforms
//   3: array<ClusterRef, read>            — cluster_refs
//   4: array<u32, read_write>             — cluster_visibility (12 u32s/entry)
//   5: atomic<u32>, read_write            — visible_counter
//   6: array<u32, read_write>             — visible_cluster_list
//   7: array<u32, read_write>             — indirect_commands (5 u32s)
//   8: texture_2d<f32>                    — hzb_texture
//   9: atomic<u32>, read_write            — cluster_visibility_counter
//  10: unused (debug instrumentation is not present in the Dawn shader)
//  11: array<MeshletData, read>           — global meshlets
//
// Debug output is stripped: CullingConfig.enable_debug_output defaults to
// false, and the Dawn port doesn't need debug parity for Sponza rendering.

// Matches C++ InstanceData (RenderSceneSnapshot.h, sizeof == 192).
// CRITICAL: simd::float3 in the C++ InstanceData has sizeof == 16 (not 12)
// due to 16-byte alignment. bounds_center occupies 16 bytes (offsets 160-175)
// with 4 bytes of trailing padding at offset 172-175. bounds_radius is at
// offset 176, NOT 172. Layout verified via static_assert on 2026-06-23.
struct InstanceData {
    world_matrix: mat4x4<f32>,
    inverse_world_matrix: mat4x4<f32>,
    meta0: vec4<u32>,   // geometry_id, material_id, cluster_start, cluster_count
    meta1: vec4<u32>,   // cluster_map_base, _pad0, _pad1, _pad2
    bounds_center_x: f32,  // offset 160
    bounds_center_y: f32,  // offset 164
    bounds_center_z: f32,  // offset 168
    _pad_after_center: u32, // offset 172 — padding from simd::float3 16-byte size
    bounds_radius: f32,    // offset 176
    _pad_br0: u32,         // offset 180
    _pad_br1: u32,         // offset 184
    _pad_br2: u32,         // offset 188
};

// Matches C++ RHIMeshlet (sizeof == 64). Packed into vec4 lanes so each
// field lands on a 16-byte boundary exactly like the C struct.
struct MeshletData {
    header: vec4<u32>,   // vertex_offset, triangle_offset, vertex_count, triangle_count
    cone0: vec4<f32>,    // cone_apex.xyz, cone_axis.x
    cone1: vec4<f32>,    // cone_axis.yz, cone_cutoff, center.x
    cone2: vec4<f32>,    // center.yz, radius, padding
};

// Matches C++ ClusterRef (16 bytes).
struct ClusterRef {
    geometry_id: u32,
    cluster_index: u32,
    meshlet_id: u32,
    _pad: u32,
};

// T4.6.5 part 35.2: matches C++ ClusterMapEntry (GPUDrivenDrawPipeline.cpp:1656-1661).
// Maps flatClusterID → (globalMeshletIndex, instanceIndex, materialID).
// Without this binding, Stage4 had to use instance bounds for ALL clusters
// (a mitigation for an older local-vs-global meshlet_id bug) → Stage5 HZB
// tested every cluster at instance center → thin geometry (pillars/cloth)
// got false-occluded by closer nearby floor at min-filter mip.
struct ClusterMapEntry {
    globalMeshletIndex: u32,
    instanceIndex: u32,
    materialID: u32,
    _pad: u32,
};

// Matches C++ CullingConstants (sizeof == 288 = 18 vec4s).
struct CullingUniforms {
    view_matrix: mat4x4<f32>,
    projection_matrix: mat4x4<f32>,
    view_projection_matrix: mat4x4<f32>,
    camera_position: vec4<f32>,
    near_plane: f32,
    far_plane: f32,
    frame_index: u32,
    enable_occlusion_culling: u32,
    enable_lod_selection: u32,
    enable_small_object_culling: u32,
    small_object_threshold: f32,
    lod_bias: f32,
    max_lod_levels: u32,
    instance_count: u32,
    cluster_count: u32,
    force_pass_all: u32,
    enable_debug_output: u32,
    reserved: u32,
    total_meshlet_count: u32,  // T4.6.5 part 35.2: OOB guard for cluster_map → meshlets lookup
    view_forward_sign: f32,    // +Z for Player cameras, -Z for RH views.
    b1_flags: u32,             // Stage B1 bitmask: bit0=parallel, bit1=5-buckets, bit2=max-HZB
    hzb_dilation_px: u32,      // Stage B1 motion dilation in half-res HZB pixels
    global_cluster_base: u32, // Stage 6 converts validated local IDs to draw IDs.
    packed_batch: u32,
    clip_guard_x: f32,
    clip_guard_y: f32,
    pad: vec2<u32>,
};

// 48 bytes/entry — matches C++ allocation (12 u32s). Use individual f32s
// instead of vec3 to keep tight 4-byte alignment and avoid WGSL's vec3
// 16-byte alignment rule. Matches Metal ClusterVisibility with packed_float3.
struct ClusterVisibility {
    is_visible: u32,        //  0
    cluster_index: u32,     //  4
    instance_index: u32,    //  8
    lod_level: u32,         // 12
    frame_index: u32,       // 16
    center_x: f32,          // 20
    center_y: f32,          // 24
    center_z: f32,          // 28
    cluster_radius: f32,    // 32
    _pad0: u32,             // 36
    _pad1: u32,             // 40
    _pad2: u32,             // 44
};

@group(0) @binding(0) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(1) var<storage, read_write> instance_visibility: array<u32>;
@group(0) @binding(2) var<uniform> uniforms: CullingUniforms;
@group(0) @binding(3) var<storage, read> cluster_refs: array<ClusterRef>;
@group(0) @binding(4) var<storage, read_write> cluster_visibility: array<u32>;
@group(0) @binding(5) var<storage, read_write> visible_counter: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> visible_cluster_list: array<u32>;
@group(0) @binding(7) var<storage, read_write> indirect_commands: array<u32>;
@group(0) @binding(8) var hzb_texture: texture_2d<f32>;
@group(0) @binding(9) var<storage, read_write> cluster_visibility_counter: atomic<u32>;
@group(0) @binding(11) var<storage, read> meshlets: array<MeshletData>;

// Constants matching Metal / C++.
const MAX_INSTANCES: u32 = 100000u;
const MAX_COMPACT_WORKGROUPS: u32 = 256u;
const MULTI_WG_LANE_SCRATCH_BASE: u32 = 16u + MAX_COMPACT_WORKGROUPS * 5u; // 1296
const CULL_FLAG_PARALLEL_EXPAND: u32      = 1u;
const CULL_FLAG_DRAW_BUCKETS: u32         = 2u;
const CULL_FLAG_CONSERVATIVE_MAX_HZB: u32 = 4u;
const CULL_FLAG_MULTI_WG_COMPACT: u32     = 8u;

fn store_vc(idx: u32, val: u32) {
    atomicStore(&visible_counter[idx], val);
}

// ---- Helpers ----------------------------------------------------------------

fn normalize_plane(plane: vec4<f32>) -> vec4<f32> {
    let n = plane.xyz;
    let len = sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    if (len > 1e-6) {
        return vec4<f32>(n / len, plane.w / len);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

// True Gribb-Hartmann world-space frustum planes extracted from ROWS of VP
// for [0, 1] clip Z (Vulkan / Metal / D3D12 / WebGPU), valid for both LH & RH.
fn extract_frustum_planes(vp: mat4x4<f32>) -> array<vec4<f32>, 6> {
    let r0 = vec4<f32>(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
    let r1 = vec4<f32>(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
    let r2 = vec4<f32>(vp[0].z, vp[1].z, vp[2].z, vp[3].z);
    let r3 = vec4<f32>(vp[0].w, vp[1].w, vp[2].w, vp[3].w);
    var f: array<vec4<f32>, 6>;
    f[0] = normalize_plane(r3 + r0); // Left   (w + x >= 0)
    f[1] = normalize_plane(r3 - r0); // Right  (w - x >= 0)
    f[2] = normalize_plane(r3 + r1); // Bottom (w + y >= 0)
    f[3] = normalize_plane(r3 - r1); // Top    (w - y >= 0)
    f[4] = normalize_plane(r2);      // Near   (z >= 0)
    f[5] = normalize_plane(r3 - r2); // Far    (w - z >= 0)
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

fn compute_tri_bucket(tri_count: u32) -> u32 {
    if (tri_count <= 8u)  { return 0u; }
    if (tri_count <= 16u) { return 1u; }
    if (tri_count <= 32u) { return 2u; }
    if (tri_count <= 64u) { return 3u; }
    return 4u;
}

// Read InstanceVisibility entry (4 u32s/entry) as a struct-like value.
struct InstanceVis {
    is_visible: u32,
    instance_index: u32,
    lod_level: u32,
    distance_rank: u32,
};

fn load_instance_vis(idx: u32) -> InstanceVis {
    let base = idx * 4u;
    var v: InstanceVis;
    v.is_visible = instance_visibility[base + 0u];
    v.instance_index = instance_visibility[base + 1u];
    v.lod_level = instance_visibility[base + 2u];
    v.distance_rank = instance_visibility[base + 3u];
    return v;
}

fn store_instance_vis(idx: u32, v: InstanceVis) {
    let base = idx * 4u;
    instance_visibility[base + 0u] = v.is_visible;
    instance_visibility[base + 1u] = v.instance_index;
    instance_visibility[base + 2u] = v.lod_level;
    instance_visibility[base + 3u] = v.distance_rank;
}

// ---- Stage 0: Reset all buffers ---------------------------------------------

@compute @workgroup_size(64, 1, 1)
fn stage0_reset_all_buffers(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;

    if (idx == 0u) {
        store_vc(0u, 0u);
        atomicStore(&cluster_visibility_counter, 0u);
        if ((uniforms.b1_flags & CULL_FLAG_DRAW_BUCKETS) != 0u) {
            for (var b: u32 = 1u; b < 12u; b = b + 1u) {
                store_vc(b, 0u);
            }
        }
    }

    if (idx < uniforms.instance_count && idx < MAX_INSTANCES) {
        var v: InstanceVis;
        v.is_visible = 0u;
        v.instance_index = 0u;
        v.lod_level = 0u;
        v.distance_rank = 0u;
        store_instance_vis(idx, v);
    }

    // ClusterVisibility entries: clear + sentinel. 12 u32s per entry.
    if (idx < uniforms.cluster_count) {
        let base = idx * 12u;
        cluster_visibility[base + 0u] = 0u;            // is_visible
        cluster_visibility[base + 1u] = 0xFFFFFFFFu;   // cluster_index sentinel
        cluster_visibility[base + 2u] = 0u;            // instance_index
        cluster_visibility[base + 3u] = 0u;            // lod_level
        cluster_visibility[base + 4u] = 0xFFFFFFFFu;   // frame_index sentinel
        // center/radius/pad left untouched — Stage 4 overwrites before reads.
    }

    if (idx < uniforms.cluster_count) {
        visible_cluster_list[idx * 2u + 0u] = 0u;
        visible_cluster_list[idx * 2u + 1u] = 0u;
    }
}

// ---- Stage 1: Instance-level frustum culling --------------------------------

@compute @workgroup_size(64, 1, 1)
fn stage1_instance_frustum_culling(@builtin(global_invocation_id) gid: vec3<u32>) {
    let instance_id = gid.x;
    if (instance_id >= uniforms.instance_count || instance_id >= MAX_INSTANCES) {
        return;
    }

    let inst = instances[instance_id];
    let bounds_center = vec3<f32>(inst.bounds_center_x, inst.bounds_center_y, inst.bounds_center_z);
    let bounds_radius = inst.bounds_radius;
    let view_center_4 = uniforms.view_matrix * vec4<f32>(bounds_center, 1.0);

    let forward_depth = view_center_4.z * uniforms.view_forward_sign;
    if (forward_depth + bounds_radius < 0.0) {
        var v: InstanceVis;
        v.is_visible = 0u;
        v.instance_index = instance_id;
        v.lod_level = 0u;
        v.distance_rank = 0u;
        store_instance_vis(instance_id, v);
        return;
    }

    // Beyond far plane.
    if (forward_depth > uniforms.far_plane + bounds_radius) {
        var v: InstanceVis;
        v.is_visible = 0u;
        v.instance_index = instance_id;
        v.lod_level = 0u;
        v.distance_rank = 0u;
        store_instance_vis(instance_id, v);
        return;
    }

    // Stage B1: true 6-plane Gribb-Hartmann frustum culling (row extraction).
    // Legacy path (b1_flags == 0) keeps near/far-only behavior.
    var culled = false;
    if (uniforms.force_pass_all == 0u && (uniforms.b1_flags & CULL_FLAG_PARALLEL_EXPAND) != 0u) {
        let planes = extract_frustum_planes(uniforms.view_projection_matrix);
        if (!sphere_in_frustum(bounds_center, bounds_radius, planes)) {
            culled = true;
        }
    }

    var v: InstanceVis;
    v.instance_index = instance_id;
    v.lod_level = 0u;
    if (culled) {
        v.is_visible = 0u;
        v.distance_rank = 0u;
    } else {
        v.is_visible = 1u;
        let distance_z = max(0.0, forward_depth);
        v.distance_rank = u32(distance_z * 100.0);
    }
    store_instance_vis(instance_id, v);
}

// ---- Stage 2: Distance & small object culling (disabled in Metal — stub) ----

@compute @workgroup_size(64, 1, 1)
fn stage2_distance_small_object_culling(@builtin(global_invocation_id) gid: vec3<u32>) {
    let instance_id = gid.x;
    if (instance_id >= uniforms.instance_count || instance_id >= MAX_INSTANCES) {
        return;
    }
    let cur = load_instance_vis(instance_id);
    if (cur.is_visible == 0u) {
        return;
    }
    let inst = instances[instance_id];
    let view_center_4 = uniforms.view_matrix * vec4<f32>(
        inst.bounds_center_x, inst.bounds_center_y, inst.bounds_center_z, 1.0);
    var v = cur;
    v.distance_rank = u32(max(0.0, view_center_4.z * uniforms.view_forward_sign) * 10.0);
    store_instance_vis(instance_id, v);
}

// ---- Stage 3: LOD selection -------------------------------------------------

fn select_lod_level(distance: f32, screen_space_error: f32,
                    lod_bias: f32, max_lod_levels: u32) -> u32 {
    var threshold = lod_bias;
    for (var lod: u32 = 0u; lod < max_lod_levels - 1u; lod = lod + 1u) {
        if (screen_space_error < threshold) {
            return lod;
        }
        threshold = threshold * 2.0;
    }
    return max_lod_levels - 1u;
}

@compute @workgroup_size(64, 1, 1)
fn stage3_lod_selection(@builtin(global_invocation_id) gid: vec3<u32>) {
    let instance_id = gid.x;
    if (instance_id >= uniforms.instance_count || instance_id >= MAX_INSTANCES) {
        return;
    }
    if (uniforms.enable_lod_selection == 0u) {
        var v = load_instance_vis(instance_id);
        v.lod_level = 0u;
        store_instance_vis(instance_id, v);
        return;
    }
    let cur = load_instance_vis(instance_id);
    if (cur.is_visible == 0u) {
        return;
    }
    let inst = instances[instance_id];
    let world_center = vec3<f32>(inst.bounds_center_x, inst.bounds_center_y, inst.bounds_center_z);
    let distance = length(world_center - uniforms.camera_position.xyz);
    let screen_space_error = 100.0 / max(distance, 0.001);
    var lod_level = select_lod_level(distance, screen_space_error,
                                     uniforms.lod_bias, uniforms.max_lod_levels);
    if (lod_level >= uniforms.max_lod_levels) {
        lod_level = uniforms.max_lod_levels - 1u;
    }
    var v = cur;
    v.lod_level = lod_level;
    store_instance_vis(instance_id, v);
}

// ---- Stage 4: Cluster expansion (single-threaded deterministic) -------------

// Writes cluster_visibility[write_pos] from packed fields.
fn store_cluster_vis(write_pos: u32, is_visible: u32, cluster_index: u32,
                     instance_index: u32, lod_level: u32, frame_index: u32,
                     center: vec3<f32>, radius: f32) {
    let base = write_pos * 12u;
    cluster_visibility[base + 0u]  = is_visible;
    cluster_visibility[base + 1u]  = cluster_index;
    cluster_visibility[base + 2u]  = instance_index;
    cluster_visibility[base + 3u]  = lod_level;
    cluster_visibility[base + 4u]  = frame_index;
    cluster_visibility[base + 5u]  = bitcast<u32>(center.x);
    cluster_visibility[base + 6u]  = bitcast<u32>(center.y);
    cluster_visibility[base + 7u]  = bitcast<u32>(center.z);
    cluster_visibility[base + 8u]  = bitcast<u32>(radius);
}

fn find_instance_for_cluster(flat_id: u32, inst_count: u32) -> u32 {
    var lo: u32 = 0u;
    var hi: u32 = inst_count;
    while (lo < hi) {
        let mid = lo + ((hi - lo) >> 1u);
        let inst = instances[mid];
        let start = inst.meta0.z;
        let count = inst.meta0.w;
        if (flat_id < start) {
            hi = mid;
        } else if (flat_id >= start + count) {
            lo = mid + 1u;
        } else {
            return mid;
        }
    }
    return 0xFFFFFFFFu;
}

fn magnitude_bound(m: mat4x4<f32>, p: vec4<f32>) -> vec4<f32> {
    return abs(m[0])*p.x + abs(m[1])*p.y + abs(m[2])*p.z + abs(m[3])*p.w;
}

fn expand_dense(gid: vec3<u32>) {
    // Pack guarantees a dense map in instance order. Each invocation owns one
    // row. Stage 0 cleared rejected rows and Stage 6 compacts them in order.
    // The ordinary path may have only a placeholder map, so keep its serial walk.
    let batch = uniforms.packed_batch != 0u;
    var first_instance = 0u;
    var end_instance = min(uniforms.instance_count, MAX_INSTANCES);
    var write_pos: u32 = 0u;
    if (batch) {
        if (gid.x >= uniforms.cluster_count) { return; }
        // Packed ranges are dense, sorted and nonempty.
        var high = end_instance;
        while (first_instance + 1u < high) {
            let mid = (first_instance + high) / 2u;
            if (instances[mid].meta0.z <= gid.x) { first_instance = mid; } else { high = mid; }
        }
        end_instance = first_instance + 1u;
        write_pos = gid.x;
    } else if (gid.x != 0u) {
        return;
    }
    let force_pass_all = uniforms.force_pass_all != 0u;

    for (var instance_id = first_instance; instance_id < end_instance; instance_id++) {

        // Skip if force_pass_all is OFF and instance is culled.
        if (!force_pass_all) {
            let cur = load_instance_vis(instance_id);
            if (cur.is_visible == 0u) {
                continue;
            }
        }

        let inst = instances[instance_id];
        var lod_level: u32 = 0u;
        if (!force_pass_all) {
            lod_level = load_instance_vis(instance_id).lod_level;
        }

        let cluster_count = inst.meta0.w;
        let global_cluster_base = inst.meta1.x;
        // Validate the entire map span without wrapping base + count. A
        // single geometry can own more than 256 clusters.
        if (global_cluster_base > uniforms.cluster_count ||
            cluster_count > uniforms.cluster_count - global_cluster_base) {
            continue;
        }

        let first = select(global_cluster_base, gid.x, batch);
        let end = select(global_cluster_base + cluster_count, gid.x + 1u, batch);
        for (var flat_id = first; flat_id < end; flat_id++) {

            var cluster_world_center = vec3<f32>(inst.bounds_center_x, inst.bounds_center_y, inst.bounds_center_z);
            var cluster_world_radius = inst.bounds_radius;
            var bucket = 4u;
            let meshlet_idx = inst.meta1.y + (flat_id - global_cluster_base);
            if (meshlet_idx < uniforms.total_meshlet_count) {
                let m = meshlets[meshlet_idx];
                bucket = compute_tri_bucket(m.header.w);
                // MeshletData packing (mirrors RHIMeshlet): cone1.w = center.x,
                // cone2.xy = center.yz, cone2.z = radius.
                let local_center = vec3<f32>(m.cone1.w, m.cone2.x, m.cone2.y);
                let local_radius = m.cone2.z;
                let world_center_4 = inst.world_matrix * vec4<f32>(local_center, 1.0);
                // Project the verified local sphere. Row lengths bound the
                // clip coordinates even under shear. Keep eye-plane crossings.
                let r = m.cone2.w;
                if (batch && !force_pass_all && uniforms.clip_guard_x > 0.0 && r > 0.0) {
                    let clip = uniforms.projection_matrix * (uniforms.view_matrix * world_center_4);
                    let rows = transpose(uniforms.view_projection_matrix * inst.world_matrix);
                    // Cover FP32 roundoff in both the center and vertex paths,
                    // including cancellation between world and eye translations.
                    let world_bound = magnitude_bound(inst.world_matrix, vec4<f32>(abs(local_center) + vec3<f32>(r), 1.0));
                    let view_bound = magnitude_bound(uniforms.view_matrix, world_bound);
                    let error = (32.0 / 8388608.0) * magnitude_bound(uniforms.projection_matrix, view_bound);
                    let dw = r * length(rows[3].xyz) + error.w;
                    let dxy = r * vec2<f32>(length(rows[0].xyz), length(rows[1].xyz)) + error.xy;
                    let guard = vec2<f32>(uniforms.clip_guard_x, uniforms.clip_guard_y);
                    if (clip.w > dw && any(abs(clip.xy) > guard * (clip.w + dw) + dxy)) {
                        continue;
                    }
                }
                cluster_world_center = world_center_4.xyz;
                // Radius scales by max axis scale of the world matrix.
                let col0_len = length(inst.world_matrix[0].xyz);
                let col1_len = length(inst.world_matrix[1].xyz);
                let col2_len = length(inst.world_matrix[2].xyz);
                let max_scale = max(max(col0_len, col1_len), col2_len);
                cluster_world_radius = local_radius * max_scale;
            }

            // The existing far-plane test applies with or without a verified sphere.
            var cluster_visible = true;
            if (!force_pass_all) {
                let view_center_4 = uniforms.view_matrix *
                                    vec4<f32>(cluster_world_center, 1.0);
                if (view_center_4.z * uniforms.view_forward_sign > uniforms.far_plane + cluster_world_radius) {
                    cluster_visible = false;
                }
            }

            if (cluster_visible) {
                if (write_pos >= uniforms.cluster_count) {
                    continue;
                }
                store_cluster_vis(write_pos, 1u, meshlet_idx, select(instance_id, inst.meta1.w, batch),
                                  lod_level, uniforms.frame_index,
                                  cluster_world_center, cluster_world_radius);
                cluster_visibility[write_pos * 12u + 10u] = bucket;
                write_pos = write_pos + 1u;
            }
        }
    }

    if (gid.x == 0u) {
        atomicStore(&cluster_visibility_counter, select(write_pos, uniforms.cluster_count, batch));
    }
}

@compute @workgroup_size(64, 1, 1)
fn stage4_cluster_expansion(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (uniforms.packed_batch != 0u || (uniforms.b1_flags & CULL_FLAG_PARALLEL_EXPAND) == 0u) { expand_dense(gid); return; }
    let force_pass_all = uniforms.force_pass_all != 0u;
    var write_count: u32 = 0u;
    var should_store_count = false;

    // Stage B1: Parallel 1-thread-per-cluster culling + bucket tagging.
    // Resolves (instance_id, meshlet_idx) via binary search over instances[] + inst.meta1.y (zero cluster_map).
    if ((uniforms.b1_flags & CULL_FLAG_PARALLEL_EXPAND) != 0u) {
        let flat_id = gid.x;
        if (flat_id == 0u) {
            write_count = uniforms.cluster_count;
            should_store_count = true;
        }
        if (flat_id < uniforms.cluster_count) {
            let base = flat_id * 12u;
            var keep = false;
            var instance_id: u32 = 0u;
            var meshlet_idx: u32 = flat_id;
            var lod_level: u32 = 0u;
            var world_center = vec3<f32>(0.0);
            var world_radius: f32 = 0.0;
            var tri_bucket: u32 = 4u;

            if (uniforms.total_meshlet_count != 0u) {
                let capped_insts = min(uniforms.instance_count, MAX_INSTANCES);
                instance_id = find_instance_for_cluster(flat_id, capped_insts);
                if (instance_id < capped_insts) {
                    let inst = instances[instance_id];
                    meshlet_idx = inst.meta1.y + (flat_id - inst.meta0.z);
                    if (meshlet_idx < uniforms.total_meshlet_count) {
                        var inst_ok = true;
                        if (!force_pass_all) {
                            let cur = load_instance_vis(instance_id);
                            inst_ok = cur.is_visible != 0u;
                            lod_level = cur.lod_level;
                        }
                        if (inst_ok) {
                            let m = meshlets[meshlet_idx];
                            let local_center = vec3<f32>(m.cone1.w, m.cone2.x, m.cone2.y);
                            let local_radius = m.cone2.z;
                            world_center = (inst.world_matrix * vec4<f32>(local_center, 1.0)).xyz;
                            let col0_len = length(inst.world_matrix[0].xyz);
                            let col1_len = length(inst.world_matrix[1].xyz);
                            let col2_len = length(inst.world_matrix[2].xyz);
                            let max_scale = max(max(col0_len, col1_len), col2_len);
                            world_radius = local_radius * max_scale;
                            tri_bucket = compute_tri_bucket(m.header.w);

                            keep = true;
                            if (!force_pass_all) {
                                let view_center_4 = uniforms.view_matrix * vec4<f32>(world_center, 1.0);
                                if (view_center_4.z * uniforms.view_forward_sign > uniforms.far_plane + world_radius) {
                                    keep = false;
                                } else {
                                    let planes = extract_frustum_planes(uniforms.view_projection_matrix);
                                    if (!sphere_in_frustum(world_center, world_radius, planes)) {
                                        keep = false;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (keep) {
                store_cluster_vis(flat_id, 1u, meshlet_idx, instance_id,
                                  lod_level, uniforms.frame_index,
                                  world_center, world_radius);
                // Word 10 (_pad1) carries the 5-tier triangle bucket (word 9 is stage6 scratch).
                cluster_visibility[base + 10u] = tri_bucket;
            } else {
                cluster_visibility[base + 0u] = 0u;
            }
        }
    }
    if (should_store_count) {
        atomicStore(&cluster_visibility_counter, write_count);
    }
}

// ---- Stage 5: HZB occlusion culling -----------------------------------------

@compute @workgroup_size(64, 1, 1)
fn stage5_occlusion_culling(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cluster_idx = gid.x;
    let total = atomicLoad(&cluster_visibility_counter);
    if (cluster_idx >= total) {
        return;
    }

    // Read cluster_visibility entry.
    let base = cluster_idx * 12u;
    let is_visible = cluster_visibility[base + 0u];
    if (is_visible == 0u || uniforms.enable_occlusion_culling == 0u) {
        return;
    }

    let center = vec3<f32>(
        bitcast<f32>(cluster_visibility[base + 5u]),
        bitcast<f32>(cluster_visibility[base + 6u]),
        bitcast<f32>(cluster_visibility[base + 7u]),
    );
    let radius = bitcast<f32>(cluster_visibility[base + 8u]);

    // Stage B1: Conservative 8-corner sphere-AABB vs half-res MAX-HZB 2x2 test.
    // Standard-Z (0 = near, 1 = far): occluded iff nearest corner depth > max(4 HZB texels) + eps.
    if ((uniforms.b1_flags & CULL_FLAG_CONSERVATIVE_MAX_HZB) != 0u) {
        let view_center = (uniforms.view_matrix * vec4<f32>(center, 1.0)).xyz;
        let z_fwd = view_center.z * uniforms.view_forward_sign;
        if (z_fwd - radius <= max(uniforms.near_plane, 1e-4)) {
            return; // Intersects or behind near plane — conservatively keep.
        }

        var ndc_min = vec2<f32>(1e30, 1e30);
        var ndc_max = vec2<f32>(-1e30, -1e30);
        var min_depth: f32 = 1.0;

        for (var corner: u32 = 0u; corner < 8u; corner = corner + 1u) {
            let sx = select(-radius, radius, (corner & 1u) != 0u);
            let sy = select(-radius, radius, (corner & 2u) != 0u);
            let sz = select(-radius, radius, (corner & 4u) != 0u);
            let c = uniforms.projection_matrix * vec4<f32>(view_center + vec3<f32>(sx, sy, sz), 1.0);
            if (c.w <= 1e-5) {
                return; // Behind camera — conservatively keep.
            }
            let inv_w = 1.0 / c.w;
            let ndc_c = c.xyz * inv_w;
            ndc_min = min(ndc_min, ndc_c.xy);
            ndc_max = max(ndc_max, ndc_c.xy);
            min_depth = min(min_depth, ndc_c.z);
        }

        // Framebuffer top-left origin: NDC +Y -> UV 0, NDC -Y -> UV 1.
        var uv_min = vec2<f32>(ndc_min.x * 0.5 + 0.5, 0.5 - ndc_max.y * 0.5);
        var uv_max = vec2<f32>(ndc_max.x * 0.5 + 0.5, 0.5 - ndc_min.y * 0.5);
        if (uv_max.x < 0.0 || uv_min.x > 1.0 || uv_max.y < 0.0 || uv_min.y > 1.0) {
            return;
        }
        uv_min = clamp(uv_min, vec2<f32>(0.0), vec2<f32>(1.0));
        uv_max = clamp(uv_max, vec2<f32>(0.0), vec2<f32>(1.0));

        let num_mips = textureNumLevels(hzb_texture);
        if (num_mips == 0u) {
            return;
        }
        let max_mip = num_mips - 1u;
        let hzb0_dims = vec2<f32>(textureDimensions(hzb_texture, 0));
        let dil = f32(uniforms.hzb_dilation_px);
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
            return; // Spans > 2x2 even at coarsest mip — conservatively keep.
        }

        let d00 = textureLoad(hzb_texture, vec2<i32>(i32(t_min.x), i32(t_min.y)), i32(mip)).r;
        let d10 = textureLoad(hzb_texture, vec2<i32>(i32(t_max.x), i32(t_min.y)), i32(mip)).r;
        let d01 = textureLoad(hzb_texture, vec2<i32>(i32(t_min.x), i32(t_max.y)), i32(mip)).r;
        let d11 = textureLoad(hzb_texture, vec2<i32>(i32(t_max.x), i32(t_max.y)), i32(mip)).r;
        let max_hzb = max(max(d00, d10), max(d01, d11));

        if (min_depth > max_hzb + 1e-5) {
            cluster_visibility[base + 0u] = 0u;
        }
        return;
    }

    let clip_pos = uniforms.view_projection_matrix * vec4<f32>(center, 1.0);
    if (clip_pos.w <= 0.0) {
        return; // Behind camera, assume visible.
    }

    let ndc = clip_pos.xy / clip_pos.w;
    // T4.6.5 part 35: HZB texture has top-left origin (framebuffer convention
    // after naga's automatic Y-flip in vertex shaders). NDC.y = +1 (world-up)
    // → top of screen → uv.y = 0 (row 0 of HZB). NDC.y = -1 (world-down) →
    // bottom → uv.y = 1. Old math `ndc.y * 0.5 + 0.5` assumed OpenGL
    // bottom-left texture origin and produced world-up geometry sampling
    // world-down HZB region → false-occlusion of ceiling / upper-half scene.
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return; // Off-screen, assume visible.
    }

    // Conservative filter: skip HZB for clusters < 8% of screen width.
    let screen_space_radius = radius / clip_pos.w;
    if (screen_space_radius < 0.08) {
        return;
    }

    // Distance-based mip selection.
    let camera_distance = length(center - uniforms.camera_position.xyz);
    var selected_mip: i32 = 0;
    if (camera_distance < 5.0) {
        selected_mip = 0;
    } else if (camera_distance < 15.0) {
        selected_mip = 1;
    } else if (camera_distance < 30.0) {
        selected_mip = 2;
    } else {
        selected_mip = 3;
    }

    let dims = textureDimensions(hzb_texture, selected_mip);
    let pixel_pos = vec2<u32>(u32(uv.x * f32(dims.x)), u32(uv.y * f32(dims.y)));
    let hzb_depth = textureLoad(hzb_texture, vec2<i32>(pixel_pos), selected_mip).r;

    let cluster_depth = clip_pos.z / clip_pos.w;

    // Dynamic bias (matches Metal:1286-1307).
    var dist_factor = 1.0;
    if (camera_distance < 10.0) {
        dist_factor = 2.0;
    } else if (camera_distance < 25.0) {
        dist_factor = 1.5;
    }
    let mip_factor = 1.0 + f32(selected_mip) * 0.2;
    let base_bias = 0.02 * dist_factor * mip_factor;
    let radius_bias = radius * 0.15;
    let total_bias = base_bias + radius_bias;

    if (hzb_depth < cluster_depth - total_bias) {
        // Require significant depth difference, scaled by camera distance.
        let depth_diff = cluster_depth - hzb_depth;
        var min_occlusion = 0.1;
        if (camera_distance < 8.0) {
            min_occlusion = 0.3;
        } else if (camera_distance < 20.0) {
            min_occlusion = 0.2;
        }
        if (depth_diff > min_occlusion) {
            // Skip culling for near-camera + non-base mip (avoids wall false-positive).
            if (camera_distance < 5.0 && selected_mip > 0) {
                return;
            }
            cluster_visibility[base + 0u] = 0u; // Mark as occluded.
        }
    }
}

// ---- Stage 6: Compact visible list ------------------------------------------

@compute @workgroup_size(64, 1, 1)
fn stage6_compact_visible_list(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = atomicLoad(&cluster_visibility_counter);
    if (idx >= total) {
        return;
    }

    let base = idx * 12u;
    let is_visible = cluster_visibility[base + 0u];
    let meshlet_id = cluster_visibility[base + 1u];
    let inst_id = cluster_visibility[base + 2u];

    let id_limit = select(0xFFFFFFFFu, uniforms.total_meshlet_count, uniforms.total_meshlet_count != 0u);
    let has_valid_index = meshlet_id != 0xFFFFFFFFu;
    let has_safe_index = meshlet_id < id_limit;

    if (is_visible != 0u && has_valid_index && has_safe_index) {
        let write_pos = atomicAdd(&visible_counter[0], 1u);
        if (write_pos < uniforms.cluster_count) {
            visible_cluster_list[write_pos * 2u + 0u] = inst_id;
            visible_cluster_list[write_pos * 2u + 1u] = meshlet_id;
        }
    }
}

// One group owns the entire input. Each lane processes a contiguous slice,
// so the prefix of 64 counts is also the prefix in Stage 4 input order.
// The separate entry leaves the original dispatch and bindings unchanged.
// Each nonempty slice lends one of its first row's three padding
// words to the scan. This avoids a second resource and a Workgroup
// array with an explicit ArrayStride in the pinned SPIR-V compiler.
// Only word 9 is scratch. Stages 4 and 5 own words 0 through 8 and word 10 (tri_bucket).
fn stage6_offset(first: u32) -> u32 {
    return first * 12u + 9u;
}

fn stage6_id(row: u32) -> u32 {
    let base = row * 12u;
    let id = cluster_visibility[base + 1u];
    let id_limit = select(0xFFFFFFFFu, uniforms.total_meshlet_count, uniforms.total_meshlet_count != 0u);
    return select(0xFFFFFFFFu, id, cluster_visibility[base] != 0u && id < id_limit);
}

@compute @workgroup_size(64, 1, 1)
fn stage6_compact_stable(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) wgid: vec3<u32>)
{
    let total = min(atomicLoad(&cluster_visibility_counter), uniforms.cluster_count);

    // Stage B1: Multi-WG parallel deterministic 5-bucket compaction (up to 256 WGs x 64 lanes).
    // Phase 0 (visible_counter[11] == 0): parallel per-WG bucket counts -> visible_counter[16 + wg*5 + b].
    // Stage 7 performs the <=256-block exclusive prefix scan, builds 5 indirect commands, sets phase = 1.
    // Phase 1 (visible_counter[11] == 1): parallel intra-WG prefix scan + deterministic scatter.
    if ((uniforms.b1_flags & CULL_FLAG_MULTI_WG_COMPACT) != 0u) {
        let num_groups = min(MAX_COMPACT_WORKGROUPS, max(1u, (uniforms.cluster_count + 63u) / 64u));
        let wg = wgid.x;
        if (wg >= num_groups) {
            return;
        }
        let wg_width = (total + num_groups - 1u) / num_groups;
        let wg_start = wg * wg_width;
        let wg_end = min(wg_start + wg_width, total);
        let wg_len = select(0u, wg_end - wg_start, wg_end > wg_start);
        let lane_width = (wg_len + 63u) / 64u;
        let first = wg_start + lane * lane_width;
        let limit = min(first + lane_width, wg_end);

        var c0: u32 = 0u;
        var c1: u32 = 0u;
        var c2: u32 = 0u;
        var c3: u32 = 0u;
        var c4: u32 = 0u;
        for (var i = first; i < limit; i++) {
            if (stage6_id(i) != 0xFFFFFFFFu) {
                let b = min(cluster_visibility[i * 12u + 10u], 4u);
                if (b == 0u) { c0 = c0 + 1u; }
                else if (b == 1u) { c1 = c1 + 1u; }
                else if (b == 2u) { c2 = c2 + 1u; }
                else if (b == 3u) { c3 = c3 + 1u; }
                else { c4 = c4 + 1u; }
            }
        }
        let wg_scratch = MULTI_WG_LANE_SCRATCH_BASE + wg * 320u;
        let sbase = wg_scratch + lane * 5u;
        store_vc(sbase + 0u, c0);
        store_vc(sbase + 1u, c1);
        store_vc(sbase + 2u, c2);
        store_vc(sbase + 3u, c3);
        store_vc(sbase + 4u, c4);
        storageBarrier();

        let phase = atomicLoad(&visible_counter[11u]);
        if (lane == 0u) {
            if (phase == 0u) {
                for (var b: u32 = 0u; b < 5u; b = b + 1u) {
                    var sum: u32 = 0u;
                    for (var l: u32 = 0u; l < 64u; l = l + 1u) {
                        sum = sum + atomicLoad(&visible_counter[wg_scratch + l * 5u + b]);
                    }
                    store_vc(16u + wg * 5u + b, sum);
                }
            } else {
                for (var b: u32 = 0u; b < 5u; b = b + 1u) {
                    var base_off = atomicLoad(&visible_counter[16u + wg * 5u + b]);
                    for (var l: u32 = 0u; l < 64u; l = l + 1u) {
                        let slot = wg_scratch + l * 5u + b;
                        let n = atomicLoad(&visible_counter[slot]);
                        store_vc(slot, base_off);
                        base_off = base_off + n;
                    }
                }
            }
        }
        storageBarrier();

        if (phase == 0u || first >= wg_end) {
            return;
        }
        var d0 = atomicLoad(&visible_counter[sbase + 0u]);
        var d1 = atomicLoad(&visible_counter[sbase + 1u]);
        var d2 = atomicLoad(&visible_counter[sbase + 2u]);
        var d3 = atomicLoad(&visible_counter[sbase + 3u]);
        var d4 = atomicLoad(&visible_counter[sbase + 4u]);
        for (var i = first; i < limit; i++) {
            let id = stage6_id(i);
            if (id != 0xFFFFFFFFu) {
                let inst_id = cluster_visibility[i * 12u + 2u];
                let b = min(cluster_visibility[i * 12u + 10u], 4u);
                if (b == 0u) { visible_cluster_list[d0 * 2u + 0u] = inst_id; visible_cluster_list[d0 * 2u + 1u] = id; d0 = d0 + 1u; }
                else if (b == 1u) { visible_cluster_list[d1 * 2u + 0u] = inst_id; visible_cluster_list[d1 * 2u + 1u] = id; d1 = d1 + 1u; }
                else if (b == 2u) { visible_cluster_list[d2 * 2u + 0u] = inst_id; visible_cluster_list[d2 * 2u + 1u] = id; d2 = d2 + 1u; }
                else if (b == 3u) { visible_cluster_list[d3 * 2u + 0u] = inst_id; visible_cluster_list[d3 * 2u + 1u] = id; d3 = d3 + 1u; }
                else { visible_cluster_list[d4 * 2u + 0u] = inst_id; visible_cluster_list[d4 * 2u + 1u] = id; d4 = d4 + 1u; }
            }
        }
        return;
    }

    let width = (total + 63u) / 64u;
    let first = lane * width;
    let limit = min(first + width, total);

    // Stage B1: Single-WG 5-bucket deterministic compaction (fallback when multi-WG bit is 0).
    if ((uniforms.b1_flags & CULL_FLAG_DRAW_BUCKETS) != 0u) {
        var c0: u32 = 0u;
        var c1: u32 = 0u;
        var c2: u32 = 0u;
        var c3: u32 = 0u;
        var c4: u32 = 0u;
        for (var i = first; i < limit; i++) {
            if (stage6_id(i) != 0xFFFFFFFFu) {
                let b = min(cluster_visibility[i * 12u + 10u], 4u);
                if (b == 0u) { c0 = c0 + 1u; }
                else if (b == 1u) { c1 = c1 + 1u; }
                else if (b == 2u) { c2 = c2 + 1u; }
                else if (b == 3u) { c3 = c3 + 1u; }
                else { c4 = c4 + 1u; }
            }
        }
        let sbase = 16u + lane * 5u;
        store_vc(sbase + 0u, c0);
        store_vc(sbase + 1u, c1);
        store_vc(sbase + 2u, c2);
        store_vc(sbase + 3u, c3);
        store_vc(sbase + 4u, c4);
        storageBarrier();

        if (lane == 0u) {
            var running: u32 = 0u;
            for (var b: u32 = 0u; b < 5u; b = b + 1u) {
                let bucket_base = running;
                var b_sum: u32 = 0u;
                for (var l: u32 = 0u; l < 64u; l = l + 1u) {
                    let slot = 16u + l * 5u + b;
                    let n = atomicLoad(&visible_counter[slot]);
                    store_vc(slot, bucket_base + b_sum);
                    b_sum = b_sum + n;
                }
                store_vc(1u + b, b_sum);
                store_vc(6u + b, bucket_base);
                running = running + b_sum;
            }
            store_vc(0u, running);
        }
        storageBarrier();

        if (first >= total) { return; }
        var d0 = atomicLoad(&visible_counter[sbase + 0u]);
        var d1 = atomicLoad(&visible_counter[sbase + 1u]);
        var d2 = atomicLoad(&visible_counter[sbase + 2u]);
        var d3 = atomicLoad(&visible_counter[sbase + 3u]);
        var d4 = atomicLoad(&visible_counter[sbase + 4u]);
        for (var i = first; i < limit; i++) {
            let id = stage6_id(i);
            if (id != 0xFFFFFFFFu) {
                let inst_id = cluster_visibility[i * 12u + 2u];
                let b = min(cluster_visibility[i * 12u + 10u], 4u);
                if (b == 0u) { visible_cluster_list[d0 * 2u + 0u] = inst_id; visible_cluster_list[d0 * 2u + 1u] = id; d0 = d0 + 1u; }
                else if (b == 1u) { visible_cluster_list[d1 * 2u + 0u] = inst_id; visible_cluster_list[d1 * 2u + 1u] = id; d1 = d1 + 1u; }
                else if (b == 2u) { visible_cluster_list[d2 * 2u + 0u] = inst_id; visible_cluster_list[d2 * 2u + 1u] = id; d2 = d2 + 1u; }
                else if (b == 3u) { visible_cluster_list[d3 * 2u + 0u] = inst_id; visible_cluster_list[d3 * 2u + 1u] = id; d3 = d3 + 1u; }
                else { visible_cluster_list[d4 * 2u + 0u] = inst_id; visible_cluster_list[d4 * 2u + 1u] = id; d4 = d4 + 1u; }
            }
        }
        return;
    }

    var count = 0u;
    for (var i = first; i < limit; i++) {
        if (stage6_id(i) != 0xFFFFFFFFu) { count++; }
    }
    if (first < total) { cluster_visibility[stage6_offset(first)] = count; }
    storageBarrier();
    if (lane == 0u) {
        var prefix = 0u;
        for (var start = 0u; start < total; start += width) {
            let at = stage6_offset(start);
            let n = cluster_visibility[at];
            cluster_visibility[at] = prefix;
            prefix += n;
        }
        store_vc(0u, prefix);
    }
    storageBarrier();
    if (first >= total) { return; }
    var dst = cluster_visibility[stage6_offset(first)];
    for (var i = first; i < limit; i++) {
        let id = stage6_id(i);
        if (id != 0xFFFFFFFFu) {
            visible_cluster_list[dst * 2u + 0u] = cluster_visibility[i * 12u + 2u];
            visible_cluster_list[dst * 2u + 1u] = id;
            dst++;
        }
    }
}

// ---- Stage 7: Build indirect commands ---------------------------------------

@compute @workgroup_size(64, 1, 1)
fn stage7_build_indirect_commands(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }

    if ((uniforms.b1_flags & CULL_FLAG_MULTI_WG_COMPACT) != 0u) {
        let num_groups = min(MAX_COMPACT_WORKGROUPS, max(1u, (uniforms.cluster_count + 63u) / 64u));
        var verts = array<u32, 5>(24u, 48u, 96u, 192u, 384u);
        var running: u32 = 0u;
        for (var b: u32 = 0u; b < 5u; b = b + 1u) {
            let bucket_base = running;
            var b_sum: u32 = 0u;
            for (var wg: u32 = 0u; wg < num_groups; wg = wg + 1u) {
                let slot = 16u + wg * 5u + b;
                let n = atomicLoad(&visible_counter[slot]);
                store_vc(slot, bucket_base + b_sum);
                b_sum = b_sum + n;
            }
            let offset = min(bucket_base, uniforms.cluster_count);
            let count = min(b_sum, uniforms.cluster_count - offset);
            store_vc(1u + b, count);
            store_vc(6u + b, offset);
            let base = b * 4u;
            indirect_commands[base + 0u] = verts[b];
            indirect_commands[base + 1u] = count;
            indirect_commands[base + 2u] = 0u;
            indirect_commands[base + 3u] = offset;
            running = running + count;
        }
        store_vc(0u, running);
        store_vc(11u, 1u); // Flip Stage 6 to SCATTER phase
        return;
    }

    if ((uniforms.b1_flags & CULL_FLAG_DRAW_BUCKETS) != 0u) {
        var verts = array<u32, 5>(24u, 48u, 96u, 192u, 384u);
        for (var b: u32 = 0u; b < 5u; b = b + 1u) {
            let offset = min(atomicLoad(&visible_counter[6u + b]), uniforms.cluster_count);
            let count = min(atomicLoad(&visible_counter[1u + b]), uniforms.cluster_count - offset);
            let base = b * 4u;
            indirect_commands[base + 0u] = verts[b];
            indirect_commands[base + 1u] = count;
            indirect_commands[base + 2u] = 0u;
            indirect_commands[base + 3u] = offset;
        }
        return;
    }

    var visible_count = atomicLoad(&visible_counter[0]);
    if (visible_count > uniforms.cluster_count) {
        visible_count = uniforms.cluster_count;
    }

    // One draw instance per visible cluster, independent of scene instance count.
    indirect_commands[0] = 384u;            // vertex_count
    indirect_commands[1] = visible_count;   // instance_count (one draw per visible meshlet)
    indirect_commands[2] = 0u;              // first_vertex
    indirect_commands[3] = 0u;              // first_instance
}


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
//   stage4_cluster_expansion         — parallel expansion of packed batches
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

// Matches C++ CullingConstants (284 bytes rounded to 288).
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
    total_meshlet_count: u32,  // T4.6.5 part 35.2: OOB guard for cluster_map → meshlets lookup
    view_forward_sign: f32, // +Z for Player cameras, -Z for RH views.
    global_cluster_base: u32, // Stage 6 converts validated local IDs to draw IDs.
    packed_batch: u32,
    clip_guard_x: f32,
    clip_guard_y: f32,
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
@group(0) @binding(5) var<storage, read_write> visible_counter: atomic<u32>;
@group(0) @binding(6) var<storage, read_write> visible_cluster_list: array<u32>;
@group(0) @binding(7) var<storage, read_write> indirect_commands: array<u32>;
@group(0) @binding(8) var hzb_texture: texture_2d<f32>;
@group(0) @binding(9) var<storage, read_write> cluster_visibility_counter: atomic<u32>;
@group(0) @binding(11) var<storage, read> meshlets: array<MeshletData>;
@group(0) @binding(12) var<storage, read> cluster_map: array<ClusterMapEntry>;

// Constants matching Metal.
const MAX_INSTANCES: u32 = 100000u;

// ---- Helpers ----------------------------------------------------------------

fn normalize_plane(plane: vec4<f32>) -> vec4<f32> {
    let n = plane.xyz;
    let len = sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    if (len > 0.0001) {
        return vec4<f32>(n / len, plane.w / len);
    }
    return plane;
}

// Returns 6 world-space frustum planes extracted from VP (column-major).
fn extract_frustum_planes(vp: mat4x4<f32>) -> array<vec4<f32>, 6> {
    var f: array<vec4<f32>, 6>;
    let col0 = vp[0]; // column 0
    let col1 = vp[1]; // column 1
    let col2 = vp[2]; // column 2
    let col3 = vp[3]; // column 3
    f[0] = normalize_plane(col3 + col0); // Left
    f[1] = normalize_plane(col3 - col0); // Right
    f[2] = normalize_plane(col3 + col1); // Bottom
    f[3] = normalize_plane(col3 - col1); // Top
    f[4] = normalize_plane(col3 + col2); // Near
    f[5] = normalize_plane(col3 - col2); // Far
    return f;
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
        atomicStore(&visible_counter, 0u);
        atomicStore(&cluster_visibility_counter, 0u);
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
        // A deployment may still have the older optional HZB Stage 4.
        // If it ignores the extended mode, fall back to whole clusters.
        if ((uniforms.packed_batch >> 2u) != 0u) { cluster_visibility[base + 11u] = 0u; }
    }

    if (idx < uniforms.cluster_count) {
        visible_cluster_list[idx] = 0u;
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

    // Side-plane culling disabled. Both the original math (view-space XY
    // against world-space VP planes) and the corrected math (world-space
    // center, normalized planes) produced false-positive culls on rotated
    // cameras in Dawn. Stage 1 now relies on near/far plane tests only;
    // off-screen side geometry is clipped by the vertex shader naturally.
    let culled = false;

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

// ---- Stage 4: Cluster expansion --------------------------------------------

// Apply |M| to a nonnegative coordinate bound without cancellation.
fn magnitude_bound(m: mat4x4<f32>, p: vec4<f32>) -> vec4<f32> {
    return abs(m[0])*p.x + abs(m[1])*p.y + abs(m[2])*p.z + abs(m[3])*p.w;
}

// The low two bits select the addressing mode. Only mixed static Player
// batches carry an expanded list capacity in the remaining bits. Older
// shaders treat this as a plain dense batch and never emit segment IDs.
const ORDERED_63: u32 = 2u;
const TRIANGLES_PER_SEGMENT: u32 = 21u;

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

@compute @workgroup_size(64, 1, 1)
fn stage4_cluster_expansion(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Pack guarantees a dense map in instance order. Each invocation owns one
    // row. Stage 0 cleared rejected rows and Stage 6 compacts them in order.
    // The ordinary path may have only a placeholder map, so keep its serial walk.
    let batch = uniforms.packed_batch != 0u;
    var first_instance = 0u;
    var end_instance = min(uniforms.instance_count, MAX_INSTANCES);
    var write_pos: u32 = 0u;
    if (batch) {
        if (gid.x >= uniforms.cluster_count) { return; }
        first_instance = cluster_map[gid.x].instanceIndex;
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
        for (var cluster_map_idx = first; cluster_map_idx < end; cluster_map_idx++) {

            // T4.6.5 part 35.2: per-cluster bounds via cluster_map → meshlets.
            // Old mitigation (instance bounds for all clusters) made Stage5 HZB
            // test every cluster at instance center → thin geometry (pillars,
            // cloth) was false-occluded by closer nearby floor sampled at
            // min-filter mip. Stage 5 now checks each projected footprint.
            //
            // First-frame defense: cluster_map may be empty (built inside
            // gpuDraw.Execute which runs AFTER cull). Fall back to instance
            // bounds if globalMeshletIndex is OOB or uniform sentinel.
            var cluster_world_center = vec3<f32>(inst.bounds_center_x, inst.bounds_center_y, inst.bounds_center_z);
            var cluster_world_radius = inst.bounds_radius;
            // When the map is unavailable binding 12 holds only a placeholder.
            // Test the real geometry pair before accessing even the first row.
            var segments = 0u;
            var meshlet_idx = uniforms.total_meshlet_count;
            if (uniforms.total_meshlet_count != 0u) {
                let entry = cluster_map[cluster_map_idx];
                if (entry.instanceIndex == instance_id) {
                    meshlet_idx = entry.globalMeshletIndex;
                }
            }
            if (meshlet_idx < uniforms.total_meshlet_count) {
                let m = meshlets[meshlet_idx];
                // Reuse the header fetched for the sphere. Zero tells the scan
                // to keep the original draw if this row survives occlusion.
                if ((uniforms.packed_batch & 3u) == ORDERED_63 && m.header.w > 0u && m.header.w <= 128u) {
                    segments = (m.header.w + TRIANGLES_PER_SEGMENT - 1u) / TRIANGLES_PER_SEGMENT;
                }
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
                store_cluster_vis(write_pos, 1u, cluster_map_idx, instance_id,
                                  lod_level, uniforms.frame_index,
                                  cluster_world_center, cluster_world_radius);
                if ((uniforms.packed_batch & 3u) == ORDERED_63) {
                    cluster_visibility[write_pos * 12u + 11u] = segments;
                }
                write_pos = write_pos + 1u;
            }
        }
    }

    if (gid.x == 0u) {
        atomicStore(&cluster_visibility_counter, select(write_pos, uniforms.cluster_count, batch));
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

    let clip = uniforms.view_projection_matrix * vec4<f32>(center, 1.0);
    let rows = transpose(uniforms.view_projection_matrix);
    let rw = rows[3].xyz;
    let min_w = clip.w - radius * length(rw);
    if (!(radius > 0.0 && min_w > 1e-5)) { return; }

    // Bound the perspective divide over the sphere, keeping z and w correlated.
    let ndc = clip.xyz / clip.w;
    let extent = (radius / min_w) * vec3<f32>(
        length(rows[0].xyz - ndc.x * rw),
        length(rows[1].xyz - ndc.y * rw),
        length(rows[2].xyz - ndc.z * rw));
    let nearest = ndc.z - extent.z - 1e-5;
    if (!(nearest > 0.0 && nearest < 1.0)) { return; }

    let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    let uv_min = uv - extent.xy * 0.5;
    let uv_max = uv + extent.xy * 0.5;
    if (!(all(uv_min >= vec2<f32>(0.0)) && all(uv_max <= vec2<f32>(1.0)))) { return; }

    // Include one pixel of raster jitter. Coarser min-depth mips cannot prove
    // full coverage, so keep large footprints and test smaller ones at mip 0.
    let dims = vec2<i32>(textureDimensions(hzb_texture, 0));
    let lo = max(vec2<i32>(floor(uv_min * vec2<f32>(dims))) - vec2<i32>(1), vec2<i32>(0));
    let hi = min(vec2<i32>(ceil(uv_max * vec2<f32>(dims))) + vec2<i32>(1), dims);
    let size = hi - lo;
    if (size.x * size.y > 2048) { return; }

    let mid = min(vec2<i32>(uv * vec2<f32>(dims)), dims - vec2<i32>(1));
    if (!(textureLoad(hzb_texture, mid, 0).r < nearest)) { return; }
    for (var y = lo.y; y < hi.y; y++) {
        for (var x = lo.x; x < hi.x; x++) {
            if (!(textureLoad(hzb_texture, vec2<i32>(x, y), 0).r < nearest)) { return; }
        }
    }
    cluster_visibility[base] = 0u;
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
    let cluster_index = cluster_visibility[base + 1u];

    let has_valid_index = cluster_index != 0xFFFFFFFFu;
    let has_safe_index = cluster_index < uniforms.cluster_count;

    if (is_visible != 0u && has_valid_index && has_safe_index) {
        let write_pos = atomicAdd(&visible_counter, 1u);
        if (write_pos < uniforms.cluster_count) {
            visible_cluster_list[write_pos] = uniforms.global_cluster_base + cluster_index;
        }
    }
}

// One group owns the entire input. Each lane processes a contiguous slice,
// so the prefix of 64 counts is also the prefix in Stage 4 input order.
// The separate entry leaves the original dispatch and bindings unchanged.
// Each nonempty slice lends words 9 and 10 of its first row to the
// cluster and segment scans. Stage 4 owns word 11 of every ordered row.
// This avoids a second resource and a Workgroup array with an explicit
// ArrayStride in the pinned SPIR-V compiler.
fn stage6_offset(first: u32) -> u32 {
    return first * 12u + 9u;
}

fn stage6_id(row: u32) -> u32 {
    let base = row * 12u;
    let id = cluster_visibility[base + 1u];
    return select(0xFFFFFFFFu, id, cluster_visibility[base] != 0u && id < uniforms.cluster_count);
}

@compute @workgroup_size(64, 1, 1)
fn stage6_compact_stable(@builtin(local_invocation_index) lane: u32) {
    let total = min(atomicLoad(&cluster_visibility_counter), uniforms.cluster_count);
    let width = (total + 63u) / 64u;
    let first = lane * width;
    let limit = min(first + width, total);
    let ordered = (uniforms.packed_batch & 3u) == ORDERED_63;
    let list_capacity = max(uniforms.cluster_count, uniforms.packed_batch >> 2u);
    var count = 0u;
    var segments = 0u;
    for (var i = first; i < limit; i++) {
        if (stage6_id(i) != 0xFFFFFFFFu) {
            count++;
            if (ordered) {
                let n = cluster_visibility[i * 12u + 11u];
                // One invalid row disqualifies the whole draw. The capacity
                // is at most 1M, so even 256 invalid slice totals fit u32.
                segments = select(segments + n, list_capacity + 1u, n == 0u);
            }
        }
    }
    if (first < total) {
        let at = stage6_offset(first);
        cluster_visibility[at] = count;
        if (ordered) { cluster_visibility[at + 1u] = segments; }
    }
    storageBarrier();
    if (lane == 0u) {
        var prefix = 0u;
        var expanded = 0u;
        for (var start = 0u; start < total; start += width) {
            let at = stage6_offset(start);
            let n = cluster_visibility[at];
            cluster_visibility[at] = prefix;
            prefix += n;
            if (ordered) {
                let pieces = cluster_visibility[at + 1u];
                cluster_visibility[at + 1u] = expanded;
                expanded += pieces;
            }
        }
        atomicStore(&visible_counter, prefix);
        if (ordered) {
            // Decide before any lane scatters. Preserve the entire plain list
            // when expansion would overflow or increase submitted vertex work.
            let split = expanded <= list_capacity && expanded * 63u < prefix * 384u;
            indirect_commands[0] = select(384u, 63u, split);
            indirect_commands[1] = select(prefix, expanded, split);
        }
    }
    storageBarrier();
    if (first >= total) { return; }
    let split = ordered && indirect_commands[0] == 63u;
    var dst = cluster_visibility[stage6_offset(first) + select(0u, 1u, split)];
    for (var i = first; i < limit; i++) {
        let id = stage6_id(i);
        if (id != 0xFFFFFFFFu) {
            var pieces = 1u;
            if (split) { pieces = cluster_visibility[i * 12u + 11u]; }
            let global_id = uniforms.global_cluster_base + id;
            visible_cluster_list[dst] = global_id;
            dst++;
            // Most rows have one segment. Keep them out of the inner loop.
            if (pieces > 1u) {
                for (var segment = 1u; segment < pieces; segment++) {
                    visible_cluster_list[dst] = global_id | (segment << 24u);
                    dst++;
                }
            }
        }
    }
}

// ---- Stage 7: Build indirect commands ---------------------------------------

@compute @workgroup_size(64, 1, 1)
fn stage7_build_indirect_commands(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }

    var visible_count = atomicLoad(&visible_counter);
    if (visible_count > uniforms.cluster_count) {
        visible_count = uniforms.cluster_count;
    }

    // Ordered compaction publishes both counts together before scatter.
    if ((uniforms.packed_batch & 3u) != ORDERED_63) {
        indirect_commands[0] = 384u;
        indirect_commands[1] = visible_count;
    }
    indirect_commands[2] = 0u;              // first_vertex
    indirect_commands[3] = 0u;              // first_instance
}


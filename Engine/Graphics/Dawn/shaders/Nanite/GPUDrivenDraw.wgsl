// GPUDrivenDraw.wgsl — Dawn port of EngineTest/shaders/GPUDrivenDraw.metal.
//
// GPU-driven meshlet draw via vertex pulling + DrawIndirect. Produces GBuffer
// MRT (albedo/normal/orm/velocity) for downstream deferred lighting.
//
// Bindings (single WebGPU namespace; mirrors C++ draw_descriptor_layout_):
//   0: uniform DrawConstants          — camera matrices (vertex+fragment)
//   1: array<Meshlet, read>           — global_meshlet_buffer_
//   2: array<u32, read>               — global_meshlet_vertices_buffer_
//   3: array<u32, read>               — global_meshlet_triangles_buffer_ (u8 packed)
//   4: array<f32, read>               — global_vertex_buffer_ (packed_float3, 12B/vertex)
//   5: array<u32, read>               — visible_cluster_list (from culling)

//   7: array<InstanceData, read>      — global_instance_data_buffer_
//   8: array<u32, read>               — global_element_buffer_ (VertexElement packed)
//   9: array<u32, read>               — global_material_data_buffer_ (MaterialData packed)
//  10: texture_2d_array<f32>          — albedo_texture_array_
//  11: texture_2d_array<f32>          — normal_texture_array_
//  12: texture_2d_array<f32>          — orm_texture_array_
//  13: sampler                        — texture_sampler_

// Matches C++ DrawConstants (368 bytes). prev_view_matrix at offset 208 is
// 16-aligned naturally (208 / 16 = 13). padding2 declared as 3 individual
// u32s to avoid WGSL vec3<u32> 16-byte alignment pushing the field to 352.
// jitter (vec2, 8 bytes) + pad3 (2×u32) appended for TAA → 368 bytes total.
struct DrawConstants {
    view_matrix: mat4x4<f32>,
    proj_matrix: mat4x4<f32>,
    world_matrix: mat4x4<f32>,
    view_width: u32,
    view_height: u32,
    meshlet_count: u32,
    padding: u32,
    prev_view_matrix: mat4x4<f32>,
    prev_proj_matrix: mat4x4<f32>,
    has_prev_frame: u32,
    debug_mode: u32,   // 0=off, 1=meshlet_id, 2=triangle_id, 3=mesh_id
    pad2_1: u32,
    pad2_2: u32,
    jitter: vec2<f32>,      // TAA sub-pixel jitter (current frame)
    prev_jitter: vec2<f32>, // previous frame's jitter — velocity must carry
                            // jitter on BOTH sides or TAA's reprojection is
                            // off by (currJitter - prevJitter) pixels.
};

// Matches C++ RHIMeshlet (64 bytes). See GlobalSDFVoxelization.wgsl.
struct Meshlet {
    header: vec4<u32>,   // vertex_offset, triangle_offset, vertex_count, triangle_count
    cone0: vec4<f32>,
    cone1: vec4<f32>,
    cone2: vec4<f32>,
};


// Matches C++ InstanceData (192 bytes).
// CRITICAL: simd::float3 in C++ has sizeof == 16 (16-byte alignment), so
// bounds_center occupies offsets 160-175 with 4 bytes of trailing padding.
// bounds_radius is at offset 176, NOT 172.
struct InstanceData {
    world_matrix: mat4x4<f32>,
    inverse_world_matrix: mat4x4<f32>,
    meta0: vec4<u32>,   // geometry_id, material_id, cluster_start, cluster_count
    meta1: vec4<u32>,   // cluster_map_base, _pad0, _pad1, _pad2
    bounds_center_x: f32,    // offset 160
    bounds_center_y: f32,    // offset 164
    bounds_center_z: f32,    // offset 168
    _pad_after_center: u32,  // offset 172
    bounds_radius: f32,      // offset 176
    _pad_br0: u32,           // offset 180
    _pad_br1: u32,           // offset 184
    _pad_br2: u32,           // offset 188
};

@group(0) @binding(0) var<uniform> uniforms: DrawConstants;
@group(0) @binding(1) var<storage, read> meshlets: array<Meshlet>;
@group(0) @binding(2) var<storage, read> meshlet_vertices: array<u32>;
@group(0) @binding(3) var<storage, read> meshlet_triangles: array<u32>;
@group(0) @binding(4) var<storage, read> positions: array<f32>;
@group(0) @binding(5) var<storage, read> compact_cluster_ids: array<u32>;
@group(0) @binding(7) var<storage, read> instance_data: array<InstanceData>;
@group(0) @binding(8) var<storage, read> elements: array<u32>;
@group(0) @binding(9) var<storage, read> material_data: array<u32>;
@group(0) @binding(10) var albedo_textures: texture_2d_array<f32>;
@group(0) @binding(11) var normal_textures: texture_2d_array<f32>;
@group(0) @binding(12) var orm_textures: texture_2d_array<f32>;
@group(0) @binding(13) var texture_sampler: sampler;

// ---- Per-vertex element access (24 bytes = 6 u32s per VertexElement) --------

struct VertexElement {
    color_t_sign: u32,
    normal: u32,
    tangent: u32,
    uv: vec2<f32>,
};

fn load_vertex_element(idx: u32) -> VertexElement {
    let base = idx * 6u;
    var e: VertexElement;
    e.color_t_sign = elements[base + 0u];
    e.normal = elements[base + 1u];
    e.tangent = elements[base + 2u];
    // base + 3u is padding.
    e.uv = vec2<f32>(
        bitcast<f32>(elements[base + 4u]),
        bitcast<f32>(elements[base + 5u]),
    );
    return e;
}

// ---- Per-material access (48 bytes = 12 u32s per MaterialData) --------------

struct MaterialInfo {
    albedo_texture_idx: u32,
    normal_texture_idx: u32,
    orm_texture_idx: u32,
    albedo_tint: vec3<f32>,
    metallic_factor: f32,
    roughness_factor: f32,
    normal_scale: f32,
    uv_scale: vec2<f32>,
    flags: u32,
};

fn load_material(idx: u32) -> MaterialInfo {
    let base = idx * 12u;
    var m: MaterialInfo;
    m.albedo_texture_idx = material_data[base + 0u];
    m.normal_texture_idx = material_data[base + 1u];
    m.orm_texture_idx = material_data[base + 2u];
    m.albedo_tint = vec3<f32>(
        bitcast<f32>(material_data[base + 3u]),
        bitcast<f32>(material_data[base + 4u]),
        bitcast<f32>(material_data[base + 5u]),
    );
    m.metallic_factor = bitcast<f32>(material_data[base + 6u]);
    m.roughness_factor = bitcast<f32>(material_data[base + 7u]);
    m.normal_scale = bitcast<f32>(material_data[base + 8u]);
    m.uv_scale = vec2<f32>(
        bitcast<f32>(material_data[base + 9u]),
        bitcast<f32>(material_data[base + 10u]),
    );
    m.flags = material_data[base + 11u];
    return m;
}

// ---- Helpers ----------------------------------------------------------------

// Unpacks a 2-component normal/tangent stored as 2x u16 packed into a u32.
// High 16 bits = x, low 16 bits = y. Decoder must use 32767.5 (i.e. 2/65535),
// NOT 32767 — asset encodes n=+1 as u16=65535, so /32767.0 yields 1.00003,
// d>1.0 fallback fires, and the actual normal gets replaced with +Z. That
// silently turned Sponza's +Y floor normal into +Z, which against the
// (-0.549, 0.768, -0.329) sun L gave NdotL<0 on the TOP and NdotL>0 on the
// FLIPPED back face — the "direct light on floor's back" symptom.
// Mirrors ForwardPBR.wgsl::unpackNormal. Z sign comes from color_t_sign's
// high byte (bit 1, mask 0x02u).
fn unpack_normal(packed: u32, color_t_sign: u32) -> vec3<f32> {
    let hi = f32((packed >> 16u) & 0xFFFFu);
    let lo = f32(packed & 0xFFFFu);
    let inv = 2.0 / 65535.0;
    var f = vec2<f32>(hi * inv - 1.0, lo * inv - 1.0);
    let d = dot(f, f);
    if (d > 1.0) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    let z = sqrt(max(0.0, 1.0 - d));
    let signs = (color_t_sign >> 24u) & 0xFFu;
    let nSign = f32(signs & 0x02u) - 1.0;
    return vec3<f32>(f.x, f.y, z * nSign);
}

// Qualified generated unit tangents can quantize just outside the XY disk.
// Preserve their in-plane direction instead of inventing an unrelated +Z axis.
fn unpack_tangent(packed: u32, color_t_sign: u32) -> vec3<f32> {
    let f = vec2<f32>(f32(packed >> 16u), f32(packed & 65535u)) * (2.0 / 65535.0) - vec2<f32>(1.0);
    if (dot(f, f) > 1.0) { return normalize(vec3<f32>(f, 0.0)); }
    return unpack_normal(packed, color_t_sign >> 1u);
}

// Vertex shader output. Interpolated across the triangle.
struct VSOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) bitangent: vec3<f32>,
    @location(4) @interpolate(flat) material_id: u32,
    @location(5) @interpolate(flat) meshlet_id: u32,
    @location(6) @interpolate(flat) triangle_id: u32,
    @location(7) @interpolate(flat) mesh_id: u32,
    @location(8) current_clip: vec4<f32>,
    @location(9) previous_clip: vec4<f32>,
    // Object-space normal captured BEFORE `normal_matrix * normal` (debug mode 5).
    // Lets us A/B world vs object normal to localize tilted-normal bugs:
    //   mode 4 world normal tilted + mode 5 object normal green (0,1,0)
    //     → source data fine, InstanceData.world_matrix isn't identity.
    //   mode 5 also tilted → source vertex data or vertex pull is wrong.
    @location(10) object_normal: vec3<f32>,
    // World-space position for derivative-based geometric-normal orientation
    // in the fragment shader (stable per-triangle, view-angle independent).
    @location(11) world_pos: vec3<f32>,
};

// Hash u32 → vec3 color for debug visualization. Uses the PCG-style hash
// from MeshletDebug in the Metal port; output in [0,1]^3.
fn hash_id_to_color(id: u32) -> vec3<f32> {
    var h = id * 2654435761u;
    h = h ^ (h >> 16u);
    h = h * 0x85ebca6bu;
    h = h ^ (h >> 13u);
    h = h * 0xc2b2ae35u;
    h = h ^ (h >> 16u);
    return vec3<f32>(
        f32(h & 0xFFu) / 255.0,
        f32((h >> 8u) & 0xFFu) / 255.0,
        f32((h >> 16u) & 0xFFu) / 255.0,
    );
}

// ---- Vertex shader ----------------------------------------------------------

@vertex
fn gpu_driven_vertex_shader(
    @builtin(vertex_index) vertex_id: u32,
    @builtin(instance_index) instance_id: u32,
) -> VSOutput {
    var out: VSOutput;

    // Step 1: visible cluster index → (instance_index, global_meshlet_index) pair.
    let instance_index = compact_cluster_ids[instance_id * 2u + 0u];
    let global_meshlet_index = compact_cluster_ids[instance_id * 2u + 1u];

    let inst = instance_data[instance_index];
    let material_id = select(inst.meta0.y, 0u, inst.meta0.y == 0xFFFFFFFFu);
    let meshlet = meshlets[global_meshlet_index];

    let triangle_count = meshlet.header.w;

    // Step 3: vertex pulling. Meshlet has 128 triangles max → 384 verts.
    let actual_vertex_count = triangle_count * 3u;
    if (vertex_id >= actual_vertex_count) {
        // Degenerate padding vertex — clip to NaN-ish position.
        out.position = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        out.uv = vec2<f32>(0.0);
        out.normal = vec3<f32>(0.0, 0.0, 1.0);
        out.tangent = vec3<f32>(1.0, 0.0, 0.0);
        out.bitangent = vec3<f32>(0.0, 1.0, 0.0);
        out.material_id = material_id;
        out.meshlet_id = global_meshlet_index;
        out.triangle_id = 0u;
        out.mesh_id = instance_index;
        out.current_clip = out.position;
        out.previous_clip = out.position;
        out.object_normal = vec3<f32>(0.0, 1.0, 0.0);
        return out;
    }

    // Local vertex index from packed u8 array.
    let tri_offset = meshlet.header.y;
    let base_byte = tri_offset + vertex_id;
    let word_idx = base_byte / 4u;
    let byte_shift = (base_byte % 4u) * 8u;
    let local_vertex_idx = (meshlet_triangles[word_idx] >> byte_shift) & 0xFFu;

    let vert_offset = meshlet.header.x;
    let vert_idx = meshlet_vertices[vert_offset + local_vertex_idx];

    // Step 4: pull position + element.
    let pos = vec3<f32>(
        positions[vert_idx * 3u],
        positions[vert_idx * 3u + 1u],
        positions[vert_idx * 3u + 2u],
    );
    let element = load_vertex_element(vert_idx);

    let normal = unpack_normal(element.normal, element.color_t_sign);
    let tangent = unpack_tangent(element.tangent, element.color_t_sign);

    // Tangent sign stored in high byte of color_t_sign (0xFF = negative).
    let tangent_sign = select(1.0, -1.0,
        (element.color_t_sign & 0x01000000u) != 0u);

    // Flip V to match WebGPU texture coordinate convention (same as Metal port).
    let uv = vec2<f32>(element.uv.x, 1.0 - element.uv.y);

    // Step 5: transforms.
    let world_pos = inst.world_matrix * vec4<f32>(pos, 1.0);
    let view_pos = uniforms.view_matrix * world_pos;
    out.position = uniforms.proj_matrix * view_pos;

    // TAA jitter: sub-pixel offset in clip space (only current frame;
    // previous frame used its own jitter, compensated by velocity reprojection).
    out.position = vec4<f32>(
        out.position.xy + uniforms.jitter * out.position.w,
        out.position.zw);

    // Velocity: current vs previous clip position. Both sides carry their
    // own frame's jitter so the motion vector lands exactly where the
    // history was rendered (TAA resolves historyUV = currUV - velocity).
    out.current_clip = out.position;   // already jittered above
    if (uniforms.has_prev_frame != 0u) {
        let prevClip = uniforms.prev_proj_matrix *
                       (uniforms.prev_view_matrix * world_pos);
        out.previous_clip = vec4<f32>(
            prevClip.xy + uniforms.prev_jitter * prevClip.w, prevClip.zw);
    } else {
        out.previous_clip = out.current_clip;
    }
    out.world_pos = world_pos.xyz;

    // Build 3x3 for normal/tangent transform (upper-left of world_matrix).
    var normal_matrix: mat3x3<f32>;
    normal_matrix[0] = inst.world_matrix[0].xyz;
    normal_matrix[1] = inst.world_matrix[1].xyz;
    normal_matrix[2] = inst.world_matrix[2].xyz;

    // Capture object-space normal BEFORE the world_matrix multiply. Debug
    // mode 5 visualizes this; comparing against mode 4 (world) tells us
    // whether a tilted normal comes from source data or from world_matrix.
    out.object_normal = normal;

    var world_normal = normalize(normal_matrix * normal);
    var world_tangent = normalize(normal_matrix * tangent);

    // Gram-Schmidt orthogonalize; rebuild frame if near-parallel.
    if (abs(dot(world_tangent, world_normal)) > 0.999) {
        let up = select(vec3<f32>(0.0, 1.0, 0.0),
                        vec3<f32>(1.0, 0.0, 0.0),
                        abs(world_normal.y) < 0.999);
        world_tangent = normalize(cross(up, world_normal));
    } else {
        world_tangent = normalize(world_tangent -
                                  dot(world_tangent, world_normal) * world_normal);
    }
    let world_bitangent = cross(world_normal, world_tangent) * tangent_sign;

    out.uv = uv;
    out.normal = world_normal;
    out.tangent = world_tangent;
    out.bitangent = world_bitangent;
    out.material_id = material_id;
    out.meshlet_id = global_meshlet_index;
    out.triangle_id = vertex_id / 3u;
    out.mesh_id = instance_index;
    return out;
}

// ---- Fragment shader --------------------------------------------------------

struct FSOutput {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) orm: vec4<f32>,
    @location(3) velocity: vec2<f32>,
};

@fragment
fn gpu_driven_fragment_shader(in: VSOutput, @builtin(front_facing) is_front: bool) -> FSOutput {
    var out: FSOutput;
    // Evaluate derivatives before the material sentinel can return: Tint
    // requires derivative operations in uniform control flow.
    let geomN = normalize(cross(dpdy(in.world_pos), dpdx(in.world_pos)));

    // Error sentinel: bright magenta. Visible against any valid scene color
    // so we can spot missing material data immediately.
    if (in.material_id == 0xFFFFFFFFu) {
        out.albedo    = vec4<f32>(1.0, 0.0, 1.0, 1.0); // MAGENTA = no material
        out.normal    = vec4<f32>(in.normal * 0.5 + 0.5, 1.0);
        out.orm       = vec4<f32>(1.0, 0.5, 0.0, 1.0);
        out.velocity  = vec2<f32>(0.0);
        return out;
    }

    // Double-sided normal orientation — winding-independent.
    // CullMode::None renders both sides and meshlet winding varies, so
    // front_facing is not a reliable orientation signal. Instead, flip N to
    // face the camera: in view space a visible surface's shading normal must
    // have positive Z (toward the viewer at the origin looking down -Z).
    // Replaces the old `if (!is_front) { N = -N; }`.
    // Double-sided normal orientation — derivative-based geometric normal.
    // geomN from screen-space position derivatives is constant across each
    // triangle, so the flip decision is stable. NOTE the cross order: in a
    // y-down framebuffer cross(dpdx, dpdy) points AWAY from the viewer —
    // swapping to cross(dpdy, dpdx) makes geomN face the camera so N aligns
    // with the VISIBLE side.
    var N = normalize(in.normal);
    if (dot(N, geomN) < 0.0) { N = -N; }
    let T = normalize(in.tangent);
    let frame_sign = select(-1.0, 1.0, dot(cross(normalize(in.normal), T), in.bitangent) >= 0.0);
    let B = normalize(cross(N, T)) * frame_sign;

    let mat = load_material(in.material_id);
    let scaled_uv = fract(in.uv * mat.uv_scale);

    let albedo_array_size = textureNumLayers(albedo_textures);
    let normal_array_size = textureNumLayers(normal_textures);
    let orm_array_size    = textureNumLayers(orm_textures);

    // === Albedo ===
    var albedo_sample = vec4<f32>(1.0);
    if (mat.albedo_texture_idx != 0xFFFFFFFFu &&
        mat.albedo_texture_idx < albedo_array_size) {
        albedo_sample = textureSampleLevel(albedo_textures, texture_sampler,
                                           scaled_uv, mat.albedo_texture_idx, 0.0);
    } else {
        // Bad idx → RED so we can tell albedo binding is broken vs texture issue.
        albedo_sample = vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }

    let base_color = albedo_sample.rgb * mat.albedo_tint;
    out.albedo = vec4<f32>(base_color, 1.0);

    // === Normal (tangent-space → world) ===
    // N already includes the back-face flip; tangent_normal is applied in the
    // (potentially flipped) TBN basis so normal-mapped back-faces stay
    // consistent with the flipped geometric normal.
    var world_normal = N;
    if (mat.normal_texture_idx != 0xFFFFFFFFu &&
        mat.normal_texture_idx < normal_array_size) {
        let normal_sample = textureSampleLevel(normal_textures, texture_sampler,
                                               scaled_uv, mat.normal_texture_idx, 0.0).rgb;
        if (length(normal_sample) > 0.1) {
            let tangent_normal = normal_sample * 2.0 - 1.0;
            var tbn: mat3x3<f32>;
            tbn[0] = T;
            tbn[1] = B;
            tbn[2] = N;
            world_normal = normalize(tbn * tangent_normal);
        }
    }
    // Bit 2 enables cutout only on explicitly tagged albedos.
    if ((mat.flags & 4u) != 0u && albedo_sample.a < 0.5) { discard; }
    // Bit 1 tags opaque albedo alpha as 1 - emission weight.
    let non_emissive = select(1.0, albedo_sample.a, (mat.flags & 2u) != 0u);
    out.normal = vec4<f32>(world_normal * 0.5 + 0.5, non_emissive);

    // === ORM ===
    var occlusion = 1.0;
    var roughness = max(mat.roughness_factor, 0.04);
    var metallic  = mat.metallic_factor;
    if (mat.orm_texture_idx != 0xFFFFFFFFu &&
        mat.orm_texture_idx < orm_array_size) {
        let orm_sample = textureSampleLevel(orm_textures, texture_sampler,
                                            scaled_uv, mat.orm_texture_idx, 0.0);
        occlusion = orm_sample.r;
        roughness = orm_sample.g;
        metallic  = orm_sample.b;
    }
    // MaterialData.flags bits[8:16) carry transmission as UNorm8.  Keep the
    // same ORM.a contract as Vulkan/Metal for deferred transport.
    let transmission = f32((mat.flags >> 8u) & 0xFFu) / 255.0;
    out.orm = vec4<f32>(occlusion, roughness, metallic, transmission);

    // === Velocity ===
    if (uniforms.has_prev_frame != 0u) {
        let current_ndc  = in.current_clip.xy / in.current_clip.w;
        let previous_ndc = in.previous_clip.xy / in.previous_clip.w;
        // Full NDC delta — TAA.comp applies its own *0.5 for NDC→UV. The
        // previous *0.5 here halved the reprojection distance (residual
        // ±0.5px/frame error → visible crawl the neighborhood clamp could
        // not fully reject).
        out.velocity = current_ndc - previous_ndc;
    } else {
        out.velocity = vec2<f32>(0.0);
    }

    // === Debug visualization override ===
    // Replaces albedo with a hashed color based on the selected ID source.
    // Normal/ORM are forced neutral so deferred lighting applies a flat shade
    // without washing out the per-id colors.
    if (uniforms.debug_mode != 0u) {
        if (uniforms.debug_mode == 4u) {
            // Visualize the geometric world-space normal (post back-face flip,
            // PRE normal-map). Normal-map perturbation would mask the underlying
            // surface direction — we want to see whether the mesh's stored
            // normal points the way we expect, not whether the texture tilts it.
            // Floor with correct +Y normal → green; flipped -Y → purple;
            // +X → red; -X → cyan-blue; +Z → blue; -Z → orange.
            // Use Mode 7 (MeshletNoIBL) for cleanest read: deferred there
            // outputs `albedo * occlusion`, so the color reaches screen
            // largely unmultipled by lighting.
            out.albedo = vec4<f32>(N * 0.5 + 0.5, 1.0);
            out.normal = vec4<f32>(0.5, 0.5, 1.0, 1.0);  // neutral, deferred-light flat
            out.orm = vec4<f32>(1.0, 1.0, 0.0, 1.0);     // full AO, smooth, non-metal
        } else if (uniforms.debug_mode == 5u) {
            // Visualize the OBJECT-SPACE normal — raw unpacked source normal
            // BEFORE `normal_matrix * normal`. Mode 4 vs mode 5 isolates
            // tilted-normal bugs:
            //   - mode 4 tilted, mode 5 green (0,1,0) → world_matrix isn't
            //     identity. Check InstanceData.world_matrix and the upstream
            //     transform::init_info.rotation (must be {0,0,0,1} identity
            //     quaternion, NOT {0,0,0,0} which silently NaN-rotates).
            //   - mode 5 also tilted → source vertex data or vertex-pull is
            //     reading the wrong element index. Check meshlet_vertices +
            //     meshlet_triangles indirection and the 24-byte VertexElement
            //     repacking in GPUDrivenDrawPipeline.cpp.
            // For static Sponza meshes (identity world), object == world, so
            // modes 4 and 5 should look IDENTICAL. Any divergence is a bug.
            let obj_n = normalize(in.object_normal);
            out.albedo = vec4<f32>(obj_n * 0.5 + 0.5, 1.0);
            out.normal = vec4<f32>(0.5, 0.5, 1.0, 1.0);  // neutral, deferred-light flat
            out.orm = vec4<f32>(1.0, 1.0, 0.0, 1.0);     // full AO, smooth, non-metal
        } else {
            // mode 1 → meshlet_id, mode 2 → triangle_id, mode 3 → mesh_id
            let id = select(in.meshlet_id,
                            select(in.triangle_id, in.mesh_id, uniforms.debug_mode == 3u),
                            uniforms.debug_mode != 1u);
            out.albedo = vec4<f32>(hash_id_to_color(id), 1.0);
            out.normal = vec4<f32>(0.5, 0.5, 1.0, 1.0);  // neutral, lit flat
            out.orm = vec4<f32>(1.0, 0.9, 0.0, 1.0);     // full AO, high roughness, non-metal
        }
    }

    return out;
}

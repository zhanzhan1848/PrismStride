// CardCapture.metal — T8.12 card-view capture (Metal port of the Vulkan
// Nanite/CardCapture.vert/.frag pair; T8.13 Vulkan↔Metal sync item 8).
//
// Draws scene geometry from one Surface Cache card's orthographic view into
// the card's atlas pages (MRT: albedo / oct-normal / axis-depth).
//
// Geometry decode is semantically identical to the Vulkan GBuffer path:
// visible-cluster list (binding 5, CPU-built per face) → instance/meshlet pair →
// meshlet / instance / material. Deltas vs the main-camera shaders:
//   - binding 0 is a card Params UBO (ortho view/proj + card frame);
//   - VS outputs world_pos so the PS can emit the card-axis depth
//     (worldToCardUV semantics: dot(local, fwd), positive into the view);
//   - cull nothing (cloth/thin geometry must capture from both windings —
//     CullMode::None is set on the shared C++ pipeline).
//
// Metal adaptation notes (behavior-neutral):
//   - One file, two named entries: card_capture_vertex / card_capture_
//     fragment. MSL libraries cannot host two functions named "main", and
//     the RHI resolves functions by name from the compiled source
//     (MetalShader::Initialize → newFunction).
//   - gl_VertexIndex / gl_InstanceIndex → [[vertex_id]] / [[instance_id]]
//     (DrawIndirect instanceCount = visible-cluster count works identically).
//   - Binding slots follow the shared C++ layout verbatim: buffers 0-9
//     (binding index = Metal slot), albedo array [[texture(10)]],
//     sampler [[sampler(11)]], MRT0/1/2 = rgba8 / rg16f / r32f.
//
// Dispatched by GPUDrivenDrawPipeline::ExecuteCardCapturePass — RT formats,
// viewport, and atlas addressing all come from the shared C++ path.

#include <metal_stdlib>
using namespace metal;

// Matches CardCaptureParamsCB (176 bytes): view, proj, center, fwd, misc.
struct CardParams {
    float4x4 view;     // card ortho view (world → card view space)
    float4x4 proj;     // card ortho projection
    float4   center;   // card center, xyz
    float4   fwd;      // card forward axis, xyz (unit, sign folded per dir)
    float4   misc;     // x = depth_near, y = depth_far
};

// Matches RHIMeshlet and the Vulkan Meshlet struct (64 bytes).
struct CardMeshlet {
    uint4  header;   // x=vertex_offset, y=triangle_offset, z=vert_count, w=tri_count
    float4 cone0;
    float4 cone1;
    float4 cone2;
};

// Matches the Vulkan InstanceData struct (192 bytes): the C++ math::v3
// bounds_center (12B + 4B pad) is carried as an float4, and the radius
// + 12B pad as a second float4 — byte-identical.
struct CardInstanceData {
    float4x4 world_matrix;            //   0
    float4x4 inverse_world_matrix;    //  64
    uint4    meta0;                   // 128
    uint4    meta1;                   // 144
    float4   bounds_center_pad;       // 160: xyz = bounds center
    float4   bounds_radius_pad;       // 176: x = bounds radius
};

struct CardCaptureVSOut {
    float4 position      [[position]];
    float2 uv            [[user(locn0)]];
    float3 normal        [[user(locn1)]];
    uint   material_id   [[user(locn2), flat]];
    float3 world_pos     [[user(locn3)]];
};

// Packed 16-bit xy + sign byte — identical decode to PipelineDraw/.CardCapture.vert.
static float3 cardUnpackNormal(uint packed, uint color_t_sign) {
    float hi = float((packed >> 16u) & 0xFFFFu);
    float lo = float(packed & 0xFFFFu);
    float inv = 2.0f / 65535.0f;
    float2 f = float2(hi * inv - 1.0f, lo * inv - 1.0f);
    float d = dot(f, f);
    if (d > 1.0f) return float3(0.0f, 0.0f, 1.0f);
    float z = sqrt(max(0.0f, 1.0f - d));
    uint signs = (color_t_sign >> 24u) & 0xFFu;
    float nSign = float(signs & 0x02u) - 1.0f;
    return float3(f.x, f.y, z * nSign);
}

vertex CardCaptureVSOut card_capture_vertex(
    uint vid [[vertex_id]],
    uint instance_id [[instance_id]],

    constant CardParams&         cb   [[buffer(0)]],
    device const CardMeshlet*    mls  [[buffer(1)]],
    device const uint*           mvs  [[buffer(2)]],
    device const uchar*          mts  [[buffer(3)]], // byte-packed local indices
    device const float*          pos  [[buffer(4)]],
    device const uint*           cids [[buffer(5)]],
    device const CardInstanceData* insts [[buffer(7)]],
    device const uint*           elems [[buffer(8)]])
{
    CardCaptureVSOut OUT;

    uint instance_index = cids[instance_id * 2u + 0u];
    uint global_meshlet_index = cids[instance_id * 2u + 1u];

    CardInstanceData inst = insts[instance_index];
    uint material_id = (inst.meta0.y == 0xFFFFFFFFu) ? 0u : inst.meta0.y;
    CardMeshlet meshlet = mls[global_meshlet_index];

    uint triangle_count = meshlet.header.w;
    uint actual_vertex_count = triangle_count * 3u;

    if (vid >= actual_vertex_count) {
        OUT.uv = float2(0.0f);
        OUT.normal = float3(0.0f, 1.0f, 0.0f);
        OUT.material_id = material_id;
        OUT.world_pos = float3(0.0f);
        OUT.position = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return OUT;
    }

    uint tri_offset = meshlet.header.y;
    uint local_vertex_idx = mts[tri_offset + vid];
    uint vert_offset = meshlet.header.x;
    uint vert_idx = mvs[vert_offset + local_vertex_idx];

    float3 p = float3(
        pos[vert_idx * 3u + 0u],
        pos[vert_idx * 3u + 1u],
        pos[vert_idx * 3u + 2u]);

    uint elem_base = vert_idx * 6u;
    uint color_t_sign = elems[elem_base + 0u];
    uint packed_normal = elems[elem_base + 1u];
    float2 uv = float2(as_type<float>(elems[elem_base + 4u]),
                       as_type<float>(elems[elem_base + 5u]));

    float3 normal = cardUnpackNormal(packed_normal, color_t_sign);

    float4 world_pos = inst.world_matrix * float4(p, 1.0f);
    // Upper 3×3 (uniform-scale model matrices — same recipe as the GLSL port).
    float3x3 normal_matrix = float3x3(
        inst.world_matrix[0].xyz,
        inst.world_matrix[1].xyz,
        inst.world_matrix[2].xyz);
    float3 world_normal = normalize(normal_matrix * normal);

    uv.y = 1.0f - uv.y;
    OUT.uv = uv;
    OUT.normal = world_normal;
    OUT.material_id = material_id;
    OUT.world_pos = world_pos.xyz;

    OUT.position = cb.proj * (cb.view * world_pos);
    return OUT;
}

// Material SSBO entry stride: 12 uints (48 B) — albedo idx at 0, orm at 2, tint at 3..5,
// metallic at 6, uv_scale at 9..10, flags at 11.
struct CardMaterialInfo {
    uint   albedo_texture_idx;
    float3 albedo_tint;
    float2 uv_scale;
    uint   flags;
};

static CardMaterialInfo cardLoadMaterial(device const uint* mats, uint idx) {
    uint base = idx * 12u;
    CardMaterialInfo m;
    m.albedo_texture_idx = mats[base + 0u];
    m.albedo_tint = float3(
        as_type<float>(mats[base + 3u]),
        as_type<float>(mats[base + 4u]),
        as_type<float>(mats[base + 5u]));
    m.uv_scale = float2(as_type<float>(mats[base + 9u]),
                        as_type<float>(mats[base + 10u]));
    m.flags = mats[base + 11u];
    return m;
}

// SMAT v1 material emission / alpha-cutoff helpers (mirrors WorldSurfaceMaterial.glsl).
static inline uint cardSurfaceRecord(device const uint* words, uint n, uint id) {
    if (n < 4u || words[n - 4u] != 0x534d4154u || words[n - 3u] != 1u || id >= words[n - 2u]) return 0u;
    uint index = words[n - 1u] + 12u * id;
    return index + 12u <= n - 4u && (words[index] & 1u) != 0u ? index : 0u;
}
static inline float4 cardSurfaceTexel(device const uint* words, uint offset, int2 pixel, int2 size) {
    int2 p = ((pixel % size) + size) % size;
    float4 c = unpack_unorm4x8_to_float(words[offset + uint(p.y * size.x + p.x)]);
    c.rgb = select(c.rgb / 12.92f, pow((c.rgb + 0.055f) / 1.055f, float3(2.4f)), c.rgb > float3(0.04045f));
    return c;
}
static inline float4 cardSurfaceTexture(device const uint* words, uint field, float2 uv) {
    uint offset = words[field];
    int2 size = int2(int(words[field + 1u]), int(words[field + 2u]));
    if (size.x == 0 || size.y == 0) return float4(1.0f);
    float2 pixel = fract(uv) * float2(size) - 0.5f;
    int2 p = int2(floor(pixel));
    float2 w = fract(pixel);
    return mix(mix(cardSurfaceTexel(words, offset, p, size),
                   cardSurfaceTexel(words, offset, p + int2(1, 0), size), w.x),
               mix(cardSurfaceTexel(words, offset, p + int2(0, 1), size),
                   cardSurfaceTexel(words, offset, p + int2(1, 1), size), w.x), w.y);
}
static inline bool cardSurfaceCovered(device const uint* words, uint record, float2 uv) {
    return record == 0u || (words[record] & 2u) == 0u ||
        as_type<float>(words[record + 4u]) * cardSurfaceTexture(words, record + 9u, uv).a >=
        as_type<float>(words[record + 5u]);
}
static inline float3 cardSurfaceEmission(device const uint* words, uint record, float2 uv, bool front) {
    if (record == 0u || (!front && (words[record] & 4u) == 0u)) return float3(0.0f);
    float3 factor = float3(as_type<float>(words[record + 1u]),
                           as_type<float>(words[record + 2u]),
                           as_type<float>(words[record + 3u]));
    return factor * cardSurfaceTexture(words, record + 6u, uv).rgb;
}

// bit7 validity, bits[3:7) transmission UNorm4, bits[0:3) thickness UNorm3
// reserved for the next Surface Cache transport phase.
static uint cardEncodeTransportAlpha(uint flags) {
    uint transmission8 = (flags >> 8u) & 0xFFu;
    uint transmission4 = (transmission8 + 8u) / 17u;
    uint thickness8 = (flags >> 16u) & 0xFFu;
    uint thickness3 = (thickness8 + 18u) / 36u;
    return 0x80u | (transmission4 << 3u) | thickness3;
}

static float2 cardOctEncode(float3 n) {
    float l1norm = abs(n.x) + abs(n.y) + abs(n.z);
    float2 result = n.xy / l1norm;
    if (n.z < 0.0f) {
        result = (1.0f - abs(result.yx)) * select(float2(-1.0f), float2(1.0f), result.xy >= float2(0.0f));
    }
    return result * 0.5f + 0.5f;
}

struct CardCapturePSOut {
    float4 albedo     [[color(0)]];   // rgba8  = base_color, alpha transport/validity
    float4 normal     [[color(1)]];   // rg16f  = oct-encoded world normal
    float  axis_depth [[color(2)]];   // r32f   = dot(world_pos - center, fwd)
};

struct CardCaptureSurfacePSOut {
    float4 albedo     [[color(0)]];
    float4 normal     [[color(1)]];
    float  axis_depth [[color(2)]];
    float4 emission   [[color(3)]];   // rgba16f = linear surface Le
};

static inline CardCapturePSOut cardCaptureCommon(
    CardCaptureVSOut IN,
    constant CardParams& cb,
    device const uint* mats,
    texture2d_array<float> albedo_textures,
    sampler texture_sampler,
    texture2d_array<float> orm_textures,
    thread float2& out_scaled_uv)
{
    CardMaterialInfo mat = cardLoadMaterial(mats, IN.material_id);
    if (!all(isfinite(mat.albedo_tint)) || !all(isfinite(mat.uv_scale)) ||
        any(mat.albedo_tint < float3(0.0f))) discard_fragment();
    float2 scaled_uv = fract(IN.uv * mat.uv_scale);
    out_scaled_uv = scaled_uv;

    float4 albedo_sample = float4(1.0f);
    const uint layers = albedo_textures.get_array_size();
    if (mat.albedo_texture_idx != 0xFFFFFFFFu) {
        if (mat.albedo_texture_idx >= layers) discard_fragment();
        albedo_sample = albedo_textures.sample(texture_sampler, scaled_uv, mat.albedo_texture_idx);
    }
    float3 base_color = albedo_sample.rgb * mat.albedo_tint;
    if (cb.misc.w > 0.5f) {
        uint base = IN.material_id * 12u;
        uint ormLayer = mats[base + 2u];
        float metallic = as_type<float>(mats[base + 6u]);
        if (ormLayer < orm_textures.get_array_size()) {
            metallic = orm_textures.sample(texture_sampler, scaled_uv, ormLayer, level(0.0f)).b;
        }
        if (!isfinite(metallic)) discard_fragment();
        base_color *= 1.0f - clamp(metallic, 0.0f, 1.0f);
    }

    const float axis_depth = dot(IN.world_pos - cb.center.xyz, cb.fwd.xyz);
    if (!all(isfinite(base_color)) || !all(isfinite(IN.normal)) ||
        dot(IN.normal, IN.normal) < 1e-8f || !isfinite(axis_depth) || axis_depth < 0.0f)
        discard_fragment();

    float3 N = normalize(IN.normal);
    if (dot(N, cb.fwd.xyz) > 0.0f) N = -N;

    CardCapturePSOut OUT;
    OUT.albedo = float4(base_color, float(cardEncodeTransportAlpha(mat.flags)) / 255.0f);
    OUT.normal = float4(cardOctEncode(N), 0.0f, 1.0f);
    OUT.axis_depth = axis_depth;
    return OUT;
}

fragment CardCapturePSOut card_capture_fragment(
    CardCaptureVSOut IN              [[stage_in]],
    bool front_facing                [[front_facing]],

    constant CardParams& cb          [[buffer(0)]],
    device const uint* mats          [[buffer(9)]],
    texture2d_array<float> albedo_textures [[texture(10)]],
    sampler texture_sampler          [[sampler(11)]],
    texture2d_array<float> orm_textures    [[texture(12)]])
{
    (void)front_facing;
    float2 scaled_uv;
    return cardCaptureCommon(IN, cb, mats, albedo_textures, texture_sampler, orm_textures, scaled_uv);
}

fragment CardCaptureSurfacePSOut card_capture_surface_fragment(
    CardCaptureVSOut IN              [[stage_in]],
    bool front_facing                [[front_facing]],

    constant CardParams& cb          [[buffer(0)]],
    device const uint* mats          [[buffer(9)]],
    texture2d_array<float> albedo_textures [[texture(10)]],
    sampler texture_sampler          [[sampler(11)]],
    texture2d_array<float> orm_textures    [[texture(12)]])
{
    (void)front_facing;
    float2 scaled_uv;
    CardCapturePSOut base = cardCaptureCommon(IN, cb, mats, albedo_textures, texture_sampler, orm_textures, scaled_uv);
    uint surfaceWords = as_type<uint>(cb.misc.z);
    uint surface = cardSurfaceRecord(mats, surfaceWords, IN.material_id);
    if (!cardSurfaceCovered(mats, surface, scaled_uv)) discard_fragment();
    CardCaptureSurfacePSOut OUT;
    OUT.albedo = base.albedo;
    OUT.normal = base.normal;
    OUT.axis_depth = base.axis_depth;
    OUT.emission = float4(cardSurfaceEmission(mats, surface, scaled_uv, dot(IN.normal, cb.fwd.xyz) < 0.0f), 1.0f);
    return OUT;
}

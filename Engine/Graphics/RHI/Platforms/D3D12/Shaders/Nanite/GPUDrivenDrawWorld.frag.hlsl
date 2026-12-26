// World-light GPUDrivenDraw fragment shader for D3D12 (HLSL 2021).
// Compiled into Nanite/GPUDrivenDrawWorld.frag.cso and (with -DPRIMAL_SURFACE_MATERIAL=1)
// Nanite/GPUDrivenDrawWorldSurface.frag.cso.

#include "../Common/TextureDimensions.hlsli"
#ifdef PRIMAL_SURFACE_MATERIAL
#include "WorldSurfaceMaterial.hlsli"
#endif

struct DrawConstants {
    row_major float4x4 view_matrix;
    row_major float4x4 proj_matrix;
    row_major float4x4 world_matrix;
    uint view_width;
    uint view_height;
    uint meshlet_count;
    uint padding;
    row_major float4x4 prev_view_matrix;
    row_major float4x4 prev_proj_matrix;
    uint has_prev_frame;
    uint debug_mode;
    uint pad2_1;
    uint world_tangent_frame;
    float2 jitter;
    float2 prev_jitter;
};

struct MaterialInfo {
    uint   albedo_texture_idx;
    uint   normal_texture_idx;
    uint   orm_texture_idx;
    float3 albedo_tint;
    float  metallic_factor;
    float  roughness_factor;
    float  normal_scale;
    float2 uv_scale;
    uint   flags;
};

cbuffer uniforms : register(b0, space0) {
    DrawConstants u : packoffset(c0);
};

ByteAddressBuffer      material_data   : register(t9, space0);
Texture2DArray<float4> albedo_textures : register(t10, space0);
Texture2DArray<float4> normal_textures : register(t11, space0);
Texture2DArray<float4> orm_textures    : register(t12, space0);
SamplerState           texture_sampler : register(s13, space0);

struct StageInput {
    float2 uv                       : TEXCOORD0;
    float3 normal                   : TEXCOORD1;
    float3 tangent                  : TEXCOORD2;
    float3 bitangent                : TEXCOORD3;
    nointerpolation uint material_id : TEXCOORD4;
    nointerpolation uint meshlet_id  : TEXCOORD5;
    nointerpolation uint triangle_id : TEXCOORD6;
    nointerpolation uint mesh_id     : TEXCOORD7;
    float4 current_clip             : TEXCOORD8;
    float4 previous_clip            : TEXCOORD9;
    float3 object_normal            : TEXCOORD10;
    float3 world_pos                : TEXCOORD11;
    float4 fragCoord                : SV_Position;
    bool   frontFacing              : SV_IsFrontFace;
};

struct StageOutput {
    float4 albedo   : SV_Target0;
    float4 normal_1 : SV_Target1;
    float4 orm      : SV_Target2;
    float2 velocity : SV_Target3;
#ifdef PRIMAL_SURFACE_MATERIAL
    float4 emission : SV_Target4;
#endif
};

MaterialInfo load_material(uint idx) {
    uint b = idx * 12u;
    MaterialInfo m;
    m.albedo_texture_idx = material_data.Load((b + 0u) * 4u);
    m.normal_texture_idx = material_data.Load((b + 1u) * 4u);
    m.orm_texture_idx    = material_data.Load((b + 2u) * 4u);
    m.albedo_tint = float3(
        asfloat(material_data.Load((b + 3u) * 4u)),
        asfloat(material_data.Load((b + 4u) * 4u)),
        asfloat(material_data.Load((b + 5u) * 4u)));
    m.metallic_factor  = asfloat(material_data.Load((b + 6u) * 4u));
    m.roughness_factor = asfloat(material_data.Load((b + 7u) * 4u));
    m.normal_scale     = asfloat(material_data.Load((b + 8u) * 4u));
    m.uv_scale = float2(
        asfloat(material_data.Load((b + 9u) * 4u)),
        asfloat(material_data.Load((b + 10u) * 4u)));
    m.flags = material_data.Load((b + 11u) * 4u);
    return m;
}

float3 hash_id_to_color(uint id) {
    uint h = id * 2654435761u;
    h ^= (h >> 16u);
    h *= 2246822507u;
    h ^= (h >> 13u);
    h *= 3266489909u;
    h ^= (h >> 16u);
    return float3(float(h & 255u) / 255.0f, float((h >> 8u) & 255u) / 255.0f, float((h >> 16u) & 255u) / 255.0f);
}

StageOutput main(StageInput input) {
    StageOutput output = (StageOutput)0;
    if (input.material_id == 0xffffffffu) {
        output.albedo = float4(1.0f, 0.0f, 1.0f, 1.0f);
        output.normal_1 = float4(input.normal * 0.5f + 0.5f, 1.0f);
        output.orm = float4(1.0f, 0.5f, 0.0f, 1.0f);
        output.velocity = float2(0.0f, 0.0f);
#ifdef PRIMAL_SURFACE_MATERIAL
        output.emission = float4(0.0f, 0.0f, 0.0f, 1.0f);
#endif
        return output;
    }

    // Orient geometric normal toward the eye in either RH/LH view convention.
    float3 N = normalize(input.normal);
    float3 geomN = cross(ddy(input.world_pos), ddx(input.world_pos));
    float3 viewPos = mul(float4(input.world_pos, 1.0f), u.view_matrix).xyz;
    float3 viewGeom = mul(float4(geomN, 0.0f), u.view_matrix).xyz;
    // clip.w = k * viewZ + b. ECS perspective has b = 1, not a parallel projection.
    float k = u.proj_matrix[2].w;
    float3 toEye = float3(0.0f, 0.0f, -viewPos.z);
    if (k != 0.0f) {
        toEye = float3(-viewPos.xy, -viewPos.z - u.proj_matrix[3].w / k);
    }
    if (dot(viewGeom, toEye) < 0.0f) geomN = -geomN;
    if (dot(N, geomN) < 0.0f) N = -N;

    float3 T = normalize(input.tangent);
    MaterialInfo mat = load_material(input.material_id);
    float2 scaled_uv = frac(input.uv * mat.uv_scale);

#ifdef PRIMAL_SURFACE_MATERIAL
    uint rec = smatRecord(material_data, input.material_id);
    if (!smatCovered(material_data, rec, scaled_uv)) discard;
    output.emission = float4(smatEmission(material_data, rec, scaled_uv, dot(input.normal, geomN) >= 0.0f), 1.0f);
#endif

    float4 albedo_sample = float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (mat.albedo_texture_idx != 0xffffffffu) {
        if (mat.albedo_texture_idx < textureDimensions(albedo_textures, 0u).z) {
            albedo_sample = albedo_textures.SampleLevel(texture_sampler, float3(scaled_uv, float(mat.albedo_texture_idx)), 0.0f);
        } else {
            albedo_sample = float4(1.0f, 0.0f, 0.0f, 1.0f);
        }
    }
    output.albedo = float4(albedo_sample.rgb * mat.albedo_tint, 1.0f);

    float3 world_normal = N;
    if (mat.normal_texture_idx != 0xffffffffu &&
        mat.normal_texture_idx < textureDimensions(normal_textures, 0u).z) {
        float3 nSamp = normal_textures.SampleLevel(texture_sampler, float3(scaled_uv, float(mat.normal_texture_idx)), 0.0f).xyz;
        if (length(nSamp) > 0.1f) {
            float3 B = normalize(cross(N, T));
            if ((u.world_tangent_frame != 0u || (mat.flags & 8u) != 0u) &&
                dot(cross(normalize(input.normal), T), input.bitangent) < 0.0f)
                B = -B;
            float3x3 tbn = float3x3(T, B, N);
            world_normal = normalize(mul(nSamp * 2.0f - 1.0f, tbn));
        }
    }
    if ((mat.flags & 4u) && albedo_sample.a < 0.5f) discard;
    output.normal_1 = float4(world_normal * 0.5f + 0.5f, (mat.flags & 2u) ? albedo_sample.a : 1.0f);

    float occlusion = 1.0f;
    float roughness = max(mat.roughness_factor, 0.04f);
    float metallic = mat.metallic_factor;
    if (mat.orm_texture_idx != 0xffffffffu &&
        mat.orm_texture_idx < textureDimensions(orm_textures, 0u).z) {
        float4 oSamp = orm_textures.SampleLevel(texture_sampler, float3(scaled_uv, float(mat.orm_texture_idx)), 0.0f);
        occlusion = oSamp.r;
        roughness = oSamp.g;
        metallic  = oSamp.b;
    }
    output.orm = float4(occlusion, roughness, metallic, float((mat.flags >> 8u) & 255u) / 255.0f);

    if (u.has_prev_frame != 0u) {
        output.velocity = (input.current_clip.xy / input.current_clip.w) - (input.previous_clip.xy / input.previous_clip.w);
    } else {
        output.velocity = float2(0.0f, 0.0f);
    }

    if (u.debug_mode != 0u) {
        if (u.debug_mode == 4u) {
            output.albedo = float4(N * 0.5f + 0.5f, 1.0f);
            output.normal_1 = float4(0.5f, 0.5f, 1.0f, 1.0f);
            output.orm = float4(1.0f, 1.0f, 0.0f, 1.0f);
        } else if (u.debug_mode == 5u) {
            output.albedo = float4(normalize(input.object_normal) * 0.5f + 0.5f, 1.0f);
            output.normal_1 = float4(0.5f, 0.5f, 1.0f, 1.0f);
            output.orm = float4(1.0f, 1.0f, 0.0f, 1.0f);
        } else {
            uint id = (u.debug_mode == 1u) ? input.meshlet_id : ((u.debug_mode == 3u) ? input.mesh_id : input.triangle_id);
            output.albedo = float4(hash_id_to_color(id), 1.0f);
            output.normal_1 = float4(0.5f, 0.5f, 1.0f, 1.0f);
            output.orm = float4(1.0f, 0.9f, 0.0f, 1.0f);
        }
    }
    return output;
}

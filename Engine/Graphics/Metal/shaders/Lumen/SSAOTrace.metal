#include <metal_stdlib>
using namespace metal;

#include "CommonTypes.metal"
#include "Common.h"

// ================================================================================================
// GTAO (Ground Truth Ambient Occlusion) Trace Shader
// Half-resolution horizon-based AO computation
// ================================================================================================

struct SSAOTraceParams {
    float radius;           // World-space AO radius
    float power;            // Contrast power
    uint  direction_count;  // Number of slice directions
    uint  sample_count;     // Samples per direction per side
    uint  frame_index;      // For temporal rotation
    uint  output_width;     // Half-res width
    uint  output_height;    // Half-res height
    float near_plane;
    float far_plane;
};

float3 ReconstructViewPosAO(float2 uv, float depth_ndc, device GlobalShaderData& gd) {
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float4 clipPos = float4(ndc, depth_ndc, 1.0f);
    float4 viewPosH = gd.InvProjection * clipPos;
    float3 viewPos = viewPosH.xyz / viewPosH.w;
    viewPos.z = -viewPos.z;
    return viewPos;
}

float InterleavedGradientNoise(uint2 pixel, uint frameIndex) {
    float3 magic = float3(0.06711056f, 0.00583715f, 52.9829189f);
    float2 noise = float2(pixel) + float2(frameIndex % 5u, (frameIndex / 5u) % 5u) * 4.0f;
    return fract(magic.z * fract(dot(noise, magic.xy)));
}

// Per-step spatial hash for breaking fixed ray marching patterns
static float hashStep(uint2 pixel, uint sliceIdx, uint stepIdx) {
    uint n = pixel.x * 374761393u + pixel.y * 668265263u + sliceIdx * 1274126177u + stepIdx * 1911520717u;
    n = (n ^ (n >> 13u)) * 1274126177u;
    return float(n & 0xFFFFu) / 65535.0f;
}

kernel void ssao_trace(
    uint3 global_id [[thread_position_in_grid]],

    texture2d<float, access::read>  gbuffer_normal  [[texture(0)]],
    depth2d<float, access::read>    gbuffer_depth   [[texture(1)]],
    texture2d<float, access::write> ssao_output     [[texture(2)]],

    device GlobalShaderData&   gd     [[buffer(0)]],
    constant SSAOTraceParams&  params [[buffer(1)]]
)
{
    uint2 pixel_pos = global_id.xy;
    if (pixel_pos.x >= params.output_width || pixel_pos.y >= params.output_height) return;

    uint2 gbuf_size = uint2(gbuffer_depth.get_width(), gbuffer_depth.get_height());
    float2 full_size = float2(gbuf_size);
    const bool exactHalf = (params.output_width * 2u == gbuf_size.x && params.output_height * 2u == gbuf_size.y);
    uint2 full_pixel;
    float2 uv;
    if (exactHalf) {
        full_pixel = pixel_pos * 2u;
        uv = (float2(full_pixel) + 0.5f) / full_size;
    } else {
        uv = (float2(pixel_pos) + 0.5f) / float2(params.output_width, params.output_height);
        full_pixel = clamp(uint2(uv * full_size), uint2(0u), gbuf_size - uint2(1u));
    }

    float depth_ndc = gbuffer_depth.read(full_pixel);
    if (depth_ndc >= 1.0f) {
        ssao_output.write(float4(1.0f, 0.0f, 0.0f, 0.0f), pixel_pos);
        return;
    }

    float4 normal_encoded = gbuffer_normal.read(full_pixel);
    float3 normal_vs = normalize(normal_encoded.xyz * 2.0f - 1.0f);
    float3 view_pos = ReconstructViewPosAO(uv, depth_ndc, gd);

#ifndef PRIMAL_SSAO_FAST
#define PRIMAL_SSAO_FAST 1
#endif

    // View direction: pixel → camera (perspective-correct reference for angle computation)
    float3 view_dir = normalize(-view_pos);

    // Normal bias: push ray origin along normal to prevent self-occlusion from depth precision
    float bias = 0.005f * abs(view_pos.z);
    float3 biased_pos = view_pos + normal_vs * bias;

    float noise = InterleavedGradientNoise(pixel_pos, 0u);
    float visibility = 0.0f;
    constexpr float PI_VAL = 3.14159265f;

#if PRIMAL_SSAO_FAST
    // View ray is exact negation of view_dir (avoids redundant normalize)
    float3 view_ray = -view_dir;
    float step_size = min(params.radius / max(abs(view_pos.z), 0.01f), 0.2f);
    float invRadiusSq = 1.0f / (params.radius * params.radius);
    float invSamples = 1.0f / float(params.sample_count);
    float invDirs = 1.0f / float(params.direction_count);
    float sliceAngleStep = PI_VAL * invDirs;
    float2 full_max = full_size - 1.0f;

    // Fast perspective view-position reconstruction (falls back to full 4x4 for oblique matrices)
    float4 ip0 = gd.InvProjection[0];
    float4 ip1 = gd.InvProjection[1];
    float4 ip2 = gd.InvProjection[2];
    float4 ip3 = gd.InvProjection[3];
    bool simplePersp = (ip0.y == 0.0f && ip0.z == 0.0f && ip0.w == 0.0f &&
                        ip1.x == 0.0f && ip1.z == 0.0f && ip1.w == 0.0f &&
                        ip2.x == 0.0f && ip2.y == 0.0f);

    for (uint slice = 0; slice < params.direction_count; ++slice) {
        float slice_angle = (float(slice) + noise) * sliceAngleStep;
        float2 slice_dir = float2(cos(slice_angle), sin(slice_angle));
        float2 slice_step = slice_dir * step_size;

        float horizon_pos = -1.0f;
        float horizon_neg = -1.0f;

        for (uint step = 1; step <= params.sample_count; ++step) {
            float jitter = hashStep(pixel_pos, slice, step);
            float t = (float(step) - 0.5f + jitter) * invSamples;
            float2 offset_uv = slice_step * t;

            // --- March positive direction ---
            {
                float2 sample_uv = uv + offset_uv;
                if (sample_uv.x > 0.0f && sample_uv.x < 1.0f &&
                    sample_uv.y > 0.0f && sample_uv.y < 1.0f) {
                    uint2 sp = uint2(clamp(sample_uv * full_size, float2(0.0f), full_max));
                    float sd = gbuffer_depth.read(sp);
                    if (sd < 1.0f) {
                        float3 sv;
                        if (simplePersp) {
                            float2 ndc = float2(sample_uv.x * 2.0f - 1.0f, 1.0f - sample_uv.y * 2.0f);
                            float invW = 1.0f / (ip2.w * sd + ip3.w);
                            sv = float3((ip0.x * ndc.x + ip3.x) * invW,
                                        (ip1.y * ndc.y + ip3.y) * invW,
                                       -(ip2.z * sd + ip3.z) * invW);
                        } else {
                            sv = ReconstructViewPosAO(sample_uv, sd, gd);
                        }
                        float3 delta = sv - biased_pos;
                        float lenSq = dot(delta, delta);
                        if (lenSq > 1e-6f) {
                            float invLen = rsqrt(lenSq);
                            float falloff = 1.0f - saturate(lenSq * invRadiusSq);
                            float thickness_w = (sd < depth_ndc)
                                ? saturate(1.0f - (depth_ndc - sd) * 30.0f) : 1.0f;
                            float cos_a = dot(delta, view_dir) * invLen;
                            float weighted = mix(-1.0f, cos_a, falloff * thickness_w);
                            horizon_pos = max(horizon_pos, weighted);
                        }
                    }
                }
            }

            // --- March negative direction ---
            {
                float2 sample_uv = uv - offset_uv;
                if (sample_uv.x > 0.0f && sample_uv.x < 1.0f &&
                    sample_uv.y > 0.0f && sample_uv.y < 1.0f) {
                    uint2 sp = uint2(clamp(sample_uv * full_size, float2(0.0f), full_max));
                    float sd = gbuffer_depth.read(sp);
                    if (sd < 1.0f) {
                        float3 sv;
                        if (simplePersp) {
                            float2 ndc = float2(sample_uv.x * 2.0f - 1.0f, 1.0f - sample_uv.y * 2.0f);
                            float invW = 1.0f / (ip2.w * sd + ip3.w);
                            sv = float3((ip0.x * ndc.x + ip3.x) * invW,
                                        (ip1.y * ndc.y + ip3.y) * invW,
                                       -(ip2.z * sd + ip3.z) * invW);
                        } else {
                            sv = ReconstructViewPosAO(sample_uv, sd, gd);
                        }
                        float3 delta = sv - biased_pos;
                        float lenSq = dot(delta, delta);
                        if (lenSq > 1e-6f) {
                            float invLen = rsqrt(lenSq);
                            float falloff = 1.0f - saturate(lenSq * invRadiusSq);
                            float thickness_w = (sd < depth_ndc)
                                ? saturate(1.0f - (depth_ndc - sd) * 30.0f) : 1.0f;
                            float cos_a = dot(delta, view_dir) * invLen;
                            float weighted = mix(-1.0f, cos_a, falloff * thickness_w);
                            horizon_neg = max(horizon_neg, weighted);
                        }
                    }
                }
            }
        }

        float3 slice_3d = float3(slice_dir.x, slice_dir.y, 0.0f);
        float3 slice_normal = normalize(cross(view_ray, slice_3d));
        float3 proj = normal_vs - slice_normal * dot(normal_vs, slice_normal);
        float plSq = dot(proj, proj);
        proj = (plSq > 1e-6f) ? (proj * rsqrt(plSq)) : view_dir;
        float n_cos = dot(proj, view_dir);
        float h1 = clamp(horizon_pos - n_cos, -1.0f, 1.0f);
        float h2 = clamp(horizon_neg - n_cos, -1.0f, 1.0f);
        // Eberly polynomial fastAcos (max error < 6.8e-5 rad)
        float a1 = abs(h1);
        float acos1 = (((-0.0187293f * a1 + 0.0742610f) * a1 - 0.2121144f) * a1 + 1.5707288f) * sqrt(max(1.0f - a1, 0.0f));
        acos1 = (h1 < 0.0f) ? (PI_VAL - acos1) : acos1;
        float a2 = abs(h2);
        float acos2 = (((-0.0187293f * a2 + 0.0742610f) * a2 - 0.2121144f) * a2 + 1.5707288f) * sqrt(max(1.0f - a2, 0.0f));
        acos2 = (h2 < 0.0f) ? (PI_VAL - acos2) : acos2;
        visibility += 0.25f * (-h2 * sqrt(max(1.0f - h2 * h2, 0.0f)) + acos2)
                    + 0.25f * ( h1 * sqrt(max(1.0f - h1 * h1, 0.0f)) + acos1);
    }

    float ao = clamp(visibility * invDirs, 0.0f, 1.0f);
#else
    // View ray: camera → pixel (for slice plane cross product)
    float3 view_ray = normalize(view_pos);

    for (uint slice = 0; slice < params.direction_count; ++slice) {
        float slice_angle = (float(slice) + noise) * PI_VAL / float(params.direction_count);
        float2 slice_dir = float2(cos(slice_angle), sin(slice_angle));

        // Screen-space step size: world radius / depth → UV-scale
        float step_size = params.radius / max(abs(view_pos.z), 0.01f);
        step_size = min(step_size, 0.2f);

        float horizon_pos = -1.0f;
        float horizon_neg = -1.0f;

        for (uint step = 1; step <= params.sample_count; ++step) {
            // Per-step spatial hash jitter: breaks concentric banding into high-freq noise
            float jitter = hashStep(pixel_pos, slice, step);
            float t = (float(step) - 0.5f + jitter) / float(params.sample_count);

            // --- March positive direction ---
            {
                float2 sample_uv = uv + slice_dir * step_size * t;
                if (sample_uv.x > 0.0f && sample_uv.x < 1.0f &&
                    sample_uv.y > 0.0f && sample_uv.y < 1.0f) {
                    uint2 sp = clamp(uint2(sample_uv * full_size), uint2(0), uint2(full_size - 1.0f));
                    float sd = gbuffer_depth.read(sp);
                    if (sd < 1.0f) {
                        float3 sv = ReconstructViewPosAO(sample_uv, sd, gd);
                        float3 delta = sv - biased_pos;
                        float len = length(delta);
                        if (len > 0.001f) {
                            // Quadratic falloff: gentle near, soft at edge
                            float falloff = 1.0f - saturate(len * len / (params.radius * params.radius));
                            // Soft thickness: reduce contribution from thin foreground objects
                            // (sample much closer = likely different surface, not a solid occluder)
                            float thickness_w = 1.0f;
                            if (sd < depth_ndc) {
                                thickness_w = saturate(1.0f - (depth_ndc - sd) * 30.0f);
                            }
                            float cos_a = dot(delta, view_dir) / len;
                            float weighted = mix(-1.0f, cos_a, falloff * thickness_w);
                            horizon_pos = max(horizon_pos, weighted);
                        }
                    }
                }
            }

            // --- March negative direction ---
            {
                float2 sample_uv = uv - slice_dir * step_size * t;
                if (sample_uv.x > 0.0f && sample_uv.x < 1.0f &&
                    sample_uv.y > 0.0f && sample_uv.y < 1.0f) {
                    uint2 sp = clamp(uint2(sample_uv * full_size), uint2(0), uint2(full_size - 1.0f));
                    float sd = gbuffer_depth.read(sp);
                    if (sd < 1.0f) {
                        float3 sv = ReconstructViewPosAO(sample_uv, sd, gd);
                        float3 delta = sv - biased_pos;
                        float len = length(delta);
                        if (len > 0.001f) {
                            float falloff = 1.0f - saturate(len * len / (params.radius * params.radius));
                            float thickness_w = 1.0f;
                            if (sd < depth_ndc) {
                                thickness_w = saturate(1.0f - (depth_ndc - sd) * 30.0f);
                            }
                            float cos_a = dot(delta, view_dir) / len;
                            float weighted = mix(-1.0f, cos_a, falloff * thickness_w);
                            horizon_neg = max(horizon_neg, weighted);
                        }
                    }
                }
            }
        }

        // Slice plane normal via cross product of view ray and screen-space slice direction
        float3 slice_3d = float3(slice_dir.x, slice_dir.y, 0.0f);
        float3 slice_normal = normalize(cross(view_ray, slice_3d));

        // Project surface normal onto slice plane
        float3 proj = normal_vs - slice_normal * dot(normal_vs, slice_normal);
        float pl = length(proj);
        if (pl > 0.001f) proj /= pl;
        else proj = view_dir;

        // Normal cosine relative to view direction (perspective-correct)
        float n_cos = dot(proj, view_dir);

        // Relative horizons
        float h1 = clamp(horizon_pos - n_cos, -1.0f, 1.0f);
        float h2 = clamp(horizon_neg - n_cos, -1.0f, 1.0f);

        // GTAO analytical integration
        visibility += 0.25f * (-h2 * sqrt(1.0f - h2 * h2) + acos(clamp(h2, -1.0f, 1.0f)))
                    + 0.25f * ( h1 * sqrt(1.0f - h1 * h1) + acos(clamp(h1, -1.0f, 1.0f)));
    }

    float ao = clamp(visibility / float(params.direction_count), 0.0f, 1.0f);
#endif
    ao = pow(ao, params.power);
    // AO floor: even deepest corners retain faint bounce light, prevent dead black
    ao = max(ao, 0.1f);

    ssao_output.write(float4(ao, 0.0f, 0.0f, 0.0f), pixel_pos);
}

#include <metal_stdlib>
using namespace metal;

#include "CommonTypes.metal"
#include "Common.h"

// ================================================================================================
// SSAO Bilateral Filter Shader
// Edge-aware upsampling from half-res to full-res using normal/depth similarity
// Uses hardware bilinear for SSAO input to stay within Apple Silicon texture read limits
// ================================================================================================

struct SSAOFilterParams {
    float sigma_depth;
    float sigma_normal;
    uint  kernel_radius;
    uint  full_width;
    uint  full_height;
    uint  half_width;
    uint  half_height;
    float adaptive_threshold;
};

kernel void ssao_filter(
    uint3 global_id [[thread_position_in_grid]],
    uint3 lid3      [[thread_position_in_threadgroup]],
    uint3 gid3      [[threadgroup_position_in_grid]],

    texture2d<float, access::sample> ssao_input      [[texture(0)]],  // Half-res AO (hardware bilinear)
    texture2d<float, access::read>   gbuffer_normal  [[texture(1)]],  // GBuffer normal
    depth2d<float, access::read>     gbuffer_depth   [[texture(2)]],  // GBuffer depth
    texture2d<float, access::write>  ssao_output     [[texture(3)]],  // Target AO output

    device GlobalShaderData&   gd     [[buffer(0)]],
    constant SSAOFilterParams& params [[buffer(1)]]
)
{
    uint2 pixel_pos = global_id.xy;
    uint2 lid = lid3.xy;
    uint2 gid = gid3.xy;
    uint2 gbuf_size = uint2(gbuffer_depth.get_width(), gbuffer_depth.get_height());
    uint2 gbuf_max = gbuf_size - uint2(1u);
    float2 gbuf_size_f = float2(gbuf_size);
    const bool exactGbuf = (gbuf_size.x == params.full_width && gbuf_size.y == params.full_height);
    float2 full_size = float2(params.full_width, params.full_height);
    float2 inv_full_size = 1.0f / max(full_size, float2(1.0f));
    constexpr sampler ssao_sampler(coord::normalized, filter::linear, address::clamp_to_edge);

    if (params.kernel_radius >= 1u && params.kernel_radius <= 2u) {
        threadgroup float s_ao[12][12];
        threadgroup float s_linDepth[12][12];
        threadgroup float3 s_normal[12][12];
        threadgroup atomic_uint s_needWide;

        const uint tid = lid.y * 8u + lid.x;
        if (tid == 0u) atomic_store_explicit(&s_needWide, 0u, memory_order_relaxed);
        const int2 tileOrigin = int2(gid * 8u) - int2(2);
        for (uint idx = tid; idx < 144u; idx += 64u) {
            int ty = int(idx / 12u);
            int tx = int(idx % 12u);
            int2 fp = tileOrigin + int2(tx, ty);
            if (fp.x < 0 || fp.x >= int(params.full_width) ||
                fp.y < 0 || fp.y >= int(params.full_height)) {
                s_linDepth[ty][tx] = -1.0f;
            } else {
                float2 uv = (float2(fp) + 0.5f) * inv_full_size;
                uint2 gp = exactGbuf ? uint2(fp) : clamp(uint2(uv * gbuf_size_f), uint2(0u), gbuf_max);
                float d = gbuffer_depth.read(gp);
                s_linDepth[ty][tx] = NDCDepthToLinear(d, 0.1f, 1000.0f);
                float4 ne = gbuffer_normal.read(gp);
                s_normal[ty][tx] = normalize(ne.xyz * 2.0f - 1.0f);
                s_ao[ty][tx] = ssao_input.sample(ssao_sampler, uv).r;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool inBounds = (pixel_pos.x < params.full_width && pixel_pos.y < params.full_height);
        float center_depth = 1.0f;
        if (inBounds) {
            float2 cuv = (float2(pixel_pos) + 0.5f) * inv_full_size;
            uint2 cgp = exactGbuf ? pixel_pos : clamp(uint2(cuv * gbuf_size_f), uint2(0u), gbuf_max);
            center_depth = gbuffer_depth.read(cgp);
        }
        int cx = int(lid.x) + 2;
        int cy = int(lid.y) + 2;
        if (inBounds && center_depth < 1.0f &&
            params.kernel_radius >= 2u && params.adaptive_threshold > 0.0f) {
            float cAO = s_ao[cy][cx];
            float maxAoDiff = max(
                max(abs(cAO - s_ao[cy][cx - 1]), abs(cAO - s_ao[cy][cx + 1])),
                max(abs(cAO - s_ao[cy - 1][cx]), abs(cAO - s_ao[cy + 1][cx])));
            if (maxAoDiff > params.adaptive_threshold) {
                atomic_fetch_or_explicit(&s_needWide, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!inBounds) return;
        if (center_depth >= 1.0f) {
            ssao_output.write(float4(1.0f, 0.0f, 0.0f, 0.0f), pixel_pos);
            return;
        }

        float center_linear = s_linDepth[cy][cx];
        float3 center_normal = s_normal[cy][cx];
        const bool useWide = (params.kernel_radius >= 2u) &&
                             (params.adaptive_threshold <= 0.0f ||
                              atomic_load_explicit(&s_needWide, memory_order_relaxed) != 0u);
        const bool pow32 = (params.sigma_normal == 32.0f);
        float ao_sum = 0.0f;
        float weight_sum = 0.0f;

        if (!useWide) {
            const float ws1_0 = 1.0f;
            const float ws1_1 = exp(-0.5f);
            for (int dy = -1; dy <= 1; ++dy) {
                float wy = (dy == 0) ? ws1_0 : ws1_1;
                int sy = cy + dy;
                for (int dx = -1; dx <= 1; ++dx) {
                    int sx = cx + dx;
                    float sample_linear = s_linDepth[sy][sx];
                    if (sample_linear < 0.0f) continue;
                    float depth_diff = abs(center_linear - sample_linear);
                    float min_depth = max(min(center_linear, sample_linear), 0.001f);
                    float w_depth = exp(-(depth_diff / min_depth) * params.sigma_depth);
                    float normal_sim = max(dot(center_normal, s_normal[sy][sx]), 0.0f);
                    float w_normal;
                    if (pow32) {
                        float n2 = normal_sim * normal_sim;
                        float n4 = n2 * n2;
                        float n8 = n4 * n4;
                        float n16 = n8 * n8;
                        w_normal = n16 * n16;
                    } else {
                        w_normal = pow(normal_sim, params.sigma_normal);
                    }
                    float wx = (dx == 0) ? ws1_0 : ws1_1;
                    float w = w_depth * w_normal * (wy * wx);
                    ao_sum += s_ao[sy][sx] * w;
                    weight_sum += w;
                }
            }
        } else {
            float ws[3];
            ws[0] = 1.0f;
            ws[1] = exp(-1.0f / 8.0f);
            ws[2] = exp(-4.0f / 8.0f);
            for (int dy = -2; dy <= 2; ++dy) {
                float wy = ws[abs(dy)];
                int sy = cy + dy;
                for (int dx = -2; dx <= 2; ++dx) {
                    int sx = cx + dx;
                    float sample_linear = s_linDepth[sy][sx];
                    if (sample_linear < 0.0f) continue;
                    float depth_diff = abs(center_linear - sample_linear);
                    float min_depth = max(min(center_linear, sample_linear), 0.001f);
                    float w_depth = exp(-(depth_diff / min_depth) * params.sigma_depth);
                    float normal_sim = max(dot(center_normal, s_normal[sy][sx]), 0.0f);
                    float w_normal;
                    if (pow32) {
                        float n2 = normal_sim * normal_sim;
                        float n4 = n2 * n2;
                        float n8 = n4 * n4;
                        float n16 = n8 * n8;
                        w_normal = n16 * n16;
                    } else {
                        w_normal = pow(normal_sim, params.sigma_normal);
                    }
                    float w = w_depth * w_normal * (wy * ws[abs(dx)]);
                    ao_sum += s_ao[sy][sx] * w;
                    weight_sum += w;
                }
            }
        }

        float ao = clamp((weight_sum > 0.0f) ? ao_sum / weight_sum : 1.0f, 0.0f, 1.0f);
        ssao_output.write(float4(ao, 0.0f, 0.0f, 0.0f), pixel_pos);
        return;
    }

    if (pixel_pos.x >= params.full_width || pixel_pos.y >= params.full_height) {
        return;
    }

    float2 center_uv = (float2(pixel_pos) + 0.5f) * inv_full_size;
    uint2 center_gp = exactGbuf ? pixel_pos : clamp(uint2(center_uv * gbuf_size_f), uint2(0u), gbuf_max);

    // Sky pixels: no occlusion
    float center_depth = gbuffer_depth.read(center_gp);
    if (center_depth >= 1.0f) {
        ssao_output.write(float4(1.0f, 0.0f, 0.0f, 0.0f), pixel_pos);
        return;
    }

    // Read center normal and depth
    float4 normal_encoded = gbuffer_normal.read(center_gp);
    float3 center_normal = normalize(normal_encoded.xyz * 2.0f - 1.0f);

    // Linear depth for center pixel (for bilateral weight)
    float center_linear = NDCDepthToLinear(center_depth, 0.1f, 1000.0f);

    float ao_sum = 0.0f;
    float weight_sum = 0.0f;

    int radius = int(params.kernel_radius);

    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            // Sample position at target res
            int2 sample_full = int2(pixel_pos) + int2(dx, dy);
            if (sample_full.x < 0 || sample_full.x >= int(params.full_width) ||
                sample_full.y < 0 || sample_full.y >= int(params.full_height)) {
                continue;
            }

            uint2 sample_full_u = uint2(sample_full);

            // Sample half-res AO with hardware bilinear interpolation
            float2 sample_uv = (float2(sample_full_u) + 0.5f) * inv_full_size;
            float ao_val = ssao_input.sample(ssao_sampler, sample_uv).r;

            // Read sample normal and depth for bilateral weight
            uint2 sample_gp = exactGbuf ? sample_full_u : clamp(uint2(sample_uv * gbuf_size_f), uint2(0u), gbuf_max);
            float4 s_normal_enc = gbuffer_normal.read(sample_gp);
            float3 sample_normal = normalize(s_normal_enc.xyz * 2.0f - 1.0f);
            float sample_depth = gbuffer_depth.read(sample_gp);
            float sample_linear = NDCDepthToLinear(sample_depth, 0.1f, 1000.0f);

            // Bilateral weights — use relative depth for consistent behavior across distance
            float depth_diff = abs(center_linear - sample_linear);
            float min_depth = max(min(center_linear, sample_linear), 0.001f);
            float relative_depth = depth_diff / min_depth;
            float w_depth = exp(-relative_depth * params.sigma_depth);

            float normal_sim = max(dot(center_normal, sample_normal), 0.0f);
            float w_normal = pow(normal_sim, params.sigma_normal);

            // Spatial weight (Gaussian)
            float dist2 = float(dx * dx + dy * dy);
            float w_spatial = exp(-dist2 / (2.0f * float(radius) * float(radius)));

            float w = w_depth * w_normal * w_spatial;

            ao_sum += ao_val * w;
            weight_sum += w;
        }
    }

    float ao = (weight_sum > 0.0f) ? ao_sum / weight_sum : 1.0f;
    ao = clamp(ao, 0.0f, 1.0f);

    ssao_output.write(float4(ao, 0.0f, 0.0f, 0.0f), pixel_pos);
}

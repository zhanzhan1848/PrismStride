/**
 * @file ScreenProbeDenoise.metal
 * @brief Screen Probe GI - Confidence-weighted bilateral filter
 *
 * Light bilateral filter on GI output, using confidence from Gather:
 * - High confidence pixels are trusted (less filtered)
 * - Low confidence pixels borrow from high-confidence neighbors
 * - Geometry constraints (depth + normal) prevent bleeding across edges
 *
 * Weights: confidence × depth × normal × spatial
 *
 * Dispatch: (renderW + 7) / 8, (renderH + 7) / 8, 1
 * ThreadGroupSize: (8, 8, 1)
 */

#include <metal_stdlib>
using namespace metal;

struct DenoiseParams {
    float sigma_depth;     // Depth weight sharpness
    float sigma_normal;    // Normal weight power
    float sigma_spatial;   // Gaussian spatial falloff
    float pad1;
    uint  kernel_radius;
    uint  render_width;
    uint  render_height;
    uint  pad2;
};

static inline float3 decodeNormal(float4 encoded) {
    return normalize(encoded.xyz * 2.0f - 1.0f);
}

kernel void screen_probe_denoise(
    uint2 pixel_pos [[thread_position_in_grid]],
    uint2 lid       [[thread_position_in_threadgroup]],
    uint2 gid       [[threadgroup_position_in_grid]],

    texture2d<float, access::sample> giInput        [[texture(0)]],
    texture2d<float, access::sample> normalTexture   [[texture(1)]],
    texture2d<float, access::read>   depthTexture    [[texture(2)]],
    texture2d<float, access::write>  giOutput        [[texture(3)]],

    constant DenoiseParams& params [[buffer(0)]])
{
    uint width = params.render_width;
    uint height = params.render_height;

    const bool exactRes =
        (giInput.get_width() == width && giInput.get_height() == height) &&
        (normalTexture.get_width() == width && normalTexture.get_height() == height) &&
        (depthTexture.get_width() == width && depthTexture.get_height() == height);
    threadgroup float4 sDenoiseGI[144];
    threadgroup float4 sDenoiseNormDepth[144];
    if (exactRes) {
        const int2 tileOrigin = int2(gid) * 8 - int2(2);
        const uint lane = lid.y * 8u + lid.x;
        for (uint idx = lane; idx < 144u; idx += 64u) {
            int2 p = tileOrigin + int2(int(idx % 12u), int(idx / 12u));
            if (p.x >= 0 && p.y >= 0 && p.x < int(width) && p.y < int(height)) {
                uint2 up = uint2(p);
                sDenoiseGI[idx] = giInput.read(up, 0);
                float3 n = decodeNormal(normalTexture.read(up, 0));
                float d = depthTexture.read(up).r;
                sDenoiseNormDepth[idx] = float4(n, d);
            } else {
                sDenoiseGI[idx] = float4(0.0f);
                sDenoiseNormDepth[idx] = float4(0.0f, 0.0f, 0.0f, -1.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pixel_pos.x >= width || pixel_pos.y >= height) return;

        const uint cIdx = (lid.y + 2u) * 12u + (lid.x + 2u);
        const float4 centerGI = sDenoiseGI[cIdx];
        const float4 cND = sDenoiseNormDepth[cIdx];
        const float centerDepth = cND.w;
        const float3 centerNormal = cND.xyz;

        if (centerDepth <= 0.0001f || centerDepth >= 0.999f) {
            giOutput.write(float4(0.0f, 0.0f, 0.0f, 0.0f), pixel_pos);
            return;
        }

        const int r = int(min(params.kernel_radius, 2u));
        const float inv2SigmaS2 = -1.0f / (2.0f * params.sigma_spatial * params.sigma_spatial);
        const float centerConfidence = clamp(centerGI.a, 0.0f, 1.0f);

        float3 filteredGI = float3(0.0f);
        float  totalWeight = 0.0f;
        float  filteredConfidence = 0.0f;
        const int ly = int(lid.y) + 2;
        const int lx = int(lid.x) + 2;

        for (int dy = -r; dy <= r; ++dy) {
            const int rowBase = (ly + dy) * 12 + lx;
            const float dy2 = float(dy * dy);
            for (int dx = -r; dx <= r; ++dx) {
                const uint sIdx = uint(rowBase + dx);
                const float4 sND = sDenoiseNormDepth[sIdx];
                if (sND.w < 0.0f) continue;

                const float4 sampleGI = sDenoiseGI[sIdx];
                const float w_depth = exp(-abs(centerDepth - sND.w) * params.sigma_depth);
                const float NdotN = max(0.0f, dot(centerNormal, sND.xyz));
                const float w_normal = pow(NdotN, params.sigma_normal);
                const float w_spatial = exp((float(dx * dx) + dy2) * inv2SigmaS2);
                const float sampleConfidence = clamp(sampleGI.a, 0.0f, 1.0f);
                const float confidenceWeight = mix(max(sampleConfidence, 0.05f), 1.0f, centerConfidence);
                const float weight = w_depth * w_normal * w_spatial * confidenceWeight;

                filteredGI += sampleGI.rgb * weight;
                filteredConfidence += sampleConfidence * weight;
                totalWeight += weight;
            }
        }

        if (totalWeight > 1e-6f) {
            filteredGI /= totalWeight;
            filteredConfidence /= totalWeight;
        } else {
            filteredGI = centerGI.rgb;
            filteredConfidence = centerConfidence;
        }

        giOutput.write(float4(filteredGI, max(centerConfidence, filteredConfidence)), pixel_pos);
        return;
    }

    if (pixel_pos.x >= width || pixel_pos.y >= height) return;

    float2 invRes = 1.0f / float2(width, height);
    float2 centerUV = (float2(pixel_pos) + 0.5f) * invRes;

    sampler bilinear(coord::normalized, filter::linear, address::clamp_to_edge);

    float4 centerGI     = giInput.sample(bilinear, centerUV);
    float  centerDepth  = depthTexture.read(pixel_pos).r;
    float3 centerNormal = decodeNormal(normalTexture.sample(bilinear, centerUV));

    // Early out for sky pixels
    if (centerDepth <= 0.0001f || centerDepth >= 0.999f) {
        giOutput.write(float4(0.0f, 0.0f, 0.0f, 0.0f), pixel_pos);
        return;
    }

    // Frozen Vulkan contract: low/zero-radiance receivers participate so
    // valid nearby probes can fill sparse reconstruction holes within the
    // same depth/normal neighborhood.
    uint radius = min(params.kernel_radius, 2u);

    float3 filteredGI = float3(0.0f);
    float  totalWeight = 0.0f;
    float filteredConfidence = 0.0f;
    float centerConfidence = clamp(centerGI.a, 0.0f, 1.0f);

    for (int dy = -int(radius); dy <= int(radius); dy++) {
        for (int dx = -int(radius); dx <= int(radius); dx++) {
            int2 samplePos = int2(pixel_pos) + int2(dx, dy);

            if (samplePos.x < 0 || samplePos.y < 0 ||
                samplePos.x >= int(width) || samplePos.y >= int(height)) {
                continue;
            }

            float2 sampleUV = (float2(samplePos) + 0.5f) * invRes;
            float4 sampleGI = giInput.sample(bilinear, sampleUV);

            float  sampleDepth  = depthTexture.read(uint2(samplePos)).r;
            float3 sampleNormal = decodeNormal(normalTexture.sample(bilinear, sampleUV));

            // Depth weight
            float depthDiff = abs(centerDepth - sampleDepth);
            float w_depth = exp(-depthDiff * params.sigma_depth);

            // Normal weight
            float NdotN = max(0.0f, dot(centerNormal, sampleNormal));
            float w_normal = pow(NdotN, params.sigma_normal);

            // Gaussian spatial weight
            float spatialDist2 = float(dx * dx + dy * dy);
            float w_spatial = exp(-spatialDist2 / (2.0f * params.sigma_spatial * params.sigma_spatial));

            float sampleConfidence = clamp(sampleGI.a, 0.0f, 1.0f);
            float confidenceWeight = mix(max(sampleConfidence, 0.05f), 1.0f, centerConfidence);
            float weight = w_depth * w_normal * w_spatial * confidenceWeight;

            filteredGI += sampleGI.rgb * weight;
            filteredConfidence += sampleConfidence * weight;
            totalWeight += weight;
        }
    }

    if (totalWeight > 1e-6f) {
        filteredGI /= totalWeight;
        filteredConfidence /= totalWeight;
    } else {
        filteredGI = centerGI.rgb;
        filteredConfidence = centerConfidence;
    }

    giOutput.write(float4(filteredGI, max(centerConfidence, filteredConfidence)), pixel_pos);
}

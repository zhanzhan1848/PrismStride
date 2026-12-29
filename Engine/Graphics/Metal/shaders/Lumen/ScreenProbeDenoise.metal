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
    float sigma_depth;          // Depth weight sharpness
    float sigma_normal;         // Normal weight power
    float sigma_spatial;        // Gaussian spatial falloff
    float confidence_threshold; // >0: converged pixels (>=thr) drop to r=1, disoccluded (<thr) keep kernel_radius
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
    float2 invRes = 1.0f / float2(max(width, 1u), max(height, 1u));
    uint2 depthSize = uint2(depthTexture.get_width(), depthTexture.get_height());
    uint2 normalSize = uint2(normalTexture.get_width(), normalTexture.get_height());
    const bool exactDepth = (depthSize.x == width && depthSize.y == height);
    const bool exactNormal = (normalSize.x == width && normalSize.y == height);

    const bool giExact = (giInput.get_width() == width && giInput.get_height() == height);
    threadgroup float4 sDenoiseGI[144];
    threadgroup float4 sDenoiseNormDepth[144];
    threadgroup atomic_uint sDenoiseNeedWide;
    if (giExact) {
        const int2 tileOrigin = int2(gid) * 8 - int2(2);
        const uint lane = lid.y * 8u + lid.x;
        if (lane == 0u) atomic_store_explicit(&sDenoiseNeedWide, 0u, memory_order_relaxed);
        for (uint idx = lane; idx < 144u; idx += 64u) {
            int2 p = tileOrigin + int2(int(idx % 12u), int(idx / 12u));
            if (p.x >= 0 && p.y >= 0 && p.x < int(width) && p.y < int(height)) {
                uint2 up = uint2(p);
                sDenoiseGI[idx] = giInput.read(up, 0);
                float2 uv = (float2(p) + 0.5f) * invRes;
                uint2 np = exactNormal ? up : clamp(uint2(uv * float2(normalSize)), uint2(0u), normalSize - uint2(1u));
                uint2 dp = exactDepth  ? up : clamp(uint2(uv * float2(depthSize)),  uint2(0u), depthSize - uint2(1u));
                float3 n = decodeNormal(normalTexture.read(np, 0));
                float d = depthTexture.read(dp).r;
                sDenoiseNormDepth[idx] = float4(n, d);
            } else {
                sDenoiseGI[idx] = float4(0.0f);
                sDenoiseNormDepth[idx] = float4(0.0f, 0.0f, 0.0f, -1.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool inBounds = (pixel_pos.x < width && pixel_pos.y < height);
        const uint cIdx = (lid.y + 2u) * 12u + (lid.x + 2u);
        const float4 centerGI = sDenoiseGI[cIdx];
        const float4 cND = sDenoiseNormDepth[cIdx];
        const float centerDepth = cND.w;
        const float3 centerNormal = cND.xyz;
        const bool isSky = (centerDepth <= 0.0001f || centerDepth >= 0.999f);
        const float centerConfidence = clamp(centerGI.a, 0.0f, 1.0f);
        const int maxR = int(min(params.kernel_radius, 2u));
        const bool pixelNeedsWide = inBounds && !isSky && (maxR >= 2) &&
            (params.confidence_threshold <= 0.0f || centerConfidence < params.confidence_threshold);
        if (pixelNeedsWide) {
            atomic_fetch_or_explicit(&sDenoiseNeedWide, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!inBounds) return;
        if (isSky) {
            giOutput.write(float4(0.0f, 0.0f, 0.0f, 0.0f), pixel_pos);
            return;
        }

        const float inv2SigmaS2 = -1.0f / (2.0f * params.sigma_spatial * params.sigma_spatial);
        float ws[3];
        ws[0] = 1.0f;
        ws[1] = exp(1.0f * inv2SigmaS2);
        ws[2] = exp(4.0f * inv2SigmaS2);

        float3 filteredGI = float3(0.0f);
        float  totalWeight = 0.0f;
        float  filteredConfidence = 0.0f;
        const int ly = int(lid.y) + 2;
        const int lx = int(lid.x) + 2;

        if (maxR <= 1 || atomic_load_explicit(&sDenoiseNeedWide, memory_order_relaxed) == 0u) {
            for (int dy = -1; dy <= 1; ++dy) {
                const int rowBase = (ly + dy) * 12 + lx;
                const float wy = ws[abs(dy)];
                for (int dx = -1; dx <= 1; ++dx) {
                    const uint sIdx = uint(rowBase + dx);
                    const float4 sND = sDenoiseNormDepth[sIdx];
                    if (sND.w < 0.0f) continue;

                    const float4 sampleGI = sDenoiseGI[sIdx];
                    const float w_depth = exp(-abs(centerDepth - sND.w) * params.sigma_depth);
                    const float NdotN = max(0.0f, dot(centerNormal, sND.xyz));
                    const float w_normal = pow(NdotN, params.sigma_normal);
                    const float w_spatial = wy * ws[abs(dx)];
                    const float sampleConfidence = clamp(sampleGI.a, 0.0f, 1.0f);
                    const float confidenceWeight = mix(max(sampleConfidence, 0.05f), 1.0f, centerConfidence);
                    const float weight = w_depth * w_normal * w_spatial * confidenceWeight;

                    filteredGI += sampleGI.rgb * weight;
                    filteredConfidence += sampleConfidence * weight;
                    totalWeight += weight;
                }
            }
        } else {
            const int r = pixelNeedsWide ? 2 : 1;
            for (int dy = -r; dy <= r; ++dy) {
                const int rowBase = (ly + dy) * 12 + lx;
                const float wy = ws[abs(dy)];
                for (int dx = -r; dx <= r; ++dx) {
                    const uint sIdx = uint(rowBase + dx);
                    const float4 sND = sDenoiseNormDepth[sIdx];
                    if (sND.w < 0.0f) continue;

                    const float4 sampleGI = sDenoiseGI[sIdx];
                    const float w_depth = exp(-abs(centerDepth - sND.w) * params.sigma_depth);
                    const float NdotN = max(0.0f, dot(centerNormal, sND.xyz));
                    const float w_normal = pow(NdotN, params.sigma_normal);
                    const float w_spatial = wy * ws[abs(dx)];
                    const float sampleConfidence = clamp(sampleGI.a, 0.0f, 1.0f);
                    const float confidenceWeight = mix(max(sampleConfidence, 0.05f), 1.0f, centerConfidence);
                    const float weight = w_depth * w_normal * w_spatial * confidenceWeight;

                    filteredGI += sampleGI.rgb * weight;
                    filteredConfidence += sampleConfidence * weight;
                    totalWeight += weight;
                }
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

    float2 centerUV = (float2(pixel_pos) + 0.5f) * invRes;

    sampler bilinear(coord::normalized, filter::linear, address::clamp_to_edge);

    float4 centerGI     = giInput.sample(bilinear, centerUV);
    uint2 centerDp      = exactDepth ? pixel_pos : clamp(uint2(centerUV * float2(depthSize)), uint2(0u), depthSize - uint2(1u));
    float  centerDepth  = depthTexture.read(centerDp).r;
    float3 centerNormal = decodeNormal(normalTexture.sample(bilinear, centerUV));

    // Early out for sky pixels
    if (centerDepth <= 0.0001f || centerDepth >= 0.999f) {
        giOutput.write(float4(0.0f, 0.0f, 0.0f, 0.0f), pixel_pos);
        return;
    }

    // Frozen Vulkan contract: low/zero-radiance receivers participate so
    // valid nearby probes can fill sparse reconstruction holes within the
    // same depth/normal neighborhood.
    float centerConfidence = clamp(centerGI.a, 0.0f, 1.0f);
    uint maxRadius = min(params.kernel_radius, 2u);
    uint radius = (maxRadius >= 2u && params.confidence_threshold > 0.0f &&
                   centerConfidence >= params.confidence_threshold) ? 1u : maxRadius;

    float3 filteredGI = float3(0.0f);
    float  totalWeight = 0.0f;
    float filteredConfidence = 0.0f;

    for (int dy = -int(radius); dy <= int(radius); dy++) {
        for (int dx = -int(radius); dx <= int(radius); dx++) {
            int2 samplePos = int2(pixel_pos) + int2(dx, dy);

            if (samplePos.x < 0 || samplePos.y < 0 ||
                samplePos.x >= int(width) || samplePos.y >= int(height)) {
                continue;
            }

            float2 sampleUV = (float2(samplePos) + 0.5f) * invRes;
            float4 sampleGI = giInput.sample(bilinear, sampleUV);

            uint2 sampleDp = exactDepth ? uint2(samplePos) : clamp(uint2(sampleUV * float2(depthSize)), uint2(0u), depthSize - uint2(1u));
            float  sampleDepth  = depthTexture.read(sampleDp).r;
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

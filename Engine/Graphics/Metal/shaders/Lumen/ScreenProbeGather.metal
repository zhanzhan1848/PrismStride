/**
 * @file ScreenProbeGather.metal
 * @brief Screen Probe GI - Gather pass (SH evaluation + probe bilateral filter)
 *
 * Evaluates radiance SH at the receiver normal, then continuously reconstructs
 * the adaptive probe lattice with a radius-two tent over 4x4 probe centers.
 * The former fixed five-tap cross changed its entire footprint at cell edges,
 * producing downsample-sized blocks even when its input SH was filtered.
 * Inactive probes are omitted and remaining weights normalized. Radius two
 * retains coarse-tier coverage around inactive checkerboard fine probes.
 *
 * Up to 16 probes are read per pixel (formerly 5); the extra gather bandwidth
 * buys continuous reconstruction without blurring full-resolution materials.
 *
 * Buffers:
 *   texture(0): depthTexture       (full-res, sampled)
 *   texture(1): normalTexture      (full-res, sampled) -- GBuffer normals, N*0.5+0.5
 *   texture(2): outputTexture      (full-res RGBA16F, storage)
 *   buffer(0):  probePositions     (gridW * gridH float4, xyz=pos w=active)
 *   buffer(2):  probeSH            (gridW * gridH * 4 float4, filtered SH)
 *   buffer(3):  global data        (ScreenProbeGlobalData, set via setBytes)
 *   buffer(4):  probeNormals       (gridW * gridH float4, xyz=normal w=valid)
 */

#include <metal_stdlib>
using namespace metal;

struct ScreenProbeGlobalData {
    float4x4 view_projection;
    float4x4 inv_view_projection;
    float4   camera_position;
    float4   grid_params;      // x=gridW, y=gridH, z=downsample, w=raysPerProbe
    float4   trace_params;     // x=maxRayDist, y=gatherRadius, z=renderWidth, w=renderHeight
    float4   sdf_origins[3];
    float4   sdf_voxel_sizes[3];
    float4   sdf_extents[3];
    float4   sdf_resolutions;
    float4   surface_cache_params; // x=atlasSize, y=cardCount, z=surfaceCacheAvailable, w=unused
};

// SH basis (must match ScreenProbeAverage::shBasis):
//   Y0 = 0.282095
//   Y1 = -0.488603 * d.y
//   Y2 = 0.488603 * d.z
//   Y3 = -0.488603 * d.x
// Average stores radiance SH; irradiance requires the per-band cosine convolution.
// B1/B4: per-band radiance→irradiance evaluation (A0=π, A1=2π/3) — the
// probe field stores radiance SH (DDGI-compatible projection) and the
// diffuse consumer integrates it over the cosine lobe.
static inline float3 evalSHIrradiance(float3 sh0, float3 sh1, float3 sh2, float3 sh3,
                                      float3 n) {
    return sh0 * (0.282095f * 3.14159265f)
         + sh1 * (-0.488603f * 2.09439510f * n.y)
         + sh2 * ( 0.488603f * 2.09439510f * n.z)
         + sh3 * (-0.488603f * 2.09439510f * n.x);
}

static inline float3 evalSH(float3 sh0, float3 sh1, float3 sh2, float3 sh3,
                            float3 N)
{
    return sh0 * 0.282095f
         + sh1 * (-0.488603f * N.y)
         + sh2 * (0.488603f * N.z)
         + sh3 * (-0.488603f * N.x);
}

kernel void screen_probe_gather(
    texture2d<float, access::sample>  depthTexture  [[texture(0)]],
    texture2d<float, access::sample>  normalTexture [[texture(1)]],
    texture2d<float, access::write>   outputTexture [[texture(2)]],

    device const float4* probePositions   [[buffer(0)]],
    device const float4* probeSH          [[buffer(2)]],
    constant ScreenProbeGlobalData& global [[buffer(3)]],
    device const float4* probeNormals     [[buffer(4)]],

    uint2 tid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]])
{
    uint outW = outputTexture.get_width();
    uint outH = outputTexture.get_height();
    uint renderW = uint(global.trace_params.z);
    uint renderH = uint(global.trace_params.w);

    uint gridW = uint(global.grid_params.x);
    uint gridH = uint(global.grid_params.y);
    float downsample = global.grid_params.z;
    float2 outToRender = float2(float(renderW) / float(max(outW, 1u)),
                                float(renderH) / float(max(outH, 1u)));
    float2 effDownsample = float2(downsample) / outToRender;

    threadgroup float4 sGatherPos[25];
    threadgroup float4 sGatherNorm[25];
    threadgroup float4 sGatherSH0[25];
    threadgroup float4 sGatherSH1[25];
    threadgroup float4 sGatherSH2[25];
    threadgroup float4 sGatherSH3[25];
    const bool useSharedProbes = (effDownsample.x >= 8.0f) && (effDownsample.y >= 8.0f);
    int2 wgTileOrigin = int2(0);
    if (useSharedProbes) {
        const float2 wgMinCoord = ((float2(gid * 8u) + 0.5f) * outToRender) / downsample - 0.5f;
        wgTileOrigin = int2(floor(wgMinCoord)) - int2(1);
        const uint lane = lid.y * 8u + lid.x;
        if (lane < 25u) {
            const int2 pc = wgTileOrigin + int2(int(lane % 5u), int(lane / 5u));
            if (pc.x >= 0 && pc.y >= 0 && pc.x < int(gridW) && pc.y < int(gridH)) {
                const uint probeIdx = uint(pc.y) * gridW + uint(pc.x);
                const float4 posData = probePositions[probeIdx];
                sGatherPos[lane] = posData;
                if (posData.w > 0.0f) {
                    const uint shBase = probeIdx * 4u;
                    const float4 sh0 = probeSH[shBase + 0u];
                    sGatherSH0[lane] = sh0;
                    if (sh0.w > 0.0f) {
                        sGatherSH1[lane] = probeSH[shBase + 1u];
                        sGatherSH2[lane] = probeSH[shBase + 2u];
                        sGatherSH3[lane] = probeSH[shBase + 3u];
                        float4 nData = probeNormals[probeIdx];
                        if (nData.w > 0.0f) nData.xyz = normalize(nData.xyz);
                        sGatherNorm[lane] = nData;
                    } else {
                        sGatherNorm[lane] = float4(0.0f);
                    }
                } else {
                    sGatherSH0[lane] = float4(0.0f);
                    sGatherNorm[lane] = float4(0.0f);
                }
            } else {
                sGatherPos[lane] = float4(0.0f);
                sGatherSH0[lane] = float4(0.0f);
                sGatherNorm[lane] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid.x >= outW || tid.y >= outH) return;

    // ---------------------------------------------------------------
    // Read pixel depth + normal (nearest GBuffer texel avoids edge depth bleed)
    // ---------------------------------------------------------------
    float2 invOutRes = 1.0f / float2(outW, outH);
    float2 pixelUV = (float2(tid) + 0.5f) * invOutRes;

    uint2 depthSize = uint2(depthTexture.get_width(), depthTexture.get_height());
    uint2 normalSize = uint2(normalTexture.get_width(), normalTexture.get_height());
    uint2 depthCoord = (depthSize.x == outW && depthSize.y == outH)
        ? tid : clamp(uint2(pixelUV * float2(depthSize)), uint2(0u), depthSize - uint2(1u));
    float depth = depthTexture.read(depthCoord, 0).r;

    if (depth <= 0.0001f || depth >= 0.999f) {
        outputTexture.write(float4(0.0f, 0.0f, 0.0f, 0.0f), tid);
        return;
    }

    uint2 normalCoord = (normalSize.x == outW && normalSize.y == outH)
        ? tid : clamp(uint2(pixelUV * float2(normalSize)), uint2(0u), normalSize - uint2(1u));
    float4 normalEncoded = normalTexture.read(normalCoord, 0);
    float3 surfaceNormal = normalize(normalEncoded.xyz * 2.0f - 1.0f);

    // Compare actual receiver/probe surface positions, not only screen
    // proximity. A foreground column and the rear wall may share normals.
    float2 ndc = float2(pixelUV.x * 2.0 - 1.0, 1.0 - pixelUV.y * 2.0);
    float4 receiverH = global.inv_view_projection * float4(ndc, depth, 1.0);
    float3 receiverPos = receiverH.xyz / receiverH.w;
    float4 footprintH = global.inv_view_projection * float4(
        ndc + float2(2.0 * downsample / float(renderW), 0.0), depth, 1.0);
    float planeSigma = max(0.02, distance(receiverPos, footprintH.xyz / footprintH.w) * 0.25);

    // Continuous tent reconstruction on the probe-center lattice. Radius two
    // includes diagonal/coarse probes when the adaptive fine tier is inactive.
    // A tap enters/leaves the 4x4 footprint at zero weight, avoiding the old
    // fixed cross's discontinuities at every downsample-sized pixel block.
    float2 probeCoord = ((float2(tid) + 0.5f) * outToRender) / downsample - 0.5f;
    int2 baseProbe = int2(floor(probeCoord));

    float3 irradianceSum = float3(0.0f);
    float  confidenceOut = 0.0f;
    float  weightSum     = 0.0f;
    // Frozen Vulkan tier0 reconstruction: retain the same-surface fallback
    // when normal attenuation leaves only a sub-threshold weight sum.
    float3 fallbackIrradianceSum = float3(0.0f);
    float fallbackConfidenceOut = 0.0f;
    float fallbackWeightSum = 0.0f;

    if (useSharedProbes) {
        const float inv2PlaneSigma2 = -0.5f / (planeSigma * planeSigma);
        const int2 baseRel = baseProbe - int2(1) - wgTileOrigin;
        for (int dy = 0; dy < 4; ++dy) {
            const int py = baseProbe.y - 1 + dy;
            const float ty = max(0.0f, 1.0f - abs(float(py) - probeCoord.y) * 0.5f);
            if (ty <= 0.0f) continue;
            const int ry = baseRel.y + dy;
            if (ry < 0 || ry >= 5) continue;
            for (int dx = 0; dx < 4; ++dx) {
                const int px = baseProbe.x - 1 + dx;
                const float tx = max(0.0f, 1.0f - abs(float(px) - probeCoord.x) * 0.5f);
                const float spatialWeight = tx * ty;
                if (spatialWeight <= 0.0f) continue;
                const int rx = baseRel.x + dx;
                if (rx < 0 || rx >= 5) continue;

                const uint sIdx = uint(ry * 5 + rx);
                const float4 posData = sGatherPos[sIdx];
                if (posData.w <= 0.0f) continue;
                const float4 sh0Data = sGatherSH0[sIdx];
                if (sh0Data.w <= 0.0f) continue;

                const float3 surfaceDelta = posData.xyz - receiverPos;
                const float planeDistance = abs(dot(surfaceDelta, surfaceNormal));
                const float geometryWeight = exp(planeDistance * planeDistance * inv2PlaneSigma2);
                if (geometryWeight < 1e-5f) continue;

                float3 irr = evalSHIrradiance(sh0Data.rgb, sGatherSH1[sIdx].rgb,
                                              sGatherSH2[sIdx].rgb, sGatherSH3[sIdx].rgb,
                                              surfaceNormal);
                irr = max(irr, float3(0.0f));

                const float sh0w = sh0Data.w;
                const float baseWeight = spatialWeight * geometryWeight * sh0w;
                fallbackIrradianceSum += irr * baseWeight;
                fallbackConfidenceOut += sh0w * baseWeight;
                fallbackWeightSum += baseWeight;

                float normalWeight = 1.0f;
                const float4 probeNormData = sGatherNorm[sIdx];
                if (probeNormData.w > 0.0f) {
                    const float nDot = dot(surfaceNormal, probeNormData.xyz);
                    normalWeight = mix(0.15f, 1.0f, smoothstep(-0.25f, 0.8f, nDot));
                }

                const float w = baseWeight * normalWeight;
                irradianceSum += irr * w;
                confidenceOut += sh0w * w;
                weightSum += w;
            }
        }
    } else
    for (int i = 0; i < 16; ++i) {
        int2 npc = baseProbe + int2(i % 4 - 1, i / 4 - 1);
        float2 tent = max(float2(0.0), 1.0 - abs(float2(npc) - probeCoord) * 0.5);
        float spatialWeight = tent.x * tent.y;
        if (spatialWeight <= 0.0) continue;
        if (npc.x < 0 || npc.y < 0 ||
            npc.x >= int(gridW) || npc.y >= int(gridH)) {
            continue;
        }

        uint probeIdx = uint(npc.y) * gridW + uint(npc.x);

        float4 posData = probePositions[probeIdx];
        if (posData.w <= 0.0f) continue;

        float3 surfaceDelta = posData.xyz - receiverPos;
        float planeDistance = abs(dot(surfaceDelta, surfaceNormal));
        float geometryWeight = exp(-0.5 * planeDistance * planeDistance / (planeSigma * planeSigma));
        // Underflow means this tap lies on a different surface; do not let
        // confidence normalization resurrect an entirely rejected neighbour.
        if (geometryWeight < 1e-5) continue;

        uint shBase = probeIdx * 4;
        float sh0w = probeSH[shBase + 0].w;
        if (sh0w <= 0.0f) continue;

        float3 sh0 = probeSH[shBase + 0].rgb;
        float3 sh1 = probeSH[shBase + 1].rgb;
        float3 sh2 = probeSH[shBase + 2].rgb;
        float3 sh3 = probeSH[shBase + 3].rgb;

        // Proper SH evaluation at the pixel's surface normal.
        float3 irr = evalSHIrradiance(sh0, sh1, sh2, sh3, surfaceNormal);   // B1
        irr = max(irr, float3(0.0f));

        float baseWeight = spatialWeight * geometryWeight * sh0w;
        fallbackIrradianceSum += irr * baseWeight;
        fallbackConfidenceOut += sh0w * baseWeight;
        fallbackWeightSum += baseWeight;

        // Placement normals attenuate curved/two-sided receivers continuously.
        float normalWeight = 1.0f;
        float4 probeNormData = probeNormals[probeIdx];
        if (probeNormData.w > 0.0f) {
            float3 probeN = normalize(probeNormData.xyz);
            float nDot = dot(surfaceNormal, probeN);
            normalWeight = mix(0.15f, 1.0f, smoothstep(-0.25f, 0.8f, nDot));
        }

        float w = baseWeight * normalWeight;
        irradianceSum += irr * w;
        confidenceOut += sh0w * w;
        weightSum += w;
    }

    if (weightSum <= 1e-6f && fallbackWeightSum > 1e-6f) {
        irradianceSum = fallbackIrradianceSum;
        confidenceOut = fallbackConfidenceOut;
        weightSum = fallbackWeightSum;
    }
    if (weightSum <= 1e-6f) {
        outputTexture.write(float4(0.0f, 0.0f, 0.0f, 0.0f), tid);
        return;
    }

    float3 finalIrr = irradianceSum / weightSum;
    float  finalConf = confidenceOut / weightSum;
    outputTexture.write(float4(max(finalIrr, float3(0.0f)), finalConf), tid);
}

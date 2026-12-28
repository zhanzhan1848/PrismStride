static const uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);

cbuffer GlobalBlock : register(b5, space0)
{
    row_major float4x4 global_view_projection : packoffset(c0);
    row_major float4x4 global_inv_view_projection : packoffset(c4);
    float4 global_camera_position : packoffset(c8);
    float4 global_grid_params : packoffset(c9);
    float4 global_trace_params : packoffset(c10);
    float4 global_sdf_origins[3] : packoffset(c11);
    float4 global_sdf_voxel_sizes[3] : packoffset(c14);
    float4 global_sdf_extents[3] : packoffset(c17);
    uint4 global_sdf_resolutions : packoffset(c20);
    float4 global_surface_cache_params : packoffset(c21);
    float4 global_ddgi_fb[2] : packoffset(c22);
    float4 global_hzb_params : packoffset(c24);
    float4 global_cache_params : packoffset(c25);
    float4 global_diag_params : packoffset(c26);
    float4 global_hint_params : packoffset(c27);
    float4 global_sky_params : packoffset(c28);
    float4 global_wrc_fb[2] : packoffset(c29);
    float4 global_repr_params : packoffset(c31);
    float4 global_tier_params : packoffset(c32);
};

ByteAddressBuffer probePositions : register(t3, space0);
ByteAddressBuffer probeSH : register(t4, space0);
ByteAddressBuffer probeNormals : register(t6, space0);
Texture2D<float4> depthTexture : register(t0, space0);
Texture2D<float4> normalTexture : register(t1, space0);
RWTexture2D<float4> outputTexture : register(u2, space0);

static uint3 gl_WorkGroupID;
static uint3 gl_LocalInvocationID;
static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

groupshared float4 sGatherPos[25];
groupshared float4 sGatherSH0[25];
groupshared float4 sGatherSH1[25];
groupshared float4 sGatherSH2[25];
groupshared float4 sGatherSH3[25];
groupshared float4 sGatherNorm[25];

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

float4 sampleBilinearRGBA(Texture2D<float4> tex, float2 uv)
{
    uint _62_dummy_parameter;
    float2 size = float2(int2(spvTextureSize(tex, uint(0), _62_dummy_parameter)));
    float2 px = (uv * size) - 0.5f.xx;
    int2 p0 = int2(floor(px));
    float2 f = frac(px);
    int2 c00 = clamp(p0, int2(0, 0), int2(size) - int2(1, 1));
    int2 c10 = clamp(p0 + int2(1, 0), int2(0, 0), int2(size) - int2(1, 1));
    int2 c01 = clamp(p0 + int2(0, 1), int2(0, 0), int2(size) - int2(1, 1));
    int2 c11 = clamp(p0 + int2(1, 1), int2(0, 0), int2(size) - int2(1, 1));
    float4 s00 = tex.Load(int3(c00, 0));
    float4 s10 = tex.Load(int3(c10, 0));
    float4 s01 = tex.Load(int3(c01, 0));
    float4 s11 = tex.Load(int3(c11, 0));
    float4 a = lerp(s00, s10, f.x.xxxx);
    float4 b = lerp(s01, s11, f.x.xxxx);
    return lerp(a, b, f.y.xxxx);
}

float3 evalSHIrradiance(float3 sh0, float3 sh1, float3 sh2, float3 sh3, float3 N)
{
    return (((sh0 * 0.88622760772705078125f) + (sh1 * ((-1.02332770824432373046875f) * N.y))) + (sh2 * (1.02332770824432373046875f * N.z))) + (sh3 * ((-1.02332770824432373046875f) * N.x));
}

void comp_main()
{
    uint2 tid = gl_GlobalInvocationID.xy;
    uint renderW = uint(global_trace_params.z);
    uint renderH = uint(global_trace_params.w);
    uint gridW = uint(global_grid_params.x);
    uint gridH = uint(global_grid_params.y);
    float downsample = global_grid_params.z;
    bool _201 = downsample >= 8.0f;
    bool _208;
    if (_201)
    {
        _208 = global_tier_params.x <= 0.5f;
    }
    else
    {
        _208 = _201;
    }
    bool useSharedProbes = _208;
    int2 wgTileOrigin = int2(0, 0);
    if (useSharedProbes)
    {
        float2 wgMinCoord = ((float2(gl_WorkGroupID.xy * uint2(8u, 8u)) + 0.5f.xx) / downsample.xx) - 0.5f.xx;
        wgTileOrigin = int2(floor(wgMinCoord)) - int2(1, 1);
        uint lane = (gl_LocalInvocationID.y * 8u) + gl_LocalInvocationID.x;
        if (lane < 25u)
        {
            int2 pc = wgTileOrigin + int2(int(lane % 5u), int(lane / 5u));
            bool _260 = pc.x >= 0;
            bool _266;
            if (_260)
            {
                _266 = pc.y >= 0;
            }
            else
            {
                _266 = _260;
            }
            bool _274;
            if (_266)
            {
                _274 = pc.x < int(gridW);
            }
            else
            {
                _274 = _266;
            }
            bool _282;
            if (_274)
            {
                _282 = pc.y < int(gridH);
            }
            else
            {
                _282 = _274;
            }
            if (_282)
            {
                uint probeIdx = (uint(pc.y) * gridW) + uint(pc.x);
                float4 posData = asfloat(probePositions.Load4(probeIdx * 16 + 0));
                sGatherPos[lane] = posData;
                if (posData.w > 0.0f)
                {
                    uint shBase = probeIdx * 4u;
                    float4 sh0 = asfloat(probeSH.Load4((shBase + 0u) * 16 + 0));
                    sGatherSH0[lane] = sh0;
                    if (sh0.w > 0.0f)
                    {
                        sGatherSH1[lane] = asfloat(probeSH.Load4((shBase + 1u) * 16 + 0));
                        sGatherSH2[lane] = asfloat(probeSH.Load4((shBase + 2u) * 16 + 0));
                        sGatherSH3[lane] = asfloat(probeSH.Load4((shBase + 3u) * 16 + 0));
                        float4 nData = asfloat(probeNormals.Load4(probeIdx * 16 + 0));
                        if (nData.w > 0.0f)
                        {
                            float4 _373 = nData;
                            float3 _375 = normalize(_373.xyz);
                            nData.x = _375.x;
                            nData.y = _375.y;
                            nData.z = _375.z;
                        }
                        sGatherNorm[lane] = nData;
                    }
                    else
                    {
                        sGatherNorm[lane] = 0.0f.xxxx;
                    }
                }
                else
                {
                    sGatherSH0[lane] = 0.0f.xxxx;
                    sGatherNorm[lane] = 0.0f.xxxx;
                }
            }
            else
            {
                sGatherPos[lane] = 0.0f.xxxx;
                sGatherSH0[lane] = 0.0f.xxxx;
                sGatherNorm[lane] = 0.0f.xxxx;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    bool _406 = tid.x >= renderW;
    bool _414;
    if (!_406)
    {
        _414 = tid.y >= renderH;
    }
    else
    {
        _414 = _406;
    }
    if (_414)
    {
        return;
    }
    float2 invRes = 1.0f.xx / float2(float(renderW), float(renderH));
    float2 pixelUV = (float2(tid) + 0.5f.xx) * invRes;
    uint _437_dummy_parameter;
    int2 _437 = int2(spvTextureSize(depthTexture, uint(0), _437_dummy_parameter));
    int2 _442 = int2(int(renderW), int(renderH));
    bool exactDepth = all(bool2(_437.x == _442.x, _437.y == _442.y));
    uint _449_dummy_parameter;
    int2 _449 = int2(spvTextureSize(normalTexture, uint(0), _449_dummy_parameter));
    int2 _454 = int2(int(renderW), int(renderH));
    bool exactNormal = all(bool2(_449.x == _454.x, _449.y == _454.y));
    float _459;
    if (exactDepth)
    {
        _459 = depthTexture.Load(int3(int2(tid), 0)).x;
    }
    else
    {
        float2 param = pixelUV;
        _459 = sampleBilinearRGBA(depthTexture, param).x;
    }
    float depth = _459;
    if ((depth <= 9.9999997473787516355514526367188e-05f) || (depth >= 0.999000012874603271484375f))
    {
        outputTexture[int2(tid)] = 0.0f.xxxx;
        return;
    }
    float4 _491;
    if (exactNormal)
    {
        _491 = normalTexture.Load(int3(int2(tid), 0));
    }
    else
    {
        float2 param_1 = pixelUV;
        _491 = sampleBilinearRGBA(normalTexture, param_1);
    }
    float4 normalEncoded = _491;
    float3 surfaceNormal = normalize((normalEncoded.xyz * 2.0f) - 1.0f.xxx);
    float2 ndc = float2((pixelUV.x * 2.0f) - 1.0f, 1.0f - (pixelUV.y * 2.0f));
    float4 receiverH = mul(float4(ndc, depth, 1.0f), global_inv_view_projection);
    float3 receiverPos = receiverH.xyz / receiverH.w.xxx;
    float4 footprintH = mul(float4(ndc + float2((2.0f * downsample) / float(renderW), 0.0f), depth, 1.0f), global_inv_view_projection);
    float planeSigma = max(0.0199999995529651641845703125f, distance(receiverPos, footprintH.xyz / footprintH.w.xxx) * 0.25f);
    float2 probeCoord = ((float2(tid) + 0.5f.xx) / downsample.xx) - 0.5f.xx;
    int2 baseProbe = int2(floor(probeCoord));
    float3 irradianceSum = 0.0f.xxx;
    float confidenceOut = 0.0f;
    float weightSum = 0.0f;
    float3 fallbackIrradianceSum = 0.0f.xxx;
    float fallbackConfidenceOut = 0.0f;
    float fallbackWeightSum = 0.0f;
    if (useSharedProbes)
    {
        float inv2PlaneSigma2 = (-0.5f) / (planeSigma * planeSigma);
        int2 baseRel = (baseProbe - int2(1, 1)) - wgTileOrigin;
        for (int dy = 0; dy < 4; dy++)
        {
            int py = (baseProbe.y - 1) + dy;
            float ty = max(0.0f, 1.0f - (abs(float(py) - probeCoord.y) * 0.5f));
            if (ty <= 0.0f)
            {
                continue;
            }
            int ry = baseRel.y + dy;
            if ((ry < 0) || (ry >= 5))
            {
                continue;
            }
            for (int dx = 0; dx < 4; dx++)
            {
                int px = (baseProbe.x - 1) + dx;
                float tx = max(0.0f, 1.0f - (abs(float(px) - probeCoord.x) * 0.5f));
                float spatialWeight = tx * ty;
                if (spatialWeight <= 0.0f)
                {
                    continue;
                }
                int rx = baseRel.x + dx;
                if ((rx < 0) || (rx >= 5))
                {
                    continue;
                }
                uint sIdx = uint((ry * 5) + rx);
                float4 posData_1 = sGatherPos[sIdx];
                if (posData_1.w <= 0.0f)
                {
                    continue;
                }
                float4 sh0Data = sGatherSH0[sIdx];
                if (sh0Data.w <= 0.0f)
                {
                    continue;
                }
                float3 surfaceDelta = posData_1.xyz - receiverPos;
                float planeDistance = abs(dot(surfaceDelta, surfaceNormal));
                float geometryWeight = exp((planeDistance * planeDistance) * inv2PlaneSigma2);
                if (geometryWeight < 9.9999997473787516355514526367188e-06f)
                {
                    continue;
                }
                float3 param_2 = sh0Data.xyz;
                float3 param_3 = sGatherSH1[sIdx].xyz;
                float3 param_4 = sGatherSH2[sIdx].xyz;
                float3 param_5 = sGatherSH3[sIdx].xyz;
                float3 param_6 = surfaceNormal;
                float3 irr = evalSHIrradiance(param_2, param_3, param_4, param_5, param_6);
                irr = max(irr, 0.0f.xxx);
                float sh0w = sh0Data.w;
                float baseWeight = (spatialWeight * geometryWeight) * sh0w;
                fallbackIrradianceSum += (irr * baseWeight);
                fallbackConfidenceOut += (sh0w * baseWeight);
                fallbackWeightSum += baseWeight;
                float normalWeight = 1.0f;
                float4 probeNormData = sGatherNorm[sIdx];
                if (probeNormData.w > 0.0f)
                {
                    float nDot = dot(surfaceNormal, probeNormData.xyz);
                    normalWeight = lerp(0.1500000059604644775390625f, 1.0f, smoothstep(-0.25f, 0.800000011920928955078125f, nDot));
                }
                float w = baseWeight * normalWeight;
                irradianceSum += (irr * w);
                confidenceOut += (sh0w * w);
                weightSum += w;
            }
        }
    }
    else
    {
        for (int i = 0; i < 16; i++)
        {
            int2 npc = baseProbe + int2((i % 4) - 1, (i / 4) - 1);
            float2 tent = max(0.0f.xx, 1.0f.xx - (abs(float2(npc) - probeCoord) * 0.5f));
            float spatialWeight_1 = tent.x * tent.y;
            if (spatialWeight_1 <= 0.0f)
            {
                continue;
            }
            bool _872 = npc.x < 0;
            bool _879;
            if (!_872)
            {
                _879 = npc.y < 0;
            }
            else
            {
                _879 = _872;
            }
            bool _888;
            if (!_879)
            {
                _888 = npc.x >= int(gridW);
            }
            else
            {
                _888 = _879;
            }
            bool _897;
            if (!_888)
            {
                _897 = npc.y >= int(gridH);
            }
            else
            {
                _897 = _888;
            }
            if (_897)
            {
                continue;
            }
            uint slotsPerTile = (global_tier_params.x > 0.5f) ? 4u : 1u;
            uint tileIdx = (uint(npc.y) * gridW) + uint(npc.x);
            uint bestSlot = 4294967295u;
            float bestGeomW = -1.0f;
            float4 bestPos = 0.0f.xxxx;
            for (uint s = 0u; s < slotsPerTile; s++)
            {
                uint candIdx = (tileIdx * slotsPerTile) + s;
                float4 posData_2 = asfloat(probePositions.Load4(candIdx * 16 + 0));
                if (posData_2.w <= 0.0f)
                {
                    continue;
                }
                float3 surfaceDelta_1 = posData_2.xyz - receiverPos;
                float planeDistance_1 = abs(dot(surfaceDelta_1, surfaceNormal));
                float geometryWeight_1 = exp((((-0.5f) * planeDistance_1) * planeDistance_1) / (planeSigma * planeSigma));
                if (geometryWeight_1 > bestGeomW)
                {
                    bestGeomW = geometryWeight_1;
                    bestSlot = candIdx;
                    bestPos = posData_2;
                }
            }
            if (bestSlot == 4294967295u)
            {
                continue;
            }
            if (bestGeomW < 9.9999997473787516355514526367188e-06f)
            {
                continue;
            }
            uint probeIdx_1 = bestSlot;
            float4 posData_3 = bestPos;
            float geometryWeight_2 = bestGeomW;
            uint shBase_1 = probeIdx_1 * 4u;
            float sh0w_1 = asfloat(probeSH.Load((shBase_1 + 0u) * 16 + 12));
            if (sh0w_1 <= 0.0f)
            {
                continue;
            }
            float3 sh0_1 = asfloat(probeSH.Load4((shBase_1 + 0u) * 16 + 0)).xyz;
            float3 sh1 = asfloat(probeSH.Load4((shBase_1 + 1u) * 16 + 0)).xyz;
            float3 sh2 = asfloat(probeSH.Load4((shBase_1 + 2u) * 16 + 0)).xyz;
            float3 sh3 = asfloat(probeSH.Load4((shBase_1 + 3u) * 16 + 0)).xyz;
            float3 param_7 = sh0_1;
            float3 param_8 = sh1;
            float3 param_9 = sh2;
            float3 param_10 = sh3;
            float3 param_11 = surfaceNormal;
            float3 irr_1 = evalSHIrradiance(param_7, param_8, param_9, param_10, param_11);
            irr_1 = max(irr_1, 0.0f.xxx);
            float baseWeight_1 = (spatialWeight_1 * geometryWeight_2) * sh0w_1;
            fallbackIrradianceSum += (irr_1 * baseWeight_1);
            fallbackConfidenceOut += (sh0w_1 * baseWeight_1);
            fallbackWeightSum += baseWeight_1;
            float normalWeight_1 = 1.0f;
            float4 probeNormData_1 = asfloat(probeNormals.Load4(probeIdx_1 * 16 + 0));
            if (probeNormData_1.w > 0.0f)
            {
                float3 probeN = normalize(probeNormData_1.xyz);
                float nDot_1 = dot(surfaceNormal, probeN);
                normalWeight_1 = lerp(0.1500000059604644775390625f, 1.0f, smoothstep(-0.25f, 0.800000011920928955078125f, nDot_1));
            }
            float w_1 = baseWeight_1 * normalWeight_1;
            irradianceSum += (irr_1 * w_1);
            confidenceOut += (sh0w_1 * w_1);
            weightSum += w_1;
        }
    }
    if ((weightSum <= 9.9999999747524270787835121154785e-07f) && (fallbackWeightSum > 9.9999999747524270787835121154785e-07f))
    {
        irradianceSum = fallbackIrradianceSum;
        confidenceOut = fallbackConfidenceOut;
        weightSum = fallbackWeightSum;
    }
    if (weightSum <= 9.9999999747524270787835121154785e-07f)
    {
        outputTexture[int2(tid)] = 0.0f.xxxx;
        return;
    }
    float3 finalIrr = irradianceSum / weightSum.xxx;
    float finalConf = confidenceOut / weightSum;
    outputTexture[int2(tid)] = float4(max(finalIrr, 0.0f.xxx), finalConf);
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

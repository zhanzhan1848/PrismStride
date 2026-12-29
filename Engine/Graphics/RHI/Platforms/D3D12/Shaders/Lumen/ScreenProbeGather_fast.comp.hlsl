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
RWTexture2D<float4> outputTexture : register(u2, space0);
Texture2D<float4> depthTexture : register(t0, space0);
Texture2D<float4> normalTexture : register(t1, space0);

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

uint2 spvImageSize(RWTexture2D<float4> Tex, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(ret.x, ret.y);
    Param = 0u;
    return ret;
}

float3 evalSHIrradiance(float3 sh0, float3 sh1, float3 sh2, float3 sh3, float3 N)
{
    return (((sh0 * 0.88622760772705078125f) + (sh1 * ((-1.02332770824432373046875f) * N.y))) + (sh2 * (1.02332770824432373046875f * N.z))) + (sh3 * ((-1.02332770824432373046875f) * N.x));
}

void comp_main()
{
    uint2 tid = gl_GlobalInvocationID.xy;
    uint _63_dummy_parameter;
    int2 outSize = int2(spvImageSize(outputTexture, _63_dummy_parameter));
    uint outW = uint(outSize.x);
    uint outH = uint(outSize.y);
    uint renderW = uint(global_trace_params.z);
    uint renderH = uint(global_trace_params.w);
    uint gridW = uint(global_grid_params.x);
    uint gridH = uint(global_grid_params.y);
    float downsample = global_grid_params.z;
    float2 outToRender = float2(float(renderW) / float(max(outW, 1u)), float(renderH) / float(max(outH, 1u)));
    float2 effDownsample = downsample.xx / outToRender;
    bool _135 = effDownsample.x >= 8.0f;
    bool _141;
    if (_135)
    {
        _141 = effDownsample.y >= 8.0f;
    }
    else
    {
        _141 = _135;
    }
    bool _149;
    if (_141)
    {
        _149 = global_tier_params.x <= 0.5f;
    }
    else
    {
        _149 = _141;
    }
    bool useSharedProbes = _149;
    int2 wgTileOrigin = int2(0, 0);
    if (useSharedProbes)
    {
        float2 wgMinCoord = (((float2(gl_WorkGroupID.xy * uint2(8u, 8u)) + 0.5f.xx) * outToRender) / downsample.xx) - 0.5f.xx;
        wgTileOrigin = int2(floor(wgMinCoord)) - int2(1, 1);
        uint lane = (gl_LocalInvocationID.y * 8u) + gl_LocalInvocationID.x;
        if (lane < 25u)
        {
            int2 pc = wgTileOrigin + int2(int(lane % 5u), int(lane / 5u));
            bool _206 = pc.x >= 0;
            bool _212;
            if (_206)
            {
                _212 = pc.y >= 0;
            }
            else
            {
                _212 = _206;
            }
            bool _220;
            if (_212)
            {
                _220 = pc.x < int(gridW);
            }
            else
            {
                _220 = _212;
            }
            bool _228;
            if (_220)
            {
                _228 = pc.y < int(gridH);
            }
            else
            {
                _228 = _220;
            }
            if (_228)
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
                            float4 _320 = nData;
                            float3 _322 = normalize(_320.xyz);
                            nData.x = _322.x;
                            nData.y = _322.y;
                            nData.z = _322.z;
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
    bool _353 = tid.x >= outW;
    bool _361;
    if (!_353)
    {
        _361 = tid.y >= outH;
    }
    else
    {
        _361 = _353;
    }
    if (_361)
    {
        return;
    }
    float2 invOutRes = 1.0f.xx / float2(float(outW), float(outH));
    float2 pixelUV = (float2(tid) + 0.5f.xx) * invOutRes;
    uint _386_dummy_parameter;
    int2 depthSize = int2(spvTextureSize(depthTexture, uint(0), _386_dummy_parameter));
    uint _390_dummy_parameter;
    int2 normalSize = int2(spvTextureSize(normalTexture, uint(0), _390_dummy_parameter));
    int2 _397;
    if (all(bool2(depthSize.x == outSize.x, depthSize.y == outSize.y)))
    {
        _397 = int2(tid);
    }
    else
    {
        _397 = clamp(int2(pixelUV * float2(depthSize)), int2(0, 0), depthSize - int2(1, 1));
    }
    int2 depthCoord = _397;
    float depth = depthTexture.Load(int3(depthCoord, 0)).x;
    if ((depth <= 9.9999997473787516355514526367188e-05f) || (depth >= 0.999000012874603271484375f))
    {
        outputTexture[int2(tid)] = 0.0f.xxxx;
        return;
    }
    int2 _435;
    if (all(bool2(normalSize.x == outSize.x, normalSize.y == outSize.y)))
    {
        _435 = int2(tid);
    }
    else
    {
        _435 = clamp(int2(pixelUV * float2(normalSize)), int2(0, 0), normalSize - int2(1, 1));
    }
    int2 normalCoord = _435;
    float4 normalEncoded = normalTexture.Load(int3(normalCoord, 0));
    float3 surfaceNormal = normalize((normalEncoded.xyz * 2.0f) - 1.0f.xxx);
    float2 ndc = float2((pixelUV.x * 2.0f) - 1.0f, 1.0f - (pixelUV.y * 2.0f));
    float4 receiverH = mul(float4(ndc, depth, 1.0f), global_inv_view_projection);
    float3 receiverPos = receiverH.xyz / receiverH.w.xxx;
    float4 footprintH = receiverH + (global_inv_view_projection[0] * ((2.0f * downsample) / float(renderW)));
    float planeSigma = max(0.0199999995529651641845703125f, distance(receiverPos, footprintH.xyz / footprintH.w.xxx) * 0.25f);
    float2 probeCoord = (((float2(tid) + 0.5f.xx) * outToRender) / downsample.xx) - 0.5f.xx;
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
        float shB1 = (-1.02332770824432373046875f) * surfaceNormal.y;
        float shB2 = 1.02332770824432373046875f * surfaceNormal.z;
        float shB3 = (-1.02332770824432373046875f) * surfaceNormal.x;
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
                float planeDistance = dot(surfaceDelta, surfaceNormal);
                float expArg = (planeDistance * planeDistance) * inv2PlaneSigma2;
                if (expArg < (-11.51292514801025390625f))
                {
                    continue;
                }
                float geometryWeight = exp(expArg);
                float3 irr = (((sh0Data.xyz * 0.88622760772705078125f) + (sGatherSH1[sIdx].xyz * shB1)) + (sGatherSH2[sIdx].xyz * shB2)) + (sGatherSH3[sIdx].xyz * shB3);
                irr = max(irr, 0.0f.xxx);
                float sh0w = sh0Data.w;
                float normalWeight = 1.0f;
                float4 probeNormData = sGatherNorm[sIdx];
                if (probeNormData.w > 0.0f)
                {
                    float nDot = dot(surfaceNormal, probeNormData.xyz);
                    normalWeight = lerp(0.1500000059604644775390625f, 1.0f, smoothstep(-0.25f, 0.800000011920928955078125f, nDot));
                }
                float w = ((spatialWeight * geometryWeight) * sh0w) * normalWeight;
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
            bool _821 = npc.x < 0;
            bool _828;
            if (!_821)
            {
                _828 = npc.y < 0;
            }
            else
            {
                _828 = _821;
            }
            bool _837;
            if (!_828)
            {
                _837 = npc.x >= int(gridW);
            }
            else
            {
                _837 = _828;
            }
            bool _846;
            if (!_837)
            {
                _846 = npc.y >= int(gridH);
            }
            else
            {
                _846 = _837;
            }
            if (_846)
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
            float3 param = sh0_1;
            float3 param_1 = sh1;
            float3 param_2 = sh2;
            float3 param_3 = sh3;
            float3 param_4 = surfaceNormal;
            float3 irr_1 = evalSHIrradiance(param, param_1, param_2, param_3, param_4);
            irr_1 = max(irr_1, 0.0f.xxx);
            float baseWeight = (spatialWeight_1 * geometryWeight_2) * sh0w_1;
            fallbackIrradianceSum += (irr_1 * baseWeight);
            fallbackConfidenceOut += (sh0w_1 * baseWeight);
            fallbackWeightSum += baseWeight;
            float normalWeight_1 = 1.0f;
            float4 probeNormData_1 = asfloat(probeNormals.Load4(probeIdx_1 * 16 + 0));
            if (probeNormData_1.w > 0.0f)
            {
                float3 probeN = normalize(probeNormData_1.xyz);
                float nDot_1 = dot(surfaceNormal, probeN);
                normalWeight_1 = lerp(0.1500000059604644775390625f, 1.0f, smoothstep(-0.25f, 0.800000011920928955078125f, nDot_1));
            }
            float w_1 = baseWeight * normalWeight_1;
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

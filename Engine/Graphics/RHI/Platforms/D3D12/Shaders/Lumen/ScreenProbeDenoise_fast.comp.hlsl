static const uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);

cbuffer DenoiseParamsBlock : register(b4, space0)
{
    float params_sigma_depth : packoffset(c0);
    float params_sigma_normal : packoffset(c0.y);
    float params_sigma_spatial : packoffset(c0.z);
    float params_confidence_threshold : packoffset(c0.w);
    uint params_kernel_radius : packoffset(c1);
    uint params_render_width : packoffset(c1.y);
    uint params_render_height : packoffset(c1.z);
    uint params_pad2 : packoffset(c1.w);
};

Texture2D<float4> depthTexture : register(t2, space0);
Texture2D<float4> normalTexture : register(t1, space0);
Texture2D<float4> giInput : register(t0, space0);
RWTexture2D<float4> giOutput : register(u3, space0);

static uint3 gl_WorkGroupID;
static uint3 gl_LocalInvocationID;
static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

groupshared uint sDenoiseNeedWide;
groupshared float4 sDenoiseGI[144];
groupshared float4 sDenoiseNormDepth[144];

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

float3 decodeNormal(float4 encoded)
{
    return normalize((encoded.xyz * 2.0f) - 1.0f.xxx);
}

float4 sampleBilinearRGBA(Texture2D<float4> tex, float2 uv)
{
    uint _145_dummy_parameter;
    float2 size = float2(int2(spvTextureSize(tex, uint(0), _145_dummy_parameter)));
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

float3 sampleBilinearRGB(Texture2D<float4> tex, float2 uv)
{
    uint _43_dummy_parameter;
    float2 size = float2(int2(spvTextureSize(tex, uint(0), _43_dummy_parameter)));
    float2 px = (uv * size) - 0.5f.xx;
    int2 p0 = int2(floor(px));
    float2 f = frac(px);
    int2 c00 = clamp(p0, int2(0, 0), int2(size) - int2(1, 1));
    int2 c10 = clamp(p0 + int2(1, 0), int2(0, 0), int2(size) - int2(1, 1));
    int2 c01 = clamp(p0 + int2(0, 1), int2(0, 0), int2(size) - int2(1, 1));
    int2 c11 = clamp(p0 + int2(1, 1), int2(0, 0), int2(size) - int2(1, 1));
    float3 s00 = tex.Load(int3(c00, 0)).xyz;
    float3 s10 = tex.Load(int3(c10, 0)).xyz;
    float3 s01 = tex.Load(int3(c01, 0)).xyz;
    float3 s11 = tex.Load(int3(c11, 0)).xyz;
    float3 a = lerp(s00, s10, f.x.xxx);
    float3 b = lerp(s01, s11, f.x.xxx);
    return lerp(a, b, f.y.xxx);
}

void comp_main()
{
    uint2 pixel_pos = gl_GlobalInvocationID.xy;
    uint width = params_render_width;
    uint height = params_render_height;
    float2 invRes = 1.0f.xx / float2(float(max(width, 1u)), float(max(height, 1u)));
    uint _263_dummy_parameter;
    int2 depthSize = int2(spvTextureSize(depthTexture, uint(0), _263_dummy_parameter));
    uint _267_dummy_parameter;
    int2 normalSize = int2(spvTextureSize(normalTexture, uint(0), _267_dummy_parameter));
    int2 _276 = int2(int(width), int(height));
    bool exactDepth = all(bool2(depthSize.x == _276.x, depthSize.y == _276.y));
    int2 _286 = int2(int(width), int(height));
    bool exactNormal = all(bool2(normalSize.x == _286.x, normalSize.y == _286.y));
    uint _292_dummy_parameter;
    int2 _292 = int2(spvTextureSize(giInput, uint(0), _292_dummy_parameter));
    int2 _297 = int2(int(width), int(height));
    bool giExact = all(bool2(_292.x == _297.x, _292.y == _297.y));
    if (giExact)
    {
        int2 tileOrigin = (int2(gl_WorkGroupID.xy) * int2(8, 8)) - int2(2, 2);
        uint lane = (gl_LocalInvocationID.y * 8u) + gl_LocalInvocationID.x;
        if (lane == 0u)
        {
            sDenoiseNeedWide = 0u;
        }
        int2 _397;
        int2 _413;
        for (uint idx = lane; idx < 144u; idx += 64u)
        {
            int2 p = tileOrigin + int2(int(idx % 12u), int(idx / 12u));
            bool _354 = p.x >= 0;
            bool _360;
            if (_354)
            {
                _360 = p.y >= 0;
            }
            else
            {
                _360 = _354;
            }
            bool _368;
            if (_360)
            {
                _368 = p.x < int(width);
            }
            else
            {
                _368 = _360;
            }
            bool _376;
            if (_368)
            {
                _376 = p.y < int(height);
            }
            else
            {
                _376 = _368;
            }
            if (_376)
            {
                sDenoiseGI[idx] = giInput.Load(int3(p, 0));
                float2 uv = (float2(p) + 0.5f.xx) * invRes;
                if (exactNormal)
                {
                    _397 = p;
                }
                else
                {
                    _397 = clamp(int2(uv * float2(normalSize)), int2(0, 0), normalSize - int2(1, 1));
                }
                int2 np = _397;
                if (exactDepth)
                {
                    _413 = p;
                }
                else
                {
                    _413 = clamp(int2(uv * float2(depthSize)), int2(0, 0), depthSize - int2(1, 1));
                }
                int2 dp = _413;
                float4 param = normalTexture.Load(int3(np, 0));
                float3 n = decodeNormal(param);
                float d = depthTexture.Load(int3(dp, 0)).x;
                sDenoiseNormDepth[idx] = float4(n, d);
            }
            else
            {
                sDenoiseGI[idx] = 0.0f.xxxx;
                sDenoiseNormDepth[idx] = float4(0.0f, 0.0f, 0.0f, -1.0f);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        bool _465 = pixel_pos.x < width;
        bool _472;
        if (_465)
        {
            _472 = pixel_pos.y < height;
        }
        else
        {
            _472 = _465;
        }
        bool inBounds = _472;
        uint cIdx = ((gl_LocalInvocationID.y + 2u) * 12u) + (gl_LocalInvocationID.x + 2u);
        float4 centerGI = sDenoiseGI[cIdx];
        float4 cND = sDenoiseNormDepth[cIdx];
        float centerDepth = cND.w;
        float3 centerNormal = cND.xyz;
        bool isSky = (centerDepth <= 9.9999997473787516355514526367188e-05f) || (centerDepth >= 0.999000012874603271484375f);
        float centerConfidence = clamp(centerGI.w, 0.0f, 1.0f);
        int maxR = int(min(params_kernel_radius, 2u));
        bool _522 = (inBounds && (!isSky)) && (maxR >= 2);
        bool _538;
        if (_522)
        {
            bool _529 = params_confidence_threshold <= 0.0f;
            bool _537;
            if (!_529)
            {
                _537 = centerConfidence < params_confidence_threshold;
            }
            else
            {
                _537 = _529;
            }
            _538 = _537;
        }
        else
        {
            _538 = _522;
        }
        bool pixelNeedsWide = _538;
        if (pixelNeedsWide)
        {
            uint _542;
            InterlockedOr(sDenoiseNeedWide, 1u, _542);
        }
        GroupMemoryBarrierWithGroupSync();
        if (!inBounds)
        {
            return;
        }
        if (isSky)
        {
            giOutput[int2(pixel_pos)] = 0.0f.xxxx;
            return;
        }
        float inv2SigmaS2 = (-1.0f) / ((2.0f * params_sigma_spatial) * params_sigma_spatial);
        float ws[3];
        ws[0] = 1.0f;
        ws[1] = exp(1.0f * inv2SigmaS2);
        ws[2] = exp(4.0f * inv2SigmaS2);
        float sn = params_sigma_normal;
        int _586;
        if (sn == 32.0f)
        {
            _586 = 32;
        }
        else
        {
            int _594;
            if (sn == 16.0f)
            {
                _594 = 16;
            }
            else
            {
                int _602;
                if (sn == 8.0f)
                {
                    _602 = 8;
                }
                else
                {
                    int _609;
                    if (sn == 64.0f)
                    {
                        _609 = 64;
                    }
                    else
                    {
                        int _616;
                        if (sn == 4.0f)
                        {
                            _616 = 4;
                        }
                        else
                        {
                            _616 = (sn == 2.0f) ? 2 : 0;
                        }
                        _609 = _616;
                    }
                    _602 = _609;
                }
                _594 = _602;
            }
            _586 = _594;
        }
        int powMode = _586;
        float3 filteredGI = 0.0f.xxx;
        float filteredConfidence = 0.0f;
        float totalWeight = 0.0f;
        int ly = int(gl_LocalInvocationID.y) + 2;
        int lx = int(gl_LocalInvocationID.x) + 2;
        bool _643 = maxR <= 1;
        bool _649;
        if (!_643)
        {
            _649 = sDenoiseNeedWide == 0u;
        }
        else
        {
            _649 = _643;
        }
        if (_649)
        {
            float w_normal;
            for (int dy = -1; dy <= 1; dy++)
            {
                int rowBase = ((ly + dy) * 12) + lx;
                float wy = ws[abs(dy)];
                for (int dx = -1; dx <= 1; dx++)
                {
                    uint sIdx = uint(rowBase + dx);
                    float4 sND = sDenoiseNormDepth[sIdx];
                    if (sND.w < 0.0f)
                    {
                        continue;
                    }
                    float NdotN = dot(centerNormal, sND.xyz);
                    if (NdotN <= 0.0f)
                    {
                        continue;
                    }
                    if (powMode == 8)
                    {
                        float x2 = NdotN * NdotN;
                        float x4 = x2 * x2;
                        w_normal = x4 * x4;
                    }
                    else
                    {
                        if (powMode == 32)
                        {
                            float x2_1 = NdotN * NdotN;
                            float x4_1 = x2_1 * x2_1;
                            float x8 = x4_1 * x4_1;
                            float x16 = x8 * x8;
                            w_normal = x16 * x16;
                        }
                        else
                        {
                            if (powMode == 16)
                            {
                                float x2_2 = NdotN * NdotN;
                                float x4_2 = x2_2 * x2_2;
                                float x8_1 = x4_2 * x4_2;
                                w_normal = x8_1 * x8_1;
                            }
                            else
                            {
                                if (powMode == 64)
                                {
                                    float x2_3 = NdotN * NdotN;
                                    float x4_3 = x2_3 * x2_3;
                                    float x8_2 = x4_3 * x4_3;
                                    float x16_1 = x8_2 * x8_2;
                                    float x32 = x16_1 * x16_1;
                                    w_normal = x32 * x32;
                                }
                                else
                                {
                                    if (powMode == 4)
                                    {
                                        float x2_4 = NdotN * NdotN;
                                        w_normal = x2_4 * x2_4;
                                    }
                                    else
                                    {
                                        if (powMode == 2)
                                        {
                                            w_normal = NdotN * NdotN;
                                        }
                                        else
                                        {
                                            w_normal = pow(NdotN, sn);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    float4 sampleGI = sDenoiseGI[sIdx];
                    float w_depth = exp((-abs(centerDepth - sND.w)) * params_sigma_depth);
                    float w_spatial = wy * ws[abs(dx)];
                    float sampleConfidence = clamp(sampleGI.w, 0.0f, 1.0f);
                    float confidenceWeight = lerp(max(sampleConfidence, 0.0500000007450580596923828125f), 1.0f, centerConfidence);
                    float weight = ((w_depth * w_normal) * w_spatial) * confidenceWeight;
                    filteredGI += (sampleGI.xyz * weight);
                    filteredConfidence += (sampleConfidence * weight);
                    totalWeight += weight;
                }
            }
        }
        else
        {
            int r = pixelNeedsWide ? 2 : 1;
            int _883 = -r;
            float w_normal_1;
            for (int dy_1 = _883; dy_1 <= r; dy_1++)
            {
                int rowBase_1 = ((ly + dy_1) * 12) + lx;
                float wy_1 = ws[abs(dy_1)];
                int _906 = -r;
                for (int dx_1 = _906; dx_1 <= r; dx_1++)
                {
                    uint sIdx_1 = uint(rowBase_1 + dx_1);
                    float4 sND_1 = sDenoiseNormDepth[sIdx_1];
                    if (sND_1.w < 0.0f)
                    {
                        continue;
                    }
                    float NdotN_1 = dot(centerNormal, sND_1.xyz);
                    if (NdotN_1 <= 0.0f)
                    {
                        continue;
                    }
                    if (powMode == 8)
                    {
                        float x2_5 = NdotN_1 * NdotN_1;
                        float x4_4 = x2_5 * x2_5;
                        w_normal_1 = x4_4 * x4_4;
                    }
                    else
                    {
                        if (powMode == 32)
                        {
                            float x2_6 = NdotN_1 * NdotN_1;
                            float x4_5 = x2_6 * x2_6;
                            float x8_3 = x4_5 * x4_5;
                            float x16_2 = x8_3 * x8_3;
                            w_normal_1 = x16_2 * x16_2;
                        }
                        else
                        {
                            if (powMode == 16)
                            {
                                float x2_7 = NdotN_1 * NdotN_1;
                                float x4_6 = x2_7 * x2_7;
                                float x8_4 = x4_6 * x4_6;
                                w_normal_1 = x8_4 * x8_4;
                            }
                            else
                            {
                                if (powMode == 64)
                                {
                                    float x2_8 = NdotN_1 * NdotN_1;
                                    float x4_7 = x2_8 * x2_8;
                                    float x8_5 = x4_7 * x4_7;
                                    float x16_3 = x8_5 * x8_5;
                                    float x32_1 = x16_3 * x16_3;
                                    w_normal_1 = x32_1 * x32_1;
                                }
                                else
                                {
                                    if (powMode == 4)
                                    {
                                        float x2_9 = NdotN_1 * NdotN_1;
                                        w_normal_1 = x2_9 * x2_9;
                                    }
                                    else
                                    {
                                        if (powMode == 2)
                                        {
                                            w_normal_1 = NdotN_1 * NdotN_1;
                                        }
                                        else
                                        {
                                            w_normal_1 = pow(NdotN_1, sn);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    float4 sampleGI_1 = sDenoiseGI[sIdx_1];
                    float w_depth_1 = exp((-abs(centerDepth - sND_1.w)) * params_sigma_depth);
                    float w_spatial_1 = wy_1 * ws[abs(dx_1)];
                    float sampleConfidence_1 = clamp(sampleGI_1.w, 0.0f, 1.0f);
                    float confidenceWeight_1 = lerp(max(sampleConfidence_1, 0.0500000007450580596923828125f), 1.0f, centerConfidence);
                    float weight_1 = ((w_depth_1 * w_normal_1) * w_spatial_1) * confidenceWeight_1;
                    filteredGI += (sampleGI_1.xyz * weight_1);
                    filteredConfidence += (sampleConfidence_1 * weight_1);
                    totalWeight += weight_1;
                }
            }
        }
        if (totalWeight > 9.9999999747524270787835121154785e-07f)
        {
            filteredGI /= totalWeight.xxx;
            filteredConfidence /= totalWeight;
        }
        else
        {
            filteredGI = centerGI.xyz;
            filteredConfidence = centerConfidence;
        }
        giOutput[int2(pixel_pos)] = float4(filteredGI, max(centerConfidence, filteredConfidence));
        return;
    }
    bool _1140 = pixel_pos.x >= width;
    bool _1148;
    if (!_1140)
    {
        _1148 = pixel_pos.y >= height;
    }
    else
    {
        _1148 = _1140;
    }
    if (_1148)
    {
        return;
    }
    float2 centerUV = (float2(pixel_pos) + 0.5f.xx) * invRes;
    float2 param_1 = centerUV;
    float4 centerGI_1 = sampleBilinearRGBA(giInput, param_1);
    int2 _1165;
    if (exactDepth)
    {
        _1165 = int2(pixel_pos);
    }
    else
    {
        _1165 = clamp(int2(centerUV * float2(depthSize)), int2(0, 0), depthSize - int2(1, 1));
    }
    int2 centerDp = _1165;
    float centerDepth_1 = depthTexture.Load(int3(centerDp, 0)).x;
    float2 param_2 = centerUV;
    float4 param_3 = float4(sampleBilinearRGB(normalTexture, param_2), 0.0f);
    float3 centerNormal_1 = decodeNormal(param_3);
    if ((centerDepth_1 <= 9.9999997473787516355514526367188e-05f) || (centerDepth_1 >= 0.999000012874603271484375f))
    {
        giOutput[int2(pixel_pos)] = 0.0f.xxxx;
        return;
    }
    float centerConfidence_1 = clamp(centerGI_1.w, 0.0f, 1.0f);
    uint maxRadius = min(params_kernel_radius, 2u);
    bool _1216 = maxRadius >= 2u;
    bool _1222;
    if (_1216)
    {
        _1222 = params_confidence_threshold > 0.0f;
    }
    else
    {
        _1222 = _1216;
    }
    bool _1229;
    if (_1222)
    {
        _1229 = centerConfidence_1 >= params_confidence_threshold;
    }
    else
    {
        _1229 = _1222;
    }
    uint radius = _1229 ? 1u : maxRadius;
    float3 filteredGI_1 = 0.0f.xxx;
    float filteredConfidence_1 = 0.0f;
    float totalWeight_1 = 0.0f;
    int _1238 = -int(radius);
    int2 _1312;
    for (int dy_2 = _1238; dy_2 <= int(radius); dy_2++)
    {
        int _1251 = -int(radius);
        for (int dx_2 = _1251; dx_2 <= int(radius); dx_2++)
        {
            int2 samplePos = int2(pixel_pos) + int2(dx_2, dy_2);
            bool _1270 = samplePos.x < 0;
            bool _1277;
            if (!_1270)
            {
                _1277 = samplePos.y < 0;
            }
            else
            {
                _1277 = _1270;
            }
            bool _1286;
            if (!_1277)
            {
                _1286 = samplePos.x >= int(width);
            }
            else
            {
                _1286 = _1277;
            }
            bool _1295;
            if (!_1286)
            {
                _1295 = samplePos.y >= int(height);
            }
            else
            {
                _1295 = _1286;
            }
            if (_1295)
            {
                continue;
            }
            float2 sampleUV = (float2(samplePos) + 0.5f.xx) * invRes;
            float2 param_4 = sampleUV;
            float4 sampleGI_2 = sampleBilinearRGBA(giInput, param_4);
            if (exactDepth)
            {
                _1312 = samplePos;
            }
            else
            {
                _1312 = clamp(int2(sampleUV * float2(depthSize)), int2(0, 0), depthSize - int2(1, 1));
            }
            int2 sampleDp = _1312;
            float sampleDepth = depthTexture.Load(int3(sampleDp, 0)).x;
            float2 param_5 = sampleUV;
            float4 param_6 = float4(sampleBilinearRGB(normalTexture, param_5), 0.0f);
            float3 sampleNormal = decodeNormal(param_6);
            float depthDiff = abs(centerDepth_1 - sampleDepth);
            float w_depth_2 = exp((-depthDiff) * params_sigma_depth);
            float NdotN_2 = max(0.0f, dot(centerNormal_1, sampleNormal));
            float w_normal_2 = pow(NdotN_2, params_sigma_normal);
            float spatialDist2 = float((dx_2 * dx_2) + (dy_2 * dy_2));
            float w_spatial_2 = exp((-spatialDist2) / ((2.0f * params_sigma_spatial) * params_sigma_spatial));
            float sampleConfidence_2 = clamp(sampleGI_2.w, 0.0f, 1.0f);
            float confidenceWeight_2 = lerp(max(sampleConfidence_2, 0.0500000007450580596923828125f), 1.0f, centerConfidence_1);
            float weight_2 = ((w_depth_2 * w_normal_2) * w_spatial_2) * confidenceWeight_2;
            filteredGI_1 += (sampleGI_2.xyz * weight_2);
            filteredConfidence_1 += (sampleConfidence_2 * weight_2);
            totalWeight_1 += weight_2;
        }
    }
    if (totalWeight_1 > 9.9999999747524270787835121154785e-07f)
    {
        filteredGI_1 /= totalWeight_1.xxx;
        filteredConfidence_1 /= totalWeight_1;
    }
    else
    {
        filteredGI_1 = centerGI_1.xyz;
        filteredConfidence_1 = centerConfidence_1;
    }
    giOutput[int2(pixel_pos)] = float4(filteredGI_1, max(centerConfidence_1, filteredConfidence_1));
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

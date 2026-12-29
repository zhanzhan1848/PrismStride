// Vulkan reference: Lumen/ScreenProbeDenoise.comp (screen_probe_denoise).
static const uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);

cbuffer DenoiseParamsBlock : register(b4, space0)
{
    float params_sigma_depth : packoffset(c0);
    float params_sigma_normal : packoffset(c0.y);
    float params_sigma_spatial : packoffset(c0.z);
    float params_pad1 : packoffset(c0.w);
    uint params_kernel_radius : packoffset(c1);
    uint params_render_width : packoffset(c1.y);
    uint params_render_height : packoffset(c1.z);
    uint params_pad2 : packoffset(c1.w);
};

Texture2D<float4> giInput : register(t0, space0);
Texture2D<float4> normalTexture : register(t1, space0);
Texture2D<float4> depthTexture : register(t2, space0);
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
    uint _255_dummy_parameter;
    int2 _255 = int2(spvTextureSize(giInput, uint(0), _255_dummy_parameter));
    int2 _260 = int2(int(width), int(height));
    bool _263 = all(bool2(_255.x == _260.x, _255.y == _260.y));
    bool _276;
    if (_263)
    {
        uint _268_dummy_parameter;
        int2 _268 = int2(spvTextureSize(normalTexture, uint(0), _268_dummy_parameter));
        int2 _273 = int2(int(width), int(height));
        _276 = all(bool2(_268.x == _273.x, _268.y == _273.y));
    }
    else
    {
        _276 = _263;
    }
    bool _289;
    if (_276)
    {
        uint _281_dummy_parameter;
        int2 _281 = int2(spvTextureSize(depthTexture, uint(0), _281_dummy_parameter));
        int2 _286 = int2(int(width), int(height));
        _289 = all(bool2(_281.x == _286.x, _281.y == _286.y));
    }
    else
    {
        _289 = _276;
    }
    bool exactRes = _289;
    if (exactRes)
    {
        int2 tileOrigin = (int2(gl_WorkGroupID.xy) * int2(8, 8)) - int2(2, 2);
        uint lane = (gl_LocalInvocationID.y * 8u) + gl_LocalInvocationID.x;
        for (uint idx = lane; idx < 144u; idx += 64u)
        {
            int2 p = tileOrigin + int2(int(idx % 12u), int(idx / 12u));
            bool _338 = p.x >= 0;
            bool _344;
            if (_338)
            {
                _344 = p.y >= 0;
            }
            else
            {
                _344 = _338;
            }
            bool _352;
            if (_344)
            {
                _352 = p.x < int(width);
            }
            else
            {
                _352 = _344;
            }
            bool _360;
            if (_352)
            {
                _360 = p.y < int(height);
            }
            else
            {
                _360 = _352;
            }
            if (_360)
            {
                sDenoiseGI[idx] = giInput.Load(int3(p, 0));
                float4 param = normalTexture.Load(int3(p, 0));
                float3 n = decodeNormal(param);
                float d = depthTexture.Load(int3(p, 0)).x;
                sDenoiseNormDepth[idx] = float4(n, d);
            }
            else
            {
                sDenoiseGI[idx] = 0.0f.xxxx;
                sDenoiseNormDepth[idx] = float4(0.0f, 0.0f, 0.0f, -1.0f);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        bool _409 = pixel_pos.x >= width;
        bool _417;
        if (!_409)
        {
            _417 = pixel_pos.y >= height;
        }
        else
        {
            _417 = _409;
        }
        if (_417)
        {
            return;
        }
        uint cIdx = ((gl_LocalInvocationID.y + 2u) * 12u) + (gl_LocalInvocationID.x + 2u);
        float4 centerGI = sDenoiseGI[cIdx];
        float4 cND = sDenoiseNormDepth[cIdx];
        float centerDepth = cND.w;
        float3 centerNormal = cND.xyz;
        if ((centerDepth <= 9.9999997473787516355514526367188e-05f) || (centerDepth >= 0.999000012874603271484375f))
        {
            giOutput[int2(pixel_pos)] = 0.0f.xxxx;
            return;
        }
        int r = int(min(params_kernel_radius, 2u));
        float inv2SigmaS2 = (-1.0f) / ((2.0f * params_sigma_spatial) * params_sigma_spatial);
        float centerConfidence = clamp(centerGI.w, 0.0f, 1.0f);
        float ws[3];
        ws[0] = 1.0f;
        ws[1] = exp(1.0f * inv2SigmaS2);
        ws[2] = exp(4.0f * inv2SigmaS2);
        float sn = params_sigma_normal;
        int _500;
        if (sn == 32.0f)
        {
            _500 = 32;
        }
        else
        {
            int _508;
            if (sn == 16.0f)
            {
                _508 = 16;
            }
            else
            {
                int _516;
                if (sn == 8.0f)
                {
                    _516 = 8;
                }
                else
                {
                    int _523;
                    if (sn == 64.0f)
                    {
                        _523 = 64;
                    }
                    else
                    {
                        int _530;
                        if (sn == 4.0f)
                        {
                            _530 = 4;
                        }
                        else
                        {
                            _530 = (sn == 2.0f) ? 2 : 0;
                        }
                        _523 = _530;
                    }
                    _516 = _523;
                }
                _508 = _516;
            }
            _500 = _508;
        }
        int powMode = _500;
        float3 filteredGI = 0.0f.xxx;
        float filteredConfidence = 0.0f;
        float totalWeight = 0.0f;
        int ly = int(gl_LocalInvocationID.y) + 2;
        int lx = int(gl_LocalInvocationID.x) + 2;
        int _558 = -r;
        float w_normal;
        for (int dy = _558; dy <= r; dy++)
        {
            int rowBase = ((ly + dy) * 12) + lx;
            float wy = ws[abs(dy)];
            int _582 = -r;
            for (int dx = _582; dx <= r; dx++)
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
                if (powMode == 32)
                {
                    float x2 = NdotN * NdotN;
                    float x4 = x2 * x2;
                    float x8 = x4 * x4;
                    float x16 = x8 * x8;
                    w_normal = x16 * x16;
                }
                else
                {
                    if (powMode == 16)
                    {
                        float x2_1 = NdotN * NdotN;
                        float x4_1 = x2_1 * x2_1;
                        float x8_1 = x4_1 * x4_1;
                        w_normal = x8_1 * x8_1;
                    }
                    else
                    {
                        if (powMode == 8)
                        {
                            float x2_2 = NdotN * NdotN;
                            float x4_2 = x2_2 * x2_2;
                            w_normal = x4_2 * x4_2;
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
    bool _817 = pixel_pos.x >= width;
    bool _825;
    if (!_817)
    {
        _825 = pixel_pos.y >= height;
    }
    else
    {
        _825 = _817;
    }
    if (_825)
    {
        return;
    }
    float2 invRes = 1.0f.xx / float2(float(width), float(height));
    float2 centerUV = (float2(pixel_pos) + 0.5f.xx) * invRes;
    float2 param_1 = centerUV;
    float4 centerGI_1 = sampleBilinearRGBA(giInput, param_1);
    float centerDepth_1 = depthTexture.Load(int3(int2(pixel_pos), 0)).x;
    float2 param_2 = centerUV;
    float4 param_3 = float4(sampleBilinearRGB(normalTexture, param_2), 0.0f);
    float3 centerNormal_1 = decodeNormal(param_3);
    if ((centerDepth_1 <= 9.9999997473787516355514526367188e-05f) || (centerDepth_1 >= 0.999000012874603271484375f))
    {
        giOutput[int2(pixel_pos)] = 0.0f.xxxx;
        return;
    }
    uint radius = min(params_kernel_radius, 2u);
    float3 filteredGI_1 = 0.0f.xxx;
    float filteredConfidence_1 = 0.0f;
    float totalWeight_1 = 0.0f;
    float centerConfidence_1 = clamp(centerGI_1.w, 0.0f, 1.0f);
    int _889 = -int(radius);
    for (int dy_1 = _889; dy_1 <= int(radius); dy_1++)
    {
        int _902 = -int(radius);
        for (int dx_1 = _902; dx_1 <= int(radius); dx_1++)
        {
            int2 samplePos = int2(pixel_pos) + int2(dx_1, dy_1);
            bool _921 = samplePos.x < 0;
            bool _928;
            if (!_921)
            {
                _928 = samplePos.y < 0;
            }
            else
            {
                _928 = _921;
            }
            bool _937;
            if (!_928)
            {
                _937 = samplePos.x >= int(width);
            }
            else
            {
                _937 = _928;
            }
            bool _946;
            if (!_937)
            {
                _946 = samplePos.y >= int(height);
            }
            else
            {
                _946 = _937;
            }
            if (_946)
            {
                continue;
            }
            float2 sampleUV = (float2(samplePos) + 0.5f.xx) * invRes;
            float2 param_4 = sampleUV;
            float4 sampleGI_1 = sampleBilinearRGBA(giInput, param_4);
            float sampleDepth = depthTexture.Load(int3(samplePos, 0)).x;
            float2 param_5 = sampleUV;
            float4 param_6 = float4(sampleBilinearRGB(normalTexture, param_5), 0.0f);
            float3 sampleNormal = decodeNormal(param_6);
            float depthDiff = abs(centerDepth_1 - sampleDepth);
            float w_depth_1 = exp((-depthDiff) * params_sigma_depth);
            float NdotN_1 = max(0.0f, dot(centerNormal_1, sampleNormal));
            float w_normal_1 = pow(NdotN_1, params_sigma_normal);
            float spatialDist2 = float((dx_1 * dx_1) + (dy_1 * dy_1));
            float w_spatial_1 = exp((-spatialDist2) / ((2.0f * params_sigma_spatial) * params_sigma_spatial));
            float sampleConfidence_1 = clamp(sampleGI_1.w, 0.0f, 1.0f);
            float confidenceWeight_1 = lerp(max(sampleConfidence_1, 0.0500000007450580596923828125f), 1.0f, centerConfidence_1);
            float weight_1 = ((w_depth_1 * w_normal_1) * w_spatial_1) * confidenceWeight_1;
            filteredGI_1 += (sampleGI_1.xyz * weight_1);
            filteredConfidence_1 += (sampleConfidence_1 * weight_1);
            totalWeight_1 += weight_1;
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

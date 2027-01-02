cbuffer PassDebugParams : register(b2, space0)
{
    row_major float4x4 params_inv_view_proj : packoffset(c0);
    row_major float4x4 params_proj : packoffset(c4);
    float4 params_misc : packoffset(c8);
    float4 params_misc2 : packoffset(c9);
};

ByteAddressBuffer instance_buf : register(t4, space0);
ByteAddressBuffer shadow_vis : register(t6, space0);
Texture2D<float4> depthTex : register(t3, space0);
SamplerState inputSamp : register(s1, space0);
Texture2D<float4> srcTex : register(t0, space0);
Texture2D<uint4> idTex : register(t5, space0);
SamplerState _idTex_sampler : register(s5, space0);

static float2 inUv;
static float4 outColor;

struct SPIRV_Cross_Input
{
    float2 inUv : TEXCOORD0;
};

struct SPIRV_Cross_Output
{
    float4 outColor : SV_Target0;
};

uint2 spvTextureSize(Texture2D<uint4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

float ndc_depth_to_linear(float ndcDepth, float nearPlane, float farPlane)
{
    return ((2.0f * nearPlane) * farPlane) / ((farPlane + nearPlane) - (ndcDepth * (farPlane - nearPlane)));
}

float3 hash_id_to_color(uint id)
{
    uint h = id * 2654435761u;
    h ^= (h >> 16u);
    h *= 2246822507u;
    h ^= (h >> 13u);
    h *= 3266489909u;
    h ^= (h >> 16u);
    return float3(float(h & 255u) / 255.0f, float((h >> 8u) & 255u) / 255.0f, float((h >> 16u) & 255u) / 255.0f);
}

float3 aces_tonemap(float3 x)
{
    return clamp((x * ((x * 2.5099999904632568359375f) + 0.02999999932944774627685546875f.xxx)) / ((x * ((x * 2.4300000667572021484375f) + 0.589999973773956298828125f.xxx)) + 0.14000000059604644775390625f.xxx), 0.0f.xxx, 1.0f.xxx);
}

void frag_main()
{
    float mode = params_misc.z;
    float2 uv = inUv;
    float near_p = params_misc.x;
    float far_p = params_misc.y;
    float d = depthTex.Sample(inputSamp, uv).x;
    bool background = d >= 0.99989998340606689453125f;
    if (mode < 0.5f)
    {
        outColor = float4(0.0500000007450580596923828125f, 0.0500000007450580596923828125f, 0.0500000007450580596923828125f, 1.0f);
    }
    else
    {
        if (mode < 1.5f)
        {
            float3 c = srcTex.Sample(inputSamp, uv).xyz;
            outColor = float4(pow(clamp(c, 0.0f.xxx, 1.0f.xxx), 0.4545454680919647216796875f.xxx), 1.0f);
        }
        else
        {
            if (mode < 2.5f)
            {
                outColor = float4(srcTex.Sample(inputSamp, uv).xyz, 1.0f);
            }
            else
            {
                if (mode < 3.5f)
                {
                    outColor = float4(srcTex.Sample(inputSamp, uv).xyz, 1.0f);
                }
                else
                {
                    if (mode < 4.5f)
                    {
                        if (background)
                        {
                            outColor = float4(0.0500000007450580596923828125f, 0.0500000007450580596923828125f, 0.0500000007450580596923828125f, 1.0f);
                            return;
                        }
                        float param = d;
                        float param_1 = near_p;
                        float param_2 = far_p;
                        float lin = ndc_depth_to_linear(param, param_1, param_2);
                        outColor = float4(clamp(lin / far_p, 0.0f, 1.0f).xxx, 1.0f);
                    }
                    else
                    {
                        if (mode < 5.5f)
                        {
                            float3 v = srcTex.Sample(inputSamp, uv).xyz + 0.5f.xxx;
                            outColor = float4(clamp(v, 0.0f.xxx, 1.0f.xxx), 1.0f);
                        }
                        else
                        {
                            if (mode < 9.5f)
                            {
                                uint _293_dummy_parameter;
                                uint _packed = idTex.Load(int3(int2(uv * float2(int2(spvTextureSize(idTex, uint(0), _293_dummy_parameter)))), 0)).x;
                                if ((d >= 1.0f) || (_packed == 0u))
                                {
                                    outColor = float4(0.0500000007450580596923828125f, 0.0500000007450580596923828125f, 0.0500000007450580596923828125f, 1.0f);
                                    return;
                                }
                                if (mode < 6.5f)
                                {
                                    uint param_3 = (_packed & 255u) - 1u;
                                    outColor = float4(hash_id_to_color(param_3), 1.0f);
                                    return;
                                }
                                uint cluster = _packed >> 8u;
                                uint id = cluster;
                                for (uint i = 0u; i < uint(params_misc.w); i++)
                                {
                                    uint base = i * 48u;
                                    uint start = instance_buf.Load((base + 34u) * 4 + 0);
                                    bool _358 = cluster >= start;
                                    bool _370;
                                    if (_358)
                                    {
                                        _370 = (cluster - start) < instance_buf.Load((base + 35u) * 4 + 0);
                                    }
                                    else
                                    {
                                        _370 = _358;
                                    }
                                    if (_370)
                                    {
                                        if (mode < 7.5f)
                                        {
                                            id = (instance_buf.Load((base + 37u) * 4 + 0) + cluster) - start;
                                        }
                                        else
                                        {
                                            if (mode >= 8.5f)
                                            {
                                                id = i;
                                            }
                                        }
                                        break;
                                    }
                                }
                                uint param_4 = id;
                                outColor = float4(hash_id_to_color(param_4), 1.0f);
                            }
                            else
                            {
                                if (mode < 10.5f)
                                {
                                    float a = srcTex.Sample(inputSamp, uv).x;
                                    outColor = float4(a.xxx, 1.0f);
                                }
                                else
                                {
                                    if (mode < 12.5f)
                                    {
                                        float3 c_1 = srcTex.Sample(inputSamp, uv).xyz;
                                        float3 param_5 = max(c_1, 0.0f.xxx);
                                        outColor = float4(aces_tonemap(param_5), 1.0f);
                                    }
                                    else
                                    {
                                        if (mode < 13.5f)
                                        {
                                            float3 c_2 = srcTex.Sample(inputSamp, uv).xyz * params_misc2.z;
                                            float3 param_6 = max(c_2, 0.0f.xxx);
                                            outColor = float4(aces_tonemap(param_6), 1.0f);
                                        }
                                        else
                                        {
                                            if (mode < 14.5f)
                                            {
                                                outColor = float4(clamp(srcTex.Sample(inputSamp, uv).xyz, 0.0f.xxx, 1.0f.xxx), 1.0f);
                                            }
                                            else
                                            {
                                                if (mode < 15.5f)
                                                {
                                                    float3 c_3 = srcTex.Sample(inputSamp, uv).xyz;
                                                    outColor = float4(pow(clamp(c_3, 0.0f.xxx, 1.0f.xxx), 0.4545454680919647216796875f.xxx), 1.0f);
                                                }
                                                else
                                                {
                                                    if (mode < 16.5f)
                                                    {
                                                        float2 f = (srcTex.Sample(inputSamp, uv).xy * 2.0f) - 1.0f.xx;
                                                        float3 n = float3(f.x, f.y, (1.0f - abs(f.x)) - abs(f.y));
                                                        float t = clamp(-n.z, 0.0f, 1.0f);
                                                        float3 _553 = n;
                                                        float3 _557 = n;
                                                        float2 _559 = _557.xy + lerp(t.xx, (-t).xx, step(0.0f.xx, _553.xy));
                                                        n.x = _559.x;
                                                        n.y = _559.y;
                                                        outColor = float4((normalize(n) * 0.5f) + 0.5f.xxx, 1.0f);
                                                    }
                                                    else
                                                    {
                                                        if (mode < 17.5f)
                                                        {
                                                            float dep = srcTex.Sample(inputSamp, uv).x;
                                                            if (dep < 0.0f)
                                                            {
                                                                outColor = float4(0.1599999964237213134765625f, 0.039999999105930328369140625f, 0.23999999463558197021484375f, 1.0f);
                                                            }
                                                            else
                                                            {
                                                                float g = pow(clamp(dep / 2.0f, 0.0f, 1.0f), 0.4000000059604644775390625f);
                                                                outColor = float4(g.xxx, 1.0f);
                                                            }
                                                        }
                                                        else
                                                        {
                                                            if (mode < 18.5f)
                                                            {
                                                                float3 c_4 = srcTex.Sample(inputSamp, uv).xyz * params_misc2.z;
                                                                float3 param_7 = max(c_4, 0.0f.xxx);
                                                                outColor = float4(aces_tonemap(param_7), 1.0f);
                                                            }
                                                            else
                                                            {
                                                                if (mode < 19.5f)
                                                                {
                                                                    float3 c_5 = srcTex.Sample(inputSamp, uv).xyz * params_misc2.z;
                                                                    float3 param_8 = max(c_5, 0.0f.xxx);
                                                                    outColor = float4(aces_tonemap(param_8), 1.0f);
                                                                }
                                                                else
                                                                {
                                                                    if (mode < 20.5f)
                                                                    {
                                                                        int2 t_1 = int2(uv * params_misc2.w);
                                                                        float v_1 = asfloat(shadow_vis.Load((t_1.x + (t_1.y * int(params_misc2.w))) * 4 + 0));
                                                                        outColor = float4(clamp(v_1, 0.0f, 1.0f).xxx, 1.0f);
                                                                    }
                                                                    else
                                                                    {
                                                                        if (mode < 21.5f)
                                                                        {
                                                                            float3 c_6 = (srcTex.Sample(inputSamp, uv).xyz * params_misc2.z) * 16.0f;
                                                                            float3 param_9 = max(c_6, 0.0f.xxx);
                                                                            outColor = float4(aces_tonemap(param_9), 1.0f);
                                                                        }
                                                                        else
                                                                        {
                                                                            if (mode < 22.5f)
                                                                            {
                                                                                float3 c_7 = (srcTex.Sample(inputSamp, uv).xyz * params_misc2.z) * 16.0f;
                                                                                float3 param_10 = max(c_7, 0.0f.xxx);
                                                                                outColor = float4(aces_tonemap(param_10), 1.0f);
                                                                            }
                                                                            else
                                                                            {
                                                                                float4 a_1 = srcTex.Sample(inputSamp, uv);
                                                                                outColor = float4(clamp(float3(a_1.x, a_1.y, a_1.z / 16.0f), 0.0f.xxx, 1.0f.xxx), 1.0f);
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
{
    inUv = stage_input.inUv;
    frag_main();
    SPIRV_Cross_Output stage_output;
    stage_output.outColor = outColor;
    return stage_output;
}

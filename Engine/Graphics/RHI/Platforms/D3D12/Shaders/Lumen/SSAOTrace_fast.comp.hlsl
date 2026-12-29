static const uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);

cbuffer GDBlock : register(b3, space0)
{
    row_major float4x4 gd_view : packoffset(c0);
    row_major float4x4 gd_projection : packoffset(c4);
    row_major float4x4 gd_invProjection : packoffset(c8);
    row_major float4x4 gd_viewProjection : packoffset(c12);
    row_major float4x4 gd_previousViewProjection : packoffset(c16);
    row_major float4x4 gd_invViewProjection : packoffset(c20);
    float4 gd_cameraPositionAndViewWidth : packoffset(c24);
    float4 gd_cameraDirectionAndViewHeight : packoffset(c25);
    uint gd_numDirectionalLights : packoffset(c26);
    uint gd_numPunctualLights : packoffset(c26.y);
    float gd_deltaTime : packoffset(c26.z);
    float gd_frameCount : packoffset(c26.w);
    uint gd_renderMode : packoffset(c27);
    uint gd_enableIBL : packoffset(c27.y);
    uint gd_enableDDGI : packoffset(c27.z);
    uint gd_pad_before_jitter : packoffset(c27.w);
    float2 gd_jitterOffset : packoffset(c28);
    float gd_debug_directLightBoost : packoffset(c28.z);
    float gd_debug_iblStrength : packoffset(c28.w);
    float gd_debug_ddgiIndirectWeight : packoffset(c29);
    float gd_debug_exposure : packoffset(c29.y);
    float gd_pad_after_debug_0 : packoffset(c29.z);
    float gd_pad_after_debug_1 : packoffset(c29.w);
};

cbuffer SSAOTraceParams : register(b4, space0)
{
    float params_radius : packoffset(c0);
    float params_power : packoffset(c0.y);
    uint params_direction_count : packoffset(c0.z);
    uint params_sample_count : packoffset(c0.w);
    uint params_frame_index : packoffset(c1);
    uint params_output_width : packoffset(c1.y);
    uint params_output_height : packoffset(c1.z);
    float params_near_plane : packoffset(c1.w);
    float params_far_plane : packoffset(c2);
};

Texture2D<float4> gbuffer_depth : register(t1, space0);
RWTexture2D<float> ssao_out : register(u2, space0);
Texture2D<float4> gbuffer_normal : register(t0, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

float3 ReconstructViewPosAO(float2 uv, float depth_ndc)
{
    float2 ndc = float2((uv.x * 2.0f) - 1.0f, 1.0f - (uv.y * 2.0f));
    float4 clipPos = float4(ndc, depth_ndc, 1.0f);
    float4 viewPosH = mul(clipPos, gd_invProjection);
    float3 viewPos = viewPosH.xyz / viewPosH.w.xxx;
    viewPos.z = -viewPos.z;
    return viewPos;
}

float InterleavedGradientNoise(uint2 pixel, uint frameIndex)
{
    float3 magic = float3(0.067110560834407806396484375f, 0.005837149918079376220703125f, 52.98291778564453125f);
    float2 _noise = float2(pixel) + (float2(float(frameIndex % 5u), float((frameIndex / 5u) % 5u)) * 4.0f);
    return frac(magic.z * frac(dot(_noise, magic.xy)));
}

float hashStep(uint2 pixel, uint sliceIdx, uint stepIdx)
{
    uint n = (((pixel.x * 374761393u) + (pixel.y * 668265263u)) + (sliceIdx * 1274126177u)) + (stepIdx * 1911520717u);
    n = (n ^ (n >> 13u)) * 1274126177u;
    return float(n & 65535u) / 65535.0f;
}

void comp_main()
{
    uint2 pixel_pos = gl_GlobalInvocationID.xy;
    bool _161 = pixel_pos.x >= params_output_width;
    bool _171;
    if (!_161)
    {
        _171 = pixel_pos.y >= params_output_height;
    }
    else
    {
        _171 = _161;
    }
    if (_171)
    {
        return;
    }
    uint _183_dummy_parameter;
    int2 gbuf_size = int2(spvTextureSize(gbuffer_depth, uint(0), _183_dummy_parameter));
    float2 full_size = float2(gbuf_size);
    int2 _197 = int2(int(params_output_width), int(params_output_height)) * int2(2, 2);
    bool exactHalf = all(bool2(_197.x == gbuf_size.x, _197.y == gbuf_size.y));
    int2 full_pixel;
    float2 uv;
    if (exactHalf)
    {
        full_pixel = int2(pixel_pos * uint2(2u, 2u));
        uv = (float2(full_pixel) + 0.5f.xx) / full_size;
    }
    else
    {
        uv = (float2(pixel_pos) + 0.5f.xx) / float2(float(params_output_width), float(params_output_height));
        full_pixel = clamp(int2(uv * full_size), int2(0, 0), gbuf_size - int2(1, 1));
    }
    float depth_ndc = gbuffer_depth.Load(int3(full_pixel, 0)).x;
    if (depth_ndc >= 1.0f)
    {
        ssao_out[int2(pixel_pos)] = float4(1.0f, 0.0f, 0.0f, 0.0f).x;
        return;
    }
    float4 normal_encoded = gbuffer_normal.Load(int3(full_pixel, 0));
    float3 normal_vs = normalize((normal_encoded.xyz * 2.0f) - 1.0f.xxx);
    float2 param = uv;
    float param_1 = depth_ndc;
    float3 view_pos = ReconstructViewPosAO(param, param_1);
    float3 view_dir = normalize(-view_pos);
    float bias = 0.004999999888241291046142578125f * abs(view_pos.z);
    float3 biased_pos = view_pos + (normal_vs * bias);
    float3 view_ray = -view_dir;
    uint2 param_2 = pixel_pos;
    uint param_3 = 0u;
    float _noise = InterleavedGradientNoise(param_2, param_3);
    float visibility = 0.0f;
    float step_size = min(params_radius / max(abs(view_pos.z), 0.00999999977648258209228515625f), 0.20000000298023223876953125f);
    float invRadiusSq = 1.0f / (params_radius * params_radius);
    float invSamples = 1.0f / float(params_sample_count);
    float invDirs = 1.0f / float(params_direction_count);
    float sliceAngleStep = 3.1415927410125732421875f * invDirs;
    float2 full_max = full_size - 1.0f.xx;
    float4 ip0 = gd_invProjection[0];
    float4 ip1 = gd_invProjection[1];
    float4 ip2 = gd_invProjection[2];
    float4 ip3 = gd_invProjection[3];
    bool _356 = ip0.y == 0.0f;
    bool _362;
    if (_356)
    {
        _362 = ip0.z == 0.0f;
    }
    else
    {
        _362 = _356;
    }
    bool _368;
    if (_362)
    {
        _368 = ip0.w == 0.0f;
    }
    else
    {
        _368 = _362;
    }
    bool _374;
    if (_368)
    {
        _374 = ip1.x == 0.0f;
    }
    else
    {
        _374 = _368;
    }
    bool _380;
    if (_374)
    {
        _380 = ip1.z == 0.0f;
    }
    else
    {
        _380 = _374;
    }
    bool _386;
    if (_380)
    {
        _386 = ip1.w == 0.0f;
    }
    else
    {
        _386 = _380;
    }
    bool _392;
    if (_386)
    {
        _392 = ip2.x == 0.0f;
    }
    else
    {
        _392 = _386;
    }
    bool _398;
    if (_392)
    {
        _398 = ip2.y == 0.0f;
    }
    else
    {
        _398 = _392;
    }
    bool simplePersp = _398;
    float3 sv;
    float _589;
    float3 sv_1;
    float _744;
    float3 _797;
    float _845;
    float _873;
    for (uint slice = 0u; slice < params_direction_count; slice++)
    {
        float slice_angle = (float(slice) + _noise) * sliceAngleStep;
        float2 slice_dir = float2(cos(slice_angle), sin(slice_angle));
        float2 slice_step = slice_dir * step_size;
        float horizon_pos = -1.0f;
        float horizon_neg = -1.0f;
        for (uint _step = 1u; _step <= params_sample_count; _step++)
        {
            uint2 param_4 = pixel_pos;
            uint param_5 = slice;
            uint param_6 = _step;
            float jitter = hashStep(param_4, param_5, param_6);
            float t = ((float(_step) - 0.5f) + jitter) * invSamples;
            float2 offset_uv = slice_step * t;
            float2 sample_uv = uv + offset_uv;
            bool _465 = sample_uv.x > 0.0f;
            bool _471;
            if (_465)
            {
                _471 = sample_uv.x < 1.0f;
            }
            else
            {
                _471 = _465;
            }
            bool _477;
            if (_471)
            {
                _477 = sample_uv.y > 0.0f;
            }
            else
            {
                _477 = _471;
            }
            bool _483;
            if (_477)
            {
                _483 = sample_uv.y < 1.0f;
            }
            else
            {
                _483 = _477;
            }
            if (_483)
            {
                int2 sp = int2(clamp(sample_uv * full_size, 0.0f.xx, full_max));
                float sd = gbuffer_depth.Load(int3(sp, 0)).x;
                if (sd < 1.0f)
                {
                    if (simplePersp)
                    {
                        float2 ndc = float2((sample_uv.x * 2.0f) - 1.0f, 1.0f - (sample_uv.y * 2.0f));
                        float invW = 1.0f / ((ip2.w * sd) + ip3.w);
                        sv = float3(((ip0.x * ndc.x) + ip3.x) * invW, ((ip1.y * ndc.y) + ip3.y) * invW, (-((ip2.z * sd) + ip3.z)) * invW);
                    }
                    else
                    {
                        float2 param_7 = sample_uv;
                        float param_8 = sd;
                        sv = ReconstructViewPosAO(param_7, param_8);
                    }
                    float3 delta = sv - biased_pos;
                    float lenSq = dot(delta, delta);
                    if (lenSq > 9.9999999747524270787835121154785e-07f)
                    {
                        float invLen = rsqrt(lenSq);
                        float falloff = 1.0f - clamp(lenSq * invRadiusSq, 0.0f, 1.0f);
                        if (sd < depth_ndc)
                        {
                            _589 = clamp(1.0f - ((depth_ndc - sd) * 30.0f), 0.0f, 1.0f);
                        }
                        else
                        {
                            _589 = 1.0f;
                        }
                        float thickness_w = _589;
                        float cos_a = dot(delta, view_dir) * invLen;
                        float weighted = lerp(-1.0f, cos_a, falloff * thickness_w);
                        horizon_pos = max(horizon_pos, weighted);
                    }
                }
            }
            float2 sample_uv_1 = uv - offset_uv;
            bool _622 = sample_uv_1.x > 0.0f;
            bool _628;
            if (_622)
            {
                _628 = sample_uv_1.x < 1.0f;
            }
            else
            {
                _628 = _622;
            }
            bool _634;
            if (_628)
            {
                _634 = sample_uv_1.y > 0.0f;
            }
            else
            {
                _634 = _628;
            }
            bool _640;
            if (_634)
            {
                _640 = sample_uv_1.y < 1.0f;
            }
            else
            {
                _640 = _634;
            }
            if (_640)
            {
                int2 sp_1 = int2(clamp(sample_uv_1 * full_size, 0.0f.xx, full_max));
                float sd_1 = gbuffer_depth.Load(int3(sp_1, 0)).x;
                if (sd_1 < 1.0f)
                {
                    if (simplePersp)
                    {
                        float2 ndc_1 = float2((sample_uv_1.x * 2.0f) - 1.0f, 1.0f - (sample_uv_1.y * 2.0f));
                        float invW_1 = 1.0f / ((ip2.w * sd_1) + ip3.w);
                        sv_1 = float3(((ip0.x * ndc_1.x) + ip3.x) * invW_1, ((ip1.y * ndc_1.y) + ip3.y) * invW_1, (-((ip2.z * sd_1) + ip3.z)) * invW_1);
                    }
                    else
                    {
                        float2 param_9 = sample_uv_1;
                        float param_10 = sd_1;
                        sv_1 = ReconstructViewPosAO(param_9, param_10);
                    }
                    float3 delta_1 = sv_1 - biased_pos;
                    float lenSq_1 = dot(delta_1, delta_1);
                    if (lenSq_1 > 9.9999999747524270787835121154785e-07f)
                    {
                        float invLen_1 = rsqrt(lenSq_1);
                        float falloff_1 = 1.0f - clamp(lenSq_1 * invRadiusSq, 0.0f, 1.0f);
                        if (sd_1 < depth_ndc)
                        {
                            _744 = clamp(1.0f - ((depth_ndc - sd_1) * 30.0f), 0.0f, 1.0f);
                        }
                        else
                        {
                            _744 = 1.0f;
                        }
                        float thickness_w_1 = _744;
                        float cos_a_1 = dot(delta_1, view_dir) * invLen_1;
                        float weighted_1 = lerp(-1.0f, cos_a_1, falloff_1 * thickness_w_1);
                        horizon_neg = max(horizon_neg, weighted_1);
                    }
                }
            }
        }
        float3 slice_3d = float3(slice_dir.x, slice_dir.y, 0.0f);
        float3 slice_normal = normalize(cross(view_ray, slice_3d));
        float3 proj = normal_vs - (slice_normal * dot(normal_vs, slice_normal));
        float plSq = dot(proj, proj);
        if (plSq > 9.9999999747524270787835121154785e-07f)
        {
            _797 = proj * rsqrt(plSq);
        }
        else
        {
            _797 = view_dir;
        }
        proj = _797;
        float n_cos = dot(proj, view_dir);
        float h1 = clamp(horizon_pos - n_cos, -1.0f, 1.0f);
        float h2 = clamp(horizon_neg - n_cos, -1.0f, 1.0f);
        float a1 = abs(h1);
        float acos1 = (((((((-0.0187292993068695068359375f) * a1) + 0.074261002242565155029296875f) * a1) - 0.212114393711090087890625f) * a1) + 1.570728778839111328125f) * sqrt(max(1.0f - a1, 0.0f));
        if (h1 < 0.0f)
        {
            _845 = 3.1415927410125732421875f - acos1;
        }
        else
        {
            _845 = acos1;
        }
        acos1 = _845;
        float a2 = abs(h2);
        float acos2 = (((((((-0.0187292993068695068359375f) * a2) + 0.074261002242565155029296875f) * a2) - 0.212114393711090087890625f) * a2) + 1.570728778839111328125f) * sqrt(max(1.0f - a2, 0.0f));
        if (h2 < 0.0f)
        {
            _873 = 3.1415927410125732421875f - acos2;
        }
        else
        {
            _873 = acos2;
        }
        acos2 = _873;
        visibility += ((0.25f * (((-h2) * sqrt(max(1.0f - (h2 * h2), 0.0f))) + acos2)) + (0.25f * ((h1 * sqrt(max(1.0f - (h1 * h1), 0.0f))) + acos1)));
    }
    float ao = clamp(visibility * invDirs, 0.0f, 1.0f);
    ao = pow(ao, params_power);
    ao = max(ao, 0.100000001490116119384765625f);
    ssao_out[int2(pixel_pos)] = float4(ao, 0.0f, 0.0f, 0.0f).x;
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

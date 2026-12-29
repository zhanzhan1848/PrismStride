static const uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);

cbuffer SSAOFilterParams : register(b5, space0)
{
    float params_sigma_depth : packoffset(c0);
    float params_sigma_normal : packoffset(c0.y);
    uint params_kernel_radius : packoffset(c0.z);
    uint params_full_width : packoffset(c0.w);
    uint params_full_height : packoffset(c1);
    uint params_half_width : packoffset(c1.y);
    uint params_half_height : packoffset(c1.z);
    float params_adaptive_threshold : packoffset(c1.w);
};

cbuffer GDBlock : register(b4, space0)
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

Texture2D<float4> ssao_input : register(t0, space0);
Texture2D<float4> gbuffer_depth : register(t2, space0);
Texture2D<float4> gbuffer_normal : register(t1, space0);
RWTexture2D<float> ssao_out : register(u3, space0);

static uint3 gl_WorkGroupID;
static uint3 gl_LocalInvocationID;
static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

groupshared uint s_needWide;
groupshared float s_halfAO[8][8];
groupshared float s_linDepth[12][12];
groupshared float3 s_normal[12][12];
groupshared float s_ao[12][12];

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

float NDCDepthToLinear(float ndcDepth, float nearPlane, float farPlane)
{
    return ((2.0f * nearPlane) * farPlane) / ((farPlane + nearPlane) - (ndcDepth * (farPlane - nearPlane)));
}

float sampleHalfResBilinear(float2 uv)
{
    float2 hcoord = (uv * float2(float(params_half_width), float(params_half_height))) - 0.5f.xx;
    int2 p0 = int2(floor(hcoord));
    float2 f = frac(hcoord);
    p0 = clamp(p0, int2(0, 0), int2(int(params_half_width) - 1, int(params_half_height) - 1));
    int2 p1 = clamp(p0 + int2(1, 1), int2(0, 0), int2(int(params_half_width) - 1, int(params_half_height) - 1));
    float v00 = ssao_input.Load(int3(p0, 0)).x;
    float v10 = ssao_input.Load(int3(int2(p1.x, p0.y), 0)).x;
    float v01 = ssao_input.Load(int3(int2(p0.x, p1.y), 0)).x;
    float v11 = ssao_input.Load(int3(p1, 0)).x;
    float a = lerp(v00, v10, f.x);
    float b = lerp(v01, v11, f.x);
    return lerp(a, b, f.y);
}

void comp_main()
{
    uint2 pixel_pos = gl_GlobalInvocationID.xy;
    uint _160_dummy_parameter;
    int2 gbuf_size = int2(spvTextureSize(gbuffer_depth, uint(0), _160_dummy_parameter));
    int2 gbuf_max = gbuf_size - int2(1, 1);
    float2 gbuf_size_f = float2(gbuf_size);
    int2 _179 = int2(int(params_full_width), int(params_full_height));
    bool exactGbuf = all(bool2(gbuf_size.x == _179.x, gbuf_size.y == _179.y));
    bool _186 = params_kernel_radius >= 1u;
    bool _193;
    if (_186)
    {
        _193 = params_kernel_radius <= 2u;
    }
    else
    {
        _193 = _186;
    }
    bool _199;
    if (_193)
    {
        _199 = params_half_width > 0u;
    }
    else
    {
        _199 = _193;
    }
    bool _205;
    if (_199)
    {
        _205 = params_half_height > 0u;
    }
    else
    {
        _205 = _199;
    }
    bool _215;
    if (_205)
    {
        _215 = (params_half_width * 2u) <= (params_full_width + 2u);
    }
    else
    {
        _215 = _205;
    }
    bool _225;
    if (_215)
    {
        _225 = (params_half_height * 2u) <= (params_full_height + 2u);
    }
    else
    {
        _225 = _215;
    }
    if (_225)
    {
        uint2 lid = gl_LocalInvocationID.xy;
        uint tid = (lid.y * 8u) + lid.x;
        if (tid == 0u)
        {
            s_needWide = 0u;
        }
        int2 fullMax = int2(int(params_full_width) - 1, int(params_full_height) - 1);
        int2 halfMax = int2(int(params_half_width) - 1, int(params_half_height) - 1);
        float2 full_size = float2(float(params_full_width), float(params_full_height));
        float2 half_size = float2(float(params_half_width), float(params_half_height));
        float2 inv_full_size = 1.0f.xx / full_size;
        int2 tileOrigin = int2(gl_WorkGroupID.xy * uint2(8u, 8u)) - int2(2, 2);
        int2 fpMin = clamp(tileOrigin, int2(0, 0), fullMax);
        float2 hMinCoord = (((float2(fpMin) + 0.5f.xx) * inv_full_size) * half_size) - 0.5f.xx;
        int2 hBase = clamp(int2(floor(hMinCoord)), int2(0, 0), halfMax);
        s_halfAO[lid.y][lid.x] = ssao_input.Load(int3(clamp(hBase + int2(lid), int2(0, 0), halfMax), 0)).x;
        GroupMemoryBarrierWithGroupSync();
        int2 _406;
        for (uint idx = tid; idx < 144u; idx += 64u)
        {
            int ty = int(idx / 12u);
            int tx = int(idx % 12u);
            int2 fp = tileOrigin + int2(tx, ty);
            bool _365 = fp.x < 0;
            bool _375;
            if (!_365)
            {
                _375 = fp.x >= int(params_full_width);
            }
            else
            {
                _375 = _365;
            }
            bool _382;
            if (!_375)
            {
                _382 = fp.y < 0;
            }
            else
            {
                _382 = _375;
            }
            bool _392;
            if (!_382)
            {
                _392 = fp.y >= int(params_full_height);
            }
            else
            {
                _392 = _382;
            }
            if (_392)
            {
                s_linDepth[ty][tx] = -1.0f;
            }
            else
            {
                if (exactGbuf)
                {
                    _406 = fp;
                }
                else
                {
                    _406 = clamp(int2(((float2(fp) + 0.5f.xx) * inv_full_size) * gbuf_size_f), int2(0, 0), gbuf_max);
                }
                int2 gp = _406;
                float d = gbuffer_depth.Load(int3(gp, 0)).x;
                float param = d;
                float param_1 = 0.100000001490116119384765625f;
                float param_2 = 1000.0f;
                s_linDepth[ty][tx] = NDCDepthToLinear(param, param_1, param_2);
                float4 ne = gbuffer_normal.Load(int3(gp, 0));
                s_normal[ty][tx] = normalize((ne.xyz * 2.0f) - 1.0f.xxx);
                float2 hcoord = (((float2(fp) + 0.5f.xx) * inv_full_size) * half_size) - 0.5f.xx;
                int2 p0 = clamp(int2(floor(hcoord)), int2(0, 0), halfMax);
                float2 f = frac(hcoord);
                int2 p1 = clamp(p0 + int2(1, 1), int2(0, 0), halfMax);
                int2 r0 = clamp(p0 - hBase, int2(0, 0), int2(7, 7));
                int2 r1 = clamp(p1 - hBase, int2(0, 0), int2(7, 7));
                float v00 = s_halfAO[r0.y][r0.x];
                float v10 = s_halfAO[r0.y][r1.x];
                float v01 = s_halfAO[r1.y][r0.x];
                float v11 = s_halfAO[r1.y][r1.x];
                s_ao[ty][tx] = lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        bool _549 = pixel_pos.x < params_full_width;
        bool _557;
        if (_549)
        {
            _557 = pixel_pos.y < params_full_height;
        }
        else
        {
            _557 = _549;
        }
        bool inBounds = _557;
        float center_depth = 1.0f;
        if (inBounds)
        {
            int2 _564;
            if (exactGbuf)
            {
                _564 = int2(pixel_pos);
            }
            else
            {
                _564 = clamp(int2(((float2(pixel_pos) + 0.5f.xx) * inv_full_size) * gbuf_size_f), int2(0, 0), gbuf_max);
            }
            int2 cgp = _564;
            center_depth = gbuffer_depth.Load(int3(cgp, 0)).x;
        }
        int cx = int(lid.x) + 2;
        int cy = int(lid.y) + 2;
        bool _599 = inBounds && (center_depth < 1.0f);
        bool _605;
        if (_599)
        {
            _605 = params_kernel_radius >= 2u;
        }
        else
        {
            _605 = _599;
        }
        bool _613;
        if (_605)
        {
            _613 = params_adaptive_threshold > 0.0f;
        }
        else
        {
            _613 = _605;
        }
        if (_613)
        {
            float cAO = s_ao[cy][cx];
            float maxAoDiff = max(max(abs(cAO - s_ao[cy][cx - 1]), abs(cAO - s_ao[cy][cx + 1])), max(abs(cAO - s_ao[cy - 1][cx]), abs(cAO - s_ao[cy + 1][cx])));
            if (maxAoDiff > params_adaptive_threshold)
            {
                uint _663;
                InterlockedOr(s_needWide, 1u, _663);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (!inBounds)
        {
            return;
        }
        if (center_depth >= 1.0f)
        {
            ssao_out[int2(pixel_pos)] = float4(1.0f, 0.0f, 0.0f, 0.0f).x;
            return;
        }
        float center_linear = s_linDepth[cy][cx];
        float3 center_normal = s_normal[cy][cx];
        bool _695 = params_kernel_radius >= 2u;
        bool _707;
        if (_695)
        {
            bool _700 = params_adaptive_threshold <= 0.0f;
            bool _706;
            if (!_700)
            {
                _706 = s_needWide != 0u;
            }
            else
            {
                _706 = _700;
            }
            _707 = _706;
        }
        else
        {
            _707 = _695;
        }
        bool useWide = _707;
        bool pow32 = params_sigma_normal == 32.0f;
        float ao_sum = 0.0f;
        float weight_sum = 0.0f;
        if (!useWide)
        {
            float w_normal;
            for (int dy = -1; dy <= 1; dy++)
            {
                float wy = (dy == 0) ? 1.0f : 0.606530666351318359375f;
                int sy = cy + dy;
                for (int dx = -1; dx <= 1; dx++)
                {
                    int sx = cx + dx;
                    float sample_linear = s_linDepth[sy][sx];
                    if (sample_linear < 0.0f)
                    {
                        continue;
                    }
                    float depth_diff = abs(center_linear - sample_linear);
                    float min_depth = max(min(center_linear, sample_linear), 0.001000000047497451305389404296875f);
                    float w_depth = exp((-(depth_diff / min_depth)) * params_sigma_depth);
                    float normal_sim = max(dot(center_normal, s_normal[sy][sx]), 0.0f);
                    if (pow32)
                    {
                        float n2 = normal_sim * normal_sim;
                        float n4 = n2 * n2;
                        float n8 = n4 * n4;
                        float n16 = n8 * n8;
                        w_normal = n16 * n16;
                    }
                    else
                    {
                        w_normal = pow(normal_sim, params_sigma_normal);
                    }
                    float wx = (dx == 0) ? 1.0f : 0.606530666351318359375f;
                    float w = (w_depth * w_normal) * (wy * wx);
                    ao_sum += (s_ao[sy][sx] * w);
                    weight_sum += w;
                }
            }
        }
        else
        {
            float ws[3];
            ws[0] = 1.0f;
            ws[1] = 0.882496893405914306640625f;
            ws[2] = 0.606530666351318359375f;
            float w_normal_1;
            for (int dy_1 = -2; dy_1 <= 2; dy_1++)
            {
                float wy_1 = ws[abs(dy_1)];
                int sy_1 = cy + dy_1;
                for (int dx_1 = -2; dx_1 <= 2; dx_1++)
                {
                    int sx_1 = cx + dx_1;
                    float sample_linear_1 = s_linDepth[sy_1][sx_1];
                    if (sample_linear_1 < 0.0f)
                    {
                        continue;
                    }
                    float depth_diff_1 = abs(center_linear - sample_linear_1);
                    float min_depth_1 = max(min(center_linear, sample_linear_1), 0.001000000047497451305389404296875f);
                    float w_depth_1 = exp((-(depth_diff_1 / min_depth_1)) * params_sigma_depth);
                    float normal_sim_1 = max(dot(center_normal, s_normal[sy_1][sx_1]), 0.0f);
                    if (pow32)
                    {
                        float n2_1 = normal_sim_1 * normal_sim_1;
                        float n4_1 = n2_1 * n2_1;
                        float n8_1 = n4_1 * n4_1;
                        float n16_1 = n8_1 * n8_1;
                        w_normal_1 = n16_1 * n16_1;
                    }
                    else
                    {
                        w_normal_1 = pow(normal_sim_1, params_sigma_normal);
                    }
                    float w_1 = (w_depth_1 * w_normal_1) * (wy_1 * ws[abs(dx_1)]);
                    ao_sum += (s_ao[sy_1][sx_1] * w_1);
                    weight_sum += w_1;
                }
            }
        }
        float _975;
        if (weight_sum > 0.0f)
        {
            _975 = ao_sum / weight_sum;
        }
        else
        {
            _975 = 1.0f;
        }
        float ao = clamp(_975, 0.0f, 1.0f);
        ssao_out[int2(pixel_pos)] = float4(ao, 0.0f, 0.0f, 0.0f).x;
        return;
    }
    bool _994 = pixel_pos.x >= params_full_width;
    bool _1003;
    if (!_994)
    {
        _1003 = pixel_pos.y >= params_full_height;
    }
    else
    {
        _1003 = _994;
    }
    if (_1003)
    {
        return;
    }
    float2 full_size_1 = float2(float(params_full_width), float(params_full_height));
    float2 center_uv = (float2(pixel_pos) + 0.5f.xx) / full_size_1;
    int2 _1024;
    if (exactGbuf)
    {
        _1024 = int2(pixel_pos);
    }
    else
    {
        _1024 = clamp(int2(center_uv * gbuf_size_f), int2(0, 0), gbuf_max);
    }
    int2 center_gp = _1024;
    float center_depth_1 = gbuffer_depth.Load(int3(center_gp, 0)).x;
    if (center_depth_1 >= 1.0f)
    {
        ssao_out[int2(pixel_pos)] = float4(1.0f, 0.0f, 0.0f, 0.0f).x;
        return;
    }
    float4 normal_encoded = gbuffer_normal.Load(int3(center_gp, 0));
    float3 center_normal_1 = normalize((normal_encoded.xyz * 2.0f) - 1.0f.xxx);
    float param_3 = center_depth_1;
    float param_4 = 0.100000001490116119384765625f;
    float param_5 = 1000.0f;
    float center_linear_1 = NDCDepthToLinear(param_3, param_4, param_5);
    float ao_sum_1 = 0.0f;
    float weight_sum_1 = 0.0f;
    int radius = int(params_kernel_radius);
    int _1075 = -radius;
    int2 _1148;
    for (int dy_2 = _1075; dy_2 <= radius; dy_2++)
    {
        int _1086 = -radius;
        for (int dx_2 = _1086; dx_2 <= radius; dx_2++)
        {
            int2 sample_full = int2(pixel_pos) + int2(dx_2, dy_2);
            bool _1104 = sample_full.x < 0;
            bool _1114;
            if (!_1104)
            {
                _1114 = sample_full.x >= int(params_full_width);
            }
            else
            {
                _1114 = _1104;
            }
            bool _1121;
            if (!_1114)
            {
                _1121 = sample_full.y < 0;
            }
            else
            {
                _1121 = _1114;
            }
            bool _1131;
            if (!_1121)
            {
                _1131 = sample_full.y >= int(params_full_height);
            }
            else
            {
                _1131 = _1121;
            }
            if (_1131)
            {
                continue;
            }
            float2 sample_uv = (float2(sample_full) + 0.5f.xx) / full_size_1;
            float2 param_6 = sample_uv;
            float ao_val = sampleHalfResBilinear(param_6);
            if (exactGbuf)
            {
                _1148 = sample_full;
            }
            else
            {
                _1148 = clamp(int2(sample_uv * gbuf_size_f), int2(0, 0), gbuf_max);
            }
            int2 sample_gp = _1148;
            float4 s_normal_enc = gbuffer_normal.Load(int3(sample_gp, 0));
            float3 sample_normal = normalize((s_normal_enc.xyz * 2.0f) - 1.0f.xxx);
            float sample_depth = gbuffer_depth.Load(int3(sample_gp, 0)).x;
            float param_7 = sample_depth;
            float param_8 = 0.100000001490116119384765625f;
            float param_9 = 1000.0f;
            float sample_linear_2 = NDCDepthToLinear(param_7, param_8, param_9);
            float depth_diff_2 = abs(center_linear_1 - sample_linear_2);
            float min_depth_2 = max(min(center_linear_1, sample_linear_2), 0.001000000047497451305389404296875f);
            float relative_depth = depth_diff_2 / min_depth_2;
            float w_depth_2 = exp((-relative_depth) * params_sigma_depth);
            float normal_sim_2 = max(dot(center_normal_1, sample_normal), 0.0f);
            float w_normal_2 = pow(normal_sim_2, params_sigma_normal);
            float dist2 = float((dx_2 * dx_2) + (dy_2 * dy_2));
            float w_spatial = exp((-dist2) / ((2.0f * float(radius)) * float(radius)));
            float w_2 = (w_depth_2 * w_normal_2) * w_spatial;
            ao_sum_1 += (ao_val * w_2);
            weight_sum_1 += w_2;
        }
    }
    float _1254;
    if (weight_sum_1 > 0.0f)
    {
        _1254 = ao_sum_1 / weight_sum_1;
    }
    else
    {
        _1254 = 1.0f;
    }
    float ao_1 = _1254;
    ao_1 = clamp(ao_1, 0.0f, 1.0f);
    ssao_out[int2(pixel_pos)] = float4(ao_1, 0.0f, 0.0f, 0.0f).x;
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

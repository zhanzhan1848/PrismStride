// Vulkan reference: Lumen/SSAOFilter.comp (ssao_filter).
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

groupshared float s_halfAO[8][8];
groupshared float s_linDepth[12][12];
groupshared float3 s_normal[12][12];
groupshared float s_ao[12][12];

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
    bool _161 = params_kernel_radius >= 1u;
    bool _168;
    if (_161)
    {
        _168 = params_kernel_radius <= 2u;
    }
    else
    {
        _168 = _161;
    }
    bool _174;
    if (_168)
    {
        _174 = params_half_width > 0u;
    }
    else
    {
        _174 = _168;
    }
    bool _180;
    if (_174)
    {
        _180 = params_half_height > 0u;
    }
    else
    {
        _180 = _174;
    }
    bool _191;
    if (_180)
    {
        _191 = (params_half_width * 2u) <= (params_full_width + 2u);
    }
    else
    {
        _191 = _180;
    }
    bool _202;
    if (_191)
    {
        _202 = (params_half_height * 2u) <= (params_full_height + 2u);
    }
    else
    {
        _202 = _191;
    }
    if (_202)
    {
        uint2 lid = gl_LocalInvocationID.xy;
        uint tid = (lid.y * 8u) + lid.x;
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
        for (uint idx = tid; idx < 144u; idx += 64u)
        {
            int ty = int(idx / 12u);
            int tx = int(idx % 12u);
            int2 fp = tileOrigin + int2(tx, ty);
            bool _336 = fp.x < 0;
            bool _346;
            if (!_336)
            {
                _346 = fp.x >= int(params_full_width);
            }
            else
            {
                _346 = _336;
            }
            bool _353;
            if (!_346)
            {
                _353 = fp.y < 0;
            }
            else
            {
                _353 = _346;
            }
            bool _363;
            if (!_353)
            {
                _363 = fp.y >= int(params_full_height);
            }
            else
            {
                _363 = _353;
            }
            if (_363)
            {
                s_linDepth[ty][tx] = -1.0f;
            }
            else
            {
                float d = gbuffer_depth.Load(int3(fp, 0)).x;
                float param = d;
                float param_1 = 0.100000001490116119384765625f;
                float param_2 = 1000.0f;
                s_linDepth[ty][tx] = NDCDepthToLinear(param, param_1, param_2);
                float4 ne = gbuffer_normal.Load(int3(fp, 0));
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
        bool _501 = pixel_pos.x >= params_full_width;
        bool _510;
        if (!_501)
        {
            _510 = pixel_pos.y >= params_full_height;
        }
        else
        {
            _510 = _501;
        }
        if (_510)
        {
            return;
        }
        float center_depth = gbuffer_depth.Load(int3(int2(pixel_pos), 0)).x;
        if (center_depth >= 1.0f)
        {
            ssao_out[int2(pixel_pos)] = float4(1.0f, 0.0f, 0.0f, 0.0f).x;
            return;
        }
        int cx = int(lid.x) + 2;
        int cy = int(lid.y) + 2;
        float center_linear = s_linDepth[cy][cx];
        float3 center_normal = s_normal[cy][cx];
        int radius = int(params_kernel_radius);
        float inv2r2 = 1.0f / (2.0f * float(radius * radius));
        float ws[3];
        ws[0] = 1.0f;
        ws[1] = exp((-1.0f) * inv2r2);
        ws[2] = exp((-4.0f) * inv2r2);
        bool pow32 = params_sigma_normal == 32.0f;
        float ao_sum = 0.0f;
        float weight_sum = 0.0f;
        int _590 = -radius;
        float w_normal;
        for (int dy = _590; dy <= radius; dy++)
        {
            float wy = ws[abs(dy)];
            int sy = cy + dy;
            int _610 = -radius;
            for (int dx = _610; dx <= radius; dx++)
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
                float w = (w_depth * w_normal) * (wy * ws[abs(dx)]);
                ao_sum += (s_ao[sy][sx] * w);
                weight_sum += w;
            }
        }
        float _718;
        if (weight_sum > 0.0f)
        {
            _718 = ao_sum / weight_sum;
        }
        else
        {
            _718 = 1.0f;
        }
        float ao = clamp(_718, 0.0f, 1.0f);
        ssao_out[int2(pixel_pos)] = float4(ao, 0.0f, 0.0f, 0.0f).x;
        return;
    }
    bool _737 = pixel_pos.x >= params_full_width;
    bool _746;
    if (!_737)
    {
        _746 = pixel_pos.y >= params_full_height;
    }
    else
    {
        _746 = _737;
    }
    if (_746)
    {
        return;
    }
    float center_depth_1 = gbuffer_depth.Load(int3(int2(pixel_pos), 0)).x;
    if (center_depth_1 >= 1.0f)
    {
        ssao_out[int2(pixel_pos)] = float4(1.0f, 0.0f, 0.0f, 0.0f).x;
        return;
    }
    float4 normal_encoded = gbuffer_normal.Load(int3(int2(pixel_pos), 0));
    float3 center_normal_1 = normalize((normal_encoded.xyz * 2.0f) - 1.0f.xxx);
    float2 full_size_1 = float2(float(params_full_width), float(params_full_height));
    float2 center_uv = (float2(pixel_pos) + 0.5f.xx) / full_size_1;
    float param_3 = center_depth_1;
    float param_4 = 0.100000001490116119384765625f;
    float param_5 = 1000.0f;
    float center_linear_1 = NDCDepthToLinear(param_3, param_4, param_5);
    float ao_sum_1 = 0.0f;
    float weight_sum_1 = 0.0f;
    int radius_1 = int(params_kernel_radius);
    int _805 = -radius_1;
    for (int dy_1 = _805; dy_1 <= radius_1; dy_1++)
    {
        int _816 = -radius_1;
        for (int dx_1 = _816; dx_1 <= radius_1; dx_1++)
        {
            int2 sample_full = int2(pixel_pos) + int2(dx_1, dy_1);
            bool _834 = sample_full.x < 0;
            bool _844;
            if (!_834)
            {
                _844 = sample_full.x >= int(params_full_width);
            }
            else
            {
                _844 = _834;
            }
            bool _851;
            if (!_844)
            {
                _851 = sample_full.y < 0;
            }
            else
            {
                _851 = _844;
            }
            bool _861;
            if (!_851)
            {
                _861 = sample_full.y >= int(params_full_height);
            }
            else
            {
                _861 = _851;
            }
            if (_861)
            {
                continue;
            }
            float2 sample_uv = (float2(sample_full) + 0.5f.xx) / full_size_1;
            float2 param_6 = sample_uv;
            float ao_val = sampleHalfResBilinear(param_6);
            float4 s_normal_enc = gbuffer_normal.Load(int3(sample_full, 0));
            float3 sample_normal = normalize((s_normal_enc.xyz * 2.0f) - 1.0f.xxx);
            float sample_depth = gbuffer_depth.Load(int3(sample_full, 0)).x;
            float param_7 = sample_depth;
            float param_8 = 0.100000001490116119384765625f;
            float param_9 = 1000.0f;
            float sample_linear_1 = NDCDepthToLinear(param_7, param_8, param_9);
            float depth_diff_1 = abs(center_linear_1 - sample_linear_1);
            float min_depth_1 = max(min(center_linear_1, sample_linear_1), 0.001000000047497451305389404296875f);
            float relative_depth = depth_diff_1 / min_depth_1;
            float w_depth_1 = exp((-relative_depth) * params_sigma_depth);
            float normal_sim_1 = max(dot(center_normal_1, sample_normal), 0.0f);
            float w_normal_1 = pow(normal_sim_1, params_sigma_normal);
            float dist2 = float((dx_1 * dx_1) + (dy_1 * dy_1));
            float w_spatial = exp((-dist2) / ((2.0f * float(radius_1)) * float(radius_1)));
            float w_1 = (w_depth_1 * w_normal_1) * w_spatial;
            ao_sum_1 += (ao_val * w_1);
            weight_sum_1 += w_1;
        }
    }
    float _970;
    if (weight_sum_1 > 0.0f)
    {
        _970 = ao_sum_1 / weight_sum_1;
    }
    else
    {
        _970 = 1.0f;
    }
    float ao_1 = _970;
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

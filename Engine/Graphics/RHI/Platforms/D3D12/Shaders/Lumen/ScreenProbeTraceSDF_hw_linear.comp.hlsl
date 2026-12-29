// Vulkan reference: Lumen/ScreenProbeTraceSDF.comp (screen_probe_trace_sdf).
struct SDFTraceResult
{
    bool hit;
    float _distance;
    float3 position;
};

static const uint3 gl_WorkGroupSize = uint3(64u, 1u, 1u);

cbuffer DetailSDFTable : register(b8, space0)
{
    float4 dtable_header : packoffset(c0);
    row_major float4x4 dtable_inv_world[4] : packoffset(c1);
    float4 dtable_normal_matrix[4][3] : packoffset(c17);
    float4 dtable_bounds_min[4] : packoffset(c29);
    float4 dtable_bounds_max[4] : packoffset(c33);
    float4 dtable_params[4] : packoffset(c37);
};

cbuffer GlobalData : register(b6, space0)
{
    row_major float4x4 global_view_projection : packoffset(c0);
    row_major float4x4 global_inv_view_projection : packoffset(c4);
    float4 global_camera_position : packoffset(c8);
    float4 global_grid_params : packoffset(c9);
    float4 global_trace_params : packoffset(c10);
    float4 global_sdf_origins[3] : packoffset(c11);
    float4 global_sdf_voxel_sizes[3] : packoffset(c14);
    float4 global_sdf_extents[3] : packoffset(c17);
    float4 global_sdf_resolutions : packoffset(c20);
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
    float4 global_tier_counts : packoffset(c33);
};

ByteAddressBuffer compactList : register(t13, space0);
ByteAddressBuffer probeNormals : register(t4, space0);
RWByteAddressBuffer hit_buffer : register(u5, space0);
ByteAddressBuffer probePositions : register(t3, space0);
ByteAddressBuffer importanceSH : register(t7, space0);
SamplerState sdf_linear_sampler : register(s14, space0);
Texture3D<float4> detail_sdf_0 : register(t9, space0);
Texture3D<float4> detail_sdf_1 : register(t10, space0);
Texture3D<float4> detail_sdf_2 : register(t11, space0);
Texture3D<float4> detail_sdf_3 : register(t12, space0);
Texture3D<float4> sdf0 : register(t0, space0);
Texture3D<float4> sdf1 : register(t1, space0);
Texture3D<float4> sdf2 : register(t2, space0);

static uint3 gl_LocalInvocationID;
static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

uint spvPackSnorm2x16(float2 value)
{
    int2 Packed = int2(round(clamp(value, -1.0, 1.0) * 32767.0)) & 0xffff;
    return uint(Packed.x | (Packed.y << 16));
}

float2 spvUnpackSnorm2x16(uint value)
{
    int SignedValue = int(value);
    int2 Packed = int2(SignedValue << 16, SignedValue) >> 16;
    return clamp(float2(Packed) / 32767.0, -1.0, 1.0);
}

uint spgiJitterHash(inout uint v)
{
    v ^= (v >> 16u);
    v *= 2146121005u;
    v ^= (v >> 15u);
    v *= 2221713035u;
    v ^= (v >> 16u);
    return v;
}

float3x3 spgiJitterRotation(uint probeIdx, float frameSeed)
{
    if (frameSeed < 0.0f)
    {
        return float3x3(float3(1.0f, 0.0f, 0.0f), float3(0.0f, 1.0f, 0.0f), float3(0.0f, 0.0f, 1.0f));
    }
    uint fs = uint(frameSeed);
    uint param = (probeIdx * 2654435769u) ^ fs;
    uint _489 = spgiJitterHash(param);
    uint h1 = _489;
    uint param_1 = h1 ^ 1757159915u;
    uint _495 = spgiJitterHash(param_1);
    uint h2 = _495;
    float a1 = float(h1) * 1.4629181199765639576071407645941e-09f;
    float a2 = float(h2) * 1.4629181199765639576071407645941e-09f;
    float c1 = cos(a1);
    float s1 = sin(a1);
    float c2 = cos(a2);
    float s2 = sin(a2);
    float3x3 rz1 = float3x3(float3(c1, s1, 0.0f), float3(-s1, c1, 0.0f), float3(0.0f, 0.0f, 1.0f));
    float3x3 rxf = float3x3(float3(1.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, -1.0f), float3(0.0f, 1.0f, 0.0f));
    float3x3 rz2 = float3x3(float3(c2, s2, 0.0f), float3(-s2, c2, 0.0f), float3(0.0f, 0.0f, 1.0f));
    return mul(rz1, mul(rxf, rz2));
}

float3 fibonacciDirection(uint rayIndex, uint totalRays)
{
    float theta = (6.283185482025146484375f * float(rayIndex)) / 1.61803400516510009765625f;
    float phi = acos(1.0f - ((2.0f * (float(rayIndex) + 0.5f)) / float(totalRays)));
    return float3(sin(phi) * cos(theta), sin(phi) * sin(theta), cos(phi));
}

float3 spgiImportanceDirection(uint rayIdx, uint raysPerProbe, uint probeIdx, float frameSeed, float3 probeNormal, float3 sh0, float3 sh1, float3 sh2, float3 sh3, inout float invNq)
{
    uint n = min(raysPerProbe, 64u);
    uint param = probeIdx;
    float param_1 = frameSeed;
    float3x3 rot = spgiJitterRotation(param, param_1);
    bool3 _563 = (abs(probeNormal.y) < 0.999000012874603271484375f).xxx;
    float3 up = float3(_563.x ? float3(0.0f, 1.0f, 0.0f).x : float3(1.0f, 0.0f, 0.0f).x, _563.y ? float3(0.0f, 1.0f, 0.0f).y : float3(1.0f, 0.0f, 0.0f).y, _563.z ? float3(0.0f, 1.0f, 0.0f).z : float3(1.0f, 0.0f, 0.0f).z);
    float3 tangent = normalize(cross(up, probeNormal));
    float3 bitangent = cross(probeNormal, tangent);
    float sum = 0.0f;
    float pdf[64];
    for (uint i = 0u; i < n; i++)
    {
        uint param_2 = i;
        uint param_3 = n;
        float3 local = mul(fibonacciDirection(param_2, param_3), rot);
        float3 world = ((tangent * local.x) + (bitangent * local.y)) + (probeNormal * local.z);
        float3 irr = (((sh0 * 0.2820949852466583251953125f) + (sh1 * ((-0.48860299587249755859375f) * world.y))) + (sh2 * (0.48860299587249755859375f * world.z))) + (sh3 * ((-0.48860299587249755859375f) * world.x));
        float lum = max(dot(irr, float3(0.2125999927520751953125f, 0.715200006961822509765625f, 0.072200000286102294921875f)), 0.0f);
        pdf[i] = max(local.z, 0.0199999995529651641845703125f) * (lum + 0.0500000007450580596923828125f);
        sum += pdf[i];
    }
    for (uint i_1 = 0u; i_1 < n; i_1++)
    {
        pdf[i_1] = (0.25f / float(n)) + ((0.75f * pdf[i_1]) / max(sum, 9.9999999747524270787835121154785e-07f));
    }
    sum = 1.0f;
    uint _689;
    if (frameSeed < 0.0f)
    {
        _689 = 0u;
    }
    else
    {
        _689 = uint(frameSeed);
    }
    uint sampleSeed = _689;
    uint param_4 = ((probeIdx * 2654435769u) ^ sampleSeed) ^ (rayIdx * 2246822507u);
    uint _706 = spgiJitterHash(param_4);
    uint sampleHash = _706;
    float jitter = (float(sampleHash & 16777215u) + 0.5f) / 16777216.0f;
    float u = ((float(rayIdx) + jitter) / float(n)) * sum;
    uint c = n - 1u;
    float acc = 0.0f;
    for (uint i_2 = 0u; i_2 < n; i_2++)
    {
        acc += pdf[i_2];
        if (u <= acc)
        {
            c = i_2;
            break;
        }
    }
    invNq = sum / (float(n) * max(pdf[c], 9.9999999747524270787835121154785e-07f));
    uint param_5 = c;
    uint param_6 = n;
    return mul(fibonacciDirection(param_5, param_6), rot);
}

float3 orientAroundNormalTBN(float3 dir, float3 normal)
{
    bool3 _421 = (abs(normal.y) < 0.999000012874603271484375f).xxx;
    float3 up = float3(_421.x ? float3(0.0f, 1.0f, 0.0f).x : float3(1.0f, 0.0f, 0.0f).x, _421.y ? float3(0.0f, 1.0f, 0.0f).y : float3(1.0f, 0.0f, 0.0f).y, _421.z ? float3(0.0f, 1.0f, 0.0f).z : float3(1.0f, 0.0f, 0.0f).z);
    float3 tangent = normalize(cross(up, normal));
    float3 bitangent = cross(normal, tangent);
    return normalize(((tangent * dir.x) + (bitangent * dir.y)) + (normal * dir.z));
}

bool isInsideCascade(float3 pos, float3 origin, float3 extent)
{
    float3 local = pos - origin;
    bool _134 = local.x >= 0.0f;
    bool _142;
    if (_134)
    {
        _142 = local.x < extent.x;
    }
    else
    {
        _142 = _134;
    }
    bool _149;
    if (_142)
    {
        _149 = local.y >= 0.0f;
    }
    else
    {
        _149 = _142;
    }
    bool _157;
    if (_149)
    {
        _157 = local.y < extent.y;
    }
    else
    {
        _157 = _149;
    }
    bool _164;
    if (_157)
    {
        _164 = local.z >= 0.0f;
    }
    else
    {
        _164 = _157;
    }
    bool _172;
    if (_164)
    {
        _172 = local.z < extent.z;
    }
    else
    {
        _172 = _164;
    }
    return _172;
}

float sampleSDFCascade(Texture3D<float4> sdfTexture, float3 worldPos, float3 cascadeOrigin, float3 cascadeExtent)
{
    float3 uvw = (worldPos - cascadeOrigin) / cascadeExtent;
    bool _183 = uvw.x < 0.0f;
    bool _191;
    if (!_183)
    {
        _191 = uvw.x > 1.0f;
    }
    else
    {
        _191 = _183;
    }
    bool _198;
    if (!_191)
    {
        _198 = uvw.y < 0.0f;
    }
    else
    {
        _198 = _191;
    }
    bool _205;
    if (!_198)
    {
        _205 = uvw.y > 1.0f;
    }
    else
    {
        _205 = _198;
    }
    bool _212;
    if (!_205)
    {
        _212 = uvw.z < 0.0f;
    }
    else
    {
        _212 = _205;
    }
    bool _219;
    if (!_212)
    {
        _219 = uvw.z > 1.0f;
    }
    else
    {
        _219 = _212;
    }
    if (_219)
    {
        return 10000000000.0f;
    }
    return sdfTexture.SampleLevel(sdf_linear_sampler, uvw, 0.0f).x;
}

float sampleBestSDF(float3 pos, Texture3D<float4> sdf0_1, Texture3D<float4> sdf1_1, Texture3D<float4> sdf2_1, float4 cascadeOrigins[3], float4 cascadeExtents[3], uint cascadeCount)
{
    bool _237 = cascadeCount > 0u;
    bool _254;
    if (_237)
    {
        float3 param = pos;
        float3 param_1 = cascadeOrigins[0].xyz;
        float3 param_2 = cascadeExtents[0].xyz;
        _254 = isInsideCascade(param, param_1, param_2);
    }
    else
    {
        _254 = _237;
    }
    if (_254)
    {
        float3 param_3 = pos;
        float3 param_4 = cascadeOrigins[0].xyz;
        float3 param_5 = cascadeExtents[0].xyz;
        return sampleSDFCascade(sdf0_1, param_3, param_4, param_5);
    }
    else
    {
        bool _271 = cascadeCount > 1u;
        bool _286;
        if (_271)
        {
            float3 param_6 = pos;
            float3 param_7 = cascadeOrigins[1].xyz;
            float3 param_8 = cascadeExtents[1].xyz;
            _286 = isInsideCascade(param_6, param_7, param_8);
        }
        else
        {
            _286 = _271;
        }
        if (_286)
        {
            float3 param_9 = pos;
            float3 param_10 = cascadeOrigins[1].xyz;
            float3 param_11 = cascadeExtents[1].xyz;
            return sampleSDFCascade(sdf1_1, param_9, param_10, param_11);
        }
        else
        {
            bool _303 = cascadeCount > 2u;
            bool _318;
            if (_303)
            {
                float3 param_12 = pos;
                float3 param_13 = cascadeOrigins[2].xyz;
                float3 param_14 = cascadeExtents[2].xyz;
                _318 = isInsideCascade(param_12, param_13, param_14);
            }
            else
            {
                _318 = _303;
            }
            if (_318)
            {
                float3 param_15 = pos;
                float3 param_16 = cascadeOrigins[2].xyz;
                float3 param_17 = cascadeExtents[2].xyz;
                return sampleSDFCascade(sdf2_1, param_15, param_16, param_17);
            }
        }
    }
    return 10000000000.0f;
}

SDFTraceResult traceSDFStepScale(float3 origin, float3 direction, float maxDist, float stepScale, inout uint outSteps, inout uint outSamples)
{
    SDFTraceResult result;
    result.hit = false;
    result.position = origin;
    result._distance = 0.0f;
    outSteps = 0u;
    outSamples = 0u;
    float hitThreshold = global_sdf_voxel_sizes[0].x * 0.5f;
    float minStep = global_sdf_voxel_sizes[0].x * 0.25f;
    if (uint(global_sdf_resolutions.w) == 1u)
    {
        float3 bmin = global_sdf_origins[0].xyz;
        float3 ext = global_sdf_extents[0].xyz;
        float3 bmax = bmin + ext;
        float t0 = 0.0f;
        float t1 = maxDist;
        bool valid = true;
        for (int a = 0; a < 3; a++)
        {
            if (abs(direction[a]) < 9.9999999600419720025001879548654e-13f)
            {
                bool _1397 = origin[a] < bmin[a];
                bool _1408;
                if (!_1397)
                {
                    _1408 = origin[a] >= bmax[a];
                }
                else
                {
                    _1408 = _1397;
                }
                if (_1408)
                {
                    valid = false;
                    break;
                }
            }
            else
            {
                float invD = 1.0f / direction[a];
                float a0 = (bmin[a] - origin[a]) * invD;
                float a1 = (bmax[a] - origin[a]) * invD;
                t0 = max(t0, min(a0, a1));
                t1 = min(t1, max(a0, a1));
                if (t0 > t1)
                {
                    valid = false;
                    break;
                }
            }
        }
        if (!valid)
        {
            return result;
        }
        float3 invExt = 1.0f.xxx / ext;
        float _1469;
        if (t0 > 0.0f)
        {
            _1469 = t0 + 9.9999997473787516355514526367188e-05f;
        }
        else
        {
            _1469 = 0.0f;
        }
        float t = _1469;
        float _1533;
        for (uint _step = 0u; _step < 32u; _step++)
        {
            if (t > t1)
            {
                break;
            }
            outSteps++;
            outSamples++;
            float3 pos = origin + (direction * t);
            float3 uvw = (pos - bmin) * invExt;
            float d = sdf0.SampleLevel(sdf_linear_sampler, uvw, 0.0f).x;
            if (d < hitThreshold)
            {
                result.hit = true;
                result.position = pos;
                result._distance = t;
                return result;
            }
            if (d > (hitThreshold * 4.0f))
            {
                _1533 = d * stepScale;
            }
            else
            {
                _1533 = max(d, minStep);
            }
            float advance = _1533;
            if ((t + advance) > maxDist)
            {
                break;
            }
            t += advance;
        }
        result.position = origin + (direction * t);
        result._distance = t;
        return result;
    }
    float3 pos_1 = origin;
    float remaining = maxDist;
    float4 param_1[3];
    float4 param_2[3];
    float _1633;
    for (uint _step_1 = 0u; _step_1 < 32u; _step_1++)
    {
        outSteps++;
        outSamples++;
        float3 param = pos_1;
        param_1[0] = global_sdf_origins[0];
        param_1[1] = global_sdf_origins[1];
        param_1[2] = global_sdf_origins[2];
        param_2[0] = global_sdf_extents[0];
        param_2[1] = global_sdf_extents[1];
        param_2[2] = global_sdf_extents[2];
        uint param_3 = uint(global_sdf_resolutions.w);
        float d_1 = sampleBestSDF(param, sdf0, sdf1, sdf2, param_1, param_2, param_3);
        if (d_1 < hitThreshold)
        {
            result.hit = true;
            result.position = pos_1;
            result._distance = length(pos_1 - origin);
            return result;
        }
        if (d_1 > (hitThreshold * 4.0f))
        {
            _1633 = d_1 * stepScale;
        }
        else
        {
            _1633 = max(d_1, minStep);
        }
        float advance_1 = _1633;
        if (advance_1 > remaining)
        {
            break;
        }
        pos_1 += (direction * advance_1);
        remaining -= advance_1;
    }
    result._distance = length(pos_1 - origin);
    return result;
}

float detailSampleRaw(Texture3D<float4> tex, float3 bounds_min, float3 extent, float res, float3 local)
{
    float3 uvw = (local - bounds_min) / max(extent, 9.9999999747524270787835121154785e-07f.xxx);
    bool _780 = uvw.x < 0.0f;
    bool _787;
    if (!_780)
    {
        _787 = uvw.x > 1.0f;
    }
    else
    {
        _787 = _780;
    }
    bool _794;
    if (!_787)
    {
        _794 = uvw.y < 0.0f;
    }
    else
    {
        _794 = _787;
    }
    bool _801;
    if (!_794)
    {
        _801 = uvw.y > 1.0f;
    }
    else
    {
        _801 = _794;
    }
    bool _808;
    if (!_801)
    {
        _808 = uvw.z < 0.0f;
    }
    else
    {
        _808 = _801;
    }
    bool _815;
    if (!_808)
    {
        _815 = uvw.z > 1.0f;
    }
    else
    {
        _815 = _808;
    }
    if (_815)
    {
        return 1.0f;
    }
    return tex.SampleLevel(sdf_linear_sampler, uvw, 0.0f).x;
}

float detailSampleK(uint k, float3 local)
{
    float3 bmin = dtable_bounds_min[k].xyz;
    float3 ext = dtable_bounds_max[k].xyz - bmin;
    float res = dtable_params[k].x;
    if (k == 0u)
    {
        float3 param = bmin;
        float3 param_1 = ext;
        float param_2 = res;
        float3 param_3 = local;
        return detailSampleRaw(detail_sdf_0, param, param_1, param_2, param_3);
    }
    if (k == 1u)
    {
        float3 param_4 = bmin;
        float3 param_5 = ext;
        float param_6 = res;
        float3 param_7 = local;
        return detailSampleRaw(detail_sdf_1, param_4, param_5, param_6, param_7);
    }
    if (k == 2u)
    {
        float3 param_8 = bmin;
        float3 param_9 = ext;
        float param_10 = res;
        float3 param_11 = local;
        return detailSampleRaw(detail_sdf_2, param_8, param_9, param_10, param_11);
    }
    float3 param_12 = bmin;
    float3 param_13 = ext;
    float param_14 = res;
    float3 param_15 = local;
    return detailSampleRaw(detail_sdf_3, param_12, param_13, param_14, param_15);
}

float detailDecode(uint k, float raw)
{
    float max_dim = dtable_params[k].y;
    if (dtable_params[k].z > 0.5f)
    {
        return ((raw * 2.0f) * max_dim) - max_dim;
    }
    return raw * max_dim;
}

bool detailSDFRefine(float3 rayOrigin, float3 rayDir, inout float t)
{
    uint count = uint(dtable_header.x);
    if (count == 0u)
    {
        return false;
    }
    float3 hitPos = rayOrigin + (rayDir * t);
    int best = -1;
    float bestAbs = 3.3999999521443642490773241379936e+38f;
    for (uint k = 0u; k < count; k++)
    {
        bool _974 = any(bool3(hitPos.x < dtable_bounds_min[k].xyz.x, hitPos.y < dtable_bounds_min[k].xyz.y, hitPos.z < dtable_bounds_min[k].xyz.z));
        bool _985;
        if (!_974)
        {
            _985 = any(bool3(hitPos.x > dtable_bounds_max[k].xyz.x, hitPos.y > dtable_bounds_max[k].xyz.y, hitPos.z > dtable_bounds_max[k].xyz.z));
        }
        else
        {
            _985 = _974;
        }
        if (_985)
        {
            continue;
        }
        float3 local = mul(float4(hitPos, 1.0f), dtable_inv_world[k]).xyz;
        uint param = k;
        float3 param_1 = local;
        uint param_2 = k;
        float param_3 = detailSampleK(param, param_1);
        float d = detailDecode(param_2, param_3);
        float a = abs(d);
        if (a < bestAbs)
        {
            bestAbs = a;
            best = int(k);
        }
    }
    if (best < 0)
    {
        return false;
    }
    uint bk = uint(best);
    float localVoxel = max(dtable_params[bk].w, 9.9999997473787516355514526367188e-06f);
    bool signedField = dtable_params[bk].z > 0.5f;
    float fBest = bestAbs;
    float tBest = t;
    if (signedField)
    {
        float tLo = t;
        float tHi = t;
        bool haveLo = false;
        bool haveHi = false;
        for (int i = -5; i <= 5; i++)
        {
            float ti = t + (float(i) * localVoxel);
            uint param_4 = bk;
            float3 param_5 = mul(float4(rayOrigin + (rayDir * ti), 1.0f), dtable_inv_world[bk]).xyz;
            uint param_6 = bk;
            float param_7 = detailSampleK(param_4, param_5);
            float fi = detailDecode(param_6, param_7);
            bool _1097 = fi < 0.0f;
            bool _1106;
            if (_1097)
            {
                _1106 = (!haveLo) || (ti > tLo);
            }
            else
            {
                _1106 = _1097;
            }
            if (_1106)
            {
                tLo = ti;
                haveLo = true;
            }
            bool _1112 = fi >= 0.0f;
            bool _1121;
            if (_1112)
            {
                _1121 = (!haveHi) || (ti < tHi);
            }
            else
            {
                _1121 = _1112;
            }
            if (_1121)
            {
                tHi = ti;
                haveHi = true;
            }
            if (abs(fi) < fBest)
            {
                fBest = abs(fi);
                tBest = ti;
            }
        }
        if (haveLo && haveHi)
        {
            for (int it = 0; it < 5; it++)
            {
                float tm = 0.5f * (tLo + tHi);
                uint param_8 = bk;
                float3 param_9 = mul(float4(rayOrigin + (rayDir * tm), 1.0f), dtable_inv_world[bk]).xyz;
                uint param_10 = bk;
                float param_11 = detailSampleK(param_8, param_9);
                float fm = detailDecode(param_10, param_11);
                if (fm < 0.0f)
                {
                    tLo = tm;
                }
                else
                {
                    tHi = tm;
                }
            }
            tBest = 0.5f * (tLo + tHi);
        }
    }
    else
    {
        for (int i_1 = 1; i_1 <= 6; i_1++)
        {
            float ti_1 = t + ((float(i_1) * 0.5f) * localVoxel);
            uint param_12 = bk;
            float3 param_13 = mul(float4(rayOrigin + (rayDir * ti_1), 1.0f), dtable_inv_world[bk]).xyz;
            uint param_14 = bk;
            float param_15 = detailSampleK(param_12, param_13);
            float fi_1 = detailDecode(param_14, param_15);
            if (abs(fi_1) < fBest)
            {
                fBest = abs(fi_1);
                tBest = ti_1;
            }
            else
            {
                break;
            }
        }
    }
    t = tBest;
    return true;
}

float sampleSDFTrilin(Texture3D<float4> tex, float3 pos, float3 origin, float3 extent, uint res)
{
    float3 uvw = (pos - origin) / extent;
    bool _1255 = uvw.x < 0.0f;
    bool _1262;
    if (!_1255)
    {
        _1262 = uvw.x > 1.0f;
    }
    else
    {
        _1262 = _1255;
    }
    bool _1269;
    if (!_1262)
    {
        _1269 = uvw.y < 0.0f;
    }
    else
    {
        _1269 = _1262;
    }
    bool _1276;
    if (!_1269)
    {
        _1276 = uvw.y > 1.0f;
    }
    else
    {
        _1276 = _1269;
    }
    bool _1283;
    if (!_1276)
    {
        _1283 = uvw.z < 0.0f;
    }
    else
    {
        _1283 = _1276;
    }
    bool _1290;
    if (!_1283)
    {
        _1290 = uvw.z > 1.0f;
    }
    else
    {
        _1290 = _1283;
    }
    if (_1290)
    {
        return 10000000000.0f;
    }
    return tex.SampleLevel(sdf_linear_sampler, uvw, 0.0f).x;
}

float sampleBestSDFTrilinear(float3 pos)
{
    uint cc = uint(global_sdf_resolutions.w);
    if (cc > 0u)
    {
        float3 param = pos;
        float3 param_1 = global_sdf_origins[0].xyz;
        float3 param_2 = global_sdf_extents[0].xyz;
        uint param_3 = uint(global_sdf_resolutions.x);
        return sampleSDFTrilin(sdf0, param, param_1, param_2, param_3);
    }
    return 10000000000.0f;
}

float2 octEncode(float3 n)
{
    float l1norm = (abs(n.x) + abs(n.y)) + abs(n.z);
    float2 result = n.xy / l1norm.xx;
    if (n.z < 0.0f)
    {
        result = (1.0f.xx - abs(result.yx)) * lerp((-1.0f).xx, 1.0f.xx, step(0.0f.xx, result));
    }
    return (result * 0.5f) + 0.5f.xx;
}

void comp_main()
{
    uint global_id = gl_GlobalInvocationID.x;
    uint lid = gl_LocalInvocationID.x;
    uint gridW = uint(global_grid_params.x);
    uint gridH = uint(global_grid_params.y);
    uint raysPerProbe = uint(global_grid_params.w);
    bool activeRay = true;
    uint probeIdx = 0u;
    uint rayIdx = 0u;
    if (global_tier_params.x > 0.5f)
    {
        probeIdx = compactList.Load((global_id / raysPerProbe) * 4 + 0);
        if (probeIdx == 4294967295u)
        {
            activeRay = false;
        }
        rayIdx = global_id % raysPerProbe;
        bool _1724;
        if (activeRay)
        {
            _1724 = global_tier_params.w > 0.5f;
        }
        else
        {
            _1724 = activeRay;
        }
        bool _1737;
        if (_1724)
        {
            _1737 = float(rayIdx) >= asfloat(probeNormals.Load(probeIdx * 16 + 12));
        }
        else
        {
            _1737 = _1724;
        }
        if (_1737)
        {
            activeRay = false;
        }
    }
    else
    {
        uint totalRays = (gridW * gridH) * raysPerProbe;
        if (global_id >= totalRays)
        {
            activeRay = false;
        }
        probeIdx = global_id / raysPerProbe;
        rayIdx = global_id % raysPerProbe;
    }
    bool _1765;
    if (activeRay)
    {
        _1765 = global_hzb_params.z > 0.0f;
    }
    else
    {
        _1765 = activeRay;
    }
    bool _1776;
    if (_1765)
    {
        _1776 = asfloat(hit_buffer.Load(global_id * 16 + 12)) == 1.0f;
    }
    else
    {
        _1776 = _1765;
    }
    if (_1776)
    {
        activeRay = false;
    }
    if (activeRay)
    {
        float4 posData = asfloat(probePositions.Load4(probeIdx * 16 + 0));
        if (posData.w <= 0.0f)
        {
            hit_buffer.Store4(global_id * 16 + 0, asuint(float4(-1.0f, 0.0f, 0.0f, 0.0f)));
            activeRay = false;
        }
        if (activeRay)
        {
            float3 probeNormal = normalize(asfloat(probeNormals.Load4(probeIdx * 16 + 0)).xyz);
            float3 probePos = posData.xyz;
            float3 rayDir;
            if (global_cache_params.y > 0.5f)
            {
                uint hb = probeIdx * 4u;
                float4 h0 = asfloat(importanceSH.Load4((hb + 0u) * 16 + 0));
                float4 h1 = asfloat(importanceSH.Load4((hb + 1u) * 16 + 0));
                float4 h2 = asfloat(importanceSH.Load4((hb + 2u) * 16 + 0));
                float4 h3 = asfloat(importanceSH.Load4((hb + 3u) * 16 + 0));
                uint param = rayIdx;
                uint param_1 = raysPerProbe;
                uint param_2 = probeIdx;
                float param_3 = global_camera_position.w;
                float3 param_4 = probeNormal;
                float3 param_5 = h0.xyz;
                float3 param_6 = h1.xyz;
                float3 param_7 = h2.xyz;
                float3 param_8 = h3.xyz;
                float param_9;
                float3 _1869 = spgiImportanceDirection(param, param_1, param_2, param_3, param_4, param_5, param_6, param_7, param_8, param_9);
                float invNq = param_9;
                rayDir = _1869;
                float3 param_10 = rayDir;
                float3 param_11 = probeNormal;
                rayDir = orientAroundNormalTBN(param_10, param_11);
            }
            else
            {
                uint param_12 = rayIdx;
                uint param_13 = raysPerProbe;
                rayDir = fibonacciDirection(param_12, param_13);
                uint param_14 = probeIdx;
                float param_15 = global_camera_position.w;
                rayDir = mul(rayDir, spgiJitterRotation(param_14, param_15));
                float3 param_16 = rayDir;
                float3 param_17 = probeNormal;
                rayDir = orientAroundNormalTBN(param_16, param_17);
            }
            float3 origin = probePos + ((probeNormal * global_sdf_voxel_sizes[0].x) * 0.25f);
            float cacheStart = global_cache_params.x;
            float _1909;
            if (cacheStart > 0.0f)
            {
                _1909 = min(global_trace_params.x, cacheStart);
            }
            else
            {
                _1909 = global_trace_params.x;
            }
            float marchDist = _1909;
            uint spgiSteps = 0u;
            uint spgiSamples = 0u;
            float3 param_18 = origin;
            float3 param_19 = rayDir;
            float param_20 = marchDist;
            float param_21 = global_hint_params.z;
            uint param_22;
            uint param_23;
            SDFTraceResult _1935 = traceSDFStepScale(param_18, param_19, param_20, param_21, param_22, param_23);
            spgiSteps = param_22;
            spgiSamples = param_23;
            SDFTraceResult res = _1935;
            if (res.hit)
            {
                float t = res._distance;
                float3 param_24 = origin;
                float3 param_25 = rayDir;
                float param_26 = t;
                bool _1951 = detailSDFRefine(param_24, param_25, param_26);
                t = param_26;
                float3 hitPos = origin + (rayDir * t);
                float3 gNormal = 0.0f.xxx;
                float h = max(global_sdf_voxel_sizes[0].x, 9.9999997473787516355514526367188e-05f);
                float3 param_27 = hitPos + float3(h, 0.0f, 0.0f);
                float4 param_28[3];
                param_28[0] = global_sdf_origins[0];
                param_28[1] = global_sdf_origins[1];
                param_28[2] = global_sdf_origins[2];
                float4 param_29[3];
                param_29[0] = global_sdf_extents[0];
                param_29[1] = global_sdf_extents[1];
                param_29[2] = global_sdf_extents[2];
                uint param_30 = uint(global_sdf_resolutions.w);
                float3 param_31 = hitPos - float3(h, 0.0f, 0.0f);
                float4 param_32[3];
                param_32[0] = global_sdf_origins[0];
                param_32[1] = global_sdf_origins[1];
                param_32[2] = global_sdf_origins[2];
                float4 param_33[3];
                param_33[0] = global_sdf_extents[0];
                param_33[1] = global_sdf_extents[1];
                param_33[2] = global_sdf_extents[2];
                uint param_34 = uint(global_sdf_resolutions.w);
                float dx = sampleBestSDF(param_27, sdf0, sdf1, sdf2, param_28, param_29, param_30) - sampleBestSDF(param_31, sdf0, sdf1, sdf2, param_32, param_33, param_34);
                float3 param_35 = hitPos + float3(0.0f, h, 0.0f);
                float4 param_36[3];
                param_36[0] = global_sdf_origins[0];
                param_36[1] = global_sdf_origins[1];
                param_36[2] = global_sdf_origins[2];
                float4 param_37[3];
                param_37[0] = global_sdf_extents[0];
                param_37[1] = global_sdf_extents[1];
                param_37[2] = global_sdf_extents[2];
                uint param_38 = uint(global_sdf_resolutions.w);
                float3 param_39 = hitPos - float3(0.0f, h, 0.0f);
                float4 param_40[3];
                param_40[0] = global_sdf_origins[0];
                param_40[1] = global_sdf_origins[1];
                param_40[2] = global_sdf_origins[2];
                float4 param_41[3];
                param_41[0] = global_sdf_extents[0];
                param_41[1] = global_sdf_extents[1];
                param_41[2] = global_sdf_extents[2];
                uint param_42 = uint(global_sdf_resolutions.w);
                float dy = sampleBestSDF(param_35, sdf0, sdf1, sdf2, param_36, param_37, param_38) - sampleBestSDF(param_39, sdf0, sdf1, sdf2, param_40, param_41, param_42);
                float3 param_43 = hitPos + float3(0.0f, 0.0f, h);
                float4 param_44[3];
                param_44[0] = global_sdf_origins[0];
                param_44[1] = global_sdf_origins[1];
                param_44[2] = global_sdf_origins[2];
                float4 param_45[3];
                param_45[0] = global_sdf_extents[0];
                param_45[1] = global_sdf_extents[1];
                param_45[2] = global_sdf_extents[2];
                uint param_46 = uint(global_sdf_resolutions.w);
                float3 param_47 = hitPos - float3(0.0f, 0.0f, h);
                float4 param_48[3];
                param_48[0] = global_sdf_origins[0];
                param_48[1] = global_sdf_origins[1];
                param_48[2] = global_sdf_origins[2];
                float4 param_49[3];
                param_49[0] = global_sdf_extents[0];
                param_49[1] = global_sdf_extents[1];
                param_49[2] = global_sdf_extents[2];
                uint param_50 = uint(global_sdf_resolutions.w);
                float dz = sampleBestSDF(param_43, sdf0, sdf1, sdf2, param_44, param_45, param_46) - sampleBestSDF(param_47, sdf0, sdf1, sdf2, param_48, param_49, param_50);
                gNormal = normalize(float3(dx, dy, dz) + 9.9999999747524270787835121154785e-07f.xxx);
                if (global_hint_params.x > 0.5f)
                {
                    float3 param_51 = hitPos + float3(h, 0.0f, 0.0f);
                    float3 param_52 = hitPos - float3(h, 0.0f, 0.0f);
                    float tdx = sampleBestSDFTrilinear(param_51) - sampleBestSDFTrilinear(param_52);
                    float3 param_53 = hitPos + float3(0.0f, h, 0.0f);
                    float3 param_54 = hitPos - float3(0.0f, h, 0.0f);
                    float tdy = sampleBestSDFTrilinear(param_53) - sampleBestSDFTrilinear(param_54);
                    float3 param_55 = hitPos + float3(0.0f, 0.0f, h);
                    float3 param_56 = hitPos - float3(0.0f, 0.0f, h);
                    float tdz = sampleBestSDFTrilinear(param_55) - sampleBestSDFTrilinear(param_56);
                    float3 tn = normalize(float3(tdx, tdy, tdz) + 9.9999999747524270787835121154785e-07f.xxx);
                    gNormal = normalize(lerp(gNormal, tn, 0.75f.xxx));
                }
                float3 param_57 = gNormal;
                float2 oct = octEncode(param_57);
                float2 octS = clamp((oct * 2.0f) - 1.0f.xx, (-1.0f).xx, 1.0f.xx);
                bool _2223 = global_diag_params.x > 5.5f;
                bool _2230;
                if (_2223)
                {
                    _2230 = global_diag_params.x < 6.5f;
                }
                else
                {
                    _2230 = _2223;
                }
                float _2231;
                if (_2230)
                {
                    _2231 = res._distance;
                }
                else
                {
                    _2231 = 0.0f;
                }
                hit_buffer.Store4(global_id * 16 + 0, asuint(float4(t, asfloat(spvPackSnorm2x16(octS)), _2231, 2.0f)));
            }
            else
            {
                if (cacheStart > 0.0f)
                {
                    hit_buffer.Store4(global_id * 16 + 0, asuint(float4(res._distance, 0.0f, 0.0f, 3.0f)));
                }
                else
                {
                    hit_buffer.Store4(global_id * 16 + 0, asuint(float4(-1.0f, 0.0f, 0.0f, 0.0f)));
                }
            }
        }
    }
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

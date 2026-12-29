// Vulkan reference: Lumen/ScreenProbeTraceFinalize.comp (screen_probe_trace_finalize).
struct SurfaceCacheCard
{
    float4 center;
    float4 extent;
    uint axis_direction;
    uint resolution;
    uint atlas_offset_x;
    uint atlas_offset_y;
    uint mesh_instance_id;
    uint static_mesh_slot;
    uint flags;
    uint page_card;
};

struct SCGridParams
{
    float3 grid_min;
    float3 grid_max;
    uint3 dims;
    float cell_size;
    uint card_count;
};

struct GeometryNode
{
    float4 lo;
    float4 hi;
    uint4 links;
};

struct GeometryTriangle
{
    float4 a;
    float4 e1;
    float4 e2;
};

struct GeometryInstance
{
    float4 inverse0;
    float4 inverse1;
    float4 inverse2;
    uint4 identity;
};

static const uint3 gl_WorkGroupSize = uint3(64u, 1u, 1u);

static const float4 _6572[6] = { float4(0.4600000083446502685546875f, 0.2599999904632568359375f, 0.60000002384185791015625f, 0.439999997615814208984375f), float4(0.0f, 0.4199999868869781494140625f, 0.2199999988079071044921875f, 0.7799999713897705078125f), float4(0.800000011920928955078125f, 0.4199999868869781494140625f, 1.0f, 0.7799999713897705078125f), float4(0.4199999868869781494140625f, 0.5f, 0.579999983310699462890625f, 0.75f), float4(0.439999997615814208984375f, 0.100000001490116119384765625f, 0.550000011920928955078125f, 0.2199999988079071044921875f), float4(0.300000011920928955078125f, 0.87999999523162841796875f, 0.699999988079071044921875f, 1.0f) };

ByteAddressBuffer geometryTop : register(t26, space0);
ByteAddressBuffer geometryBottom : register(t27, space0);
ByteAddressBuffer geometryTriangles : register(t28, space0);
ByteAddressBuffer geometryInstances : register(t29, space0);
cbuffer GlobalData : register(b5, space0)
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

ByteAddressBuffer _2697 : register(t19, space0);
RWByteAddressBuffer _2843 : register(u20, space0);
RWByteAddressBuffer _3037 : register(u18, space0);
ByteAddressBuffer scgo : register(t9, space0);
ByteAddressBuffer compactList : register(t21, space0);
RWByteAddressBuffer probeRadiance : register(u6, space0);
ByteAddressBuffer probeNormals : register(t3, space0);
ByteAddressBuffer probePositions : register(t2, space0);
ByteAddressBuffer importanceSH : register(t12, space0);
ByteAddressBuffer hit_buffer : register(t4, space0);
ByteAddressBuffer zeroOwners : register(t30, space0);
ByteAddressBuffer zeroMaterials : register(t31, space0);
ByteAddressBuffer cardLookup : register(t8, space0);
ByteAddressBuffer cards : register(t7, space0);
ByteAddressBuffer scgc : register(t10, space0);
RWByteAddressBuffer _4025 : register(u22, space0);
ByteAddressBuffer ddgiIrr : register(t11, space0);
ByteAddressBuffer ddgiOrigins : register(t25, space0);
ByteAddressBuffer ddgiDepth : register(t24, space0);
Texture2D<float4> prevFrameColor : register(t0, space0);
Texture2D<float4> surface_cache_depth : register(t17, space0);
Texture2D<float4> surface_cache_lighting : register(t1, space0);
Texture2D<float4> surface_cache_albedo : register(t23, space0);
Texture3D<float4> radianceCascadeL0 : register(t13, space0);
Texture3D<float4> radianceCascadeL1x : register(t14, space0);
Texture3D<float4> radianceCascadeL1y : register(t15, space0);
Texture3D<float4> radianceCascadeL1z : register(t16, space0);

static uint3 gl_LocalInvocationID;
static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

groupshared uint s_scGridHdr[12];

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

uint spvPackHalf2x16(float2 value)
{
    uint2 Packed = f32tof16(value);
    return Packed.x | (Packed.y << 16);
}

float2 spvUnpackHalf2x16(uint value)
{
    return f16tof32(uint2(value & 0xffff, value >> 16));
}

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
    uint _1025 = spgiJitterHash(param);
    uint h1 = _1025;
    uint param_1 = h1 ^ 1757159915u;
    uint _1031 = spgiJitterHash(param_1);
    uint h2 = _1031;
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
    bool3 _1099 = (abs(probeNormal.y) < 0.999000012874603271484375f).xxx;
    float3 up = float3(_1099.x ? float3(0.0f, 1.0f, 0.0f).x : float3(1.0f, 0.0f, 0.0f).x, _1099.y ? float3(0.0f, 1.0f, 0.0f).y : float3(1.0f, 0.0f, 0.0f).y, _1099.z ? float3(0.0f, 1.0f, 0.0f).z : float3(1.0f, 0.0f, 0.0f).z);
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
    uint _1223;
    if (frameSeed < 0.0f)
    {
        _1223 = 0u;
    }
    else
    {
        _1223 = uint(frameSeed);
    }
    uint sampleSeed = _1223;
    uint param_4 = ((probeIdx * 2654435769u) ^ sampleSeed) ^ (rayIdx * 2246822507u);
    uint _1240 = spgiJitterHash(param_4);
    uint sampleHash = _1240;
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
    bool3 _957 = (abs(normal.y) < 0.999000012874603271484375f).xxx;
    float3 up = float3(_957.x ? float3(0.0f, 1.0f, 0.0f).x : float3(1.0f, 0.0f, 0.0f).x, _957.y ? float3(0.0f, 1.0f, 0.0f).y : float3(1.0f, 0.0f, 0.0f).y, _957.z ? float3(0.0f, 1.0f, 0.0f).z : float3(1.0f, 0.0f, 0.0f).z);
    float3 tangent = normalize(cross(up, normal));
    float3 bitangent = cross(normal, tangent);
    return normalize(((tangent * dir.x) + (bitangent * dir.y)) + (normal * dir.z));
}

float3 sampleBilinearRGB(Texture2D<float4> tex, float2 uv)
{
    uint _2854_dummy_parameter;
    float2 size = float2(int2(spvTextureSize(tex, uint(0), _2854_dummy_parameter)));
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

float3 samplePrevFrameColorAt(float2 uv)
{
    float2 param = uv;
    return sampleBilinearRGB(prevFrameColor, param);
}

float3 octDecode(inout float2 f)
{
    f = (f * 2.0f) - 1.0f.xx;
    float3 n = float3(f.x, f.y, (1.0f - abs(f.x)) - abs(f.y));
    float t = clamp(-n.z, 0.0f, 1.0f);
    float3 _804 = n;
    float3 _808 = n;
    float2 _810 = _808.xy + lerp(t.xx, (-t).xx, step(0.0f.xx, _804.xy));
    n.x = _810.x;
    n.y = _810.y;
    return normalize(n);
}

bool geometryBoxInv(GeometryNode n, float3 o, float3 d, float3 invD, bool nonzero, inout float nearT, inout float farT, inout float tHitNear)
{
    if (nonzero)
    {
        float3 a = (n.lo.xyz - o) * invD;
        float3 b = (n.hi.xyz - o) * invD;
        float3 t0 = min(a, b);
        float3 t1 = max(a, b);
        float tmin = max(max(nearT, t0.x), max(t0.y, t0.z));
        float tmax = min(min(farT, t1.x), min(t1.y, t1.z));
        tHitNear = tmin;
        return tmin <= tmax;
    }
    for (uint k = 0u; k < 3u; k++)
    {
        if (d[k] == 0.0f)
        {
            bool _1464 = o[k] < n.lo[k];
            bool _1475;
            if (!_1464)
            {
                _1475 = o[k] > n.hi[k];
            }
            else
            {
                _1475 = _1464;
            }
            if (_1475)
            {
                tHitNear = 1000000015047466219876688855040.0f;
                return false;
            }
        }
        else
        {
            float a_1 = (n.lo[k] - o[k]) * invD[k];
            float b_1 = (n.hi[k] - o[k]) * invD[k];
            nearT = max(nearT, min(a_1, b_1));
            farT = min(farT, max(a_1, b_1));
            if (nearT > farT)
            {
                tHitNear = 1000000015047466219876688855040.0f;
                return false;
            }
        }
    }
    tHitNear = nearT;
    return true;
}

float geometryDifferenceOfProducts(float a, float b, float c, float d)
{
    precise float _1330 = c * d;
    float cd = _1330;
    float error = mad(-c, d, cd);
    float difference = mad(a, b, -cd);
    return difference + error;
}

float3 geometryTriangleNormal(float3 a, float3 b)
{
    float param = a.y;
    float param_1 = b.z;
    float param_2 = a.z;
    float param_3 = b.y;
    float param_4 = a.z;
    float param_5 = b.x;
    float param_6 = a.x;
    float param_7 = b.z;
    float param_8 = a.x;
    float param_9 = b.y;
    float param_10 = a.y;
    float param_11 = b.x;
    return float3(geometryDifferenceOfProducts(param, param_1, param_2, param_3), geometryDifferenceOfProducts(param_4, param_5, param_6, param_7), geometryDifferenceOfProducts(param_8, param_9, param_10, param_11));
}

int geometryFirstHit(float3 o, float3 d, float nearT, float farT, inout float bestT, inout uint owner, inout uint bestPrimitive, out float3 firstN, out float3 firstA, out float3 firstE1, out float3 firstE2)
{
    firstN = 0.0f.xxx;
    firstA = 0.0f.xxx;
    firstE1 = 0.0f.xxx;
    firstE2 = 0.0f.xxx;
    bestT = farT;
    owner = 0u;
    bestPrimitive = 4294967295u;
    bool found = false;
    uint _1533;
    geometryTop.GetDimensions(_1533);
    _1533 = (_1533 - 0) / 48;
    uint topLen = uint(int(_1533));
    uint _1541;
    geometryBottom.GetDimensions(_1541);
    _1541 = (_1541 - 0) / 48;
    uint botLen = uint(int(_1541));
    uint _1550;
    geometryTriangles.GetDimensions(_1550);
    _1550 = (_1550 - 0) / 48;
    uint triLen = uint(int(_1550));
    uint _1559;
    geometryInstances.GetDimensions(_1559);
    _1559 = (_1559 - 0) / 64;
    uint instLen = uint(int(_1559));
    if (topLen == 0u)
    {
        return -1;
    }
    bool _1571 = all(bool3(d.x != 0.0f.xxx.x, d.y != 0.0f.xxx.y, d.z != 0.0f.xxx.z));
    bool _1578;
    if (_1571)
    {
        _1578 = !any(isnan(d));
    }
    else
    {
        _1578 = _1571;
    }
    bool _1585;
    if (_1578)
    {
        _1585 = !any(isinf(d));
    }
    else
    {
        _1585 = _1578;
    }
    bool topNonzero = _1585;
    float _1590;
    if (d.x != 0.0f)
    {
        _1590 = 1.0f / d.x;
    }
    else
    {
        _1590 = 0.0f;
    }
    float _1601;
    if (d.y != 0.0f)
    {
        _1601 = 1.0f / d.y;
    }
    else
    {
        _1601 = 0.0f;
    }
    float _1612;
    if (d.z != 0.0f)
    {
        _1612 = 1.0f / d.z;
    }
    else
    {
        _1612 = 0.0f;
    }
    float3 topInvD = float3(_1590, _1601, _1612);
    GeometryNode _1625;
    _1625.lo = asfloat(geometryTop.Load4(0));
    _1625.hi = asfloat(geometryTop.Load4(16));
    _1625.links = geometryTop.Load4(32);
    GeometryNode param;
    param.lo = _1625.lo;
    param.hi = _1625.hi;
    param.links = _1625.links;
    float3 param_1 = o;
    float3 param_2 = d;
    float3 param_3 = topInvD;
    bool param_4 = topNonzero;
    float param_5 = nearT;
    float param_6 = bestT;
    float param_7;
    bool _1645 = geometryBoxInv(param, param_1, param_2, param_3, param_4, param_5, param_6, param_7);
    float rootNear = param_7;
    if (!_1645)
    {
        return 0;
    }
    uint tp = 1u;
    uint ts[64];
    ts[0] = 0u;
    float tt[64];
    tt[0] = rootNear;
    GeometryNode n;
    GeometryNode param_8;
    float param_15;
    GeometryNode param_16;
    float param_23;
    GeometryInstance inst;
    float _1966;
    float _1977;
    float _1988;
    GeometryNode param_24;
    float param_31;
    uint bs[64];
    float bt[64];
    GeometryNode b;
    GeometryNode param_32;
    float param_39;
    GeometryNode param_40;
    float param_47;
    GeometryTriangle tri;
    float3 _2477;
    while (tp != 0u)
    {
        uint _1667 = tp;
        uint _1668 = _1667 - uint(1);
        tp = _1668;
        uint at = ts[_1668];
        if (tt[tp] > bestT)
        {
            continue;
        }
        if (at >= topLen)
        {
            return -1;
        }
        GeometryNode _1688;
        _1688.lo = asfloat(geometryTop.Load4(at * 48 + 0));
        _1688.hi = asfloat(geometryTop.Load4(at * 48 + 16));
        _1688.links = geometryTop.Load4(at * 48 + 32);
        n.lo = _1688.lo;
        n.hi = _1688.hi;
        n.links = _1688.links;
        if (n.links.w == 0u)
        {
            uint c0 = n.links.x;
            uint c1 = n.links.y;
            if ((c0 >= topLen) || (c1 >= topLen))
            {
                return -1;
            }
            GeometryNode _1721;
            _1721.lo = asfloat(geometryTop.Load4(c0 * 48 + 0));
            _1721.hi = asfloat(geometryTop.Load4(c0 * 48 + 16));
            _1721.links = geometryTop.Load4(c0 * 48 + 32);
            param_8.lo = _1721.lo;
            param_8.hi = _1721.hi;
            param_8.links = _1721.links;
            float3 param_9 = o;
            float3 param_10 = d;
            float3 param_11 = topInvD;
            bool param_12 = topNonzero;
            float param_13 = nearT;
            float param_14 = bestT;
            bool _1741 = geometryBoxInv(param_8, param_9, param_10, param_11, param_12, param_13, param_14, param_15);
            float t0 = param_15;
            bool h0 = _1741;
            GeometryNode _1748;
            _1748.lo = asfloat(geometryTop.Load4(c1 * 48 + 0));
            _1748.hi = asfloat(geometryTop.Load4(c1 * 48 + 16));
            _1748.links = geometryTop.Load4(c1 * 48 + 32);
            param_16.lo = _1748.lo;
            param_16.hi = _1748.hi;
            param_16.links = _1748.links;
            float3 param_17 = o;
            float3 param_18 = d;
            float3 param_19 = topInvD;
            bool param_20 = topNonzero;
            float param_21 = nearT;
            float param_22 = bestT;
            bool _1768 = geometryBoxInv(param_16, param_17, param_18, param_19, param_20, param_21, param_22, param_23);
            float t1 = param_23;
            bool h1 = _1768;
            if (h0 && h1)
            {
                if ((tp + 2u) > 64u)
                {
                    return -1;
                }
                if (t0 <= t1)
                {
                    ts[tp] = c1;
                    tt[tp] = t1;
                    tp++;
                    ts[tp] = c0;
                    tt[tp] = t0;
                    tp++;
                }
                else
                {
                    ts[tp] = c0;
                    tt[tp] = t0;
                    tp++;
                    ts[tp] = c1;
                    tt[tp] = t1;
                    tp++;
                }
            }
            else
            {
                if (h0)
                {
                    if ((tp + 1u) > 64u)
                    {
                        return -1;
                    }
                    ts[tp] = c0;
                    tt[tp] = t0;
                    tp++;
                }
                else
                {
                    if (h1)
                    {
                        if ((tp + 1u) > 64u)
                        {
                            return -1;
                        }
                        ts[tp] = c1;
                        tt[tp] = t1;
                        tp++;
                    }
                }
            }
            continue;
        }
        if (n.links.z >= instLen)
        {
            return -1;
        }
        GeometryInstance _1870;
        _1870.inverse0 = asfloat(geometryInstances.Load4(n.links.z * 64 + 0));
        _1870.inverse1 = asfloat(geometryInstances.Load4(n.links.z * 64 + 16));
        _1870.inverse2 = asfloat(geometryInstances.Load4(n.links.z * 64 + 32));
        _1870.identity = geometryInstances.Load4(n.links.z * 64 + 48);
        inst.inverse0 = _1870.inverse0;
        inst.inverse1 = _1870.inverse1;
        inst.inverse2 = _1870.inverse2;
        inst.identity = _1870.identity;
        float3 lo = float3(dot(inst.inverse0, float4(o, 1.0f)), dot(inst.inverse1, float4(o, 1.0f)), dot(inst.inverse2, float4(o, 1.0f)));
        float3 ld = float3(dot(inst.inverse0.xyz, d), dot(inst.inverse1.xyz, d), dot(inst.inverse2.xyz, d));
        bool _1924 = any(isnan(lo));
        bool _1931;
        if (!_1924)
        {
            _1931 = any(isinf(lo));
        }
        else
        {
            _1931 = _1924;
        }
        bool _1938;
        if (!_1931)
        {
            _1938 = any(isnan(ld));
        }
        else
        {
            _1938 = _1931;
        }
        bool _1945;
        if (!_1938)
        {
            _1945 = any(isinf(ld));
        }
        else
        {
            _1945 = _1938;
        }
        if (_1945)
        {
            return -1;
        }
        uint bRoot = inst.identity.x;
        if (bRoot >= botLen)
        {
            return -1;
        }
        bool botNonzero = all(bool3(ld.x != 0.0f.xxx.x, ld.y != 0.0f.xxx.y, ld.z != 0.0f.xxx.z));
        if (ld.x != 0.0f)
        {
            _1966 = 1.0f / ld.x;
        }
        else
        {
            _1966 = 0.0f;
        }
        if (ld.y != 0.0f)
        {
            _1977 = 1.0f / ld.y;
        }
        else
        {
            _1977 = 0.0f;
        }
        if (ld.z != 0.0f)
        {
            _1988 = 1.0f / ld.z;
        }
        else
        {
            _1988 = 0.0f;
        }
        float3 botInvD = float3(_1966, _1977, _1988);
        GeometryNode _2001;
        _2001.lo = asfloat(geometryBottom.Load4(bRoot * 48 + 0));
        _2001.hi = asfloat(geometryBottom.Load4(bRoot * 48 + 16));
        _2001.links = geometryBottom.Load4(bRoot * 48 + 32);
        param_24.lo = _2001.lo;
        param_24.hi = _2001.hi;
        param_24.links = _2001.links;
        float3 param_25 = lo;
        float3 param_26 = ld;
        float3 param_27 = botInvD;
        bool param_28 = botNonzero;
        float param_29 = nearT;
        float param_30 = bestT;
        bool _2021 = geometryBoxInv(param_24, param_25, param_26, param_27, param_28, param_29, param_30, param_31);
        float bRootNear = param_31;
        if (!_2021)
        {
            continue;
        }
        uint bp = 1u;
        bs[0] = bRoot;
        bt[0] = bRootNear;
        while (bp != 0u)
        {
            uint _2041 = bp;
            uint _2042 = _2041 - uint(1);
            bp = _2042;
            at = bs[_2042];
            if (bt[bp] > bestT)
            {
                continue;
            }
            if (at >= botLen)
            {
                return -1;
            }
            GeometryNode _2062;
            _2062.lo = asfloat(geometryBottom.Load4(at * 48 + 0));
            _2062.hi = asfloat(geometryBottom.Load4(at * 48 + 16));
            _2062.links = geometryBottom.Load4(at * 48 + 32);
            b.lo = _2062.lo;
            b.hi = _2062.hi;
            b.links = _2062.links;
            if (b.links.w == 0u)
            {
                uint c0_1 = b.links.x;
                uint c1_1 = b.links.y;
                if ((c0_1 >= botLen) || (c1_1 >= botLen))
                {
                    return -1;
                }
                GeometryNode _2095;
                _2095.lo = asfloat(geometryBottom.Load4(c0_1 * 48 + 0));
                _2095.hi = asfloat(geometryBottom.Load4(c0_1 * 48 + 16));
                _2095.links = geometryBottom.Load4(c0_1 * 48 + 32);
                param_32.lo = _2095.lo;
                param_32.hi = _2095.hi;
                param_32.links = _2095.links;
                float3 param_33 = lo;
                float3 param_34 = ld;
                float3 param_35 = botInvD;
                bool param_36 = botNonzero;
                float param_37 = nearT;
                float param_38 = bestT;
                bool _2115 = geometryBoxInv(param_32, param_33, param_34, param_35, param_36, param_37, param_38, param_39);
                float t0_1 = param_39;
                bool h0_1 = _2115;
                GeometryNode _2122;
                _2122.lo = asfloat(geometryBottom.Load4(c1_1 * 48 + 0));
                _2122.hi = asfloat(geometryBottom.Load4(c1_1 * 48 + 16));
                _2122.links = geometryBottom.Load4(c1_1 * 48 + 32);
                param_40.lo = _2122.lo;
                param_40.hi = _2122.hi;
                param_40.links = _2122.links;
                float3 param_41 = lo;
                float3 param_42 = ld;
                float3 param_43 = botInvD;
                bool param_44 = botNonzero;
                float param_45 = nearT;
                float param_46 = bestT;
                bool _2142 = geometryBoxInv(param_40, param_41, param_42, param_43, param_44, param_45, param_46, param_47);
                float t1_1 = param_47;
                bool h1_1 = _2142;
                if (h0_1 && h1_1)
                {
                    if ((bp + 2u) > 64u)
                    {
                        return -1;
                    }
                    if (t0_1 <= t1_1)
                    {
                        bs[bp] = c1_1;
                        bt[bp] = t1_1;
                        bp++;
                        bs[bp] = c0_1;
                        bt[bp] = t0_1;
                        bp++;
                    }
                    else
                    {
                        bs[bp] = c0_1;
                        bt[bp] = t0_1;
                        bp++;
                        bs[bp] = c1_1;
                        bt[bp] = t1_1;
                        bp++;
                    }
                }
                else
                {
                    if (h0_1)
                    {
                        if ((bp + 1u) > 64u)
                        {
                            return -1;
                        }
                        bs[bp] = c0_1;
                        bt[bp] = t0_1;
                        bp++;
                    }
                    else
                    {
                        if (h1_1)
                        {
                            if ((bp + 1u) > 64u)
                            {
                                return -1;
                            }
                            bs[bp] = c1_1;
                            bt[bp] = t1_1;
                            bp++;
                        }
                    }
                }
                continue;
            }
            bool _2233 = b.links.z > triLen;
            bool _2244;
            if (!_2233)
            {
                _2244 = b.links.w > (triLen - b.links.z);
            }
            else
            {
                _2244 = _2233;
            }
            if (_2244)
            {
                return -1;
            }
            for (uint i = 0u; i < b.links.w; i++)
            {
                GeometryTriangle _2267;
                _2267.a = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 0));
                _2267.e1 = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 16));
                _2267.e2 = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 32));
                tri.a = _2267.a;
                tri.e1 = _2267.e1;
                tri.e2 = _2267.e2;
                float3 p = cross(ld, tri.e2.xyz);
                float det = dot(tri.e1.xyz, p);
                if (det == 0.0f)
                {
                    continue;
                }
                float invDet = 1.0f / det;
                float3 v = lo - tri.a.xyz;
                float u = dot(v, p) * invDet;
                bool _2307 = isnan(u);
                bool _2313;
                if (!_2307)
                {
                    _2313 = isinf(u);
                }
                else
                {
                    _2313 = _2307;
                }
                if (_2313)
                {
                    return -1;
                }
                if ((u < 0.0f) || (u > 1.0f))
                {
                    continue;
                }
                float3 q = cross(v, tri.e1.xyz);
                float bary = dot(ld, q) * invDet;
                bool _2338 = isnan(bary);
                bool _2344;
                if (!_2338)
                {
                    _2344 = isinf(bary);
                }
                else
                {
                    _2344 = _2338;
                }
                if (_2344)
                {
                    return -1;
                }
                bool _2349 = bary < 0.0f;
                bool _2357;
                if (!_2349)
                {
                    _2357 = (u + bary) > 1.0f;
                }
                else
                {
                    _2357 = _2349;
                }
                if (_2357)
                {
                    continue;
                }
                float3 param_48 = tri.e1.xyz;
                float3 param_49 = tri.e2.xyz;
                float3 normal = geometryTriangleNormal(param_48, param_49);
                float planeDet = dot(ld, normal);
                if (planeDet == 0.0f)
                {
                    return -1;
                }
                float t = dot(tri.a.xyz - lo, normal) / planeDet;
                bool _2391 = isnan(t);
                bool _2397;
                if (!_2391)
                {
                    _2397 = isinf(t);
                }
                else
                {
                    _2397 = _2391;
                }
                if (_2397)
                {
                    return -1;
                }
                bool _2403 = t < nearT;
                bool _2410;
                if (!_2403)
                {
                    _2410 = t > bestT;
                }
                else
                {
                    _2410 = _2403;
                }
                if (_2410)
                {
                    continue;
                }
                uint primitive = asuint(tri.a.w);
                bool _2424;
                if (found)
                {
                    _2424 = t == bestT;
                }
                else
                {
                    _2424 = found;
                }
                bool _2445;
                if (_2424)
                {
                    bool _2430 = inst.identity.y > owner;
                    bool _2444;
                    if (!_2430)
                    {
                        bool _2437 = inst.identity.y == owner;
                        bool _2443;
                        if (_2437)
                        {
                            _2443 = primitive >= bestPrimitive;
                        }
                        else
                        {
                            _2443 = _2437;
                        }
                        _2444 = _2443;
                    }
                    else
                    {
                        _2444 = _2430;
                    }
                    _2445 = _2444;
                }
                else
                {
                    _2445 = _2424;
                }
                if (_2445)
                {
                    continue;
                }
                owner = inst.identity.y;
                bestPrimitive = primitive;
                bestT = t;
                found = true;
                bool _2459 = all(bool4(inst.inverse0.x == float4(1.0f, 0.0f, 0.0f, 0.0f).x, inst.inverse0.y == float4(1.0f, 0.0f, 0.0f, 0.0f).y, inst.inverse0.z == float4(1.0f, 0.0f, 0.0f, 0.0f).z, inst.inverse0.w == float4(1.0f, 0.0f, 0.0f, 0.0f).w));
                bool _2467;
                if (_2459)
                {
                    _2467 = all(bool4(inst.inverse1.x == float4(0.0f, 1.0f, 0.0f, 0.0f).x, inst.inverse1.y == float4(0.0f, 1.0f, 0.0f, 0.0f).y, inst.inverse1.z == float4(0.0f, 1.0f, 0.0f, 0.0f).z, inst.inverse1.w == float4(0.0f, 1.0f, 0.0f, 0.0f).w));
                }
                else
                {
                    _2467 = _2459;
                }
                bool _2475;
                if (_2467)
                {
                    _2475 = all(bool4(inst.inverse2.x == float4(0.0f, 0.0f, 1.0f, 0.0f).x, inst.inverse2.y == float4(0.0f, 0.0f, 1.0f, 0.0f).y, inst.inverse2.z == float4(0.0f, 0.0f, 1.0f, 0.0f).z, inst.inverse2.w == float4(0.0f, 0.0f, 1.0f, 0.0f).w));
                }
                else
                {
                    _2475 = _2467;
                }
                bool identity = _2475;
                if (identity)
                {
                    _2477 = normalize(normal);
                }
                else
                {
                    _2477 = 0.0f.xxx;
                }
                firstN = _2477;
                firstA = tri.a.xyz;
                firstE1 = tri.e1.xyz;
                firstE2 = tri.e2.xyz;
            }
        }
    }
    return int(found);
}

SCGridParams scGridDecode(uint4 h0, uint4 h1, uint4 h2)
{
    SCGridParams gp;
    gp.grid_min = asfloat(h0.xyz);
    gp.card_count = h0.w;
    gp.grid_max = asfloat(h1.xyz);
    gp.cell_size = asfloat(h1.w);
    gp.dims = h2.xyz;
    return gp;
}

uint scGridCellIndex(SCGridParams gp, float3 p)
{
    float3 g = (p - gp.grid_min) / gp.cell_size.xxx;
    bool _853 = g.x < 0.0f;
    bool _860;
    if (!_853)
    {
        _860 = g.y < 0.0f;
    }
    else
    {
        _860 = _853;
    }
    bool _867;
    if (!_860)
    {
        _867 = g.z < 0.0f;
    }
    else
    {
        _867 = _860;
    }
    if (_867)
    {
        return 4294967295u;
    }
    uint3 c = uint3(g);
    bool _879 = c.x >= gp.dims.x;
    bool _888;
    if (!_879)
    {
        _888 = c.y >= gp.dims.y;
    }
    else
    {
        _888 = _879;
    }
    bool _897;
    if (!_888)
    {
        _897 = c.z >= gp.dims.z;
    }
    else
    {
        _897 = _888;
    }
    if (_897)
    {
        return 4294967295u;
    }
    return c.x + (gp.dims.x * (c.y + (gp.dims.y * c.z)));
}

float3 scCardFaceNormal(SurfaceCacheCard card)
{
    uint axis = card.axis_direction & 255u;
    uint dir = (card.axis_direction >> 8u) & 255u;
    float s = (dir > 0u) ? 1.0f : (-1.0f);
    float3 _556;
    if (axis == 0u)
    {
        _556 = float3(s, 0.0f, 0.0f);
    }
    else
    {
        float3 _564;
        if (axis == 1u)
        {
            _564 = float3(0.0f, s, 0.0f);
        }
        else
        {
            _564 = float3(0.0f, 0.0f, s);
        }
        _556 = _564;
    }
    return _556;
}

bool worldToCardUVMarginPad(float3 world_pos, SurfaceCacheCard card, inout float2 out_uv, float margin_uv, float pad_m)
{
    float3 local = world_pos - card.center.xyz;
    uint axis = card.axis_direction & 255u;
    uint dir = (card.axis_direction >> uint(8)) & 255u;
    float depth;
    float u;
    float v;
    if (axis == 0u)
    {
        depth = local.x * ((dir > 0u) ? 1.0f : (-1.0f));
        u = (local.y / (card.extent.y * 2.0f)) + 0.5f;
        v = (local.z / (card.extent.z * 2.0f)) + 0.5f;
    }
    else
    {
        if (axis == 1u)
        {
            depth = local.y * ((dir > 0u) ? 1.0f : (-1.0f));
            u = (local.x / (card.extent.x * 2.0f)) + 0.5f;
            v = (local.z / (card.extent.z * 2.0f)) + 0.5f;
        }
        else
        {
            depth = local.z * ((dir > 0u) ? 1.0f : (-1.0f));
            u = (local.x / (card.extent.x * 2.0f)) + 0.5f;
            v = (local.y / (card.extent.y * 2.0f)) + 0.5f;
        }
    }
    if (depth < 0.0f)
    {
        return false;
    }
    float padU = 0.0f;
    float padV = 0.0f;
    if (pad_m > 0.0f)
    {
        float _411;
        if (axis == 0u)
        {
            _411 = card.extent.y;
        }
        else
        {
            float _419;
            if (axis == 1u)
            {
                _419 = card.extent.x;
            }
            else
            {
                _419 = card.extent.x;
            }
            _411 = _419;
        }
        float eu = _411;
        float _432;
        if (axis == 0u)
        {
            _432 = card.extent.z;
        }
        else
        {
            float _440;
            if (axis == 1u)
            {
                _440 = card.extent.z;
            }
            else
            {
                _440 = card.extent.y;
            }
            _432 = _440;
        }
        float ev = _432;
        float _453;
        if (eu > 9.9999997473787516355514526367188e-05f)
        {
            _453 = pad_m / (eu * 2.0f);
        }
        else
        {
            _453 = 0.0f;
        }
        padU = _453;
        float _464;
        if (ev > 9.9999997473787516355514526367188e-05f)
        {
            _464 = pad_m / (ev * 2.0f);
        }
        else
        {
            _464 = 0.0f;
        }
        padV = _464;
    }
    bool _478 = u < ((-margin_uv) - padU);
    bool _488;
    if (!_478)
    {
        _488 = u >= ((1.0f + margin_uv) + padU);
    }
    else
    {
        _488 = _478;
    }
    bool _498;
    if (!_488)
    {
        _498 = v < ((-margin_uv) - padV);
    }
    else
    {
        _498 = _488;
    }
    bool _508;
    if (!_498)
    {
        _508 = v >= ((1.0f + margin_uv) + padV);
    }
    else
    {
        _508 = _498;
    }
    if (_508)
    {
        return false;
    }
    u = clamp(u, 0.0f, 0.999998986721038818359375f);
    v = clamp(v, 0.0f, 0.999998986721038818359375f);
    out_uv.x = float(card.atlas_offset_x) + (u * float(card.resolution));
    out_uv.y = float(card.atlas_offset_y) + (v * float(card.resolution));
    return true;
}

float3 cardTexelToWorld(uint2 atlas_uv, float depth, SurfaceCacheCard card)
{
    float u = (float(atlas_uv.x - card.atlas_offset_x) + 0.5f) / float(card.resolution);
    float v = (float(atlas_uv.y - card.atlas_offset_y) + 0.5f) / float(card.resolution);
    uint axis = card.axis_direction & 255u;
    uint dir = (card.axis_direction >> uint(8)) & 255u;
    float3 local_pos;
    if (axis == 0u)
    {
        local_pos.x = ((dir > 0u) ? 1.0f : (-1.0f)) * depth;
        local_pos.y = ((u - 0.5f) * card.extent.y) * 2.0f;
        local_pos.z = ((v - 0.5f) * card.extent.z) * 2.0f;
    }
    else
    {
        if (axis == 1u)
        {
            local_pos.y = ((dir > 0u) ? 1.0f : (-1.0f)) * depth;
            local_pos.x = ((u - 0.5f) * card.extent.x) * 2.0f;
            local_pos.z = ((v - 0.5f) * card.extent.z) * 2.0f;
        }
        else
        {
            local_pos.z = ((dir > 0u) ? 1.0f : (-1.0f)) * depth;
            local_pos.x = ((u - 0.5f) * card.extent.x) * 2.0f;
            local_pos.y = ((v - 0.5f) * card.extent.y) * 2.0f;
        }
    }
    return local_pos + card.center.xyz;
}

bool scQueryCardCandidateDbg(SurfaceCacheCard card, float3 hitPos, float3 surfaceFacing, float tolFloor, float qpadM, Texture2D<float4> depthAtlas, Texture2D<float4> lightingAtlas, float3 hitNormalHint, out float3 outRadiance, out float outKey, out uint outReject)
{
    outRadiance = 0.0f.xxx;
    outKey = 1000000015047466219876688855040.0f;
    outReject = 0u;
    float3 param = hitPos;
    SurfaceCacheCard param_1 = card;
    float param_3 = 1.0f / float(max(card.resolution, 1u));
    float param_4 = qpadM;
    float2 param_2;
    bool _592 = worldToCardUVMarginPad(param, param_1, param_2, param_3, param_4);
    float2 atlasUV = param_2;
    if (!_592)
    {
        outReject = 1u;
        return false;
    }
    SurfaceCacheCard param_5 = card;
    if (dot(scCardFaceNormal(param_5), surfaceFacing) >= 0.0f)
    {
        outReject = 2u;
        return false;
    }
    float hintPenalty = 0.0f;
    if (dot(hitNormalHint, hitNormalHint) > 0.25f)
    {
        SurfaceCacheCard param_6 = card;
        float d = dot(scCardFaceNormal(param_6), hitNormalHint);
        if (d > (-0.5f))
        {
            outReject = 7u;
        }
        hintPenalty = max(d + 1.0f, 0.0f);
    }
    uint2 texel = uint2(clamp(atlasUV, 0.0f.xx, float2(float((card.atlas_offset_x + card.resolution) - 1u), float((card.atlas_offset_y + card.resolution) - 1u))));
    float depth = depthAtlas.Load(int3(int2(texel), 0)).x;
    bool _658 = isnan(depth);
    bool _664;
    if (!_658)
    {
        _664 = isinf(depth);
    }
    else
    {
        _664 = _658;
    }
    if (_664 || (depth < 0.0f))
    {
        outReject = 3u;
        return false;
    }
    uint2 param_7 = texel;
    float param_8 = depth;
    SurfaceCacheCard param_9 = card;
    float3 captured = cardTexelToWorld(param_7, param_8, param_9);
    float3 delta = captured - hitPos;
    SurfaceCacheCard param_10 = card;
    float3 n = scCardFaceNormal(param_10);
    float along = dot(delta, n);
    float3 perpV = delta - (n * along);
    float perp = length(perpV);
    float footprint = length(card.extent.xyz) / float(max(card.resolution, 1u));
    float tolAlong = tolFloor + footprint;
    float tolPerp = max(footprint * 1.5f, tolFloor);
    if (abs(along) > tolAlong)
    {
        outReject = 4u;
        return false;
    }
    if (perp > tolPerp)
    {
        outReject = 5u;
        return false;
    }
    float3 c = lightingAtlas.Load(int3(int2(texel), 0)).xyz;
    bool _745 = any(isnan(c));
    bool _752;
    if (!_745)
    {
        _752 = any(isinf(c));
    }
    else
    {
        _752 = _745;
    }
    if (_752)
    {
        outReject = 6u;
        return false;
    }
    outRadiance = c;
    outKey = (perp + (0.5f * abs(along))) + (hintPenalty * ((perp + abs(along)) + max(tolFloor, 0.0500000007450580596923828125f)));
    return true;
}

bool zeroTrianglePoint(float3 p, float3 a, float3 e1, float3 e2, float3 n)
{
    if (abs(dot(p - a, n)) > 0.00200000009499490261077880859375f)
    {
        return false;
    }
    float3 v = p - a;
    float aa = dot(e1, e1);
    float bb = dot(e2, e2);
    float ab = dot(e1, e2);
    float param = aa;
    float param_1 = bb;
    float param_2 = ab;
    float param_3 = ab;
    float det = geometryDifferenceOfProducts(param, param_1, param_2, param_3);
    if (det <= 9.9999999600419720025001879548654e-13f)
    {
        return false;
    }
    float u = ((dot(v, e1) * bb) - (dot(v, e2) * ab)) / det;
    float w = ((dot(v, e2) * aa) - (dot(v, e1) * ab)) / det;
    bool _2574 = (u >= 0.0f) && (w >= 0.0f);
    bool _2581;
    if (_2574)
    {
        _2581 = (u + w) <= 1.0f;
    }
    else
    {
        _2581 = _2574;
    }
    return _2581;
}

float3 wrcSampleRadiance(float3 stopPos, float3 dir, out bool ok)
{
    ok = false;
    if (global_wrc_fb[1].w <= 0.5f)
    {
        return 0.0f.xxx;
    }
    float3 org = global_wrc_fb[0].xyz;
    float spacing = max(global_wrc_fb[0].w, 0.00999999977648258209228515625f);
    int3 counts = int3(global_wrc_fb[1].xyz);
    float3 gp = (stopPos - org) / spacing.xxx;
    float3 gridMax = float3(counts - int3(1, 1, 1));
    bool _2632 = any(bool3(gp.x < 0.0f.xxx.x, gp.y < 0.0f.xxx.y, gp.z < 0.0f.xxx.z));
    bool _2640;
    if (!_2632)
    {
        _2640 = any(bool3(gp.x > gridMax.x, gp.y > gridMax.y, gp.z > gridMax.z));
    }
    else
    {
        _2640 = _2632;
    }
    if (_2640)
    {
        return 0.0f.xxx;
    }
    int3 c0 = clamp(int3(round(gp)), int3(0, 0, 0), counts - int3(1, 1, 1));
    uint pidx = uint(c0.x) + (uint(counts.x) * (uint(c0.y) + (uint(counts.y) * uint(c0.z))));
    uint rbase = pidx * 128u;
    uint metaBase = (((uint(counts.x) * uint(counts.y)) * uint(counts.z)) * 128u) + (pidx * 4u);
    uint state = _2697.Load((metaBase + 2u) * 4 + 0);
    bool _2705 = (state & 1u) == 0u;
    bool _2712;
    if (!_2705)
    {
        _2712 = (state & 2u) != 0u;
    }
    else
    {
        _2712 = _2705;
    }
    if (_2712)
    {
        return 0.0f.xxx;
    }
    float3 acc = 0.0f.xxx;
    float wSum = 0.0f;
    for (uint k = 0u; k < 64u; k++)
    {
        float y = 1.0f - ((2.0f * (float(k) + 0.5f)) / 64.0f);
        float r = sqrt(max(1.0f - (y * y), 0.0f));
        float a = 2.3999631404876708984375f * float(k);
        float3 wk = float3(cos(a) * r, y, sin(a) * r);
        float c = dot(wk, dir);
        if (c <= 0.25f)
        {
            continue;
        }
        float w = ((((c * c) * c) * c) * c) * c;
        uint2 p = uint2(_2697.Load((rbase + (k * 2u)) * 4 + 0), _2697.Load(((rbase + (k * 2u)) + 1u) * 4 + 0));
        float2 lo = spvUnpackHalf2x16(p.x);
        float2 hi = spvUnpackHalf2x16(p.y);
        acc += (float3(lo.x, lo.y, hi.x) * w);
        wSum += w;
    }
    if (wSum <= 0.0f)
    {
        return 0.0f.xxx;
    }
    float3 r_1 = acc / wSum.xxx;
    bool _2829 = any(isnan(r_1));
    bool _2836;
    if (!_2829)
    {
        _2836 = any(isinf(r_1));
    }
    else
    {
        _2836 = _2829;
    }
    if (_2836)
    {
        return 0.0f.xxx;
    }
    ok = true;
    uint _2846;
    _2843.InterlockedAdd(pidx * 4 + 0, 1u, _2846);
    return min(r_1, 64.0f.xxx);
}

float3 EvaluateSkyBase(float3 dir)
{
    float up = clamp(dir.y, 0.0f, 1.0f);
    float3 horizonCol = float3(4.400000095367431640625f, 4.19999980926513671875f, 3.7999999523162841796875f);
    float3 zenithCol = float3(5.5f, 5.7600002288818359375f, 6.0f);
    return lerp(horizonCol, zenithCol, pow(up, 0.449999988079071044921875f).xxx);
}

void spgiStatRecord(uint probeIdx, uint branch, float3 radiance, float cosTheta)
{
    if (global_diag_params.x < 0.5f)
    {
        return;
    }
    uint gridW = max(uint(global_grid_params.x), 1u);
    uint gridH = max(uint(global_grid_params.y), 1u);
    float lum = dot(radiance, float3(0.2125999927520751953125f, 0.715200006961822509765625f, 0.072200000286102294921875f));
    uint lumQ = uint(clamp(lum, 0.0f, 65535.0f) * 64.0f);
    uint _2982;
    if (branch == 6u)
    {
        _2982 = uint(clamp(cosTheta, 0.0f, 4.0f) * 16.0f);
    }
    else
    {
        _2982 = uint(clamp(cosTheta, 0.0f, 1.0f) * 32.0f);
    }
    uint cosQ = _2982;
    uint col = min((((probeIdx % gridW) * 4u) / gridW), 3u);
    uint row = min((((probeIdx / gridW) * 4u) / gridH), 3u);
    uint bucket = (1u + col) + (row * 4u);
    uint _3040;
    _3037.InterlockedAdd(branch * 272 + 0, 1u, _3040);
    uint _3044;
    _3037.InterlockedAdd(branch * 272 + 4, lumQ, _3044);
    uint _3048;
    _3037.InterlockedMax(branch * 272 + 8, lumQ, _3048);
    uint _3052;
    _3037.InterlockedAdd(branch * 272 + 12, cosQ, _3052);
    uint _3056;
    _3037.InterlockedAdd(branch * 272 + bucket * 16 + 0, 1u, _3056);
    uint _3061;
    _3037.InterlockedAdd(branch * 272 + bucket * 16 + 4, lumQ, _3061);
    uint _3066;
    _3037.InterlockedMax(branch * 272 + bucket * 16 + 8, lumQ, _3066);
    uint _3071;
    _3037.InterlockedAdd(branch * 272 + bucket * 16 + 12, cosQ, _3071);
}

void comp_main()
{
    if (gl_LocalInvocationID.x < 12u)
    {
        uint _3090;
        if (global_surface_cache_params.z > 0.5f)
        {
            _3090 = scgo.Load(gl_LocalInvocationID.x * 4 + 0);
        }
        else
        {
            _3090 = 0u;
        }
        s_scGridHdr[gl_LocalInvocationID.x] = _3090;
    }
    GroupMemoryBarrierWithGroupSync();
    uint global_id = gl_GlobalInvocationID.x;
    uint gridW = uint(global_grid_params.x);
    uint gridH = uint(global_grid_params.y);
    uint raysPerProbe = uint(global_grid_params.w);
    uint probeIdx;
    uint rayIdx;
    if (global_tier_params.x > 0.5f)
    {
        probeIdx = compactList.Load((global_id / raysPerProbe) * 4 + 0);
        if (probeIdx == 4294967295u)
        {
            probeRadiance.Store4(global_id * 16 + 0, asuint(float4(0.0f, 0.0f, 0.0f, -1.0f)));
            return;
        }
        rayIdx = global_id % raysPerProbe;
        bool _3156 = global_tier_params.w > 0.5f;
        bool _3169;
        if (_3156)
        {
            _3169 = float(rayIdx) >= asfloat(probeNormals.Load(probeIdx * 16 + 12));
        }
        else
        {
            _3169 = _3156;
        }
        if (_3169)
        {
            probeRadiance.Store4(global_id * 16 + 0, asuint(0.0f.xxxx));
            return;
        }
    }
    else
    {
        uint totalRays = (gridW * gridH) * raysPerProbe;
        if (global_id >= totalRays)
        {
            return;
        }
        probeIdx = global_id / raysPerProbe;
        rayIdx = global_id % raysPerProbe;
    }
    bool measuredVisibility = global_tier_counts.w > 0.5f;
    uint zeroFlags = uint(global_surface_cache_params.w);
    float4 posData = asfloat(probePositions.Load4(probeIdx * 16 + 0));
    float4 normData = asfloat(probeNormals.Load4(probeIdx * 16 + 0));
    if (posData.w <= 0.0f)
    {
        probeRadiance.Store4(global_id * 16 + 0, asuint(float4(0.0f, 0.0f, 0.0f, -1.0f)));
        return;
    }
    float3 probePos = posData.xyz;
    float3 probeNormal = normalize(normData.xyz);
    float invNq = 1.0f;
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
        float3 _3290 = spgiImportanceDirection(param, param_1, param_2, param_3, param_4, param_5, param_6, param_7, param_8, param_9);
        invNq = param_9;
        rayDir = _3290;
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
    float4 hit = asfloat(hit_buffer.Load4(global_id * 16 + 0));
    bool _3340;
    if (measuredVisibility)
    {
        _3340 = hit.w == 3.0f;
    }
    else
    {
        _3340 = measuredVisibility;
    }
    if (_3340)
    {
        hit = float4(-1.0f, 0.0f, 0.0f, 0.0f);
    }
    float3 radiance = 0.0f.xxx;
    float cosTheta = 0.0f;
    bool useWorldFallback = false;
    uint scRejectReason = 5u;
    uint auditEvalCount = 0u;
    uint auditBounds = 0u;
    uint auditOrient = 0u;
    uint auditDepth = 0u;
    uint auditCardSlot = 4294967295u;
    bool _3355 = global_diag_params.x > 5.5f;
    bool _3362;
    if (_3355)
    {
        _3362 = global_diag_params.x < 6.5f;
    }
    else
    {
        _3362 = _3355;
    }
    if (_3362)
    {
        uint px = probeIdx % gridW;
        uint py = probeIdx / gridW;
        uint _3377;
        if (px == 260u)
        {
            _3377 = 0u;
        }
        else
        {
            uint _3384;
            if (px == 285u)
            {
                _3384 = 1u;
            }
            else
            {
                _3384 = (px == 310u) ? 2u : 3u;
            }
            _3377 = _3384;
        }
        uint sx = _3377;
        uint _3398;
        if (py == 82u)
        {
            _3398 = 0u;
        }
        else
        {
            uint _3405;
            if (py == 112u)
            {
                _3405 = 1u;
            }
            else
            {
                _3405 = (py == 138u) ? 2u : 3u;
            }
            _3398 = _3405;
        }
        uint sy = _3398;
        if (global_hint_params.y > 0.5f)
        {
            uint _3424;
            if (px == 110u)
            {
                _3424 = 0u;
            }
            else
            {
                uint _3431;
                if (px == 160u)
                {
                    _3431 = 1u;
                }
                else
                {
                    _3431 = (px == 210u) ? 2u : 3u;
                }
                _3424 = _3431;
            }
            sx = _3424;
            uint _3443;
            if (py == 160u)
            {
                _3443 = 0u;
            }
            else
            {
                uint _3450;
                if (py == 168u)
                {
                    _3450 = 1u;
                }
                else
                {
                    _3450 = (py == 176u) ? 2u : 3u;
                }
                _3443 = _3450;
            }
            sy = _3443;
        }
        uint _3463;
        if (rayIdx == 0u)
        {
            _3463 = 0u;
        }
        else
        {
            uint _3469;
            if (rayIdx == 12u)
            {
                _3469 = 1u;
            }
            else
            {
                uint _3476;
                if (rayIdx == 24u)
                {
                    _3476 = 2u;
                }
                else
                {
                    _3476 = (rayIdx == 36u) ? 3u : 4u;
                }
                _3469 = _3476;
            }
            _3463 = _3469;
        }
        uint sr = _3463;
        if (((sx < 3u) && (sy < 3u)) && (sr < 4u))
        {
            auditCardSlot = (((sy * 3u) + sx) * 4u) + sr;
        }
    }
    uint statBranch = 3u;
    if (hit.w == 1.0f)
    {
        float2 param_18 = hit.yz;
        radiance = samplePrevFrameColorAt(param_18);
        bool _3515 = any(isnan(radiance));
        bool _3522;
        if (!_3515)
        {
            _3522 = any(isinf(radiance));
        }
        else
        {
            _3522 = _3515;
        }
        if (_3522)
        {
            radiance = 0.0f.xxx;
        }
        float hzbHitLum = dot(radiance, float3(0.2125999927520751953125f, 0.715200006961822509765625f, 0.072200000286102294921875f));
        bool _3530 = global_diag_params.x < 1.5f;
        bool _3538;
        if (!_3530)
        {
            _3538 = global_diag_params.x > 2.5f;
        }
        else
        {
            _3538 = _3530;
        }
        if (_3538)
        {
            radiance *= (1.0f / (1.0f + (max(hzbHitLum - global_tier_counts.y, 0.0f) * 2.0f)));
        }
        cosTheta = max(dot(probeNormal, rayDir), 0.0f);
        statBranch = 0u;
    }
    else
    {
        if (hit.w == 2.0f)
        {
            float3 hitPos = origin + (rayDir * hit.x);
            float3 hitNormalHint = 0.0f.xxx;
            float2 octS = spvUnpackSnorm2x16(asuint(hit.y));
            float2 param_19 = clamp((octS * 0.5f) + 0.5f.xx, 0.0f.xx, 1.0f.xx);
            float3 _3582 = octDecode(param_19);
            float3 decoded = _3582;
            if (dot(decoded, decoded) > 0.25f)
            {
                hitNormalHint = decoded;
            }
            float faceGate = global_diag_params.y;
            bool usedSurfaceCache = false;
            uint zeroOwner = 4294967295u;
            uint zeroPrimitive = 4294967295u;
            float3 zeroN = 0.0f.xxx;
            float3 zeroA = 0.0f.xxx;
            float3 zeroE1 = 0.0f.xxx;
            float3 zeroE2 = 0.0f.xxx;
            uint zeroStatus = 0u;
            float firstT = -1.0f;
            float param_24;
            uint param_25;
            uint param_26;
            float3 param_27;
            float3 param_28;
            float3 param_29;
            float3 param_30;
            uint _3659;
            uint _3929;
            uint _3945;
            float3 _3962;
            uint _3999;
            SurfaceCacheCard queryCard;
            float2 param_39;
            float3 param_48;
            float param_49;
            uint param_50;
            float2 param_53;
            float2 param_62;
            for (uint zeroAttempt = 0u; zeroAttempt < 3u; zeroAttempt++)
            {
                if (zeroAttempt == 1u)
                {
                    bool _3621;
                    if (!usedSurfaceCache)
                    {
                        _3621 = (zeroFlags & 1u) == 0u;
                    }
                    else
                    {
                        _3621 = usedSurfaceCache;
                    }
                    bool _3628;
                    if (!_3621)
                    {
                        _3628 = hit.x != 0.0f;
                    }
                    else
                    {
                        _3628 = _3621;
                    }
                    if (_3628)
                    {
                        break;
                    }
                    zeroStatus = 1u;
                    float3 param_20 = origin;
                    float3 param_21 = rayDir;
                    float param_22 = 1.9999999494757503271102905273438e-05f;
                    float param_23 = global_trace_params.x;
                    int _3649 = geometryFirstHit(param_20, param_21, param_22, param_23, param_24, param_25, param_26, param_27, param_28, param_29, param_30);
                    firstT = param_24;
                    zeroOwner = param_25;
                    zeroPrimitive = param_26;
                    zeroN = param_27;
                    zeroA = param_28;
                    zeroE1 = param_29;
                    zeroE2 = param_30;
                    int first = _3649;
                    if (first < 0)
                    {
                        _3659 = 2u;
                    }
                    else
                    {
                        _3659 = (first == 0) ? 3u : 4u;
                    }
                    zeroStatus = _3659;
                    bool _3668 = first != 1;
                    bool _3676;
                    if (!_3668)
                    {
                        _3676 = dot(zeroN, zeroN) < 0.5f;
                    }
                    else
                    {
                        _3676 = _3668;
                    }
                    bool _3684;
                    if (!_3676)
                    {
                        _3684 = dot(zeroN, rayDir) >= 0.0f;
                    }
                    else
                    {
                        _3684 = _3676;
                    }
                    bool _3697;
                    if (!_3684)
                    {
                        uint _3693;
                        zeroOwners.GetDimensions(_3693);
                        _3693 = (_3693 - 0) / 16;
                        _3697 = zeroOwner >= uint(int(_3693));
                    }
                    else
                    {
                        _3697 = _3684;
                    }
                    if (_3697)
                    {
                        break;
                    }
                    uint4 own = zeroOwners.Load4(zeroOwner * 16 + 0);
                    bool _3708 = own.y != 1u;
                    bool _3716;
                    if (!_3708)
                    {
                        _3716 = own.z != zeroOwner;
                    }
                    else
                    {
                        _3716 = _3708;
                    }
                    bool _3726;
                    if (!_3716)
                    {
                        _3726 = own.w != uint(global_camera_position.w);
                    }
                    else
                    {
                        _3726 = _3716;
                    }
                    bool _3741;
                    if (!_3726)
                    {
                        uint _3736;
                        zeroMaterials.GetDimensions(_3736);
                        _3736 = (_3736 - 0) / 16;
                        _3741 = own.x >= (uint(int(_3736)) / 3u);
                    }
                    else
                    {
                        _3741 = _3726;
                    }
                    if (_3741)
                    {
                        zeroStatus = 5u;
                        break;
                    }
                    if (zeroMaterials.Load(((own.x * 3u) + 2u) * 16 + 12) != 0u)
                    {
                        zeroStatus = 6u;
                        break;
                    }
                    bool _3757 = global_cache_params.x > 0.0f;
                    bool _3764;
                    if (_3757)
                    {
                        _3764 = firstT > global_cache_params.x;
                    }
                    else
                    {
                        _3764 = _3757;
                    }
                    if (_3764)
                    {
                        zeroStatus = 7u;
                        break;
                    }
                    hitPos = origin + (rayDir * firstT);
                    hitNormalHint = zeroN;
                    zeroStatus = 8u;
                }
                if (zeroAttempt == 2u)
                {
                    bool _3781 = usedSurfaceCache || (zeroStatus != 8u);
                    bool _3788;
                    if (!_3781)
                    {
                        _3788 = (zeroFlags & 4u) == 0u;
                    }
                    else
                    {
                        _3788 = _3781;
                    }
                    if (_3788)
                    {
                        break;
                    }
                    uint _3797;
                    cardLookup.GetDimensions(_3797);
                    _3797 = (_3797 - 0) / 4;
                    if (zeroOwner >= (uint(int(_3797)) / 12u))
                    {
                        zeroStatus = 12u;
                        break;
                    }
                    uint db = cardLookup.Load(((zeroOwner * 12u) + 10u) * 4 + 0);
                    uint de = cardLookup.Load(((zeroOwner * 12u) + 11u) * 4 + 0);
                    bool _3821 = db > de;
                    bool _3835;
                    if (!_3821)
                    {
                        uint _3831;
                        cards.GetDimensions(_3831);
                        _3831 = (_3831 - 0) / 64;
                        _3835 = de > uint(int(_3831));
                    }
                    else
                    {
                        _3835 = _3821;
                    }
                    bool _3844;
                    if (!_3835)
                    {
                        _3844 = de > uint(global_surface_cache_params.y);
                    }
                    else
                    {
                        _3844 = _3835;
                    }
                    if (_3844)
                    {
                        zeroStatus = 12u;
                        break;
                    }
                    zeroStatus = 10u;
                }
                bool _3850 = global_surface_cache_params.z > 0.5f;
                bool _3862;
                if (_3850)
                {
                    uint _3855_dummy_parameter;
                    int2 _3855 = int2(spvTextureSize(surface_cache_depth, uint(0), _3855_dummy_parameter));
                    uint _3858_dummy_parameter;
                    int2 _3858 = int2(spvTextureSize(surface_cache_lighting, uint(0), _3858_dummy_parameter));
                    _3862 = all(bool2(_3855.x == _3858.x, _3855.y == _3858.y));
                }
                else
                {
                    _3862 = _3850;
                }
                if (_3862)
                {
                    uint4 gh0 = uint4(s_scGridHdr[0], s_scGridHdr[1], s_scGridHdr[2], s_scGridHdr[3]);
                    uint4 gh1 = uint4(s_scGridHdr[4], s_scGridHdr[5], s_scGridHdr[6], s_scGridHdr[7]);
                    uint4 gh2 = uint4(s_scGridHdr[8], s_scGridHdr[9], s_scGridHdr[10], s_scGridHdr[11]);
                    uint4 param_31 = gh0;
                    uint4 param_32 = gh1;
                    uint4 param_33 = gh2;
                    SCGridParams gp = scGridDecode(param_31, param_32, param_33);
                    SCGridParams param_34 = gp;
                    float3 param_35 = hitPos;
                    uint cell = scGridCellIndex(param_34, param_35);
                    float bestKey = 1000000015047466219876688855040.0f;
                    bool anyAccept = false;
                    bool anyOrient = false;
                    bool anyBounds = false;
                    bool anyDepth = false;
                    uint evalCount = 0u;
                    bool ownerRetry = zeroAttempt == 2u;
                    if (ownerRetry || (cell != 4294967295u))
                    {
                        if (ownerRetry)
                        {
                            _3929 = cardLookup.Load(((zeroOwner * 12u) + 10u) * 4 + 0);
                        }
                        else
                        {
                            _3929 = scgo.Load((16u + cell) * 4 + 0);
                        }
                        uint begin = _3929;
                        if (ownerRetry)
                        {
                            _3945 = cardLookup.Load(((zeroOwner * 12u) + 11u) * 4 + 0);
                        }
                        else
                        {
                            _3945 = scgo.Load((17u + cell) * 4 + 0);
                        }
                        uint end = _3945;
                        if (faceGate < 0.0f)
                        {
                            _3962 = 0.0f.xxx;
                        }
                        else
                        {
                            _3962 = hitNormalHint * (0.5f / max(faceGate, 0.001000000047497451305389404296875f));
                        }
                        float3 hintForQuery = _3962;
                        bool hintSoft = global_tier_counts.z > 0.5f;
                        float queryTol = max(0.1500000059604644775390625f, global_sdf_voxel_sizes[0].x * 1.25f);
                        float queryPad = min(queryTol, 0.449999988079071044921875f);
                        for (uint gi = begin; gi < end; gi++)
                        {
                            if (ownerRetry)
                            {
                                _3999 = gi;
                            }
                            else
                            {
                                _3999 = scgc.Load(gi * 4 + 0);
                            }
                            uint ci = _3999;
                            uint scReject = 0u;
                            do
                            {
                                if (global_diag_params.x > 0.5f)
                                {
                                    uint _4027;
                                    _4025.InterlockedAdd(0, 1u, _4027);
                                }
                            } while (false);
                            evalCount++;
                            SurfaceCacheCard _4034;
                            _4034.center = asfloat(cards.Load4(ci * 64 + 0));
                            _4034.extent = asfloat(cards.Load4(ci * 64 + 16));
                            _4034.axis_direction = cards.Load(ci * 64 + 32);
                            _4034.resolution = cards.Load(ci * 64 + 36);
                            _4034.atlas_offset_x = cards.Load(ci * 64 + 40);
                            _4034.atlas_offset_y = cards.Load(ci * 64 + 44);
                            _4034.mesh_instance_id = cards.Load(ci * 64 + 48);
                            _4034.static_mesh_slot = cards.Load(ci * 64 + 52);
                            _4034.flags = cards.Load(ci * 64 + 56);
                            _4034.page_card = cards.Load(ci * 64 + 60);
                            queryCard.center = _4034.center;
                            queryCard.extent = _4034.extent;
                            queryCard.axis_direction = _4034.axis_direction;
                            queryCard.resolution = _4034.resolution;
                            queryCard.atlas_offset_x = _4034.atlas_offset_x;
                            queryCard.atlas_offset_y = _4034.atlas_offset_y;
                            queryCard.mesh_instance_id = _4034.mesh_instance_id;
                            queryCard.static_mesh_slot = _4034.static_mesh_slot;
                            queryCard.flags = _4034.flags;
                            queryCard.page_card = _4034.page_card;
                            bool _4056 = zeroAttempt >= 1u;
                            bool _4063;
                            if (_4056)
                            {
                                _4063 = queryCard.mesh_instance_id != zeroOwner;
                            }
                            else
                            {
                                _4063 = _4056;
                            }
                            if (_4063)
                            {
                                continue;
                            }
                            float3 queryFacing = -rayDir;
                            float backsideTransport = 1.0f;
                            bool transmissiveBackface = false;
                            SurfaceCacheCard param_36 = queryCard;
                            if (dot(scCardFaceNormal(param_36), queryFacing) >= 0.0f)
                            {
                                float3 param_37 = hitPos;
                                SurfaceCacheCard param_38 = queryCard;
                                float param_40 = 1.0f / float(max(queryCard.resolution, 1u));
                                float param_41 = queryPad;
                                bool _4094 = worldToCardUVMarginPad(param_37, param_38, param_39, param_40, param_41);
                                float2 materialUV = param_39;
                                if (_4094)
                                {
                                    uint2 materialTexel = uint2(clamp(materialUV, 0.0f.xx, float2(float((queryCard.atlas_offset_x + queryCard.resolution) - 1u), float((queryCard.atlas_offset_y + queryCard.resolution) - 1u))));
                                    uint transportBits = uint(round(clamp(surface_cache_albedo.Load(int3(int2(materialTexel), 0)).w, 0.0f, 1.0f) * 255.0f));
                                    float transmission = float((transportBits >> 3u) & 15u) / 15.0f;
                                    float thickness = float(transportBits & 7u) / 7.0f;
                                    backsideTransport = transmission * exp((-2.0f) * thickness);
                                    transmissiveBackface = ((transportBits & 128u) != 0u) && (backsideTransport > 0.0039215688593685626983642578125f);
                                }
                                if (transmissiveBackface)
                                {
                                    queryFacing = rayDir;
                                }
                                else
                                {
                                    if (auditCardSlot == 4294967295u)
                                    {
                                        do
                                        {
                                            if (global_diag_params.x > 0.5f)
                                            {
                                                uint _4174;
                                                _4025.InterlockedAdd(8, 1u, _4174);
                                            }
                                        } while (false);
                                        anyOrient = true;
                                        auditOrient++;
                                        continue;
                                    }
                                }
                            }
                            SurfaceCacheCard param_42 = queryCard;
                            float3 param_43 = hitPos;
                            float3 param_44 = queryFacing;
                            float param_45 = queryTol;
                            float param_46 = queryPad;
                            float3 param_47 = hintForQuery;
                            bool _4196 = scQueryCardCandidateDbg(param_42, param_43, param_44, param_45, param_46, surface_cache_depth, surface_cache_lighting, param_47, param_48, param_49, param_50);
                            float3 candidate = param_48;
                            float key = param_49;
                            scReject = param_50;
                            bool candidateAccepted = _4196;
                            bool _4201 = auditCardSlot != 4294967295u;
                            bool _4208;
                            if (_4201)
                            {
                                _4208 = (gi - begin) < 8u;
                            }
                            else
                            {
                                _4208 = _4201;
                            }
                            if (_4208)
                            {
                                _3037.Store4(auditCardSlot * 128 + (gi - begin) * 16 + 4208, uint4(ci, scReject, queryCard.mesh_instance_id, queryCard.axis_direction | (candidateAccepted ? 65536u : 0u)));
                                float4 metrics = (-1.0f).xxxx;
                                float3 param_51 = hitPos;
                                SurfaceCacheCard param_52 = queryCard;
                                float param_54 = 1.0f / float(max(queryCard.resolution, 1u));
                                float param_55 = queryPad;
                                bool _4243 = worldToCardUVMarginPad(param_51, param_52, param_53, param_54, param_55);
                                float2 auditUV = param_53;
                                if (_4243)
                                {
                                    uint2 auditTexel = uint2(clamp(auditUV, 0.0f.xx, float2(float((queryCard.atlas_offset_x + queryCard.resolution) - 1u), float((queryCard.atlas_offset_y + queryCard.resolution) - 1u))));
                                    float capturedDepth = surface_cache_depth.Load(int3(int2(auditTexel), 0)).x;
                                    bool _4274 = !isnan(capturedDepth);
                                    bool _4280;
                                    if (_4274)
                                    {
                                        _4280 = !isinf(capturedDepth);
                                    }
                                    else
                                    {
                                        _4280 = _4274;
                                    }
                                    if (_4280 && (capturedDepth >= 0.0f))
                                    {
                                        uint2 param_56 = auditTexel;
                                        float param_57 = capturedDepth;
                                        SurfaceCacheCard param_58 = queryCard;
                                        float3 delta = cardTexelToWorld(param_56, param_57, param_58) - hitPos;
                                        SurfaceCacheCard param_59 = queryCard;
                                        float3 face = scCardFaceNormal(param_59);
                                        float along = dot(delta, face);
                                        float footprint = length(queryCard.extent.xyz) / float(max(queryCard.resolution, 1u));
                                        metrics = float4(capturedDepth, along, length(delta - (face * along)), queryTol + footprint);
                                    }
                                }
                                _3037.Store4(auditCardSlot * 128 + (gi - begin) * 16 + 8816, asuint(metrics));
                            }
                            if (candidateAccepted && (zeroAttempt >= 1u))
                            {
                                float3 param_60 = hitPos;
                                SurfaceCacheCard param_61 = queryCard;
                                float param_63 = 1.0f / float(max(queryCard.resolution, 1u));
                                float param_64 = queryPad;
                                bool _4352 = worldToCardUVMarginPad(param_60, param_61, param_62, param_63, param_64);
                                float2 uv = param_62;
                                candidateAccepted = _4352;
                                if (candidateAccepted)
                                {
                                    int2 px_1 = int2(clamp(uv, 0.0f.xx, float2(float((queryCard.atlas_offset_x + queryCard.resolution) - 1u), float((queryCard.atlas_offset_y + queryCard.resolution) - 1u))));
                                    float d = surface_cache_depth.Load(int3(px_1, 0)).x;
                                    uint2 param_65 = uint2(px_1);
                                    float param_66 = d;
                                    SurfaceCacheCard param_67 = queryCard;
                                    float3 p = cardTexelToWorld(param_65, param_66, param_67);
                                    uint transport = uint(round(clamp(surface_cache_albedo.Load(int3(px_1, 0)).w, 0.0f, 1.0f) * 255.0f));
                                    bool _4401 = (transport & 128u) != 0u;
                                    bool _4408;
                                    if (_4401)
                                    {
                                        _4408 = ((transport >> 3u) & 15u) == 0u;
                                    }
                                    else
                                    {
                                        _4408 = _4401;
                                    }
                                    bool _4411 = _4408 && (!transmissiveBackface);
                                    bool _4425;
                                    if (_4411)
                                    {
                                        float3 param_68 = p;
                                        float3 param_69 = zeroA;
                                        float3 param_70 = zeroE1;
                                        float3 param_71 = zeroE2;
                                        float3 param_72 = zeroN;
                                        _4425 = zeroTrianglePoint(param_68, param_69, param_70, param_71, param_72);
                                    }
                                    else
                                    {
                                        _4425 = _4411;
                                    }
                                    candidateAccepted = _4425;
                                }
                            }
                            if (candidateAccepted)
                            {
                                if (transmissiveBackface)
                                {
                                    candidate *= backsideTransport;
                                }
                                if (transmissiveBackface)
                                {
                                    do
                                    {
                                        if (global_diag_params.x > 0.5f)
                                        {
                                            uint _4448;
                                            _4025.InterlockedAdd(32, 1u, _4448);
                                        }
                                    } while (false);
                                }
                                if (scReject == 7u)
                                {
                                    do
                                    {
                                        if (global_diag_params.x > 0.5f)
                                        {
                                            uint _4463;
                                            _4025.InterlockedAdd(28, 1u, _4463);
                                        }
                                    } while (false);
                                    if (!hintSoft)
                                    {
                                        do
                                        {
                                            if (global_diag_params.x > 0.5f)
                                            {
                                                uint _4478;
                                                _4025.InterlockedAdd(8, 1u, _4478);
                                            }
                                        } while (false);
                                        anyOrient = true;
                                        auditOrient++;
                                        continue;
                                    }
                                }
                                if (key < bestKey)
                                {
                                    bestKey = key;
                                    radiance = candidate;
                                    usedSurfaceCache = true;
                                    if (zeroAttempt != 0u)
                                    {
                                        zeroStatus = (zeroAttempt == 2u) ? 11u : 9u;
                                    }
                                }
                            }
                            else
                            {
                                if (scReject == 1u)
                                {
                                    do
                                    {
                                        if (global_diag_params.x > 0.5f)
                                        {
                                            uint _4512;
                                            _4025.InterlockedAdd(4, 1u, _4512);
                                        }
                                    } while (false);
                                    anyBounds = true;
                                    auditBounds++;
                                }
                                else
                                {
                                    if (scReject == 2u)
                                    {
                                        do
                                        {
                                            if (global_diag_params.x > 0.5f)
                                            {
                                                uint _4530;
                                                _4025.InterlockedAdd(8, 1u, _4530);
                                            }
                                        } while (false);
                                        anyOrient = true;
                                        auditOrient++;
                                    }
                                    else
                                    {
                                        if (scReject == 7u)
                                        {
                                            do
                                            {
                                                if (global_diag_params.x > 0.5f)
                                                {
                                                    uint _4548;
                                                    _4025.InterlockedAdd(28, 1u, _4548);
                                                }
                                            } while (false);
                                            anyOrient = true;
                                            auditOrient++;
                                        }
                                        else
                                        {
                                            if (scReject >= 3u)
                                            {
                                                do
                                                {
                                                    if (global_diag_params.x > 0.5f)
                                                    {
                                                        uint _4566;
                                                        _4025.InterlockedAdd(12, 1u, _4566);
                                                    }
                                                } while (false);
                                                anyDepth = true;
                                                auditDepth++;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        auditEvalCount = evalCount;
                        if (evalCount == 0u)
                        {
                            do
                            {
                                if (global_diag_params.x > 0.5f)
                                {
                                    uint _4586;
                                    _4025.InterlockedAdd(44, 1u, _4586);
                                }
                            } while (false);
                        }
                    }
                    else
                    {
                        do
                        {
                            if (global_diag_params.x > 0.5f)
                            {
                                uint _4598;
                                _4025.InterlockedAdd(44, 1u, _4598);
                            }
                        } while (false);
                    }
                    if (usedSurfaceCache)
                    {
                        scRejectReason = 0u;
                        do
                        {
                            if (global_diag_params.x > 0.5f)
                            {
                                uint _4612;
                                _4025.InterlockedAdd(16, 1u, _4612);
                            }
                        } while (false);
                        do
                        {
                            if (global_diag_params.x > 0.5f)
                            {
                                uint _4623;
                                _4025.InterlockedAdd(36, 1u, _4623);
                            }
                        } while (false);
                    }
                    else
                    {
                        if (evalCount > 0u)
                        {
                            if (anyOrient)
                            {
                                do
                                {
                                    if (global_diag_params.x > 0.5f)
                                    {
                                        uint _4642;
                                        _4025.InterlockedAdd(40, 1u, _4642);
                                    }
                                } while (false);
                                scRejectReason = 1u;
                            }
                            else
                            {
                                if (anyBounds)
                                {
                                    do
                                    {
                                        if (global_diag_params.x > 0.5f)
                                        {
                                            uint _4657;
                                            _4025.InterlockedAdd(52, 1u, _4657);
                                        }
                                    } while (false);
                                    scRejectReason = 2u;
                                }
                                else
                                {
                                    if (anyDepth)
                                    {
                                        do
                                        {
                                            if (global_diag_params.x > 0.5f)
                                            {
                                                uint _4672;
                                                _4025.InterlockedAdd(56, 1u, _4672);
                                            }
                                        } while (false);
                                        scRejectReason = 3u;
                                    }
                                    else
                                    {
                                        scRejectReason = 5u;
                                    }
                                }
                            }
                        }
                        else
                        {
                            scRejectReason = 4u;
                        }
                    }
                }
            }
            if (!usedSurfaceCache)
            {
                useWorldFallback = true;
                if (global_diag_params.x > 0.5f)
                {
                    uint _4694;
                    _4025.InterlockedAdd(((hit.x <= (global_sdf_voxel_sizes[0].x * 0.5f)) ? 12u : 15u) * 4 + 0, 1u, _4694);
                }
            }
            if (global_diag_params.w < 0.5f)
            {
                float scLum = dot(radiance, float3(0.2125999927520751953125f, 0.715200006961822509765625f, 0.072200000286102294921875f));
                radiance *= (1.0f / (1.0f + (max(scLum - global_tier_counts.y, 0.0f) * 2.0f)));
            }
            bool _4715 = any(isnan(radiance));
            bool _4722;
            if (!_4715)
            {
                _4722 = any(isinf(radiance));
            }
            else
            {
                _4722 = _4715;
            }
            if (_4722)
            {
                radiance = 0.0f.xxx;
            }
            cosTheta = max(dot(probeNormal, rayDir), 0.0f);
            statBranch = usedSurfaceCache ? 1u : 3u;
        }
        else
        {
            if (hit.w == 3.0f)
            {
                statBranch = 2u;
                float3 stopPos = origin + (rayDir * max(hit.x, 0.0f));
                bool ddgiOk = false;
                bool wrcOk = false;
                float3 param_73 = stopPos;
                float3 param_74 = rayDir;
                bool param_75;
                float3 _4753 = wrcSampleRadiance(param_73, param_74, param_75);
                wrcOk = param_75;
                float3 wrcRad = _4753;
                if (wrcOk)
                {
                    radiance = max(wrcRad, 0.0f.xxx);
                    cosTheta = max(dot(probeNormal, rayDir), 0.0f);
                    ddgiOk = true;
                }
                bool _4765 = !ddgiOk;
                bool _4771;
                if (_4765)
                {
                    _4771 = global_cache_params.w > 0.5f;
                }
                else
                {
                    _4771 = _4765;
                }
                bool _4777;
                if (_4771)
                {
                    _4777 = global_ddgi_fb[1].w > 0.5f;
                }
                else
                {
                    _4777 = _4771;
                }
                if (_4777)
                {
                    float ddgiSpan = max(max(global_ddgi_fb[1].x, global_ddgi_fb[1].y), global_ddgi_fb[1].z) * global_ddgi_fb[0].w;
                    float cExtent = max(ddgiSpan * 2.0f, 1.0f);
                    float3 cOrg = global_ddgi_fb[0].xyz - (cExtent * 0.25f).xxx;
                    float cSpacing = cExtent / 32.0f;
                    float3 cgp = (stopPos - cOrg) / cSpacing.xxx;
                    bool _4816 = all(bool3(cgp.x >= 0.0f.xxx.x, cgp.y >= 0.0f.xxx.y, cgp.z >= 0.0f.xxx.z));
                    bool _4823;
                    if (_4816)
                    {
                        _4823 = all(bool3(cgp.x < 32.0f.xxx.x, cgp.y < 32.0f.xxx.y, cgp.z < 32.0f.xxx.z));
                    }
                    else
                    {
                        _4823 = _4816;
                    }
                    if (_4823)
                    {
                        int3 ct = clamp(int3(floor(cgp)), int3(0, 0, 0), int3(31, 31, 31));
                        float4 cL0 = radianceCascadeL0.Load(int4(ct, 0));
                        float3 cL1x = radianceCascadeL1x.Load(int4(ct, 0)).xyz;
                        float3 cL1y = radianceCascadeL1y.Load(int4(ct, 0)).xyz;
                        float3 cL1z = radianceCascadeL1z.Load(int4(ct, 0)).xyz;
                        bool _4860 = cL0.w > 0.5f;
                        bool _4867;
                        if (_4860)
                        {
                            _4867 = any(bool3(cL0.xyz.x > 0.0f.xxx.x, cL0.xyz.y > 0.0f.xxx.y, cL0.xyz.z > 0.0f.xxx.z));
                        }
                        else
                        {
                            _4867 = _4860;
                        }
                        if (_4867)
                        {
                            float3 irr = (((cL0.xyz * 0.2820949852466583251953125f) - ((cL1x * 0.48860299587249755859375f) * rayDir.y)) + ((cL1y * 0.48860299587249755859375f) * rayDir.z)) - ((cL1z * 0.48860299587249755859375f) * rayDir.x);
                            bool _4894 = any(isnan(irr));
                            bool _4901;
                            if (!_4894)
                            {
                                _4901 = any(isinf(irr));
                            }
                            else
                            {
                                _4901 = _4894;
                            }
                            if (_4901)
                            {
                                irr = 0.0f.xxx;
                            }
                            radiance = min(max(irr, 0.0f.xxx), 64.0f.xxx);
                            cosTheta = max(dot(probeNormal, rayDir), 0.0f);
                            ddgiOk = true;
                        }
                    }
                }
                bool _4912 = !ddgiOk;
                bool _4918;
                if (_4912)
                {
                    _4918 = global_ddgi_fb[1].w > 0.5f;
                }
                else
                {
                    _4918 = _4912;
                }
                if (_4918)
                {
                    float3 org = global_ddgi_fb[0].xyz;
                    float spacing = max(global_ddgi_fb[0].w, 0.00999999977648258209228515625f);
                    int3 counts = int3(global_ddgi_fb[1].xyz);
                    float3 gp_1 = (stopPos - org) / spacing.xxx;
                    float3 gridMax = float3(counts - int3(1, 1, 1));
                    bool _4947 = all(bool3(gp_1.x >= 0.0f.xxx.x, gp_1.y >= 0.0f.xxx.y, gp_1.z >= 0.0f.xxx.z));
                    bool _4954;
                    if (_4947)
                    {
                        _4954 = all(bool3(gp_1.x <= gridMax.x, gp_1.y <= gridMax.y, gp_1.z <= gridMax.z));
                    }
                    else
                    {
                        _4954 = _4947;
                    }
                    if (_4954)
                    {
                        float3 f = clamp(frac(gp_1), 0.0f.xxx, 1.0f.xxx);
                        int3 b0 = clamp(int3(floor(gp_1)), int3(0, 0, 0), counts - int3(1, 1, 1));
                        bool _4974 = f.x >= f.y;
                        bool _4982;
                        if (_4974)
                        {
                            _4982 = f.x >= f.z;
                        }
                        else
                        {
                            _4982 = _4974;
                        }
                        int _4983;
                        if (_4982)
                        {
                            _4983 = 0;
                        }
                        else
                        {
                            _4983 = (f.y >= f.z) ? 1 : 2;
                        }
                        int ax = _4983;
                        int ay;
                        if (ax == 0)
                        {
                            ay = (f.y >= f.z) ? 1 : 2;
                        }
                        else
                        {
                            if (ax == 1)
                            {
                                ay = (f.x >= f.z) ? 0 : 2;
                            }
                            else
                            {
                                ay = (f.x >= f.y) ? 0 : 1;
                            }
                        }
                        int az = (3 - ax) - ay;
                        float fa = f[ax];
                        float fb = f[ay];
                        float fc = f[az];
                        int3 c0 = b0;
                        int3 _5045 = ax.xxx;
                        int3 c1 = min((b0 + int3(bool3(_5045.x == int3(0, 1, 2).x, _5045.y == int3(0, 1, 2).y, _5045.z == int3(0, 1, 2).z))), (counts - int3(1, 1, 1)));
                        int3 _5056 = ay.xxx;
                        int3 c2 = min((c1 + int3(bool3(_5056.x == int3(0, 1, 2).x, _5056.y == int3(0, 1, 2).y, _5056.z == int3(0, 1, 2).z))), (counts - int3(1, 1, 1)));
                        int3 _5066 = az.xxx;
                        int3 c3 = min((c2 + int3(bool3(_5066.x == int3(0, 1, 2).x, _5066.y == int3(0, 1, 2).y, _5066.z == int3(0, 1, 2).z))), (counts - int3(1, 1, 1)));
                        float w0 = 1.0f - fa;
                        float w1 = fa - fb;
                        float w2 = fb - fc;
                        float w3 = fc;
                        int3 _5093[4] = { c0, c1, c2, c3 };
                        int3 cn[4] = _5093;
                        float _5101[4] = { w0, w1, w2, w3 };
                        float wn[4] = _5101;
                        float3 acc = 0.0f.xxx;
                        float wsum = 0.0f;
                        for (int i = 0; i < 4; i++)
                        {
                            if (wn[i] <= 0.0f)
                            {
                                continue;
                            }
                            uint pidx = uint(cn[i].x) + (uint(counts.x) * (uint(cn[i].y) + (uint(counts.y) * uint(cn[i].z))));
                            float3 sh0 = asfloat(ddgiIrr.Load4(((pidx * 9u) + 0u) * 16 + 0)).xyz;
                            float3 sh1 = asfloat(ddgiIrr.Load4(((pidx * 9u) + 1u) * 16 + 0)).xyz;
                            float3 sh2 = asfloat(ddgiIrr.Load4(((pidx * 9u) + 2u) * 16 + 0)).xyz;
                            float3 sh3 = asfloat(ddgiIrr.Load4(((pidx * 9u) + 3u) * 16 + 0)).xyz;
                            float3 irr_1 = (((sh0 * 0.2820949852466583251953125f) - ((sh1 * 0.48860299587249755859375f) * rayDir.y)) + ((sh2 * 0.48860299587249755859375f) * rayDir.z)) - ((sh3 * 0.48860299587249755859375f) * rayDir.x);
                            acc += (max(irr_1, 0.0f.xxx) * wn[i]);
                            wsum += wn[i];
                        }
                        if (wsum > 0.0f)
                        {
                            radiance = acc / wsum.xxx;
                            bool _5220 = any(isnan(radiance));
                            bool _5227;
                            if (!_5220)
                            {
                                _5227 = any(isinf(radiance));
                            }
                            else
                            {
                                _5227 = _5220;
                            }
                            if (_5227)
                            {
                                radiance = 0.0f.xxx;
                            }
                            radiance = min(radiance, 64.0f.xxx);
                            cosTheta = max(dot(probeNormal, rayDir), 0.0f);
                            ddgiOk = true;
                        }
                    }
                }
                if (!ddgiOk)
                {
                    float skyWeight = max(dot(probeNormal, rayDir), 0.0f);
                    if (skyWeight > 0.0f)
                    {
                        float3 param_76 = rayDir;
                        radiance = EvaluateSkyBase(param_76) * global_sky_params.xyz;
                        cosTheta = skyWeight;
                    }
                    else
                    {
                        bool servedF1a = false;
                        bool _5262 = global_sky_params.w > 0.0f;
                        bool _5268;
                        if (_5262)
                        {
                            _5268 = global_ddgi_fb[1].w > 0.5f;
                        }
                        else
                        {
                            _5268 = _5262;
                        }
                        bool _5274;
                        if (_5268)
                        {
                            _5274 = global_cache_params.w > 0.5f;
                        }
                        else
                        {
                            _5274 = _5268;
                        }
                        if (_5274)
                        {
                            float ddgiSpanF = max(max(global_ddgi_fb[1].x, global_ddgi_fb[1].y), global_ddgi_fb[1].z) * global_ddgi_fb[0].w;
                            float cExtentF = max(ddgiSpanF * 2.0f, 1.0f);
                            float3 cOrgF = global_ddgi_fb[0].xyz - (cExtentF * 0.25f).xxx;
                            float3 cgpF = (probePos - cOrgF) / (cExtentF / 32.0f).xxx;
                            bool _5311 = all(bool3(cgpF.x >= 0.0f.xxx.x, cgpF.y >= 0.0f.xxx.y, cgpF.z >= 0.0f.xxx.z));
                            bool _5317;
                            if (_5311)
                            {
                                _5317 = all(bool3(cgpF.x < 32.0f.xxx.x, cgpF.y < 32.0f.xxx.y, cgpF.z < 32.0f.xxx.z));
                            }
                            else
                            {
                                _5317 = _5311;
                            }
                            if (_5317)
                            {
                                int3 ctF = clamp(int3(floor(cgpF)), int3(0, 0, 0), int3(31, 31, 31));
                                float4 cL0F = radianceCascadeL0.Load(int4(ctF, 0));
                                bool _5331 = cL0F.w > 0.5f;
                                bool _5338;
                                if (_5331)
                                {
                                    _5338 = any(bool3(cL0F.xyz.x > 0.0f.xxx.x, cL0F.xyz.y > 0.0f.xxx.y, cL0F.xyz.z > 0.0f.xxx.z));
                                }
                                else
                                {
                                    _5338 = _5331;
                                }
                                if (_5338)
                                {
                                    float3 fb_1 = cL0F.xyz * 0.2820949852466583251953125f;
                                    bool _5347 = any(isnan(fb_1));
                                    bool _5354;
                                    if (!_5347)
                                    {
                                        _5354 = any(isinf(fb_1));
                                    }
                                    else
                                    {
                                        _5354 = _5347;
                                    }
                                    if (_5354)
                                    {
                                        fb_1 = 0.0f.xxx;
                                    }
                                    float3 param_77 = rayDir;
                                    float3 cap = (EvaluateSkyBase(param_77) * global_sky_params.xyz) * global_sky_params.w;
                                    radiance = min(fb_1, cap);
                                    cosTheta = max(dot(probeNormal, rayDir), 0.0f);
                                    servedF1a = true;
                                }
                            }
                        }
                        do
                        {
                            if (global_diag_params.x > 0.5f)
                            {
                                uint _5387;
                                _4025.InterlockedAdd((servedF1a ? 6u : 5u) * 4 + 0, 1u, _5387);
                            }
                        } while (false);
                    }
                }
            }
        }
    }
    bool _5407;
    if (!useWorldFallback)
    {
        bool _5394 = hit.w != 1.0f;
        bool _5400;
        if (_5394)
        {
            _5400 = hit.w != 2.0f;
        }
        else
        {
            _5400 = _5394;
        }
        bool _5406;
        if (_5400)
        {
            _5406 = hit.w != 3.0f;
        }
        else
        {
            _5406 = _5400;
        }
        _5407 = _5406;
    }
    else
    {
        _5407 = useWorldFallback;
    }
    if (_5407)
    {
        bool ddgiOk_1 = false;
        if (global_ddgi_fb[1].w > 0.5f)
        {
            float3 org_1 = global_ddgi_fb[0].xyz;
            float spacing_1 = max(global_ddgi_fb[0].w, 0.00999999977648258209228515625f);
            int3 counts_1 = int3(global_ddgi_fb[1].xyz);
            float3 gp_2 = (probePos - org_1) / spacing_1.xxx;
            float3 gridMax_1 = float3(counts_1 - int3(1, 1, 1));
            bool _5442 = all(bool3(gp_2.x >= 0.0f.xxx.x, gp_2.y >= 0.0f.xxx.y, gp_2.z >= 0.0f.xxx.z));
            bool _5449;
            if (_5442)
            {
                _5449 = all(bool3(gp_2.x <= gridMax_1.x, gp_2.y <= gridMax_1.y, gp_2.z <= gridMax_1.z));
            }
            else
            {
                _5449 = _5442;
            }
            if (_5449)
            {
                int3 b0_1 = clamp(int3(floor(gp_2)), int3(0, 0, 0), counts_1 - int3(1, 1, 1));
                int3 b1 = min((b0_1 + int3(1, 1, 1)), (counts_1 - int3(1, 1, 1)));
                float3 fr = clamp(frac(gp_2), 0.0f.xxx, 1.0f.xxx);
                float3 acc_1 = 0.0f.xxx;
                float wsum_1 = 0.0f;
                float unoccludedWsum = 0.0f;
                float shDx = rayDir.x;
                float shDy = rayDir.y;
                float shDz = rayDir.z;
                float shB1 = (-0.48860299587249755859375f) * shDy;
                float shB2 = 0.48860299587249755859375f * shDz;
                float shB3 = (-0.48860299587249755859375f) * shDx;
                float shB4 = (1.09254801273345947265625f * shDy) * shDx;
                float shB5 = ((-1.09254801273345947265625f) * shDy) * shDz;
                float shB6 = 0.3153919875621795654296875f * (((3.0f * shDz) * shDz) - 1.0f);
                float shB7 = ((-1.09254801273345947265625f) * shDx) * shDz;
                float shB8 = 0.546274006366729736328125f * ((shDx * shDx) - (shDy * shDy));
                float3 _5700;
                float3 _5704;
                float3 _5721;
                float3 _5750;
                float _5816;
                float visibility;
                float _5878;
                float _5883;
                float _5911;
                for (int z = 0; z < 2; z++)
                {
                    for (int y = 0; y < 2; y++)
                    {
                        for (int x = 0; x < 2; x++)
                        {
                            float tw = (lerp(1.0f - fr.x, fr.x, float(x)) * lerp(1.0f - fr.y, fr.y, float(y))) * lerp(1.0f - fr.z, fr.z, float(z));
                            if (tw <= 0.0f)
                            {
                                continue;
                            }
                            int3 pc = int3(lerp(float3(b0_1), float3(b1), float3(int3(x, y, z))));
                            uint pidx_1 = uint(pc.x) + (uint(counts_1.x) * (uint(pc.y) + (uint(counts_1.y) * uint(pc.z))));
                            float3 toProbe = normalize((org_1 + (float3(pc) * spacing_1)) - probePos);
                            float dirW = 0.25f + (0.75f * clamp((dot(toProbe, rayDir) * 0.5f) + 0.5f, 0.0f, 1.0f));
                            float w = tw * dirW;
                            unoccludedWsum += w;
                            if ((global_hint_params.w > 0.5f) || measuredVisibility)
                            {
                                bool _5672;
                                if (measuredVisibility)
                                {
                                    uint _5654;
                                    ddgiOrigins.GetDimensions(_5654);
                                    _5654 = (_5654 - 0) / 16;
                                    bool _5657 = pidx_1 >= uint(int(_5654));
                                    bool _5671;
                                    if (!_5657)
                                    {
                                        uint _5666;
                                        ddgiDepth.GetDimensions(_5666);
                                        _5666 = (_5666 - 0) / 4;
                                        _5671 = pidx_1 >= (uint(int(_5666)) / 128u);
                                    }
                                    else
                                    {
                                        _5671 = _5657;
                                    }
                                    _5672 = _5671;
                                }
                                else
                                {
                                    _5672 = measuredVisibility;
                                }
                                if (_5672)
                                {
                                    continue;
                                }
                                float4 relocated = asfloat(ddgiOrigins.Load4(pidx_1 * 16 + 0));
                                bool _5683 = relocated.w > 0.25f;
                                bool _5690;
                                if (_5683)
                                {
                                    _5690 = !any(isnan(relocated));
                                }
                                else
                                {
                                    _5690 = _5683;
                                }
                                bool _5697;
                                if (_5690)
                                {
                                    _5697 = !any(isinf(relocated));
                                }
                                else
                                {
                                    _5697 = _5690;
                                }
                                bool measuredOrigin = _5697;
                                if (measuredVisibility)
                                {
                                    if (measuredOrigin)
                                    {
                                        _5704 = relocated.xyz;
                                    }
                                    else
                                    {
                                        _5704 = org_1 + (float3(pc) * spacing_1);
                                    }
                                    _5700 = _5704;
                                }
                                else
                                {
                                    if (relocated.w > 0.0f)
                                    {
                                        _5721 = relocated.xyz;
                                    }
                                    else
                                    {
                                        _5721 = org_1 + (float3(pc) * spacing_1);
                                    }
                                    _5700 = _5721;
                                }
                                float3 anchor = _5700;
                                float3 delta_1 = probePos - anchor;
                                float distanceToProbe = length(delta_1);
                                bool _5749;
                                if (measuredVisibility)
                                {
                                    _5749 = !(distanceToProbe > 9.9999997473787516355514526367188e-05f);
                                }
                                else
                                {
                                    _5749 = measuredVisibility;
                                }
                                if (_5749)
                                {
                                    _5750 = probeNormal;
                                }
                                else
                                {
                                    _5750 = delta_1 / max(distanceToProbe, 9.9999997473787516355514526367188e-05f).xxx;
                                }
                                float3 direction = _5750;
                                float2 oct = direction.xy / max(dot(abs(direction), 1.0f.xxx), 9.9999997473787516355514526367188e-05f).xx;
                                if (direction.z < 0.0f)
                                {
                                    bool2 _5782 = bool2(oct.x >= 0.0f.xx.x, oct.y >= 0.0f.xx.y);
                                    oct = (1.0f.xx - abs(oct.yx)) * float2(_5782.x ? 1.0f.xx.x : (-1.0f).xx.x, _5782.y ? 1.0f.xx.y : (-1.0f).xx.y);
                                }
                                uint2 texel = uint2(clamp(((oct * 0.5f) + 0.5f.xx) * 8.0f, 0.0f.xx, 7.0f.xx));
                                uint depthIndex = ((pidx_1 * 128u) + (texel.y * 8u)) + texel.x;
                                float mean = asfloat(ddgiDepth.Load(depthIndex * 4 + 0));
                                float storedVariance = asfloat(ddgiDepth.Load((depthIndex + 64u) * 4 + 0));
                                if (measuredVisibility)
                                {
                                    _5816 = storedVariance;
                                }
                                else
                                {
                                    _5816 = max(storedVariance, 9.9999997473787516355514526367188e-05f);
                                }
                                float variance = _5816;
                                float beyond = max(distanceToProbe - mean, 0.0f);
                                if (measuredVisibility)
                                {
                                    bool _5839;
                                    if (measuredOrigin)
                                    {
                                        _5839 = !isnan(distanceToProbe);
                                    }
                                    else
                                    {
                                        _5839 = measuredOrigin;
                                    }
                                    bool _5845;
                                    if (_5839)
                                    {
                                        _5845 = !isinf(distanceToProbe);
                                    }
                                    else
                                    {
                                        _5845 = _5839;
                                    }
                                    bool _5851;
                                    if (_5845)
                                    {
                                        _5851 = !isnan(mean);
                                    }
                                    else
                                    {
                                        _5851 = _5845;
                                    }
                                    bool _5857;
                                    if (_5851)
                                    {
                                        _5857 = !isinf(mean);
                                    }
                                    else
                                    {
                                        _5857 = _5851;
                                    }
                                    bool _5860 = _5857 && (mean >= 0.0f);
                                    bool _5866;
                                    if (_5860)
                                    {
                                        _5866 = !isnan(variance);
                                    }
                                    else
                                    {
                                        _5866 = _5860;
                                    }
                                    bool _5872;
                                    if (_5866)
                                    {
                                        _5872 = !isinf(variance);
                                    }
                                    else
                                    {
                                        _5872 = _5866;
                                    }
                                    bool known = _5872 && (variance >= 0.0f);
                                    if (known)
                                    {
                                        if (beyond == 0.0f)
                                        {
                                            _5883 = 1.0f;
                                        }
                                        else
                                        {
                                            _5883 = variance / (variance + (beyond * beyond));
                                        }
                                        _5878 = _5883;
                                    }
                                    else
                                    {
                                        _5878 = 0.0f;
                                    }
                                    visibility = _5878;
                                }
                                else
                                {
                                    visibility = clamp((2.0f * variance) / (variance + (beyond * beyond)), 0.20000000298023223876953125f, 1.0f);
                                }
                                if (relocated.w > 0.75f)
                                {
                                    _5911 = 1.0f;
                                }
                                else
                                {
                                    _5911 = (relocated.w > 0.0f) ? 0.5f : 0.0f;
                                }
                                visibility *= _5911;
                                if (auditCardSlot != 4294967295u)
                                {
                                    uint ordinal = uint(((z * 4) + (y * 2)) + x);
                                    _3037.Store4(auditCardSlot * 384 + ordinal * 48 + 13808, asuint(float4(anchor, relocated.w)));
                                    _3037.Store4(auditCardSlot * 384 + ordinal * 48 + 13824, asuint(float4(distanceToProbe, mean, variance, float(pidx_1))));
                                    _3037.Store4(auditCardSlot * 384 + ordinal * 48 + 13840, asuint(float4(w, visibility, 0.0f, float((texel.y * 8u) + texel.x))));
                                }
                                w *= visibility;
                            }
                            if ((w <= 0.0f) && (auditCardSlot == 4294967295u))
                            {
                                continue;
                            }
                            float3 irr_2 = ((((((((asfloat(ddgiIrr.Load4(((pidx_1 * 9u) + 0u) * 16 + 0)).xyz * 0.2820949852466583251953125f) + (asfloat(ddgiIrr.Load4(((pidx_1 * 9u) + 1u) * 16 + 0)).xyz * shB1)) + (asfloat(ddgiIrr.Load4(((pidx_1 * 9u) + 2u) * 16 + 0)).xyz * shB2)) + (asfloat(ddgiIrr.Load4(((pidx_1 * 9u) + 3u) * 16 + 0)).xyz * shB3)) + (asfloat(ddgiIrr.Load4(((pidx_1 * 9u) + 4u) * 16 + 0)).xyz * shB4)) + (asfloat(ddgiIrr.Load4(((pidx_1 * 9u) + 5u) * 16 + 0)).xyz * shB5)) + (asfloat(ddgiIrr.Load4(((pidx_1 * 9u) + 6u) * 16 + 0)).xyz * shB6)) + (asfloat(ddgiIrr.Load4(((pidx_1 * 9u) + 7u) * 16 + 0)).xyz * shB7)) + (asfloat(ddgiIrr.Load4(((pidx_1 * 9u) + 8u) * 16 + 0)).xyz * shB8);
                            bool _6071;
                            if (measuredVisibility)
                            {
                                bool _6063 = any(isnan(irr_2));
                                bool _6070;
                                if (!_6063)
                                {
                                    _6070 = any(isinf(irr_2));
                                }
                                else
                                {
                                    _6070 = _6063;
                                }
                                _6071 = _6070;
                            }
                            else
                            {
                                _6071 = measuredVisibility;
                            }
                            if (_6071)
                            {
                                continue;
                            }
                            if ((global_hint_params.w > 0.5f) && (auditCardSlot != 4294967295u))
                            {
                                _3037.Store(auditCardSlot * 384 + uint(((z * 4) + (y * 2)) + x) * 48 + 13848, asuint(dot(max(irr_2, 0.0f.xxx), float3(0.2125999927520751953125f, 0.715200006961822509765625f, 0.072200000286102294921875f))));
                            }
                            acc_1 += (max(irr_2, 0.0f.xxx) * w);
                            wsum_1 += w;
                        }
                    }
                }
                bool _6117;
                if (measuredVisibility)
                {
                    _6117 = !(wsum_1 > 0.0f);
                }
                else
                {
                    _6117 = measuredVisibility;
                }
                if (_6117)
                {
                    probeRadiance.Store4(global_id * 16 + 0, asuint(0.0f.xxxx));
                    return;
                }
                bool _6124 = wsum_1 > 0.0f;
                bool _6131;
                if (!_6124)
                {
                    _6131 = global_hint_params.w > 0.5f;
                }
                else
                {
                    _6131 = _6124;
                }
                if (_6131)
                {
                    radiance = acc_1 / max(wsum_1, 9.9999997473787516355514526367188e-05f).xxx;
                    if ((global_hint_params.w > 1.5f) || measuredVisibility)
                    {
                        radiance *= clamp(wsum_1 / max(unoccludedWsum, 9.9999997473787516355514526367188e-05f), 0.0f, 1.0f);
                    }
                    bool _6155 = any(isnan(radiance));
                    bool _6162;
                    if (!_6155)
                    {
                        _6162 = any(isinf(radiance));
                    }
                    else
                    {
                        _6162 = _6155;
                    }
                    if (_6162)
                    {
                        radiance = 0.0f.xxx;
                    }
                    radiance = min(radiance, 64.0f.xxx);
                    cosTheta = max(dot(probeNormal, rayDir), 0.0f);
                    ddgiOk_1 = true;
                }
            }
        }
        if ((!ddgiOk_1) && measuredVisibility)
        {
            probeRadiance.Store4(global_id * 16 + 0, asuint(0.0f.xxxx));
            return;
        }
        if (!ddgiOk_1)
        {
            float skyWeight_1 = max(dot(probeNormal, rayDir), 0.0f);
            if (skyWeight_1 > 0.0f)
            {
                float3 param_78 = rayDir;
                radiance = EvaluateSkyBase(param_78) * global_sky_params.xyz;
                cosTheta = skyWeight_1;
            }
            else
            {
                bool servedF1a_1 = false;
                bool _6205 = global_sky_params.w > 0.0f;
                bool _6211;
                if (_6205)
                {
                    _6211 = global_ddgi_fb[1].w > 0.5f;
                }
                else
                {
                    _6211 = _6205;
                }
                bool _6217;
                if (_6211)
                {
                    _6217 = global_cache_params.w > 0.5f;
                }
                else
                {
                    _6217 = _6211;
                }
                if (_6217)
                {
                    float ddgiSpanF_1 = max(max(global_ddgi_fb[1].x, global_ddgi_fb[1].y), global_ddgi_fb[1].z) * global_ddgi_fb[0].w;
                    float cExtentF_1 = max(ddgiSpanF_1 * 2.0f, 1.0f);
                    float3 cOrgF_1 = global_ddgi_fb[0].xyz - (cExtentF_1 * 0.25f).xxx;
                    float3 cgpF_1 = (probePos - cOrgF_1) / (cExtentF_1 / 32.0f).xxx;
                    bool _6254 = all(bool3(cgpF_1.x >= 0.0f.xxx.x, cgpF_1.y >= 0.0f.xxx.y, cgpF_1.z >= 0.0f.xxx.z));
                    bool _6260;
                    if (_6254)
                    {
                        _6260 = all(bool3(cgpF_1.x < 32.0f.xxx.x, cgpF_1.y < 32.0f.xxx.y, cgpF_1.z < 32.0f.xxx.z));
                    }
                    else
                    {
                        _6260 = _6254;
                    }
                    if (_6260)
                    {
                        int3 ctF_1 = clamp(int3(floor(cgpF_1)), int3(0, 0, 0), int3(31, 31, 31));
                        float4 cL0F_1 = radianceCascadeL0.Load(int4(ctF_1, 0));
                        bool _6274 = cL0F_1.w > 0.5f;
                        bool _6281;
                        if (_6274)
                        {
                            _6281 = any(bool3(cL0F_1.xyz.x > 0.0f.xxx.x, cL0F_1.xyz.y > 0.0f.xxx.y, cL0F_1.xyz.z > 0.0f.xxx.z));
                        }
                        else
                        {
                            _6281 = _6274;
                        }
                        if (_6281)
                        {
                            float3 fb_2 = cL0F_1.xyz * 0.2820949852466583251953125f;
                            bool _6290 = any(isnan(fb_2));
                            bool _6297;
                            if (!_6290)
                            {
                                _6297 = any(isinf(fb_2));
                            }
                            else
                            {
                                _6297 = _6290;
                            }
                            if (_6297)
                            {
                                fb_2 = 0.0f.xxx;
                            }
                            float3 param_79 = rayDir;
                            float3 cap_1 = (EvaluateSkyBase(param_79) * global_sky_params.xyz) * global_sky_params.w;
                            radiance = min(fb_2, cap_1);
                            cosTheta = max(dot(probeNormal, rayDir), 0.0f);
                            servedF1a_1 = true;
                        }
                    }
                }
                do
                {
                    if (global_diag_params.x > 0.5f)
                    {
                        uint _6330;
                        _4025.InterlockedAdd((servedF1a_1 ? 6u : 5u) * 4 + 0, 1u, _6330);
                    }
                } while (false);
            }
        }
        uint param_80 = probeIdx;
        uint param_81 = ddgiOk_1 ? 4u : 5u;
        float3 param_82 = radiance;
        float param_83 = cosTheta;
        spgiStatRecord(param_80, param_81, param_82, param_83);
        if (hit.w == 2.0f)
        {
            uint param_84 = probeIdx;
            uint param_85 = 6u;
            float3 param_86 = radiance;
            float param_87 = hit.x;
            spgiStatRecord(param_84, param_85, param_86, param_87);
        }
    }
    if (auditCardSlot != 4294967295u)
    {
        uint slot = auditCardSlot;
        _3037.Store4(slot * 64 + 1904, asuint(float4(origin + (rayDir * max(hit.x, 0.0f)), hit.x)));
        _3037.Store4(slot * 64 + 1920, asuint(float4(probePos, float(probeIdx))));
        float _6389;
        if (hit.w == 2.0f)
        {
            _6389 = float(scRejectReason);
        }
        else
        {
            float _6398;
            if (hit.w == 1.0f)
            {
                _6398 = -1.0f;
            }
            else
            {
                _6398 = (hit.w == 3.0f) ? (-3.0f) : (-4.0f);
            }
            _6389 = _6398;
        }
        float reason = _6389;
        _3037.Store4(slot * 64 + 1936, asuint(float4(rayDir, reason)));
        float _6428;
        if (hit.w == 2.0f)
        {
            _6428 = hit.z;
        }
        else
        {
            _6428 = -1.0f;
        }
        _3037.Store4(slot * 64 + 1952, asuint(float4(float(auditEvalCount), float(auditBounds), float(auditOrient), _6428)));
    }
    bool geoHit = statBranch <= 1u;
    uint param_88 = probeIdx;
    uint param_89 = statBranch;
    float3 param_90 = radiance;
    float param_91 = cosTheta;
    spgiStatRecord(param_88, param_89, param_90, param_91);
    bool _6452 = global_diag_params.x > 3.5f;
    bool _6459;
    if (_6452)
    {
        _6459 = global_diag_params.x < 4.5f;
    }
    else
    {
        _6459 = _6452;
    }
    if (_6459)
    {
        if (statBranch <= 1u)
        {
            radiance = 0.0f.xxx;
        }
    }
    else
    {
        bool _6469 = global_diag_params.x > 4.5f;
        bool _6475;
        if (_6469)
        {
            _6475 = global_diag_params.x < 5.5f;
        }
        else
        {
            _6475 = _6469;
        }
        if (_6475)
        {
            if (statBranch >= 2u)
            {
                radiance = 0.0f.xxx;
            }
        }
    }
    if (global_diag_params.x > 0.5f)
    {
        float4 clip = mul(float4(probePos, 1.0f), global_view_projection);
        if (clip.w > 0.0f)
        {
            float2 uv_1 = float2(((clip.x / clip.w) * 0.5f) + 0.5f, 0.5f - ((clip.y / clip.w) * 0.5f));
            uint category = (statBranch <= 1u) ? 2u : 3u;
            bool _6528;
            if (useWorldFallback)
            {
                _6528 = hit.w == 2.0f;
            }
            else
            {
                _6528 = useWorldFallback;
            }
            if (_6528)
            {
                category = (hit.x <= (global_sdf_voxel_sizes[0].x * 0.5f)) ? 0u : 1u;
            }
            float lum = clamp(dot(radiance, float3(0.2125999927520751953125f, 0.715200006961822509765625f, 0.072200000286102294921875f)), 0.0f, 64.0f);
            for (uint r = 0u; r < 6u; r++)
            {
                bool _6580 = all(bool2(uv_1.x >= _6572[r].xy.x, uv_1.y >= _6572[r].xy.y));
                bool _6591;
                if (_6580)
                {
                    _6591 = all(bool2(uv_1.x < _6572[r].zw.x, uv_1.y < _6572[r].zw.y));
                }
                else
                {
                    _6591 = _6580;
                }
                if (_6591)
                {
                    uint _6597;
                    _3037.InterlockedAdd(r * 64 + category * 16 + 13424, 1u, _6597);
                    uint _6604;
                    _3037.InterlockedAdd(r * 64 + category * 16 + 13428, uint(lum * 64.0f), _6604);
                    uint _6614;
                    _3037.InterlockedAdd(r * 64 + category * 16 + 13432, uint((lum * max(cosTheta, 0.0f)) * 64.0f), _6614);
                    uint _6623;
                    _3037.InterlockedAdd(r * 64 + category * 16 + 13436, uint(clamp(cosTheta, 0.0f, 1.0f) * 256.0f), _6623);
                }
            }
        }
    }
    float _6629;
    if (geoHit)
    {
        _6629 = cosTheta * invNq;
    }
    else
    {
        _6629 = (-cosTheta) * invNq;
    }
    probeRadiance.Store4(global_id * 16 + 0, asuint(float4(radiance, _6629)));
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

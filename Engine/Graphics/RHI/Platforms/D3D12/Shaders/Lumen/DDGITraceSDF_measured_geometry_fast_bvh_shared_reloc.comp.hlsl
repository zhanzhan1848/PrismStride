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

static const uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);

static const float3 _2870[14] = { float3(1.0f, 0.0f, 0.0f), float3(-1.0f, 0.0f, 0.0f), float3(0.0f, 1.0f, 0.0f), float3(0.0f, -1.0f, 0.0f), float3(0.0f, 0.0f, 1.0f), float3(0.0f, 0.0f, -1.0f), 0.57735025882720947265625f.xxx, float3(-0.57735025882720947265625f, 0.57735025882720947265625f, 0.57735025882720947265625f), float3(0.57735025882720947265625f, -0.57735025882720947265625f, 0.57735025882720947265625f), float3(-0.57735025882720947265625f, -0.57735025882720947265625f, 0.57735025882720947265625f), float3(0.57735025882720947265625f, 0.57735025882720947265625f, -0.57735025882720947265625f), float3(-0.57735025882720947265625f, 0.57735025882720947265625f, -0.57735025882720947265625f), float3(0.57735025882720947265625f, -0.57735025882720947265625f, -0.57735025882720947265625f), (-0.57735025882720947265625f).xxx };

ByteAddressBuffer geometryTop : register(t13, space0);
ByteAddressBuffer geometryBottom : register(t14, space0);
ByteAddressBuffer geometryTriangles : register(t15, space0);
ByteAddressBuffer geometryInstances : register(t16, space0);
cbuffer DDGIVolumeData : register(b3, space0)
{
    float4 volume_ProbeOrigin : packoffset(c0);
    float volume_ProbeSpacing : packoffset(c1);
    float volume_pad_before_counts_0 : packoffset(c1.y);
    float volume_pad_before_counts_1 : packoffset(c1.z);
    float volume_pad_before_counts_2 : packoffset(c1.w);
    uint4 volume_ProbeCounts : packoffset(c2);
    uint volume_RaysPerProbe : packoffset(c3);
    uint volume_ProbeCountTotal : packoffset(c3.y);
    float volume_IrradianceBlurSigma : packoffset(c3.z);
    float volume_DepthBlurSigma : packoffset(c3.w);
    float volume_DeltaTime : packoffset(c4);
    uint volume_FrameIndex : packoffset(c4.y);
    float volume_RayMaxDistance : packoffset(c4.z);
    float volume_ProbeHysteresis : packoffset(c4.w);
    float volume_TemporalAlpha : packoffset(c5);
    uint volume_ProbeUpdateCount : packoffset(c5.y);
    uint volume_SCLookupCount : packoffset(c5.z);
    uint volume_SCAtlasSize : packoffset(c5.w);
    int volume_ProbeRelocationShiftX : packoffset(c6);
    int volume_ProbeRelocationShiftY : packoffset(c6.y);
    int volume_ProbeRelocationShiftZ : packoffset(c6.z);
    int volume_RaySampleMode : packoffset(c6.w);
    float4 volume_SdfOrigins[3] : packoffset(c7);
    float4 volume_SdfVoxelSizes[3] : packoffset(c10);
    float4 volume_SdfExtents[3] : packoffset(c13);
    uint4 volume_SdfResolutionsAndCount : packoffset(c16);
    float4 volume_LightDirection : packoffset(c17);
    float4 volume_LightColor : packoffset(c18);
    float4 volume_SkyColor : packoffset(c19);
    float4 volume_Albedo : packoffset(c20);
};

cbuffer DetailSDFTable : register(b11, space0)
{
    float4 dtable_header : packoffset(c0);
    row_major float4x4 dtable_inv_world[4] : packoffset(c1);
    float4 dtable_normal_matrix[4][3] : packoffset(c17);
    float4 dtable_bounds_min[4] : packoffset(c29);
    float4 dtable_bounds_max[4] : packoffset(c33);
    float4 dtable_params[4] : packoffset(c37);
};

ByteAddressBuffer pul : register(t5, space0);
RWByteAddressBuffer robuf : register(u12, space0);
RWByteAddressBuffer hn : register(u6, space0);
RWByteAddressBuffer hd : register(u4, space0);
Texture3D<float4> sdf_cascade_0 : register(t0, space0);
Texture3D<float4> sdf_cascade_1 : register(t1, space0);
Texture3D<float4> sdf_cascade_2 : register(t2, space0);
Texture3D<float4> detail_sdf_0 : register(t7, space0);
Texture3D<float4> detail_sdf_1 : register(t8, space0);
Texture3D<float4> detail_sdf_2 : register(t9, space0);
Texture3D<float4> detail_sdf_3 : register(t10, space0);

static uint3 gl_WorkGroupID;
static uint3 gl_LocalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
};

groupshared float4 s_ddgi_relocated_origin;

uint3 ddgiProbeGridCoord(uint probeIdx, uint3 counts)
{
    uint pz = probeIdx / (counts.x * counts.y);
    uint rem = probeIdx % (counts.x * counts.y);
    uint py = rem / counts.x;
    uint px = rem % counts.x;
    return uint3(px, py, pz);
}

float3 ddgiProbeWorldPos(uint3 gc, float3 origin, float spacing)
{
    return origin + (float3(float(gc.x), float(gc.y), float(gc.z)) * spacing);
}

bool isInsideCascade(float3 pos, float3 origin, float3 extent)
{
    float3 local = pos - origin;
    bool _2154 = local.x >= 0.0f;
    bool _2162;
    if (_2154)
    {
        _2162 = local.x < extent.x;
    }
    else
    {
        _2162 = _2154;
    }
    bool _2168;
    if (_2162)
    {
        _2168 = local.y >= 0.0f;
    }
    else
    {
        _2168 = _2162;
    }
    bool _2176;
    if (_2168)
    {
        _2176 = local.y < extent.y;
    }
    else
    {
        _2176 = _2168;
    }
    bool _2182;
    if (_2176)
    {
        _2182 = local.z >= 0.0f;
    }
    else
    {
        _2182 = _2176;
    }
    bool _2190;
    if (_2182)
    {
        _2190 = local.z < extent.z;
    }
    else
    {
        _2190 = _2182;
    }
    return _2190;
}

float sampleSDFCascade(Texture3D<float4> sdfTexture, float3 worldPos, float3 cascadeOrigin, float3 cascadeExtent, uint resolution)
{
    float3 uvw = (worldPos - cascadeOrigin) / cascadeExtent;
    bool _2201 = uvw.x < 0.0f;
    bool _2208;
    if (!_2201)
    {
        _2208 = uvw.x > 1.0f;
    }
    else
    {
        _2208 = _2201;
    }
    bool _2215;
    if (!_2208)
    {
        _2215 = uvw.y < 0.0f;
    }
    else
    {
        _2215 = _2208;
    }
    bool _2222;
    if (!_2215)
    {
        _2222 = uvw.y > 1.0f;
    }
    else
    {
        _2222 = _2215;
    }
    bool _2229;
    if (!_2222)
    {
        _2229 = uvw.z < 0.0f;
    }
    else
    {
        _2229 = _2222;
    }
    bool _2236;
    if (!_2229)
    {
        _2236 = uvw.z > 1.0f;
    }
    else
    {
        _2236 = _2229;
    }
    if (_2236)
    {
        return 10000000000.0f;
    }
    float3 p = (uvw * float(resolution)) - 0.5f.xxx;
    int3 base = int3(floor(p));
    float3 f = p - float3(base);
    int3 resI = (int(resolution) - 1).xxx;
    int3 c0 = clamp(base, int3(0, 0, 0), resI);
    int3 c1 = clamp(base + int3(1, 1, 1), int3(0, 0, 0), resI);
    float d000 = sdfTexture.Load(int4(int3(c0.x, c0.y, c0.z), 0)).x;
    float d100 = sdfTexture.Load(int4(int3(c1.x, c0.y, c0.z), 0)).x;
    float d010 = sdfTexture.Load(int4(int3(c0.x, c1.y, c0.z), 0)).x;
    float d110 = sdfTexture.Load(int4(int3(c1.x, c1.y, c0.z), 0)).x;
    float d001 = sdfTexture.Load(int4(int3(c0.x, c0.y, c1.z), 0)).x;
    float d101 = sdfTexture.Load(int4(int3(c1.x, c0.y, c1.z), 0)).x;
    float d011 = sdfTexture.Load(int4(int3(c0.x, c1.y, c1.z), 0)).x;
    float d111 = sdfTexture.Load(int4(int3(c1.x, c1.y, c1.z), 0)).x;
    return lerp(lerp(lerp(d000, d100, f.x), lerp(d010, d110, f.x), f.y), lerp(lerp(d001, d101, f.x), lerp(d011, d111, f.x), f.y), f.z);
}

float sampleBestSDF(float3 pos)
{
    uint cc = volume_SdfResolutionsAndCount.w;
    bool _2717 = cc > 0u;
    bool _2731;
    if (_2717)
    {
        float3 param = pos;
        float3 param_1 = volume_SdfOrigins[0].xyz;
        float3 param_2 = volume_SdfExtents[0].xyz;
        _2731 = isInsideCascade(param, param_1, param_2);
    }
    else
    {
        _2731 = _2717;
    }
    if (_2731)
    {
        float3 param_3 = pos;
        float3 param_4 = volume_SdfOrigins[0].xyz;
        float3 param_5 = volume_SdfExtents[0].xyz;
        uint param_6 = volume_SdfResolutionsAndCount.x;
        return sampleSDFCascade(sdf_cascade_0, param_3, param_4, param_5, param_6);
    }
    else
    {
        bool _2751 = cc > 1u;
        bool _2765;
        if (_2751)
        {
            float3 param_7 = pos;
            float3 param_8 = volume_SdfOrigins[1].xyz;
            float3 param_9 = volume_SdfExtents[1].xyz;
            _2765 = isInsideCascade(param_7, param_8, param_9);
        }
        else
        {
            _2765 = _2751;
        }
        if (_2765)
        {
            float3 param_10 = pos;
            float3 param_11 = volume_SdfOrigins[1].xyz;
            float3 param_12 = volume_SdfExtents[1].xyz;
            uint param_13 = volume_SdfResolutionsAndCount.y;
            return sampleSDFCascade(sdf_cascade_1, param_10, param_11, param_12, param_13);
        }
        else
        {
            bool _2786 = cc > 2u;
            bool _2800;
            if (_2786)
            {
                float3 param_14 = pos;
                float3 param_15 = volume_SdfOrigins[2].xyz;
                float3 param_16 = volume_SdfExtents[2].xyz;
                _2800 = isInsideCascade(param_14, param_15, param_16);
            }
            else
            {
                _2800 = _2786;
            }
            if (_2800)
            {
                float3 param_17 = pos;
                float3 param_18 = volume_SdfOrigins[2].xyz;
                float3 param_19 = volume_SdfExtents[2].xyz;
                uint param_20 = volume_SdfResolutionsAndCount.z;
                return sampleSDFCascade(sdf_cascade_2, param_17, param_18, param_19, param_20);
            }
        }
    }
    return 10000000000.0f;
}

float3 ddgiRelocateProbeOrigin(float3 probePos, float spacing, out float outState)
{
    outState = 1.0f;
    float voxel = volume_SdfVoxelSizes[0].x;
    float skin = max(voxel * 1.5f, spacing * 0.0500000007450580596923828125f);
    float maxPush = spacing * 0.949999988079071044921875f;
    float3 param = probePos;
    float d0 = sampleBestSDF(param);
    if (d0 > skin)
    {
        return probePos;
    }
    float3 best = probePos;
    float bestD = d0;
    float stepLen = max(voxel, spacing * 0.100000001490116119384765625f);
    for (int _round = 0; _round < 3; _round++)
    {
        float3 roundBest = best;
        float roundBestD = bestD;
        for (int k = 0; k < 14; k++)
        {
            float3 p = best;
            for (int st = 0; st < 10; st++)
            {
                p += (_2870[k] * stepLen);
                float3 delta = p - probePos;
                if (dot(delta, delta) > (maxPush * maxPush))
                {
                    break;
                }
                float3 param_1 = p;
                float d = sampleBestSDF(param_1);
                if ((d < 1000000000.0f) && (d > roundBestD))
                {
                    roundBestD = d;
                    roundBest = p;
                }
                if (d > skin)
                {
                    break;
                }
            }
        }
        if (roundBestD <= bestD)
        {
            break;
        }
        best = roundBest;
        bestD = roundBestD;
        if (bestD > skin)
        {
            break;
        }
    }
    if (bestD <= skin)
    {
        float3 freeBest = best;
        float freeBestD = bestD;
        for (int dx = -1; dx <= 1; dx++)
        {
            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dz = -1; dz <= 1; dz++)
                {
                    if (((dx == 0) && (dy == 0)) && (dz == 0))
                    {
                        continue;
                    }
                    float3 c = probePos + (float3(float(dx), float(dy), float(dz)) * spacing);
                    float3 param_2 = c;
                    float d_1 = sampleBestSDF(param_2);
                    if ((d_1 < 1000000000.0f) && (d_1 > freeBestD))
                    {
                        freeBestD = d_1;
                        freeBest = c;
                    }
                }
            }
        }
        if (freeBestD > skin)
        {
            best = freeBest;
            outState = 0.5f;
        }
    }
    return best;
}

float3 ddgiDepthRayDirection(uint rayIndex)
{
    uint cell = rayIndex / 2u;
    float offset = ((rayIndex & 1u) == 0u) ? 0.25f : 0.75f;
    float2 uv = (((float2(float(cell % 8u), float(cell / 8u)) + offset.xx) / 8.0f.xx) * 2.0f) - 1.0f.xx;
    float3 d = float3(uv, (1.0f - abs(uv.x)) - abs(uv.y));
    if (d.z < 0.0f)
    {
        float3 _619 = d;
        float3 _624 = d;
        bool2 _626 = bool2(_624.xy.x >= 0.0f.xx.x, _624.xy.y >= 0.0f.xx.y);
        float2 _628 = (1.0f.xx - abs(_619.yx)) * float2(_626.x ? 1.0f.xx.x : (-1.0f).xx.x, _626.y ? 1.0f.xx.y : (-1.0f).xx.y);
        d.x = _628.x;
        d.y = _628.y;
    }
    return normalize(d);
}

uint ddgiOctSampleHash(inout uint x)
{
    x ^= (x >> 16u);
    x *= 2146121005u;
    x ^= (x >> 15u);
    x *= 2221713035u;
    return x ^ (x >> 16u);
}

float4 ddgiOctStratifiedSample(uint rayIndex, uint rayCount, uint frameIndex)
{
    uint cell = rayIndex / (rayCount / 64u);
    uint param = frameIndex ^ 2654435769u;
    uint _208 = ddgiOctSampleHash(param);
    uint param_1 = rayIndex ^ 2246822507u;
    uint _213 = ddgiOctSampleHash(param_1);
    uint seed = _208 ^ _213;
    uint param_2 = seed ^ 1757159915u;
    uint _222 = ddgiOctSampleHash(param_2);
    uint param_3 = seed ^ 48610963u;
    uint _230 = ddgiOctSampleHash(param_3);
    float2 jitter = (float2(float(_222 >> 14u), float(_230 >> 14u)) + 0.5f.xx) / 262144.0f.xx;
    float2 uv = (float2(float(cell % 8u), float(cell / 8u)) + jitter) / 8.0f.xx;
    float2 oct = (uv * 2.0f) - 1.0f.xx;
    float3 q = float3(oct, (1.0f - abs(oct.x)) - abs(oct.y));
    if (q.z < 0.0f)
    {
        float3 _283 = q;
        float3 _291 = q;
        bool2 _295 = bool2(_291.xy.x >= 0.0f.xx.x, _291.xy.y >= 0.0f.xx.y);
        float2 _297 = (1.0f.xx - abs(_283.yx)) * float2(_295.x ? 1.0f.xx.x : (-1.0f).xx.x, _295.y ? 1.0f.xx.y : (-1.0f).xx.y);
        q.x = _297.x;
        q.y = _297.y;
    }
    float qLength = length(q);
    return float4(q / qLength.xxx, ((qLength * qLength) * qLength) * 0.25f);
}

float4 ddgiSampleRayDirection(uint rayIndex, uint rayCount, uint frameIndex, inout uint mode, float3 toLight)
{
    if (mode == 7u)
    {
        bool _328 = rayCount >= 64u;
        bool _334;
        if (_328)
        {
            _334 = (rayCount % 64u) == 0u;
        }
        else
        {
            _334 = _328;
        }
        if (_334)
        {
            uint param = rayIndex;
            uint param_1 = rayCount;
            uint param_2 = frameIndex;
            return ddgiOctStratifiedSample(param, param_1, param_2);
        }
        mode = 0u;
    }
    float u = frac((float(rayIndex) + 0.5f) * 0.61803400516510009765625f);
    float v = frac(((float(rayIndex) + 0.5f) * 0.61803400516510009765625f) * 0.61803400516510009765625f);
    if ((((mode != 0u) && (mode != 3u)) && (mode != 4u)) && (mode != 5u))
    {
        u = frac(u + (float(frameIndex) * 0.61803400516510009765625f));
        v = frac(v + ((float(frameIndex) * 0.61803400516510009765625f) * 0.61803400516510009765625f));
    }
    if (mode == 3u)
    {
        v = (float(rayIndex) + 0.5f) / max(float(rayCount), 1.0f);
    }
    if (mode == 2u)
    {
        float3 w = normalize(toLight);
        float s = (w.z >= 0.0f) ? 1.0f : (-1.0f);
        float a = (-1.0f) / (s + w.z);
        float b = (w.x * w.y) * a;
        float3 tangent = float3(1.0f + (((s * w.x) * w.x) * a), s * b, (-s) * w.x);
        float3 bitangent = float3(b, s + ((w.y * w.y) * a), -w.y);
        float3 dir;
        if (v < 0.5f)
        {
            float xi = v * 2.0f;
            float cosT = sqrt(max(1.0f - xi, 0.0f));
            float sinT = sqrt(max(1.0f - (cosT * cosT), 0.0f));
            float th = 6.283185482025146484375f * u;
            dir = ((w * cosT) + (tangent * (sinT * cos(th)))) + (bitangent * (sinT * sin(th)));
        }
        else
        {
            float vu = (v - 0.5f) * 2.0f;
            float ph = acos(clamp(1.0f - (2.0f * vu), -1.0f, 1.0f));
            float sp = sin(ph);
            float th_1 = 6.283185482025146484375f * u;
            dir = float3(sp * cos(th_1), sp * sin(th_1), cos(ph));
        }
        float cosL = max(dot(dir, w), 0.0f);
        float pdf = max(((0.5f * cosL) / 3.1415927410125732421875f) + 0.0397887341678142547607421875f, 9.9999997473787516355514526367188e-06f);
        return float4(dir, pdf);
    }
    float theta = 6.283185482025146484375f * u;
    float phi = acos(clamp(1.0f - (2.0f * v), -1.0f, 1.0f));
    float sinPhi = sin(phi);
    return float4(sinPhi * cos(theta), sinPhi * sin(theta), cos(phi), 0.079577468335628509521484375f);
}

bool measuredGeometryReady(float3 origin, float3 direction, float maxDistance)
{
    bool _1960 = volume_SdfVoxelSizes[2].w != 1.0f;
    bool _1970;
    if (!_1960)
    {
        _1970 = volume_RaySampleMode != 7;
    }
    else
    {
        _1970 = _1960;
    }
    bool _1977;
    if (!_1970)
    {
        uint _1974;
        geometryTop.GetDimensions(_1974);
        _1974 = (_1974 - 0) / 48;
        _1977 = int(_1974) == 0;
    }
    else
    {
        _1977 = _1970;
    }
    bool _1984;
    if (!_1977)
    {
        uint _1981;
        geometryBottom.GetDimensions(_1981);
        _1981 = (_1981 - 0) / 48;
        _1984 = int(_1981) == 0;
    }
    else
    {
        _1984 = _1977;
    }
    bool _1991;
    if (!_1984)
    {
        uint _1988;
        geometryTriangles.GetDimensions(_1988);
        _1988 = (_1988 - 0) / 48;
        _1991 = int(_1988) == 0;
    }
    else
    {
        _1991 = _1984;
    }
    bool _1998;
    if (!_1991)
    {
        uint _1995;
        geometryInstances.GetDimensions(_1995);
        _1995 = (_1995 - 0) / 64;
        _1998 = int(_1995) == 0;
    }
    else
    {
        _1998 = _1991;
    }
    bool _2005;
    if (!_1998)
    {
        _2005 = any(isnan(origin));
    }
    else
    {
        _2005 = _1998;
    }
    bool _2012;
    if (!_2005)
    {
        _2012 = any(isinf(origin));
    }
    else
    {
        _2012 = _2005;
    }
    bool _2019;
    if (!_2012)
    {
        _2019 = any(isnan(direction));
    }
    else
    {
        _2019 = _2012;
    }
    bool _2026;
    if (!_2019)
    {
        _2026 = any(isinf(direction));
    }
    else
    {
        _2026 = _2019;
    }
    bool _2032;
    if (!_2026)
    {
        _2032 = isnan(maxDistance);
    }
    else
    {
        _2032 = _2026;
    }
    bool _2038;
    if (!_2032)
    {
        _2038 = isinf(maxDistance);
    }
    else
    {
        _2038 = _2032;
    }
    if (_2038 || (maxDistance <= 0.0f))
    {
        return false;
    }
    GeometryNode _2047;
    _2047.lo = asfloat(geometryTop.Load4(0));
    _2047.hi = asfloat(geometryTop.Load4(16));
    _2047.links = geometryTop.Load4(32);
    GeometryNode root;
    root.lo = _2047.lo;
    root.hi = _2047.hi;
    root.links = _2047.links;
    bool _2059 = !any(isnan(root.lo.xyz));
    bool _2068;
    if (_2059)
    {
        _2068 = !any(isinf(root.lo.xyz));
    }
    else
    {
        _2068 = _2059;
    }
    bool _2077;
    if (_2068)
    {
        _2077 = !any(isnan(root.hi.xyz));
    }
    else
    {
        _2077 = _2068;
    }
    bool _2086;
    if (_2077)
    {
        _2086 = !any(isinf(root.hi.xyz));
    }
    else
    {
        _2086 = _2077;
    }
    bool _2097;
    if (_2086)
    {
        _2097 = all(bool3(root.lo.xyz.x <= root.hi.xyz.x, root.lo.xyz.y <= root.hi.xyz.y, root.lo.xyz.z <= root.hi.xyz.z));
    }
    else
    {
        _2097 = _2086;
    }
    return _2097;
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
            bool _859 = o[k] < n.lo[k];
            bool _870;
            if (!_859)
            {
                _870 = o[k] > n.hi[k];
            }
            else
            {
                _870 = _859;
            }
            if (_870)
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
    precise float _640 = c * d;
    float cd = _640;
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
    uint _931;
    geometryTop.GetDimensions(_931);
    _931 = (_931 - 0) / 48;
    uint topLen = uint(int(_931));
    uint _939;
    geometryBottom.GetDimensions(_939);
    _939 = (_939 - 0) / 48;
    uint botLen = uint(int(_939));
    uint _948;
    geometryTriangles.GetDimensions(_948);
    _948 = (_948 - 0) / 48;
    uint triLen = uint(int(_948));
    uint _957;
    geometryInstances.GetDimensions(_957);
    _957 = (_957 - 0) / 64;
    uint instLen = uint(int(_957));
    if (topLen == 0u)
    {
        return -1;
    }
    bool _970 = all(bool3(d.x != 0.0f.xxx.x, d.y != 0.0f.xxx.y, d.z != 0.0f.xxx.z));
    bool _977;
    if (_970)
    {
        _977 = !any(isnan(d));
    }
    else
    {
        _977 = _970;
    }
    bool _984;
    if (_977)
    {
        _984 = !any(isinf(d));
    }
    else
    {
        _984 = _977;
    }
    bool topNonzero = _984;
    float _989;
    if (d.x != 0.0f)
    {
        _989 = 1.0f / d.x;
    }
    else
    {
        _989 = 0.0f;
    }
    float _1000;
    if (d.y != 0.0f)
    {
        _1000 = 1.0f / d.y;
    }
    else
    {
        _1000 = 0.0f;
    }
    float _1011;
    if (d.z != 0.0f)
    {
        _1011 = 1.0f / d.z;
    }
    else
    {
        _1011 = 0.0f;
    }
    float3 topInvD = float3(_989, _1000, _1011);
    GeometryNode _1024;
    _1024.lo = asfloat(geometryTop.Load4(0));
    _1024.hi = asfloat(geometryTop.Load4(16));
    _1024.links = geometryTop.Load4(32);
    GeometryNode param;
    param.lo = _1024.lo;
    param.hi = _1024.hi;
    param.links = _1024.links;
    float3 param_1 = o;
    float3 param_2 = d;
    float3 param_3 = topInvD;
    bool param_4 = topNonzero;
    float param_5 = nearT;
    float param_6 = bestT;
    float param_7;
    bool _1046 = geometryBoxInv(param, param_1, param_2, param_3, param_4, param_5, param_6, param_7);
    float rootNear = param_7;
    if (!_1046)
    {
        return 0;
    }
    uint topVisited = 0u;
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
    float _1369;
    float _1380;
    float _1391;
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
    while (tp != 0u)
    {
        uint _1070 = topVisited;
        topVisited = _1070 + uint(1);
        if (_1070 >= topLen)
        {
            return -1;
        }
        uint _1078 = tp;
        uint _1079 = _1078 - uint(1);
        tp = _1079;
        uint at = ts[_1079];
        if (tt[tp] > bestT)
        {
            continue;
        }
        if (at >= topLen)
        {
            return -1;
        }
        GeometryNode _1099;
        _1099.lo = asfloat(geometryTop.Load4(at * 48 + 0));
        _1099.hi = asfloat(geometryTop.Load4(at * 48 + 16));
        _1099.links = geometryTop.Load4(at * 48 + 32);
        n.lo = _1099.lo;
        n.hi = _1099.hi;
        n.links = _1099.links;
        if (n.links.w == 0u)
        {
            uint c0 = n.links.x;
            uint c1 = n.links.y;
            if ((c0 >= topLen) || (c1 >= topLen))
            {
                return -1;
            }
            GeometryNode _1132;
            _1132.lo = asfloat(geometryTop.Load4(c0 * 48 + 0));
            _1132.hi = asfloat(geometryTop.Load4(c0 * 48 + 16));
            _1132.links = geometryTop.Load4(c0 * 48 + 32);
            param_8.lo = _1132.lo;
            param_8.hi = _1132.hi;
            param_8.links = _1132.links;
            float3 param_9 = o;
            float3 param_10 = d;
            float3 param_11 = topInvD;
            bool param_12 = topNonzero;
            float param_13 = nearT;
            float param_14 = bestT;
            bool _1152 = geometryBoxInv(param_8, param_9, param_10, param_11, param_12, param_13, param_14, param_15);
            float t0 = param_15;
            bool h0 = _1152;
            GeometryNode _1159;
            _1159.lo = asfloat(geometryTop.Load4(c1 * 48 + 0));
            _1159.hi = asfloat(geometryTop.Load4(c1 * 48 + 16));
            _1159.links = geometryTop.Load4(c1 * 48 + 32);
            param_16.lo = _1159.lo;
            param_16.hi = _1159.hi;
            param_16.links = _1159.links;
            float3 param_17 = o;
            float3 param_18 = d;
            float3 param_19 = topInvD;
            bool param_20 = topNonzero;
            float param_21 = nearT;
            float param_22 = bestT;
            bool _1179 = geometryBoxInv(param_16, param_17, param_18, param_19, param_20, param_21, param_22, param_23);
            float t1 = param_23;
            bool h1 = _1179;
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
        GeometryInstance _1281;
        _1281.inverse0 = asfloat(geometryInstances.Load4(n.links.z * 64 + 0));
        _1281.inverse1 = asfloat(geometryInstances.Load4(n.links.z * 64 + 16));
        _1281.inverse2 = asfloat(geometryInstances.Load4(n.links.z * 64 + 32));
        _1281.identity = geometryInstances.Load4(n.links.z * 64 + 48);
        inst.inverse0 = _1281.inverse0;
        inst.inverse1 = _1281.inverse1;
        inst.inverse2 = _1281.inverse2;
        inst.identity = _1281.identity;
        float3 lo = float3(dot(inst.inverse0, float4(o, 1.0f)), dot(inst.inverse1, float4(o, 1.0f)), dot(inst.inverse2, float4(o, 1.0f)));
        float3 ld = float3(dot(inst.inverse0.xyz, d), dot(inst.inverse1.xyz, d), dot(inst.inverse2.xyz, d));
        bool _1336 = any(isnan(lo));
        bool _1343;
        if (!_1336)
        {
            _1343 = any(isinf(lo));
        }
        else
        {
            _1343 = _1336;
        }
        bool _1350;
        if (!_1343)
        {
            _1350 = any(isnan(ld));
        }
        else
        {
            _1350 = _1343;
        }
        bool _1357;
        if (!_1350)
        {
            _1357 = any(isinf(ld));
        }
        else
        {
            _1357 = _1350;
        }
        if (_1357)
        {
            return -1;
        }
        bool botNonzero = all(bool3(ld.x != 0.0f.xxx.x, ld.y != 0.0f.xxx.y, ld.z != 0.0f.xxx.z));
        if (ld.x != 0.0f)
        {
            _1369 = 1.0f / ld.x;
        }
        else
        {
            _1369 = 0.0f;
        }
        if (ld.y != 0.0f)
        {
            _1380 = 1.0f / ld.y;
        }
        else
        {
            _1380 = 0.0f;
        }
        if (ld.z != 0.0f)
        {
            _1391 = 1.0f / ld.z;
        }
        else
        {
            _1391 = 0.0f;
        }
        float3 botInvD = float3(_1369, _1380, _1391);
        uint bRoot = inst.identity.x;
        if (bRoot >= botLen)
        {
            return -1;
        }
        GeometryNode _1413;
        _1413.lo = asfloat(geometryBottom.Load4(bRoot * 48 + 0));
        _1413.hi = asfloat(geometryBottom.Load4(bRoot * 48 + 16));
        _1413.links = geometryBottom.Load4(bRoot * 48 + 32);
        param_24.lo = _1413.lo;
        param_24.hi = _1413.hi;
        param_24.links = _1413.links;
        float3 param_25 = lo;
        float3 param_26 = ld;
        float3 param_27 = botInvD;
        bool param_28 = botNonzero;
        float param_29 = nearT;
        float param_30 = bestT;
        bool _1433 = geometryBoxInv(param_24, param_25, param_26, param_27, param_28, param_29, param_30, param_31);
        float bRootNear = param_31;
        if (!_1433)
        {
            continue;
        }
        uint bottomVisited = 0u;
        uint bp = 1u;
        bs[0] = bRoot;
        bt[0] = bRootNear;
        while (bp != 0u)
        {
            uint _1454 = bottomVisited;
            bottomVisited = _1454 + uint(1);
            if (_1454 >= botLen)
            {
                return -1;
            }
            uint _1461 = bp;
            uint _1462 = _1461 - uint(1);
            bp = _1462;
            at = bs[_1462];
            if (bt[bp] > bestT)
            {
                continue;
            }
            if (at >= botLen)
            {
                return -1;
            }
            GeometryNode _1482;
            _1482.lo = asfloat(geometryBottom.Load4(at * 48 + 0));
            _1482.hi = asfloat(geometryBottom.Load4(at * 48 + 16));
            _1482.links = geometryBottom.Load4(at * 48 + 32);
            b.lo = _1482.lo;
            b.hi = _1482.hi;
            b.links = _1482.links;
            if (b.links.w == 0u)
            {
                uint c0_1 = b.links.x;
                uint c1_1 = b.links.y;
                if ((c0_1 >= botLen) || (c1_1 >= botLen))
                {
                    return -1;
                }
                GeometryNode _1515;
                _1515.lo = asfloat(geometryBottom.Load4(c0_1 * 48 + 0));
                _1515.hi = asfloat(geometryBottom.Load4(c0_1 * 48 + 16));
                _1515.links = geometryBottom.Load4(c0_1 * 48 + 32);
                param_32.lo = _1515.lo;
                param_32.hi = _1515.hi;
                param_32.links = _1515.links;
                float3 param_33 = lo;
                float3 param_34 = ld;
                float3 param_35 = botInvD;
                bool param_36 = botNonzero;
                float param_37 = nearT;
                float param_38 = bestT;
                bool _1535 = geometryBoxInv(param_32, param_33, param_34, param_35, param_36, param_37, param_38, param_39);
                float t0_1 = param_39;
                bool h0_1 = _1535;
                GeometryNode _1542;
                _1542.lo = asfloat(geometryBottom.Load4(c1_1 * 48 + 0));
                _1542.hi = asfloat(geometryBottom.Load4(c1_1 * 48 + 16));
                _1542.links = geometryBottom.Load4(c1_1 * 48 + 32);
                param_40.lo = _1542.lo;
                param_40.hi = _1542.hi;
                param_40.links = _1542.links;
                float3 param_41 = lo;
                float3 param_42 = ld;
                float3 param_43 = botInvD;
                bool param_44 = botNonzero;
                float param_45 = nearT;
                float param_46 = bestT;
                bool _1562 = geometryBoxInv(param_40, param_41, param_42, param_43, param_44, param_45, param_46, param_47);
                float t1_1 = param_47;
                bool h1_1 = _1562;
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
            bool _1653 = b.links.z > triLen;
            bool _1664;
            if (!_1653)
            {
                _1664 = b.links.w > (triLen - b.links.z);
            }
            else
            {
                _1664 = _1653;
            }
            if (_1664)
            {
                return -1;
            }
            for (uint i = 0u; i < b.links.w; i++)
            {
                GeometryTriangle _1687;
                _1687.a = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 0));
                _1687.e1 = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 16));
                _1687.e2 = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 32));
                tri.a = _1687.a;
                tri.e1 = _1687.e1;
                tri.e2 = _1687.e2;
                float3 p = cross(ld, tri.e2.xyz);
                float det = dot(tri.e1.xyz, p);
                if (det == 0.0f)
                {
                    continue;
                }
                float invDet = 1.0f / det;
                float3 v = lo - tri.a.xyz;
                float u = dot(v, p) * invDet;
                bool _1727 = isnan(u);
                bool _1733;
                if (!_1727)
                {
                    _1733 = isinf(u);
                }
                else
                {
                    _1733 = _1727;
                }
                if (_1733)
                {
                    return -1;
                }
                if ((u < 0.0f) || (u > 1.0f))
                {
                    continue;
                }
                float3 q = cross(v, tri.e1.xyz);
                float bary = dot(ld, q) * invDet;
                bool _1758 = isnan(bary);
                bool _1764;
                if (!_1758)
                {
                    _1764 = isinf(bary);
                }
                else
                {
                    _1764 = _1758;
                }
                if (_1764)
                {
                    return -1;
                }
                bool _1769 = bary < 0.0f;
                bool _1777;
                if (!_1769)
                {
                    _1777 = (u + bary) > 1.0f;
                }
                else
                {
                    _1777 = _1769;
                }
                if (_1777)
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
                bool _1811 = isnan(t);
                bool _1817;
                if (!_1811)
                {
                    _1817 = isinf(t);
                }
                else
                {
                    _1817 = _1811;
                }
                if (_1817)
                {
                    return -1;
                }
                bool _1823 = t < nearT;
                bool _1830;
                if (!_1823)
                {
                    _1830 = t > bestT;
                }
                else
                {
                    _1830 = _1823;
                }
                if (_1830)
                {
                    continue;
                }
                uint primitive = asuint(tri.a.w);
                bool _1844;
                if (found)
                {
                    _1844 = t == bestT;
                }
                else
                {
                    _1844 = found;
                }
                bool _1865;
                if (_1844)
                {
                    bool _1850 = inst.identity.y > owner;
                    bool _1864;
                    if (!_1850)
                    {
                        bool _1857 = inst.identity.y == owner;
                        bool _1863;
                        if (_1857)
                        {
                            _1863 = primitive >= bestPrimitive;
                        }
                        else
                        {
                            _1863 = _1857;
                        }
                        _1864 = _1863;
                    }
                    else
                    {
                        _1864 = _1850;
                    }
                    _1865 = _1864;
                }
                else
                {
                    _1865 = _1844;
                }
                if (_1865)
                {
                    continue;
                }
                owner = inst.identity.y;
                bestPrimitive = primitive;
                bestT = t;
                found = true;
                float3 worldN = float3(dot(float3(inst.inverse0.x, inst.inverse1.x, inst.inverse2.x), normal), dot(float3(inst.inverse0.y, inst.inverse1.y, inst.inverse2.y), normal), dot(float3(inst.inverse0.z, inst.inverse1.z, inst.inverse2.z), normal));
                float normalScale = max(abs(worldN.x), max(abs(worldN.y), abs(worldN.z)));
                bool _1916 = any(isnan(worldN));
                bool _1923;
                if (!_1916)
                {
                    _1923 = any(isinf(worldN));
                }
                else
                {
                    _1923 = _1916;
                }
                if (_1923 || (normalScale <= 0.0f))
                {
                    return -1;
                }
                firstN = normalize(worldN / normalScale.xxx);
                firstA = tri.a.xyz;
                firstE1 = tri.e1.xyz;
                firstE2 = tri.e2.xyz;
            }
        }
    }
    return int(found);
}

bool geometryBox(GeometryNode n, float3 o, float3 d, inout float nearT, inout float farT)
{
    for (uint k = 0u; k < 3u; k++)
    {
        if (d[k] == 0.0f)
        {
            bool _721 = o[k] < n.lo[k];
            bool _733;
            if (!_721)
            {
                _733 = o[k] > n.hi[k];
            }
            else
            {
                _733 = _721;
            }
            if (_733)
            {
                return false;
            }
        }
        else
        {
            float a = (n.lo[k] - o[k]) / d[k];
            float b = (n.hi[k] - o[k]) / d[k];
            nearT = max(nearT, min(a, b));
            farT = min(farT, max(a, b));
            if (nearT > farT)
            {
                return false;
            }
        }
    }
    return true;
}

void comp_main()
{
    uint tid = (gl_LocalInvocationID.y * 8u) + gl_LocalInvocationID.x;
    uint group_id = gl_WorkGroupID.x;
    if (group_id >= volume_ProbeUpdateCount)
    {
        return;
    }
    uint probeIdx = pul.Load(group_id * 4 + 0);
    if (probeIdx >= volume_ProbeCountTotal)
    {
        return;
    }
    uint3 counts = volume_ProbeCounts.xyz;
    uint param = probeIdx;
    uint3 param_1 = counts;
    uint3 gc = ddgiProbeGridCoord(param, param_1);
    uint3 param_2 = gc;
    float3 param_3 = volume_ProbeOrigin.xyz;
    float param_4 = volume_ProbeSpacing;
    float3 probePos = ddgiProbeWorldPos(param_2, param_3, param_4);
    float originState = 1.0f;
    if (tid == 0u)
    {
        float3 param_5 = probePos;
        float param_6 = volume_ProbeSpacing;
        float param_7;
        float3 _3919 = ddgiRelocateProbeOrigin(param_5, param_6, param_7);
        originState = param_7;
        probePos = _3919;
        s_ddgi_relocated_origin = float4(probePos, originState);
        robuf.Store4(probeIdx * 16 + 0, asuint(s_ddgi_relocated_origin));
    }
    GroupMemoryBarrierWithGroupSync();
    bool _3940 = tid >= volume_RaysPerProbe;
    bool _3946;
    if (_3940)
    {
        _3946 = volume_RaySampleMode != 5;
    }
    else
    {
        _3946 = _3940;
    }
    if (_3946)
    {
        return;
    }
    probePos = s_ddgi_relocated_origin.xyz;
    originState = s_ddgi_relocated_origin.w;
    float3 _3975;
    if ((((volume_LightDirection.x * volume_LightDirection.x) + (volume_LightDirection.y * volume_LightDirection.y)) + (volume_LightDirection.z * volume_LightDirection.z)) > 9.9999999392252902907785028219223e-09f)
    {
        _3975 = normalize(-volume_LightDirection.xyz);
    }
    else
    {
        _3975 = float3(0.0f, -1.0f, 0.0f);
    }
    float3 toLight = _3975;
    uint traceRayCount = volume_RaysPerProbe;
    float3 _4005;
    float param_21;
    uint param_22;
    uint param_23;
    float3 param_24;
    float3 param_25;
    float3 param_26;
    float3 param_27;
    GeometryNode param_28;
    for (uint rayId = tid; rayId < traceRayCount; rayId += 64u)
    {
        bool depthOnly = rayId >= volume_RaysPerProbe;
        if (depthOnly)
        {
            uint param_8 = rayId - volume_RaysPerProbe;
            _4005 = ddgiDepthRayDirection(param_8);
        }
        else
        {
            uint param_9 = rayId;
            uint param_10 = volume_RaysPerProbe;
            uint param_11 = volume_FrameIndex;
            uint param_12 = uint(volume_RaySampleMode);
            float3 param_13 = toLight;
            float4 _4030 = ddgiSampleRayDirection(param_9, param_10, param_11, param_12, param_13);
            _4005 = _4030.xyz;
        }
        float3 rayDir = _4005;
        bool _4034 = !depthOnly;
        bool _4041;
        if (_4034)
        {
            _4041 = volume_Albedo.w > 0.5f;
        }
        else
        {
            _4041 = _4034;
        }
        if (_4041)
        {
            uint sourceRayIdx = (group_id * volume_RaysPerProbe) + rayId;
            uint sourceBase = ((5u * volume_ProbeCountTotal) * volume_RaysPerProbe) + (4u * sourceRayIdx);
            hn.Store4((sourceBase + 0u) * 16 + 0, asuint(float4(probePos, asfloat(((volume_FrameIndex & 65535u) << 16u) | (probeIdx + 1u)))));
            hn.Store4((sourceBase + 1u) * 16 + 0, asuint(float4(rayDir, float(rayId + 1u))));
        }
        uint measuredRayIdx = (group_id * volume_RaysPerProbe) + rayId;
        float measuredDistance = -1.0f;
        float4 measuredNormal = 0.0f.xxxx;
        bool _4104 = !depthOnly;
        bool _4116;
        if (_4104)
        {
            float3 param_14 = probePos;
            float3 param_15 = rayDir;
            float param_16 = volume_RayMaxDistance;
            _4116 = measuredGeometryReady(param_14, param_15, param_16);
        }
        else
        {
            _4116 = _4104;
        }
        if (_4116)
        {
            float3 param_17 = probePos;
            float3 param_18 = rayDir;
            float param_19 = 0.0f;
            float param_20 = volume_RayMaxDistance;
            int _4142 = geometryFirstHit(param_17, param_18, param_19, param_20, param_21, param_22, param_23, param_24, param_25, param_26, param_27);
            float firstT = param_21;
            uint owner = param_22;
            uint primitive = param_23;
            float3 firstN = param_24;
            float3 firstA = param_25;
            float3 firstE1 = param_26;
            float3 firstE2 = param_27;
            int outcome = _4142;
            if (outcome == 1)
            {
                bool _4156 = !isnan(firstT);
                bool _4162;
                if (_4156)
                {
                    _4162 = !isinf(firstT);
                }
                else
                {
                    _4162 = _4156;
                }
                bool _4166 = _4162 && (firstT > 1.9999999494757503271102905273438e-05f);
                bool _4174;
                if (_4166)
                {
                    _4174 = firstT < (volume_RayMaxDistance - 1.9999999494757503271102905273438e-05f);
                }
                else
                {
                    _4174 = _4166;
                }
                bool _4177 = _4174 && (owner <= 65535u);
                bool _4184;
                if (_4177)
                {
                    _4184 = !any(isnan(firstN));
                }
                else
                {
                    _4184 = _4177;
                }
                bool _4191;
                if (_4184)
                {
                    _4191 = !any(isinf(firstN));
                }
                else
                {
                    _4191 = _4184;
                }
                bool _4198;
                if (_4191)
                {
                    _4198 = dot(firstN, firstN) > 0.25f;
                }
                else
                {
                    _4198 = _4191;
                }
                if (_4198)
                {
                    if (dot(firstN, rayDir) > 0.0f)
                    {
                        firstN = -firstN;
                    }
                    measuredDistance = firstT;
                    measuredNormal = float4(firstN, float(owner + 2u));
                }
            }
            else
            {
                if (outcome == 0)
                {
                    GeometryNode _4227;
                    _4227.lo = asfloat(geometryTop.Load4(0));
                    _4227.hi = asfloat(geometryTop.Load4(16));
                    _4227.links = geometryTop.Load4(32);
                    param_28.lo = _4227.lo;
                    param_28.hi = _4227.hi;
                    param_28.links = _4227.links;
                    float3 param_29 = probePos;
                    float3 param_30 = rayDir;
                    float param_31 = volume_RayMaxDistance;
                    float param_32 = 3.4028234663852885981170418348452e+38f;
                    bool _4242 = geometryBox(param_28, param_29, param_30, param_31, param_32);
                    bool sceneAhead = _4242;
                    measuredDistance = sceneAhead ? (-3.0f) : (-2.0f);
                }
            }
        }
        hn.Store4(measuredRayIdx * 16 + 0, asuint(measuredNormal));
        hd.Store(measuredRayIdx * 4 + 0, asuint(measuredDistance));
    }
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    comp_main();
}

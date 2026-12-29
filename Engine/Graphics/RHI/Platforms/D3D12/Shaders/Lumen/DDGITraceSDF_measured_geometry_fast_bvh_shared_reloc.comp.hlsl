// Vulkan reference: Lumen/DDGITraceSDF_measured_geometry.comp (ddgi_trace_sdf).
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

static const float3 _2890[14] = { float3(1.0f, 0.0f, 0.0f), float3(-1.0f, 0.0f, 0.0f), float3(0.0f, 1.0f, 0.0f), float3(0.0f, -1.0f, 0.0f), float3(0.0f, 0.0f, 1.0f), float3(0.0f, 0.0f, -1.0f), 0.57735025882720947265625f.xxx, float3(-0.57735025882720947265625f, 0.57735025882720947265625f, 0.57735025882720947265625f), float3(0.57735025882720947265625f, -0.57735025882720947265625f, 0.57735025882720947265625f), float3(-0.57735025882720947265625f, -0.57735025882720947265625f, 0.57735025882720947265625f), float3(0.57735025882720947265625f, 0.57735025882720947265625f, -0.57735025882720947265625f), float3(-0.57735025882720947265625f, 0.57735025882720947265625f, -0.57735025882720947265625f), float3(0.57735025882720947265625f, -0.57735025882720947265625f, -0.57735025882720947265625f), (-0.57735025882720947265625f).xxx };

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
    bool _2174 = local.x >= 0.0f;
    bool _2182;
    if (_2174)
    {
        _2182 = local.x < extent.x;
    }
    else
    {
        _2182 = _2174;
    }
    bool _2188;
    if (_2182)
    {
        _2188 = local.y >= 0.0f;
    }
    else
    {
        _2188 = _2182;
    }
    bool _2196;
    if (_2188)
    {
        _2196 = local.y < extent.y;
    }
    else
    {
        _2196 = _2188;
    }
    bool _2202;
    if (_2196)
    {
        _2202 = local.z >= 0.0f;
    }
    else
    {
        _2202 = _2196;
    }
    bool _2210;
    if (_2202)
    {
        _2210 = local.z < extent.z;
    }
    else
    {
        _2210 = _2202;
    }
    return _2210;
}

float sampleSDFCascade(Texture3D<float4> sdfTexture, float3 worldPos, float3 cascadeOrigin, float3 cascadeExtent, uint resolution)
{
    float3 uvw = (worldPos - cascadeOrigin) / cascadeExtent;
    bool _2221 = uvw.x < 0.0f;
    bool _2228;
    if (!_2221)
    {
        _2228 = uvw.x > 1.0f;
    }
    else
    {
        _2228 = _2221;
    }
    bool _2235;
    if (!_2228)
    {
        _2235 = uvw.y < 0.0f;
    }
    else
    {
        _2235 = _2228;
    }
    bool _2242;
    if (!_2235)
    {
        _2242 = uvw.y > 1.0f;
    }
    else
    {
        _2242 = _2235;
    }
    bool _2249;
    if (!_2242)
    {
        _2249 = uvw.z < 0.0f;
    }
    else
    {
        _2249 = _2242;
    }
    bool _2256;
    if (!_2249)
    {
        _2256 = uvw.z > 1.0f;
    }
    else
    {
        _2256 = _2249;
    }
    if (_2256)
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
    bool _2737 = cc > 0u;
    bool _2751;
    if (_2737)
    {
        float3 param = pos;
        float3 param_1 = volume_SdfOrigins[0].xyz;
        float3 param_2 = volume_SdfExtents[0].xyz;
        _2751 = isInsideCascade(param, param_1, param_2);
    }
    else
    {
        _2751 = _2737;
    }
    if (_2751)
    {
        float3 param_3 = pos;
        float3 param_4 = volume_SdfOrigins[0].xyz;
        float3 param_5 = volume_SdfExtents[0].xyz;
        uint param_6 = volume_SdfResolutionsAndCount.x;
        return sampleSDFCascade(sdf_cascade_0, param_3, param_4, param_5, param_6);
    }
    else
    {
        bool _2771 = cc > 1u;
        bool _2785;
        if (_2771)
        {
            float3 param_7 = pos;
            float3 param_8 = volume_SdfOrigins[1].xyz;
            float3 param_9 = volume_SdfExtents[1].xyz;
            _2785 = isInsideCascade(param_7, param_8, param_9);
        }
        else
        {
            _2785 = _2771;
        }
        if (_2785)
        {
            float3 param_10 = pos;
            float3 param_11 = volume_SdfOrigins[1].xyz;
            float3 param_12 = volume_SdfExtents[1].xyz;
            uint param_13 = volume_SdfResolutionsAndCount.y;
            return sampleSDFCascade(sdf_cascade_1, param_10, param_11, param_12, param_13);
        }
        else
        {
            bool _2806 = cc > 2u;
            bool _2820;
            if (_2806)
            {
                float3 param_14 = pos;
                float3 param_15 = volume_SdfOrigins[2].xyz;
                float3 param_16 = volume_SdfExtents[2].xyz;
                _2820 = isInsideCascade(param_14, param_15, param_16);
            }
            else
            {
                _2820 = _2806;
            }
            if (_2820)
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
                p += (_2890[k] * stepLen);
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
    bool _1980 = volume_SdfVoxelSizes[2].w != 1.0f;
    bool _1990;
    if (!_1980)
    {
        _1990 = volume_RaySampleMode != 7;
    }
    else
    {
        _1990 = _1980;
    }
    bool _1997;
    if (!_1990)
    {
        uint _1994;
        geometryTop.GetDimensions(_1994);
        _1994 = (_1994 - 0) / 48;
        _1997 = int(_1994) == 0;
    }
    else
    {
        _1997 = _1990;
    }
    bool _2004;
    if (!_1997)
    {
        uint _2001;
        geometryBottom.GetDimensions(_2001);
        _2001 = (_2001 - 0) / 48;
        _2004 = int(_2001) == 0;
    }
    else
    {
        _2004 = _1997;
    }
    bool _2011;
    if (!_2004)
    {
        uint _2008;
        geometryTriangles.GetDimensions(_2008);
        _2008 = (_2008 - 0) / 48;
        _2011 = int(_2008) == 0;
    }
    else
    {
        _2011 = _2004;
    }
    bool _2018;
    if (!_2011)
    {
        uint _2015;
        geometryInstances.GetDimensions(_2015);
        _2015 = (_2015 - 0) / 64;
        _2018 = int(_2015) == 0;
    }
    else
    {
        _2018 = _2011;
    }
    bool _2025;
    if (!_2018)
    {
        _2025 = any(isnan(origin));
    }
    else
    {
        _2025 = _2018;
    }
    bool _2032;
    if (!_2025)
    {
        _2032 = any(isinf(origin));
    }
    else
    {
        _2032 = _2025;
    }
    bool _2039;
    if (!_2032)
    {
        _2039 = any(isnan(direction));
    }
    else
    {
        _2039 = _2032;
    }
    bool _2046;
    if (!_2039)
    {
        _2046 = any(isinf(direction));
    }
    else
    {
        _2046 = _2039;
    }
    bool _2052;
    if (!_2046)
    {
        _2052 = isnan(maxDistance);
    }
    else
    {
        _2052 = _2046;
    }
    bool _2058;
    if (!_2052)
    {
        _2058 = isinf(maxDistance);
    }
    else
    {
        _2058 = _2052;
    }
    if (_2058 || (maxDistance <= 0.0f))
    {
        return false;
    }
    GeometryNode _2067;
    _2067.lo = asfloat(geometryTop.Load4(0));
    _2067.hi = asfloat(geometryTop.Load4(16));
    _2067.links = geometryTop.Load4(32);
    GeometryNode root;
    root.lo = _2067.lo;
    root.hi = _2067.hi;
    root.links = _2067.links;
    bool _2079 = !any(isnan(root.lo.xyz));
    bool _2088;
    if (_2079)
    {
        _2088 = !any(isinf(root.lo.xyz));
    }
    else
    {
        _2088 = _2079;
    }
    bool _2097;
    if (_2088)
    {
        _2097 = !any(isnan(root.hi.xyz));
    }
    else
    {
        _2097 = _2088;
    }
    bool _2106;
    if (_2097)
    {
        _2106 = !any(isinf(root.hi.xyz));
    }
    else
    {
        _2106 = _2097;
    }
    bool _2117;
    if (_2106)
    {
        _2117 = all(bool3(root.lo.xyz.x <= root.hi.xyz.x, root.lo.xyz.y <= root.hi.xyz.y, root.lo.xyz.z <= root.hi.xyz.z));
    }
    else
    {
        _2117 = _2106;
    }
    return _2117;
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
    uint bestInstIdx = 0u;
    float3 bestLocalNormal = 0.0f.xxx;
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
    float _1372;
    float _1383;
    float _1394;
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
        uint _1072 = topVisited;
        topVisited = _1072 + uint(1);
        if (_1072 >= topLen)
        {
            return -1;
        }
        uint _1080 = tp;
        uint _1081 = _1080 - uint(1);
        tp = _1081;
        uint at = ts[_1081];
        if (tt[tp] > bestT)
        {
            continue;
        }
        if (at >= topLen)
        {
            return -1;
        }
        GeometryNode _1101;
        _1101.lo = asfloat(geometryTop.Load4(at * 48 + 0));
        _1101.hi = asfloat(geometryTop.Load4(at * 48 + 16));
        _1101.links = geometryTop.Load4(at * 48 + 32);
        n.lo = _1101.lo;
        n.hi = _1101.hi;
        n.links = _1101.links;
        if (n.links.w == 0u)
        {
            uint c0 = n.links.x;
            uint c1 = n.links.y;
            if ((c0 >= topLen) || (c1 >= topLen))
            {
                return -1;
            }
            GeometryNode _1134;
            _1134.lo = asfloat(geometryTop.Load4(c0 * 48 + 0));
            _1134.hi = asfloat(geometryTop.Load4(c0 * 48 + 16));
            _1134.links = geometryTop.Load4(c0 * 48 + 32);
            param_8.lo = _1134.lo;
            param_8.hi = _1134.hi;
            param_8.links = _1134.links;
            float3 param_9 = o;
            float3 param_10 = d;
            float3 param_11 = topInvD;
            bool param_12 = topNonzero;
            float param_13 = nearT;
            float param_14 = bestT;
            bool _1154 = geometryBoxInv(param_8, param_9, param_10, param_11, param_12, param_13, param_14, param_15);
            float t0 = param_15;
            bool h0 = _1154;
            GeometryNode _1161;
            _1161.lo = asfloat(geometryTop.Load4(c1 * 48 + 0));
            _1161.hi = asfloat(geometryTop.Load4(c1 * 48 + 16));
            _1161.links = geometryTop.Load4(c1 * 48 + 32);
            param_16.lo = _1161.lo;
            param_16.hi = _1161.hi;
            param_16.links = _1161.links;
            float3 param_17 = o;
            float3 param_18 = d;
            float3 param_19 = topInvD;
            bool param_20 = topNonzero;
            float param_21 = nearT;
            float param_22 = bestT;
            bool _1181 = geometryBoxInv(param_16, param_17, param_18, param_19, param_20, param_21, param_22, param_23);
            float t1 = param_23;
            bool h1 = _1181;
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
        uint curInstIdx = n.links.z;
        if (curInstIdx >= instLen)
        {
            return -1;
        }
        GeometryInstance _1284;
        _1284.inverse0 = asfloat(geometryInstances.Load4(curInstIdx * 64 + 0));
        _1284.inverse1 = asfloat(geometryInstances.Load4(curInstIdx * 64 + 16));
        _1284.inverse2 = asfloat(geometryInstances.Load4(curInstIdx * 64 + 32));
        _1284.identity = geometryInstances.Load4(curInstIdx * 64 + 48);
        inst.inverse0 = _1284.inverse0;
        inst.inverse1 = _1284.inverse1;
        inst.inverse2 = _1284.inverse2;
        inst.identity = _1284.identity;
        float3 lo = float3(dot(inst.inverse0, float4(o, 1.0f)), dot(inst.inverse1, float4(o, 1.0f)), dot(inst.inverse2, float4(o, 1.0f)));
        float3 ld = float3(dot(inst.inverse0.xyz, d), dot(inst.inverse1.xyz, d), dot(inst.inverse2.xyz, d));
        bool _1339 = any(isnan(lo));
        bool _1346;
        if (!_1339)
        {
            _1346 = any(isinf(lo));
        }
        else
        {
            _1346 = _1339;
        }
        bool _1353;
        if (!_1346)
        {
            _1353 = any(isnan(ld));
        }
        else
        {
            _1353 = _1346;
        }
        bool _1360;
        if (!_1353)
        {
            _1360 = any(isinf(ld));
        }
        else
        {
            _1360 = _1353;
        }
        if (_1360)
        {
            return -1;
        }
        bool botNonzero = all(bool3(ld.x != 0.0f.xxx.x, ld.y != 0.0f.xxx.y, ld.z != 0.0f.xxx.z));
        if (ld.x != 0.0f)
        {
            _1372 = 1.0f / ld.x;
        }
        else
        {
            _1372 = 0.0f;
        }
        if (ld.y != 0.0f)
        {
            _1383 = 1.0f / ld.y;
        }
        else
        {
            _1383 = 0.0f;
        }
        if (ld.z != 0.0f)
        {
            _1394 = 1.0f / ld.z;
        }
        else
        {
            _1394 = 0.0f;
        }
        float3 botInvD = float3(_1372, _1383, _1394);
        uint bRoot = inst.identity.x;
        if (bRoot >= botLen)
        {
            return -1;
        }
        GeometryNode _1416;
        _1416.lo = asfloat(geometryBottom.Load4(bRoot * 48 + 0));
        _1416.hi = asfloat(geometryBottom.Load4(bRoot * 48 + 16));
        _1416.links = geometryBottom.Load4(bRoot * 48 + 32);
        param_24.lo = _1416.lo;
        param_24.hi = _1416.hi;
        param_24.links = _1416.links;
        float3 param_25 = lo;
        float3 param_26 = ld;
        float3 param_27 = botInvD;
        bool param_28 = botNonzero;
        float param_29 = nearT;
        float param_30 = bestT;
        bool _1436 = geometryBoxInv(param_24, param_25, param_26, param_27, param_28, param_29, param_30, param_31);
        float bRootNear = param_31;
        if (!_1436)
        {
            continue;
        }
        uint bottomVisited = 0u;
        uint bp = 1u;
        bs[0] = bRoot;
        bt[0] = bRootNear;
        while (bp != 0u)
        {
            uint _1457 = bottomVisited;
            bottomVisited = _1457 + uint(1);
            if (_1457 >= botLen)
            {
                return -1;
            }
            uint _1464 = bp;
            uint _1465 = _1464 - uint(1);
            bp = _1465;
            at = bs[_1465];
            if (bt[bp] > bestT)
            {
                continue;
            }
            if (at >= botLen)
            {
                return -1;
            }
            GeometryNode _1485;
            _1485.lo = asfloat(geometryBottom.Load4(at * 48 + 0));
            _1485.hi = asfloat(geometryBottom.Load4(at * 48 + 16));
            _1485.links = geometryBottom.Load4(at * 48 + 32);
            b.lo = _1485.lo;
            b.hi = _1485.hi;
            b.links = _1485.links;
            if (b.links.w == 0u)
            {
                uint c0_1 = b.links.x;
                uint c1_1 = b.links.y;
                if ((c0_1 >= botLen) || (c1_1 >= botLen))
                {
                    return -1;
                }
                GeometryNode _1518;
                _1518.lo = asfloat(geometryBottom.Load4(c0_1 * 48 + 0));
                _1518.hi = asfloat(geometryBottom.Load4(c0_1 * 48 + 16));
                _1518.links = geometryBottom.Load4(c0_1 * 48 + 32);
                param_32.lo = _1518.lo;
                param_32.hi = _1518.hi;
                param_32.links = _1518.links;
                float3 param_33 = lo;
                float3 param_34 = ld;
                float3 param_35 = botInvD;
                bool param_36 = botNonzero;
                float param_37 = nearT;
                float param_38 = bestT;
                bool _1538 = geometryBoxInv(param_32, param_33, param_34, param_35, param_36, param_37, param_38, param_39);
                float t0_1 = param_39;
                bool h0_1 = _1538;
                GeometryNode _1545;
                _1545.lo = asfloat(geometryBottom.Load4(c1_1 * 48 + 0));
                _1545.hi = asfloat(geometryBottom.Load4(c1_1 * 48 + 16));
                _1545.links = geometryBottom.Load4(c1_1 * 48 + 32);
                param_40.lo = _1545.lo;
                param_40.hi = _1545.hi;
                param_40.links = _1545.links;
                float3 param_41 = lo;
                float3 param_42 = ld;
                float3 param_43 = botInvD;
                bool param_44 = botNonzero;
                float param_45 = nearT;
                float param_46 = bestT;
                bool _1565 = geometryBoxInv(param_40, param_41, param_42, param_43, param_44, param_45, param_46, param_47);
                float t1_1 = param_47;
                bool h1_1 = _1565;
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
            bool _1656 = b.links.z > triLen;
            bool _1667;
            if (!_1656)
            {
                _1667 = b.links.w > (triLen - b.links.z);
            }
            else
            {
                _1667 = _1656;
            }
            if (_1667)
            {
                return -1;
            }
            for (uint i = 0u; i < b.links.w; i++)
            {
                GeometryTriangle _1690;
                _1690.a = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 0));
                _1690.e1 = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 16));
                _1690.e2 = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 32));
                tri.a = _1690.a;
                tri.e1 = _1690.e1;
                tri.e2 = _1690.e2;
                float3 p = cross(ld, tri.e2.xyz);
                float det = dot(tri.e1.xyz, p);
                if (det == 0.0f)
                {
                    continue;
                }
                float invDet = 1.0f / det;
                float3 v = lo - tri.a.xyz;
                float u = dot(v, p) * invDet;
                bool _1730 = isnan(u);
                bool _1736;
                if (!_1730)
                {
                    _1736 = isinf(u);
                }
                else
                {
                    _1736 = _1730;
                }
                if (_1736)
                {
                    return -1;
                }
                if ((u < 0.0f) || (u > 1.0f))
                {
                    continue;
                }
                float3 q = cross(v, tri.e1.xyz);
                float bary = dot(ld, q) * invDet;
                bool _1761 = isnan(bary);
                bool _1767;
                if (!_1761)
                {
                    _1767 = isinf(bary);
                }
                else
                {
                    _1767 = _1761;
                }
                if (_1767)
                {
                    return -1;
                }
                bool _1772 = bary < 0.0f;
                bool _1780;
                if (!_1772)
                {
                    _1780 = (u + bary) > 1.0f;
                }
                else
                {
                    _1780 = _1772;
                }
                if (_1780)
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
                bool _1814 = isnan(t);
                bool _1820;
                if (!_1814)
                {
                    _1820 = isinf(t);
                }
                else
                {
                    _1820 = _1814;
                }
                if (_1820)
                {
                    return -1;
                }
                bool _1826 = t < nearT;
                bool _1833;
                if (!_1826)
                {
                    _1833 = t > bestT;
                }
                else
                {
                    _1833 = _1826;
                }
                if (_1833)
                {
                    continue;
                }
                uint primitive = asuint(tri.a.w);
                bool _1847;
                if (found)
                {
                    _1847 = t == bestT;
                }
                else
                {
                    _1847 = found;
                }
                bool _1868;
                if (_1847)
                {
                    bool _1853 = inst.identity.y > owner;
                    bool _1867;
                    if (!_1853)
                    {
                        bool _1860 = inst.identity.y == owner;
                        bool _1866;
                        if (_1860)
                        {
                            _1866 = primitive >= bestPrimitive;
                        }
                        else
                        {
                            _1866 = _1860;
                        }
                        _1867 = _1866;
                    }
                    else
                    {
                        _1867 = _1853;
                    }
                    _1868 = _1867;
                }
                else
                {
                    _1868 = _1847;
                }
                if (_1868)
                {
                    continue;
                }
                owner = inst.identity.y;
                bestPrimitive = primitive;
                bestT = t;
                found = true;
                bestInstIdx = curInstIdx;
                bestLocalNormal = normal;
                firstA = tri.a.xyz;
                firstE1 = tri.e1.xyz;
                firstE2 = tri.e2.xyz;
            }
        }
    }
    if (!found)
    {
        return 0;
    }
    GeometryInstance _1897;
    _1897.inverse0 = asfloat(geometryInstances.Load4(bestInstIdx * 64 + 0));
    _1897.inverse1 = asfloat(geometryInstances.Load4(bestInstIdx * 64 + 16));
    _1897.inverse2 = asfloat(geometryInstances.Load4(bestInstIdx * 64 + 32));
    _1897.identity = geometryInstances.Load4(bestInstIdx * 64 + 48);
    GeometryInstance winInst;
    winInst.inverse0 = _1897.inverse0;
    winInst.inverse1 = _1897.inverse1;
    winInst.inverse2 = _1897.inverse2;
    winInst.identity = _1897.identity;
    float3 worldN = float3(dot(float3(winInst.inverse0.x, winInst.inverse1.x, winInst.inverse2.x), bestLocalNormal), dot(float3(winInst.inverse0.y, winInst.inverse1.y, winInst.inverse2.y), bestLocalNormal), dot(float3(winInst.inverse0.z, winInst.inverse1.z, winInst.inverse2.z), bestLocalNormal));
    float normalScale = max(abs(worldN.x), max(abs(worldN.y), abs(worldN.z)));
    bool _1949 = any(isnan(worldN));
    bool _1956;
    if (!_1949)
    {
        _1956 = any(isinf(worldN));
    }
    else
    {
        _1956 = _1949;
    }
    if (_1956 || (normalScale <= 0.0f))
    {
        return -1;
    }
    firstN = normalize(worldN / normalScale.xxx);
    return 1;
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
        float3 _3939 = ddgiRelocateProbeOrigin(param_5, param_6, param_7);
        originState = param_7;
        probePos = _3939;
        s_ddgi_relocated_origin = float4(probePos, originState);
        robuf.Store4(probeIdx * 16 + 0, asuint(s_ddgi_relocated_origin));
    }
    GroupMemoryBarrierWithGroupSync();
    bool _3960 = tid >= volume_RaysPerProbe;
    bool _3966;
    if (_3960)
    {
        _3966 = volume_RaySampleMode != 5;
    }
    else
    {
        _3966 = _3960;
    }
    if (_3966)
    {
        return;
    }
    probePos = s_ddgi_relocated_origin.xyz;
    originState = s_ddgi_relocated_origin.w;
    float3 _3995;
    if ((((volume_LightDirection.x * volume_LightDirection.x) + (volume_LightDirection.y * volume_LightDirection.y)) + (volume_LightDirection.z * volume_LightDirection.z)) > 9.9999999392252902907785028219223e-09f)
    {
        _3995 = normalize(-volume_LightDirection.xyz);
    }
    else
    {
        _3995 = float3(0.0f, -1.0f, 0.0f);
    }
    float3 toLight = _3995;
    uint traceRayCount = volume_RaysPerProbe;
    float3 _4025;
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
            _4025 = ddgiDepthRayDirection(param_8);
        }
        else
        {
            uint param_9 = rayId;
            uint param_10 = volume_RaysPerProbe;
            uint param_11 = volume_FrameIndex;
            uint param_12 = uint(volume_RaySampleMode);
            float3 param_13 = toLight;
            float4 _4050 = ddgiSampleRayDirection(param_9, param_10, param_11, param_12, param_13);
            _4025 = _4050.xyz;
        }
        float3 rayDir = _4025;
        bool _4054 = !depthOnly;
        bool _4061;
        if (_4054)
        {
            _4061 = volume_Albedo.w > 0.5f;
        }
        else
        {
            _4061 = _4054;
        }
        if (_4061)
        {
            uint sourceRayIdx = (group_id * volume_RaysPerProbe) + rayId;
            uint sourceBase = ((5u * volume_ProbeCountTotal) * volume_RaysPerProbe) + (4u * sourceRayIdx);
            hn.Store4((sourceBase + 0u) * 16 + 0, asuint(float4(probePos, asfloat(((volume_FrameIndex & 65535u) << 16u) | (probeIdx + 1u)))));
            hn.Store4((sourceBase + 1u) * 16 + 0, asuint(float4(rayDir, float(rayId + 1u))));
        }
        uint measuredRayIdx = (group_id * volume_RaysPerProbe) + rayId;
        float measuredDistance = -1.0f;
        float4 measuredNormal = 0.0f.xxxx;
        bool _4124 = !depthOnly;
        bool _4136;
        if (_4124)
        {
            float3 param_14 = probePos;
            float3 param_15 = rayDir;
            float param_16 = volume_RayMaxDistance;
            _4136 = measuredGeometryReady(param_14, param_15, param_16);
        }
        else
        {
            _4136 = _4124;
        }
        if (_4136)
        {
            float3 param_17 = probePos;
            float3 param_18 = rayDir;
            float param_19 = 0.0f;
            float param_20 = volume_RayMaxDistance;
            int _4162 = geometryFirstHit(param_17, param_18, param_19, param_20, param_21, param_22, param_23, param_24, param_25, param_26, param_27);
            float firstT = param_21;
            uint owner = param_22;
            uint primitive = param_23;
            float3 firstN = param_24;
            float3 firstA = param_25;
            float3 firstE1 = param_26;
            float3 firstE2 = param_27;
            int outcome = _4162;
            if (outcome == 1)
            {
                bool _4176 = !isnan(firstT);
                bool _4182;
                if (_4176)
                {
                    _4182 = !isinf(firstT);
                }
                else
                {
                    _4182 = _4176;
                }
                bool _4186 = _4182 && (firstT > 1.9999999494757503271102905273438e-05f);
                bool _4194;
                if (_4186)
                {
                    _4194 = firstT < (volume_RayMaxDistance - 1.9999999494757503271102905273438e-05f);
                }
                else
                {
                    _4194 = _4186;
                }
                bool _4197 = _4194 && (owner <= 65535u);
                bool _4204;
                if (_4197)
                {
                    _4204 = !any(isnan(firstN));
                }
                else
                {
                    _4204 = _4197;
                }
                bool _4211;
                if (_4204)
                {
                    _4211 = !any(isinf(firstN));
                }
                else
                {
                    _4211 = _4204;
                }
                bool _4218;
                if (_4211)
                {
                    _4218 = dot(firstN, firstN) > 0.25f;
                }
                else
                {
                    _4218 = _4211;
                }
                if (_4218)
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
                    GeometryNode _4247;
                    _4247.lo = asfloat(geometryTop.Load4(0));
                    _4247.hi = asfloat(geometryTop.Load4(16));
                    _4247.links = geometryTop.Load4(32);
                    param_28.lo = _4247.lo;
                    param_28.hi = _4247.hi;
                    param_28.links = _4247.links;
                    float3 param_29 = probePos;
                    float3 param_30 = rayDir;
                    float param_31 = volume_RayMaxDistance;
                    float param_32 = 3.4028234663852885981170418348452e+38f;
                    bool _4262 = geometryBox(param_28, param_29, param_30, param_31, param_32);
                    bool sceneAhead = _4262;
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

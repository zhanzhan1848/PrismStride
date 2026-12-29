// Vulkan reference: Lumen/WRCTraceSDF.comp (wrc_trace_sdf).
static const uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);

static const bool _856[3] = { false, false, false };
static const float _860[3] = { 0.0f, 0.0f, 0.0f };
static const float _862[3] = { -1.0f, -1.0f, -1.0f };

cbuffer WRCVolumeDataBlock : register(b3, space0)
{
    float4 volume_ProbeOrigin : packoffset(c0);
    uint4 volume_ProbeCounts : packoffset(c1);
    uint4 volume_ProbeMeta : packoffset(c2);
    float4 volume_TraceParams : packoffset(c3);
    float4 volume_SdfOrigins[3] : packoffset(c4);
    float4 volume_SdfVoxelSizes[3] : packoffset(c7);
    float4 volume_SdfExtents[3] : packoffset(c10);
    uint4 volume_SdfResolutionsAndCount : packoffset(c13);
    float4 volume_LightDirection : packoffset(c14);
    float4 volume_LightColor : packoffset(c15);
    float4 volume_SkyColor : packoffset(c16);
    uint4 volume_SCParams : packoffset(c17);
};

ByteAddressBuffer pul : register(t5, space0);
RWByteAddressBuffer hd : register(u4, space0);
Texture3D<float4> sdf_cascade_0 : register(t0, space0);
Texture3D<float4> sdf_cascade_1 : register(t1, space0);
Texture3D<float4> sdf_cascade_2 : register(t2, space0);

static uint3 gl_WorkGroupID;
static uint3 gl_LocalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
};

groupshared uint s_wrcInSkin;

bool isInsideCascade(float3 pos, float3 origin, float3 extent)
{
    float3 local = pos - origin;
    bool _106 = local.x >= 0.0f;
    bool _114;
    if (_106)
    {
        _114 = local.x < extent.x;
    }
    else
    {
        _114 = _106;
    }
    bool _121;
    if (_114)
    {
        _121 = local.y >= 0.0f;
    }
    else
    {
        _121 = _114;
    }
    bool _129;
    if (_121)
    {
        _129 = local.y < extent.y;
    }
    else
    {
        _129 = _121;
    }
    bool _136;
    if (_129)
    {
        _136 = local.z >= 0.0f;
    }
    else
    {
        _136 = _129;
    }
    bool _144;
    if (_136)
    {
        _144 = local.z < extent.z;
    }
    else
    {
        _144 = _136;
    }
    return _144;
}

float sampleSDFCascade(Texture3D<float4> sdfTexture, float3 worldPos, float3 cascadeOrigin, float3 cascadeExtent, uint resolution)
{
    float3 uvw = (worldPos - cascadeOrigin) / cascadeExtent;
    bool _281 = uvw.x < 0.0f;
    bool _288;
    if (!_281)
    {
        _288 = uvw.x > 1.0f;
    }
    else
    {
        _288 = _281;
    }
    bool _295;
    if (!_288)
    {
        _295 = uvw.y < 0.0f;
    }
    else
    {
        _295 = _288;
    }
    bool _302;
    if (!_295)
    {
        _302 = uvw.y > 1.0f;
    }
    else
    {
        _302 = _295;
    }
    bool _309;
    if (!_302)
    {
        _309 = uvw.z < 0.0f;
    }
    else
    {
        _309 = _302;
    }
    bool _316;
    if (!_309)
    {
        _316 = uvw.z > 1.0f;
    }
    else
    {
        _316 = _309;
    }
    if (_316)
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
    bool _551 = cc > 0u;
    bool _565;
    if (_551)
    {
        float3 param = pos;
        float3 param_1 = volume_SdfOrigins[0].xyz;
        float3 param_2 = volume_SdfExtents[0].xyz;
        _565 = isInsideCascade(param, param_1, param_2);
    }
    else
    {
        _565 = _551;
    }
    if (_565)
    {
        float3 param_3 = pos;
        float3 param_4 = volume_SdfOrigins[0].xyz;
        float3 param_5 = volume_SdfExtents[0].xyz;
        uint param_6 = volume_SdfResolutionsAndCount.x;
        return sampleSDFCascade(sdf_cascade_0, param_3, param_4, param_5, param_6);
    }
    else
    {
        bool _585 = cc > 1u;
        bool _599;
        if (_585)
        {
            float3 param_7 = pos;
            float3 param_8 = volume_SdfOrigins[1].xyz;
            float3 param_9 = volume_SdfExtents[1].xyz;
            _599 = isInsideCascade(param_7, param_8, param_9);
        }
        else
        {
            _599 = _585;
        }
        if (_599)
        {
            float3 param_10 = pos;
            float3 param_11 = volume_SdfOrigins[1].xyz;
            float3 param_12 = volume_SdfExtents[1].xyz;
            uint param_13 = volume_SdfResolutionsAndCount.y;
            return sampleSDFCascade(sdf_cascade_1, param_10, param_11, param_12, param_13);
        }
        else
        {
            bool _619 = cc > 2u;
            bool _633;
            if (_619)
            {
                float3 param_14 = pos;
                float3 param_15 = volume_SdfOrigins[2].xyz;
                float3 param_16 = volume_SdfExtents[2].xyz;
                _633 = isInsideCascade(param_14, param_15, param_16);
            }
            else
            {
                _633 = _619;
            }
            if (_633)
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

float3 wrcSampleDirection(uint k, uint count)
{
    float y = 1.0f - ((2.0f * (float(k) + 0.5f)) / float(count));
    float r = sqrt(max(1.0f - (y * y), 0.0f));
    float ga = 2.3999631404876708984375f;
    float a = ga * float(k);
    return float3(cos(a) * r, y, sin(a) * r);
}

bool clipRayToSdfBox(float3 o, float3 d, float3 bmin, float3 extent, float rayMax, inout float tEnter, inout float tExit)
{
    float t0 = 0.0f;
    float t1 = rayMax;
    float3 bmax = bmin + extent;
    for (int a = 0; a < 3; a++)
    {
        if (abs(d[a]) < 9.9999999600419720025001879548654e-13f)
        {
            bool _180 = o[a] < bmin[a];
            bool _191;
            if (!_180)
            {
                _191 = o[a] >= bmax[a];
            }
            else
            {
                _191 = _180;
            }
            if (_191)
            {
                tEnter = 0.0f;
                tExit = -1.0f;
                return false;
            }
        }
        else
        {
            float invD = 1.0f / d[a];
            float a0 = (bmin[a] - o[a]) * invD;
            float a1 = (bmax[a] - o[a]) * invD;
            t0 = max(t0, min(a0, a1));
            t1 = min(t1, max(a0, a1));
            if (t0 > t1)
            {
                tEnter = 0.0f;
                tExit = -1.0f;
                return false;
            }
        }
    }
    tEnter = t0;
    tExit = t1;
    return true;
}

bool isCascadeContained(float3 innerMin, float3 innerExt, float3 outerMin, float3 outerExt)
{
    float3 innerMax = innerMin + innerExt;
    float3 outerMax = outerMin + outerExt;
    float3 _259 = outerMin - 9.9999997473787516355514526367188e-06f.xxx;
    bool _262 = all(bool3(innerMin.x >= _259.x, innerMin.y >= _259.y, innerMin.z >= _259.z));
    bool _270;
    if (_262)
    {
        float3 _267 = outerMax + 9.9999997473787516355514526367188e-06f.xxx;
        _270 = all(bool3(innerMax.x <= _267.x, innerMax.y <= _267.y, innerMax.z <= _267.z));
    }
    else
    {
        _270 = _262;
    }
    return _270;
}

float sampleSDFCascadeByIndex(uint c, float3 pos)
{
    if (c == 0u)
    {
        float3 param = pos;
        float3 param_1 = volume_SdfOrigins[0].xyz;
        float3 param_2 = volume_SdfExtents[0].xyz;
        uint param_3 = volume_SdfResolutionsAndCount.x;
        return sampleSDFCascade(sdf_cascade_0, param, param_1, param_2, param_3);
    }
    else
    {
        if (c == 1u)
        {
            float3 param_4 = pos;
            float3 param_5 = volume_SdfOrigins[1].xyz;
            float3 param_6 = volume_SdfExtents[1].xyz;
            uint param_7 = volume_SdfResolutionsAndCount.y;
            return sampleSDFCascade(sdf_cascade_1, param_4, param_5, param_6, param_7);
        }
    }
    float3 param_8 = pos;
    float3 param_9 = volume_SdfOrigins[2].xyz;
    float3 param_10 = volume_SdfExtents[2].xyz;
    uint param_11 = volume_SdfResolutionsAndCount.z;
    return sampleSDFCascade(sdf_cascade_2, param_8, param_9, param_10, param_11);
}

void comp_main()
{
    uint tid = (gl_LocalInvocationID.y * 8u) + gl_LocalInvocationID.x;
    uint group_id = gl_WorkGroupID.x;
    if (group_id >= volume_ProbeMeta.w)
    {
        return;
    }
    uint probeIdx = pul.Load(group_id * 4 + 0);
    if (probeIdx >= volume_ProbeMeta.y)
    {
        return;
    }
    bool laneActive = tid < volume_ProbeMeta.x;
    uint3 counts = volume_ProbeCounts.xyz;
    uint pz = probeIdx / (counts.x * counts.y);
    uint rem = probeIdx % (counts.x * counts.y);
    uint py = rem / counts.x;
    uint px = rem % counts.x;
    float3 probePos = volume_ProbeOrigin.xyz + (float3(float(px), float(py), float(pz)) * volume_ProbeOrigin.w);
    if (tid == 0u)
    {
        float3 param = probePos;
        float d0 = sampleBestSDF(param);
        hd.Store(((volume_ProbeMeta.w * volume_ProbeMeta.x) + group_id) * 4 + 0, asuint((d0 >= 1000000000.0f) ? 1000000000.0f : d0));
        float wrcSkin = max(volume_SdfVoxelSizes[0].x * 1.5f, volume_ProbeOrigin.w * 0.0500000007450580596923828125f);
        s_wrcInSkin = uint((d0 >= 0.0f) && (d0 < wrcSkin));
    }
    GroupMemoryBarrierWithGroupSync();
    bool probeInSkin = s_wrcInSkin != 0u;
    if (laneActive)
    {
        uint param_1 = tid;
        uint param_2 = volume_ProbeMeta.x;
        float3 rayDir = wrcSampleDirection(param_1, param_2);
        float t = 0.0f;
        float hitDistance = -1.0f;
        float hitThreshold = max(volume_SdfVoxelSizes[0].x * 1.25f, 0.449999988079071044921875f);
        float minStep = volume_SdfVoxelSizes[0].x * 0.25f;
        uint cc = min(3u, volume_SdfResolutionsAndCount.w);
        uint _825;
        if (cc > 0u)
        {
            _825 = cc - 1u;
        }
        else
        {
            _825 = 0u;
        }
        uint coarsest = _825;
        float fallbackStride = volume_SdfExtents[coarsest].x * 0.100000001490116119384765625f;
        float prevD = 3.3999999521443642490773241379936e+38f;
        float prevT = 0.0f;
        bool clearedSkin = false;
        bool signedCoarseField = volume_ProbeCounts.w != 0u;
        float tLimit = volume_TraceParams.x;
        bool clipActive = false;
        bool skipMarch = false;
        bool monotonicNested = false;
        uint minCascade = 0u;
        bool cHit[3] = _856;
        float cEnter[3] = _860;
        float cExit[3] = _862;
        if (probeInSkin)
        {
            hitDistance = -1.0f;
            skipMarch = true;
        }
        else
        {
            if (cc == 1u)
            {
                float tEnter = 0.0f;
                float tExit = 0.0f;
                float3 param_3 = probePos;
                float3 param_4 = rayDir;
                float3 param_5 = volume_SdfOrigins[0].xyz;
                float3 param_6 = volume_SdfExtents[0].xyz;
                float param_7 = volume_TraceParams.x;
                float param_8;
                float param_9;
                bool _890 = clipRayToSdfBox(param_3, param_4, param_5, param_6, param_7, param_8, param_9);
                tEnter = param_8;
                tExit = param_9;
                if (!_890)
                {
                    hitDistance = -2.0f;
                    skipMarch = true;
                }
                else
                {
                    clipActive = true;
                    if (tEnter > 0.0f)
                    {
                        t = tEnter + 9.9999997473787516355514526367188e-05f;
                        prevT = t;
                        clearedSkin = true;
                    }
                    tLimit = min(volume_TraceParams.x, tExit);
                }
            }
            else
            {
                if (cc > 1u)
                {
                    bool anyHit = false;
                    float uEnter = volume_TraceParams.x;
                    float uExit = -1.0f;
                    float param_15;
                    float param_16;
                    for (uint c = 0u; c < cc; c++)
                    {
                        float e0 = 0.0f;
                        float e1 = -1.0f;
                        float3 param_10 = probePos;
                        float3 param_11 = rayDir;
                        float3 param_12 = volume_SdfOrigins[c].xyz;
                        float3 param_13 = volume_SdfExtents[c].xyz;
                        float param_14 = volume_TraceParams.x;
                        bool _950 = clipRayToSdfBox(param_10, param_11, param_12, param_13, param_14, param_15, param_16);
                        e0 = param_15;
                        e1 = param_16;
                        if (_950)
                        {
                            cHit[c] = true;
                            cEnter[c] = e0;
                            cExit[c] = e1;
                            anyHit = true;
                            uEnter = min(uEnter, e0);
                            uExit = max(uExit, e1);
                        }
                    }
                    if (!anyHit)
                    {
                        hitDistance = -2.0f;
                        skipMarch = true;
                    }
                    else
                    {
                        clipActive = true;
                        if (uEnter > 0.0f)
                        {
                            t = uEnter + 9.9999997473787516355514526367188e-05f;
                            prevT = t;
                            clearedSkin = true;
                        }
                        tLimit = min(volume_TraceParams.x, uExit);
                        float3 param_17 = volume_SdfOrigins[0].xyz;
                        float3 param_18 = volume_SdfExtents[0].xyz;
                        float3 param_19 = volume_SdfOrigins[1].xyz;
                        float3 param_20 = volume_SdfExtents[1].xyz;
                        bool nested = isCascadeContained(param_17, param_18, param_19, param_20);
                        if (nested && (cc > 2u))
                        {
                            float3 param_21 = volume_SdfOrigins[1].xyz;
                            float3 param_22 = volume_SdfExtents[1].xyz;
                            float3 param_23 = volume_SdfOrigins[2].xyz;
                            float3 param_24 = volume_SdfExtents[2].xyz;
                            nested = isCascadeContained(param_21, param_22, param_23, param_24);
                        }
                        bool _1031 = nested && cHit[0];
                        bool _1045;
                        if (_1031)
                        {
                            float3 param_25 = probePos;
                            float3 param_26 = volume_SdfOrigins[0].xyz;
                            float3 param_27 = volume_SdfExtents[0].xyz;
                            _1045 = isInsideCascade(param_25, param_26, param_27);
                        }
                        else
                        {
                            _1045 = _1031;
                        }
                        monotonicNested = _1045;
                    }
                }
            }
        }
        float advance;
        for (uint _step = 0u; (!skipMarch) && (_step < 48u); _step++)
        {
            if (t > tLimit)
            {
                hitDistance = -2.0f;
                break;
            }
            float3 pos = probePos + (rayDir * t);
            float d = 10000000000.0f;
            if (monotonicNested)
            {
                for (;;)
                {
                    bool _1081 = minCascade < cc;
                    bool _1089;
                    if (_1081)
                    {
                        _1089 = t >= cExit[minCascade];
                    }
                    else
                    {
                        _1089 = _1081;
                    }
                    if (_1089)
                    {
                        minCascade++;
                        continue;
                    }
                    else
                    {
                        break;
                    }
                }
                if (minCascade >= cc)
                {
                    hitDistance = -2.0f;
                    break;
                }
                uint param_28 = minCascade;
                float3 param_29 = pos;
                d = sampleSDFCascadeByIndex(param_28, param_29);
            }
            else
            {
                if (clipActive && (cc > 1u))
                {
                    for (uint c_1 = 0u; c_1 < cc; c_1++)
                    {
                        bool _1129;
                        if (cHit[c_1])
                        {
                            _1129 = t >= cEnter[c_1];
                        }
                        else
                        {
                            _1129 = cHit[c_1];
                        }
                        bool _1137;
                        if (_1129)
                        {
                            _1137 = t < cExit[c_1];
                        }
                        else
                        {
                            _1137 = _1129;
                        }
                        if (_1137)
                        {
                            uint param_30 = c_1;
                            float3 param_31 = pos;
                            d = sampleSDFCascadeByIndex(param_30, param_31);
                            break;
                        }
                    }
                }
                else
                {
                    float3 param_32 = pos;
                    d = sampleBestSDF(param_32);
                }
            }
            if (d >= 1000000000.0f)
            {
                if (clipActive)
                {
                    hitDistance = -2.0f;
                    break;
                }
                t += fallbackStride;
                if (t > volume_TraceParams.x)
                {
                    hitDistance = -2.0f;
                    break;
                }
                continue;
            }
            if ((((signedCoarseField && clearedSkin) && (d <= 0.0f)) && (prevD > 0.0f)) && (prevD < 1000000000.0f))
            {
                float tLo = prevT;
                float tHi = t;
                for (int b = 0; b < 5; b++)
                {
                    float tMid = 0.5f * (tLo + tHi);
                    float3 param_33 = probePos + (rayDir * tMid);
                    float dMid = sampleBestSDF(param_33);
                    if (dMid <= 0.0f)
                    {
                        tHi = tMid;
                    }
                    else
                    {
                        tLo = tMid;
                    }
                }
                hitDistance = tHi;
                break;
            }
            if (d < hitThreshold)
            {
                if (!clearedSkin)
                {
                    t += max(d, minStep);
                    if (t > tLimit)
                    {
                        hitDistance = -2.0f;
                        break;
                    }
                    continue;
                }
                hitDistance = t;
                break;
            }
            clearedSkin = true;
            if ((d > 6.0f) && (d >= prevD))
            {
                advance = d * 1.5f;
            }
            else
            {
                advance = clamp(d, minStep, max(volume_SdfVoxelSizes[0].x * 2.0f, 0.20000000298023223876953125f));
            }
            prevD = d;
            prevT = t;
            t += advance;
            if (t > tLimit)
            {
                hitDistance = -2.0f;
                break;
            }
        }
        hd.Store(((group_id * volume_ProbeMeta.x) + tid) * 4 + 0, asuint(hitDistance));
    }
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    comp_main();
}

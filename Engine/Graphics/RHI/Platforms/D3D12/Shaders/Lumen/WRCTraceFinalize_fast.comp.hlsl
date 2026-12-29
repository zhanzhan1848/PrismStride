// Vulkan reference: Lumen/WRCTraceFinalize.comp (wrc_trace_finalize).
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

static const uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);

struct SurfaceCacheCardLookup
{
    float4 aabb_min;
    float4 aabb_max;
    uint card_start;
    uint card_count;
    uint _pad0;
    uint _pad1;
};

cbuffer WRCVolumeDataBlock : register(b2, space0)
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
    float4 volume_SCQueryParams : packoffset(c18);
};

ByteAddressBuffer scgo : register(t8, space0);
ByteAddressBuffer pul : register(t5, space0);
ByteAddressBuffer hd : register(t3, space0);
RWByteAddressBuffer dbg : register(u10, space0);
ByteAddressBuffer scgc : register(t9, space0);
ByteAddressBuffer cd : register(t7, space0);
RWByteAddressBuffer _1548 : register(u12, space0);
RWByteAddressBuffer bins : register(u11, space0);
RWByteAddressBuffer rd : register(u4, space0);
ByteAddressBuffer cl : register(t6, space0);
Texture2D<float4> lighting_atlas : register(t0, space0);
Texture2D<float4> depth_atlas : register(t1, space0);

static uint3 gl_WorkGroupID;
static uint3 gl_LocalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
};

groupshared uint s_wrcGridHdr[12];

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
    bool _751 = g.x < 0.0f;
    bool _758;
    if (!_751)
    {
        _758 = g.y < 0.0f;
    }
    else
    {
        _758 = _751;
    }
    bool _765;
    if (!_758)
    {
        _765 = g.z < 0.0f;
    }
    else
    {
        _765 = _758;
    }
    if (_765)
    {
        return 4294967295u;
    }
    uint3 c = uint3(g);
    bool _777 = c.x >= gp.dims.x;
    bool _786;
    if (!_777)
    {
        _786 = c.y >= gp.dims.y;
    }
    else
    {
        _786 = _777;
    }
    bool _795;
    if (!_786)
    {
        _795 = c.z >= gp.dims.z;
    }
    else
    {
        _795 = _786;
    }
    if (_795)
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
    float3 _497;
    if (axis == 0u)
    {
        _497 = float3(s, 0.0f, 0.0f);
    }
    else
    {
        float3 _505;
        if (axis == 1u)
        {
            _505 = float3(0.0f, s, 0.0f);
        }
        else
        {
            _505 = float3(0.0f, 0.0f, s);
        }
        _497 = _505;
    }
    return _497;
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
        float _330;
        if (axis == 0u)
        {
            _330 = card.extent.y;
        }
        else
        {
            float _338;
            if (axis == 1u)
            {
                _338 = card.extent.x;
            }
            else
            {
                _338 = card.extent.x;
            }
            _330 = _338;
        }
        float eu = _330;
        float _351;
        if (axis == 0u)
        {
            _351 = card.extent.z;
        }
        else
        {
            float _359;
            if (axis == 1u)
            {
                _359 = card.extent.z;
            }
            else
            {
                _359 = card.extent.y;
            }
            _351 = _359;
        }
        float ev = _351;
        float _372;
        if (eu > 9.9999997473787516355514526367188e-05f)
        {
            _372 = pad_m / (eu * 2.0f);
        }
        else
        {
            _372 = 0.0f;
        }
        padU = _372;
        float _383;
        if (ev > 9.9999997473787516355514526367188e-05f)
        {
            _383 = pad_m / (ev * 2.0f);
        }
        else
        {
            _383 = 0.0f;
        }
        padV = _383;
    }
    bool _397 = u < ((-margin_uv) - padU);
    bool _407;
    if (!_397)
    {
        _407 = u >= ((1.0f + margin_uv) + padU);
    }
    else
    {
        _407 = _397;
    }
    bool _417;
    if (!_407)
    {
        _417 = v < ((-margin_uv) - padV);
    }
    else
    {
        _417 = _407;
    }
    bool _427;
    if (!_417)
    {
        _427 = v >= ((1.0f + margin_uv) + padV);
    }
    else
    {
        _427 = _417;
    }
    if (_427)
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
    bool _533 = worldToCardUVMarginPad(param, param_1, param_2, param_3, param_4);
    float2 atlasUV = param_2;
    if (!_533)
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
    bool _599 = isnan(depth);
    bool _605;
    if (!_599)
    {
        _605 = isinf(depth);
    }
    else
    {
        _605 = _599;
    }
    if (_605 || (depth < 0.0f))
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
    bool _686 = any(isnan(c));
    bool _693;
    if (!_686)
    {
        _693 = any(isinf(c));
    }
    else
    {
        _693 = _686;
    }
    if (_693)
    {
        outReject = 6u;
        return false;
    }
    outRadiance = c;
    outKey = (perp + (0.5f * abs(along))) + (hintPenalty * ((perp + abs(along)) + max(tolFloor, 0.0500000007450580596923828125f)));
    return true;
}

uint wrcRejectBin(SCGridParams gp, float3 p)
{
    float3 g = (p - gp.grid_min) / max(gp.grid_max - gp.grid_min, 0.001000000047497451305389404296875f.xxx);
    uint3 c = uint3(clamp(g * 8.0f, 0.0f.xxx, 7.0f.xxx));
    return c.x + (8u * (c.y + (8u * c.z)));
}

SCGridParams wrcGridLoad()
{
    uint4 param = uint4(scgo.Load(0), scgo.Load(4), scgo.Load(8), scgo.Load(12));
    uint4 param_1 = uint4(scgo.Load(16), scgo.Load(20), scgo.Load(24), scgo.Load(28));
    uint4 param_2 = uint4(scgo.Load(32), scgo.Load(36), scgo.Load(40), scgo.Load(44));
    return scGridDecode(param, param_1, param_2);
}

bool worldToCardUVMargin(float3 world_pos, SurfaceCacheCard card, out float2 out_uv, float margin_uv)
{
    float3 param = world_pos;
    SurfaceCacheCard param_1 = card;
    float param_3 = margin_uv;
    float param_4 = 0.0f;
    float2 param_2;
    bool _467 = worldToCardUVMarginPad(param, param_1, param_2, param_3, param_4);
    out_uv = param_2;
    return _467;
}

bool worldToCardUV(float3 world_pos, SurfaceCacheCard card, out float2 out_uv)
{
    float3 param = world_pos;
    SurfaceCacheCard param_1 = card;
    float param_3 = 0.0f;
    float2 param_2;
    bool _477 = worldToCardUVMargin(param, param_1, param_2, param_3);
    out_uv = param_2;
    return _477;
}

float3 wrcSampleAtlasBilinear(float2 uvPx)
{
    float atlasSize = float(volume_SCParams.y);
    float2 coord = clamp(uvPx, 0.0f.xx, (atlasSize - 1.0f).xx) - 0.5f.xx;
    int2 base = int2(int(floor(coord.x)), int(floor(coord.y)));
    float2 f = clamp(frac(coord), 0.0f.xx, 1.0f.xx);
    int maxC = int(atlasSize) - 1;
    float3 c00 = lighting_atlas.Load(int3(clamp(base, int2(0, 0), maxC.xx), 0)).xyz;
    float3 c10 = lighting_atlas.Load(int3(clamp(base + int2(1, 0), int2(0, 0), maxC.xx), 0)).xyz;
    float3 c01 = lighting_atlas.Load(int3(clamp(base + int2(0, 1), int2(0, 0), maxC.xx), 0)).xyz;
    float3 c11 = lighting_atlas.Load(int3(clamp(base + int2(1, 1), int2(0, 0), maxC.xx), 0)).xyz;
    return ((((c00 * (1.0f - f.x)) * (1.0f - f.y)) + ((c10 * f.x) * (1.0f - f.y))) + ((c01 * (1.0f - f.x)) * f.y)) + ((c11 * f.x) * f.y);
}

float3 EvaluateSkyBase(float3 dir)
{
    float up = clamp(dir.y, 0.0f, 1.0f);
    float3 horizonCol = float3(4.400000095367431640625f, 4.19999980926513671875f, 3.7999999523162841796875f);
    float3 zenithCol = float3(5.5f, 5.7600002288818359375f, 6.0f);
    return lerp(horizonCol, zenithCol, pow(up, 0.449999988079071044921875f).xxx);
}

void comp_main()
{
    uint tid = (gl_LocalInvocationID.y * 8u) + gl_LocalInvocationID.x;
    uint group_id = gl_WorkGroupID.x;
    if (tid < 12u)
    {
        uint _1057;
        if (volume_SCParams.z != 0u)
        {
            _1057 = scgo.Load(tid * 4 + 0);
        }
        else
        {
            _1057 = 0u;
        }
        s_wrcGridHdr[tid] = _1057;
    }
    GroupMemoryBarrierWithGroupSync();
    if (group_id >= volume_ProbeMeta.w)
    {
        return;
    }
    if (tid >= volume_ProbeMeta.x)
    {
        return;
    }
    uint probeIdx = pul.Load(group_id * 4 + 0);
    if (probeIdx >= volume_ProbeMeta.y)
    {
        return;
    }
    uint globalRayIdx = (group_id * volume_ProbeMeta.x) + tid;
    float hitDistance = asfloat(hd.Load(globalRayIdx * 4 + 0));
    uint3 counts = volume_ProbeCounts.xyz;
    uint pz = probeIdx / (counts.x * counts.y);
    uint rem = probeIdx % (counts.x * counts.y);
    uint py = rem / counts.x;
    uint px = rem % counts.x;
    float3 probePos = volume_ProbeOrigin.xyz + (float3(float(px), float(py), float(pz)) * volume_ProbeOrigin.w);
    float y = 1.0f - ((2.0f * (float(tid) + 0.5f)) / float(volume_ProbeMeta.x));
    float r = sqrt(max(1.0f - (y * y), 0.0f));
    float ga = 2.3999631404876708984375f;
    float a = ga * float(tid);
    float3 rayDir = float3(cos(a) * r, y, sin(a) * r);
    float4 result = float4(0.0f, 0.0f, 0.0f, hitDistance);
    if (hitDistance >= 0.0f)
    {
        float3 hitPos = probePos + (rayDir * hitDistance);
        float bestKey = 1000000015047466219876688855040.0f;
        bool found = false;
        if (volume_SCParams.w != 0u)
        {
            uint _1223;
            dbg.InterlockedAdd(0, 1u, _1223);
        }
        if (volume_SCParams.z != 0u)
        {
            if (volume_SCParams.w != 0u)
            {
                uint _1235;
                dbg.InterlockedAdd(4, 1u, _1235);
            }
            uint deviceReads = 0u;
            uint4 param = uint4(s_wrcGridHdr[0], s_wrcGridHdr[1], s_wrcGridHdr[2], s_wrcGridHdr[3]);
            uint4 param_1 = uint4(s_wrcGridHdr[4], s_wrcGridHdr[5], s_wrcGridHdr[6], s_wrcGridHdr[7]);
            uint4 param_2 = uint4(s_wrcGridHdr[8], s_wrcGridHdr[9], s_wrcGridHdr[10], s_wrcGridHdr[11]);
            SCGridParams gp = scGridDecode(param, param_1, param_2);
            float _1274;
            if (volume_SCQueryParams.x > 0.0f)
            {
                _1274 = volume_SCQueryParams.x;
            }
            else
            {
                _1274 = max(volume_SdfVoxelSizes[0].x * 1.25f, 0.89999997615814208984375f);
            }
            float kQueryTol = _1274;
            bool dbgOn = volume_SCParams.w != 0u;
            SCGridParams param_3 = gp;
            float3 param_4 = hitPos;
            uint cell = scGridCellIndex(param_3, param_4);
            if (cell != 4294967295u)
            {
                if (volume_SCParams.w != 0u)
                {
                    uint _1307;
                    dbg.InterlockedAdd(8, 1u, _1307);
                }
                uint begin = scgo.Load((16u + cell) * 4 + 0);
                uint end = scgo.Load((17u + cell) * 4 + 0);
                bool _1323 = (end - begin) > 16u;
                bool _1329;
                if (_1323)
                {
                    _1329 = volume_SCParams.w != 0u;
                }
                else
                {
                    _1329 = _1323;
                }
                if (_1329)
                {
                    uint _1333;
                    dbg.InterlockedAdd(56, 1u, _1333);
                }
                SurfaceCacheCard card;
                float3 param_12;
                float param_13;
                uint param_14;
                float2 param_17;
                float3 param_26;
                float param_27;
                uint param_28;
                for (uint gi = begin; (gi < end) && (deviceReads < 16u); gi++)
                {
                    uint cardIdx = scgc.Load(gi * 4 + 0);
                    if (cardIdx >= 4096u)
                    {
                        continue;
                    }
                    SurfaceCacheCard _1370;
                    _1370.center = asfloat(cd.Load4(cardIdx * 64 + 0));
                    _1370.extent = asfloat(cd.Load4(cardIdx * 64 + 16));
                    _1370.axis_direction = cd.Load(cardIdx * 64 + 32);
                    _1370.resolution = cd.Load(cardIdx * 64 + 36);
                    _1370.atlas_offset_x = cd.Load(cardIdx * 64 + 40);
                    _1370.atlas_offset_y = cd.Load(cardIdx * 64 + 44);
                    _1370.mesh_instance_id = cd.Load(cardIdx * 64 + 48);
                    _1370.static_mesh_slot = cd.Load(cardIdx * 64 + 52);
                    _1370.flags = cd.Load(cardIdx * 64 + 56);
                    _1370.page_card = cd.Load(cardIdx * 64 + 60);
                    card.center = _1370.center;
                    card.extent = _1370.extent;
                    card.axis_direction = _1370.axis_direction;
                    card.resolution = _1370.resolution;
                    card.atlas_offset_x = _1370.atlas_offset_x;
                    card.atlas_offset_y = _1370.atlas_offset_y;
                    card.mesh_instance_id = _1370.mesh_instance_id;
                    card.static_mesh_slot = _1370.static_mesh_slot;
                    card.flags = _1370.flags;
                    card.page_card = _1370.page_card;
                    deviceReads++;
                    if (!dbgOn)
                    {
                        SurfaceCacheCard param_5 = card;
                        if (dot(scCardFaceNormal(param_5), -rayDir) >= 0.0f)
                        {
                            continue;
                        }
                        SurfaceCacheCard param_6 = card;
                        float3 param_7 = hitPos;
                        float3 param_8 = -rayDir;
                        float param_9 = kQueryTol;
                        float param_10 = volume_SCQueryParams.y;
                        float3 param_11 = 0.0f.xxx;
                        bool _1427 = scQueryCardCandidateDbg(param_6, param_7, param_8, param_9, param_10, depth_atlas, lighting_atlas, param_11, param_12, param_13, param_14);
                        float3 scRadiance = param_12;
                        float key = param_13;
                        uint reject = param_14;
                        if (_1427)
                        {
                            if (key < bestKey)
                            {
                                bestKey = key;
                                result.x = scRadiance.x;
                                result.y = scRadiance.y;
                                result.z = scRadiance.z;
                                found = true;
                            }
                        }
                        continue;
                    }
                    if (volume_SCParams.w != 0u)
                    {
                        uint _1453;
                        dbg.InterlockedAdd(16, 1u, _1453);
                    }
                    float3 param_15 = hitPos;
                    SurfaceCacheCard param_16 = card;
                    float param_18 = 0.0f;
                    float param_19 = 0.0f;
                    bool _1463 = worldToCardUVMarginPad(param_15, param_16, param_17, param_18, param_19);
                    float2 strictUV = param_17;
                    bool strictIn = _1463;
                    SurfaceCacheCard param_20 = card;
                    float3 param_21 = hitPos;
                    float3 param_22 = -rayDir;
                    float param_23 = kQueryTol;
                    float param_24 = volume_SCQueryParams.y;
                    float3 param_25 = 0.0f.xxx;
                    bool _1484 = scQueryCardCandidateDbg(param_20, param_21, param_22, param_23, param_24, depth_atlas, lighting_atlas, param_25, param_26, param_27, param_28);
                    float3 scRadiance_1 = param_26;
                    float key_1 = param_27;
                    uint reject_1 = param_28;
                    if (_1484)
                    {
                        if (volume_SCParams.w != 0u)
                        {
                            uint _1496;
                            dbg.InterlockedAdd(60, 1u, _1496);
                            if (!strictIn)
                            {
                                uint _1502;
                                dbg.InterlockedAdd(36, 1u, _1502);
                            }
                        }
                        if (key_1 < bestKey)
                        {
                            bestKey = key_1;
                            result.x = scRadiance_1.x;
                            result.y = scRadiance_1.y;
                            result.z = scRadiance_1.z;
                            found = true;
                            if (volume_SCParams.w != 0u)
                            {
                                uint _1522;
                                dbg.InterlockedAdd(12, 1u, _1522);
                            }
                        }
                    }
                    else
                    {
                        if (volume_SCParams.w != 0u)
                        {
                            if (reject_1 == 1u)
                            {
                                uint _1534;
                                dbg.InterlockedAdd(20, 1u, _1534);
                                if (!strictIn)
                                {
                                    uint _1540;
                                    dbg.InterlockedAdd(32, 1u, _1540);
                                }
                                if (cardIdx < 4096u)
                                {
                                    uint _1551;
                                    _1548.InterlockedAdd(cardIdx * 4 + 0, 1u, _1551);
                                }
                                SCGridParams param_29 = gp;
                                float3 param_30 = hitPos;
                                uint rb = wrcRejectBin(param_29, param_30);
                                uint _1565;
                                bins.InterlockedAdd(rb * 16 + 0, 1u, _1565);
                                uint _1568;
                                bins.InterlockedAdd(rb * 16 + 4, 1u, _1568);
                            }
                            else
                            {
                                if ((reject_1 == 2u) || (reject_1 == 7u))
                                {
                                    uint _1578;
                                    dbg.InterlockedAdd(24, 1u, _1578);
                                }
                                else
                                {
                                    if (reject_1 == 3u)
                                    {
                                        uint _1585;
                                        dbg.InterlockedAdd(48, 1u, _1585);
                                    }
                                    else
                                    {
                                        if (reject_1 == 4u)
                                        {
                                            uint _1592;
                                            dbg.InterlockedAdd(40, 1u, _1592);
                                            SCGridParams param_31 = gp;
                                            float3 param_32 = hitPos;
                                            uint _1599;
                                            bins.InterlockedAdd(wrcRejectBin(param_31, param_32) * 16 + 8, 1u, _1599);
                                        }
                                        else
                                        {
                                            if (reject_1 == 5u)
                                            {
                                                uint _1606;
                                                dbg.InterlockedAdd(44, 1u, _1606);
                                                SCGridParams param_33 = gp;
                                                float3 param_34 = hitPos;
                                                uint _1613;
                                                bins.InterlockedAdd(wrcRejectBin(param_33, param_34) * 16 + 8, 1u, _1613);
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
        bool _1622;
        if (found)
        {
            _1622 = volume_SCParams.w != 0u;
        }
        else
        {
            _1622 = found;
        }
        if (_1622)
        {
            uint _1626;
            dbg.InterlockedAdd(28, 1u, _1626);
        }
        if (!found)
        {
            result.x = 0.0f;
            result.y = 0.0f;
            result.z = 0.0f;
            float fbK = volume_SCQueryParams.z;
            bool _1641 = fbK > 0.0f;
            bool _1647;
            if (_1641)
            {
                _1647 = volume_SCParams.z != 0u;
            }
            else
            {
                _1647 = _1641;
            }
            if (_1647)
            {
                uint deviceReads_1 = 0u;
                SCGridParams gpF = wrcGridLoad();
                SCGridParams param_35 = gpF;
                float3 param_36 = probePos;
                uint cellF = scGridCellIndex(param_35, param_36);
                if (cellF != 4294967295u)
                {
                    uint beginF = scgo.Load((16u + cellF) * 4 + 0);
                    uint endF = scgo.Load((17u + cellF) * 4 + 0);
                    SurfaceCacheCard cardF;
                    float2 param_39;
                    for (uint gi_1 = beginF; (gi_1 < endF) && (deviceReads_1 < 8u); gi_1++)
                    {
                        uint cardIdx_1 = scgc.Load(gi_1 * 4 + 0);
                        if (cardIdx_1 >= 4096u)
                        {
                            continue;
                        }
                        SurfaceCacheCard _1698;
                        _1698.center = asfloat(cd.Load4(cardIdx_1 * 64 + 0));
                        _1698.extent = asfloat(cd.Load4(cardIdx_1 * 64 + 16));
                        _1698.axis_direction = cd.Load(cardIdx_1 * 64 + 32);
                        _1698.resolution = cd.Load(cardIdx_1 * 64 + 36);
                        _1698.atlas_offset_x = cd.Load(cardIdx_1 * 64 + 40);
                        _1698.atlas_offset_y = cd.Load(cardIdx_1 * 64 + 44);
                        _1698.mesh_instance_id = cd.Load(cardIdx_1 * 64 + 48);
                        _1698.static_mesh_slot = cd.Load(cardIdx_1 * 64 + 52);
                        _1698.flags = cd.Load(cardIdx_1 * 64 + 56);
                        _1698.page_card = cd.Load(cardIdx_1 * 64 + 60);
                        cardF.center = _1698.center;
                        cardF.extent = _1698.extent;
                        cardF.axis_direction = _1698.axis_direction;
                        cardF.resolution = _1698.resolution;
                        cardF.atlas_offset_x = _1698.atlas_offset_x;
                        cardF.atlas_offset_y = _1698.atlas_offset_y;
                        cardF.mesh_instance_id = _1698.mesh_instance_id;
                        cardF.static_mesh_slot = _1698.static_mesh_slot;
                        cardF.flags = _1698.flags;
                        cardF.page_card = _1698.page_card;
                        deviceReads_1++;
                        float3 param_37 = probePos;
                        SurfaceCacheCard param_38 = cardF;
                        bool _1727 = worldToCardUV(param_37, param_38, param_39);
                        float2 atlasUVF = param_39;
                        if (_1727)
                        {
                            float2 param_40 = atlasUVF;
                            float3 fbRad = wrcSampleAtlasBilinear(param_40);
                            if (dot(fbRad, fbRad) > 9.9999997473787516355514526367188e-05f)
                            {
                                float3 param_41 = rayDir;
                                float3 capF = ((EvaluateSkyBase(param_41) * volume_SkyColor.xyz) * volume_SkyColor.w) * fbK;
                                float3 _1756 = min(fbRad, capF);
                                result.x = _1756.x;
                                result.y = _1756.y;
                                result.z = _1756.z;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    else
    {
        if (hitDistance <= (-1.5f))
        {
            float3 param_42 = rayDir;
            float3 _1781 = (EvaluateSkyBase(param_42) * volume_SkyColor.xyz) * volume_SkyColor.w;
            result.x = _1781.x;
            result.y = _1781.y;
            result.z = _1781.z;
        }
        else
        {
            bool found_1 = false;
            if (volume_SCParams.z != 0u)
            {
                uint deviceReads_2 = 0u;
                SCGridParams gp_1 = wrcGridLoad();
                SCGridParams param_43 = gp_1;
                float3 param_44 = probePos;
                uint cell_1 = scGridCellIndex(param_43, param_44);
                if (cell_1 != 4294967295u)
                {
                    uint begin_1 = scgo.Load((16u + cell_1) * 4 + 0);
                    uint end_1 = scgo.Load((17u + cell_1) * 4 + 0);
                    SurfaceCacheCard card_1;
                    float2 param_47;
                    for (uint gi_2 = begin_1; (gi_2 < end_1) && (deviceReads_2 < 8u); gi_2++)
                    {
                        uint cardIdx_2 = scgc.Load(gi_2 * 4 + 0);
                        if (cardIdx_2 >= 4096u)
                        {
                            continue;
                        }
                        SurfaceCacheCard _1843;
                        _1843.center = asfloat(cd.Load4(cardIdx_2 * 64 + 0));
                        _1843.extent = asfloat(cd.Load4(cardIdx_2 * 64 + 16));
                        _1843.axis_direction = cd.Load(cardIdx_2 * 64 + 32);
                        _1843.resolution = cd.Load(cardIdx_2 * 64 + 36);
                        _1843.atlas_offset_x = cd.Load(cardIdx_2 * 64 + 40);
                        _1843.atlas_offset_y = cd.Load(cardIdx_2 * 64 + 44);
                        _1843.mesh_instance_id = cd.Load(cardIdx_2 * 64 + 48);
                        _1843.static_mesh_slot = cd.Load(cardIdx_2 * 64 + 52);
                        _1843.flags = cd.Load(cardIdx_2 * 64 + 56);
                        _1843.page_card = cd.Load(cardIdx_2 * 64 + 60);
                        card_1.center = _1843.center;
                        card_1.extent = _1843.extent;
                        card_1.axis_direction = _1843.axis_direction;
                        card_1.resolution = _1843.resolution;
                        card_1.atlas_offset_x = _1843.atlas_offset_x;
                        card_1.atlas_offset_y = _1843.atlas_offset_y;
                        card_1.mesh_instance_id = _1843.mesh_instance_id;
                        card_1.static_mesh_slot = _1843.static_mesh_slot;
                        card_1.flags = _1843.flags;
                        card_1.page_card = _1843.page_card;
                        deviceReads_2++;
                        float3 param_45 = probePos;
                        SurfaceCacheCard param_46 = card_1;
                        bool _1872 = worldToCardUV(param_45, param_46, param_47);
                        float2 atlasUV = param_47;
                        if (_1872)
                        {
                            float2 param_48 = atlasUV;
                            float3 missRadiance = wrcSampleAtlasBilinear(param_48);
                            if (dot(missRadiance, missRadiance) > 9.9999997473787516355514526367188e-05f)
                            {
                                result.x = missRadiance.x;
                                result.y = missRadiance.y;
                                result.z = missRadiance.z;
                                found_1 = true;
                                if (volume_SCParams.w != 0u)
                                {
                                    uint _1899;
                                    dbg.InterlockedAdd(12, 1u, _1899);
                                }
                                break;
                            }
                        }
                    }
                }
            }
            if (!found_1)
            {
                result.x = 0.0f;
                result.y = 0.0f;
                result.z = 0.0f;
            }
        }
    }
    bool _1916 = any(isnan(result.xyz));
    bool _1924;
    if (!_1916)
    {
        _1924 = any(isinf(result.xyz));
    }
    else
    {
        _1924 = _1916;
    }
    if (_1924)
    {
        result.x = 0.0f;
        result.y = 0.0f;
        result.z = 0.0f;
    }
    float4 _1933 = result;
    float3 _1937 = min(_1933.xyz, 64.0f.xxx);
    result.x = _1937.x;
    result.y = _1937.y;
    result.z = _1937.z;
    bool _1947 = any(isnan(result.xyz));
    bool _1955;
    if (!_1947)
    {
        _1955 = any(isinf(result.xyz));
    }
    else
    {
        _1955 = _1947;
    }
    if (_1955)
    {
        result.x = 0.0f;
        result.y = 0.0f;
        result.z = 0.0f;
    }
    float4 _1964 = result;
    float3 _1966 = min(_1964.xyz, 64.0f.xxx);
    result.x = _1966.x;
    result.y = _1966.y;
    result.z = _1966.z;
    rd.Store4(((probeIdx * volume_ProbeMeta.x) + tid) * 16 + 0, asuint(result));
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    comp_main();
}

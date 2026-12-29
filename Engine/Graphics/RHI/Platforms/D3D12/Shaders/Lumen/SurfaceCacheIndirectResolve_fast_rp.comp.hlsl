// Vulkan reference: Lumen/SurfaceCacheIndirectResolve.comp (surface_cache_indirect_resolve).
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

struct SurfaceCacheParams
{
    uint atlas_size;
    uint page_size;
    uint capture_budget_pages;
    uint max_cards;
    float update_distance;
    float importance_weight;
    uint max_lights_per_tile;
    uint indirect_rays_per_probe;
    float indirect_temporal_weight;
    float indirect_near_distance;
    uint lookup_count;
    uint _pad;
};

struct IndirectResolveParams
{
    SurfaceCacheParams sc_params;
    uint tile_size;
    uint rays_per_probe;
    float temporal_weight;
    uint frame_index;
    uint lookup_count;
    uint refresh_stride;
    uint refresh_phase;
    float hit_band;
    uint recon_enabled;
    uint card_count;
    uint page_table_enabled;
    float4 tile_sky_color;
    float tile_growth_cap;
    uint ray_lookup;
    float ray_max_distance;
    float _pad_gr;
};

struct ProbeRayHit
{
    float4 hit_position_dist;
    uint4 hit_type_pad;
};

struct SurfaceCacheCardLookup
{
    float4 aabb_min;
    float4 aabb_max;
    uint card_start;
    uint card_count;
    uint _pad0;
    uint _pad1;
};

static const uint3 gl_WorkGroupSize = uint3(32u, 2u, 1u);

static const SCGridParams _1267 = { 0.0f.xxx, 0.0f.xxx, uint3(0u, 0u, 0u), 1.0f, 0u };

ByteAddressBuffer scgo : register(t19, space0);
cbuffer IndirectResolveParamsBlock : register(b5, space0)
{
    IndirectResolveParams irp_params : packoffset(c0);
};

RWByteAddressBuffer tile_valid : register(u10, space0);
ByteAddressBuffer ray_hits : register(t8, space0);
ByteAddressBuffer scgc : register(t20, space0);
ByteAddressBuffer cards : register(t7, space0);
ByteAddressBuffer pageTable : register(t16, space0);
ByteAddressBuffer lookups : register(t6, space0);
ByteAddressBuffer tile_owners : register(t18, space0);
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

RWByteAddressBuffer ray_stats : register(u17, space0);
cbuffer SPIRV_Cross_NumWorkgroups
{
    uint3 SPIRV_Cross_NumWorkgroups_1_count : packoffset(c0);
};

Texture2D<float4> depth_atlas : register(t11, space0);
Texture2D<float4> normal_atlas : register(t12, space0);
Texture2D<float4> prev_lighting : register(t0, space0);
Texture2D<float4> prev_tile_grid : register(t15, space0);
RWTexture2D<float4> tile_grid : register(u13, space0);
RWTexture2D<float4> tile_aux : register(u14, space0);
RWTexture2D<unorm float4> albedo_atlas : register(u1, space0);
Texture2D<float4> sky_cubemap : register(t2, space0);
RWTexture2D<float4> indirect_out : register(u3, space0);
Texture2D<float4> prev_indirect_out : register(t9, space0);

static uint3 gl_WorkGroupID;
static uint3 gl_LocalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
};

groupshared uint s_scResHdr[12];
groupshared float4 s_rpMeta[2];
groupshared float3 s_rpNormal[2];
groupshared float3 s_rpTan[2];
groupshared float3 s_rpBitan[2];
groupshared float3 s_rpRad[2][32];
groupshared uint2 s_rpCnt[2][32];

float3 octDecode(inout float2 f)
{
    f = (f * 2.0f) - 1.0f.xx;
    float3 n = float3(f.x, f.y, (1.0f - abs(f.x)) - abs(f.y));
    float t = clamp(-n.z, 0.0f, 1.0f);
    float3 _773 = n;
    float3 _777 = n;
    float2 _779 = _777.xy + lerp(t.xx, (-t).xx, step(0.0f.xx, _773.xy));
    n.x = _779.x;
    n.y = _779.y;
    return normalize(n);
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

uint scTileHash32(inout uint x)
{
    x ^= (x >> 16u);
    x *= 2146121005u;
    x ^= (x >> 15u);
    x *= 2221713035u;
    x ^= (x >> 16u);
    return x;
}

float2 scTileRayXi(uint tileIndex, uint rayIndex, uint frameIndex)
{
    uint seed = ((tileIndex * 2654435769u) ^ (rayIndex * 2246822507u)) ^ (frameIndex * 3266489909u);
    uint param = seed ^ 1757159915u;
    uint _826 = scTileHash32(param);
    uint param_1 = seed ^ 48610963u;
    uint _833 = scTileHash32(param_1);
    return float2(float(_826 >> 8u), float(_833 >> 8u)) * 5.9604644775390625e-08f;
}

uint scGridCellIndex(SCGridParams gp, float3 p)
{
    float3 g = (p - gp.grid_min) / gp.cell_size.xxx;
    bool _875 = g.x < 0.0f;
    bool _882;
    if (!_875)
    {
        _882 = g.y < 0.0f;
    }
    else
    {
        _882 = _875;
    }
    bool _889;
    if (!_882)
    {
        _889 = g.z < 0.0f;
    }
    else
    {
        _889 = _882;
    }
    if (_889)
    {
        return 4294967295u;
    }
    uint3 c = uint3(g);
    bool _901 = c.x >= gp.dims.x;
    bool _910;
    if (!_901)
    {
        _910 = c.y >= gp.dims.y;
    }
    else
    {
        _910 = _901;
    }
    bool _919;
    if (!_910)
    {
        _919 = c.z >= gp.dims.z;
    }
    else
    {
        _919 = _910;
    }
    if (_919)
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
    float3 _504;
    if (axis == 0u)
    {
        _504 = float3(s, 0.0f, 0.0f);
    }
    else
    {
        float3 _512;
        if (axis == 1u)
        {
            _512 = float3(0.0f, s, 0.0f);
        }
        else
        {
            _512 = float3(0.0f, 0.0f, s);
        }
        _504 = _512;
    }
    return _504;
}

SurfaceCacheCard scResolveCardOrigin(inout SurfaceCacheCard card, bool pageTableEnabled, uint pageEntry, uint page_size)
{
    if (pageTableEnabled)
    {
        card.atlas_offset_x = ((pageEntry >> 16u) & 65535u) * page_size;
        card.atlas_offset_y = (pageEntry & 65535u) * page_size;
    }
    return card;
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
        float _359;
        if (axis == 0u)
        {
            _359 = card.extent.y;
        }
        else
        {
            float _367;
            if (axis == 1u)
            {
                _367 = card.extent.x;
            }
            else
            {
                _367 = card.extent.x;
            }
            _359 = _367;
        }
        float eu = _359;
        float _380;
        if (axis == 0u)
        {
            _380 = card.extent.z;
        }
        else
        {
            float _388;
            if (axis == 1u)
            {
                _388 = card.extent.z;
            }
            else
            {
                _388 = card.extent.y;
            }
            _380 = _388;
        }
        float ev = _380;
        float _401;
        if (eu > 9.9999997473787516355514526367188e-05f)
        {
            _401 = pad_m / (eu * 2.0f);
        }
        else
        {
            _401 = 0.0f;
        }
        padU = _401;
        float _412;
        if (ev > 9.9999997473787516355514526367188e-05f)
        {
            _412 = pad_m / (ev * 2.0f);
        }
        else
        {
            _412 = 0.0f;
        }
        padV = _412;
    }
    bool _426 = u < ((-margin_uv) - padU);
    bool _436;
    if (!_426)
    {
        _436 = u >= ((1.0f + margin_uv) + padU);
    }
    else
    {
        _436 = _426;
    }
    bool _446;
    if (!_436)
    {
        _446 = v < ((-margin_uv) - padV);
    }
    else
    {
        _446 = _436;
    }
    bool _456;
    if (!_446)
    {
        _456 = v >= ((1.0f + margin_uv) + padV);
    }
    else
    {
        _456 = _446;
    }
    if (_456)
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
    bool _540 = worldToCardUVMarginPad(param, param_1, param_2, param_3, param_4);
    float2 atlasUV = param_2;
    if (!_540)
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
    bool _606 = isnan(depth);
    bool _612;
    if (!_606)
    {
        _612 = isinf(depth);
    }
    else
    {
        _612 = _606;
    }
    if (_612 || (depth < 0.0f))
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
    bool _693 = any(isnan(c));
    bool _700;
    if (!_693)
    {
        _700 = any(isinf(c));
    }
    else
    {
        _700 = _693;
    }
    if (_700)
    {
        outReject = 6u;
        return false;
    }
    outRadiance = c;
    outKey = (perp + (0.5f * abs(along))) + (hintPenalty * ((perp + abs(along)) + max(tolFloor, 0.0500000007450580596923828125f)));
    return true;
}

bool scQueryCardCandidate(SurfaceCacheCard card, float3 hitPos, float3 surfaceFacing, float tolFloor, Texture2D<float4> depthAtlas, Texture2D<float4> lightingAtlas, float3 hitNormalHint, out float3 outRadiance, out float outKey)
{
    SurfaceCacheCard param = card;
    float3 param_1 = hitPos;
    float3 param_2 = surfaceFacing;
    float param_3 = tolFloor;
    float param_4 = 0.0f;
    float3 param_5 = hitNormalHint;
    float3 param_6;
    float param_7;
    uint param_8;
    bool _739 = scQueryCardCandidateDbg(param, param_1, param_2, param_3, param_4, depthAtlas, lightingAtlas, param_5, param_6, param_7, param_8);
    outRadiance = param_6;
    outKey = param_7;
    uint rejectDummy = param_8;
    return _739;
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
    uint lane = gl_LocalInvocationID.x;
    uint sub = gl_LocalInvocationID.y;
    uint resTid = (sub * 32u) + lane;
    if (resTid < 12u)
    {
        uint _990;
        scgo.GetDimensions(_990);
        _990 = (_990 - 0) / 4;
        uint _994;
        if (int(_990) >= 16)
        {
            _994 = scgo.Load(resTid * 4 + 0);
        }
        else
        {
            _994 = 0u;
        }
        s_scResHdr[resTid] = _994;
    }
    uint tile_size = irp_params.tile_size;
    uint _1016;
    if (tile_size > 0u)
    {
        _1016 = irp_params.sc_params.atlas_size / tile_size;
    }
    else
    {
        _1016 = 0u;
    }
    uint tiles_x = _1016;
    uint totalTiles = tiles_x * tiles_x;
    uint stride = max(irp_params.refresh_stride, 1u);
    uint _1037;
    if (stride > 1u)
    {
        _1037 = irp_params.refresh_phase;
    }
    else
    {
        _1037 = 0u;
    }
    uint phase = _1037;
    uint wgLinear = (gl_WorkGroupID.y * SPIRV_Cross_NumWorkgroups_1_count.x) + gl_WorkGroupID.x;
    uint groupIdx = (wgLinear * 2u) + sub;
    uint baseTile = groupIdx * stride;
    uint probe_idx = baseTile + phase;
    bool inRange = (tiles_x > 0u) && (probe_idx < totalTiles);
    if (lane == 0u)
    {
        if (inRange)
        {
            uint px = probe_idx % tiles_x;
            uint py = probe_idx / tiles_x;
            uint2 centerTexel = uint2(px * tile_size, py * tile_size) + (tile_size / 2u).xx;
            float cd = depth_atlas.Load(int3(int2(centerTexel), 0)).x;
            float2 en = normal_atlas.Load(int3(int2(centerTexel), 0)).xy;
            float2 param = en;
            float3 _1120 = octDecode(param);
            float3 pn = _1120;
            bool3 _1129 = (abs(pn.y) < 0.999000012874603271484375f).xxx;
            float3 tup = float3(_1129.x ? float3(0.0f, 1.0f, 0.0f).x : float3(1.0f, 0.0f, 0.0f).x, _1129.y ? float3(0.0f, 1.0f, 0.0f).y : float3(1.0f, 0.0f, 0.0f).y, _1129.z ? float3(0.0f, 1.0f, 0.0f).z : float3(1.0f, 0.0f, 0.0f).z);
            float3 ttan = normalize(cross(tup, pn));
            float3 tbit = cross(pn, ttan);
            uint tvW = probe_idx >> 5u;
            uint tvB = 1u << (probe_idx & 31u);
            uint _1155;
            tile_valid.InterlockedOr(tvW * 4 + 0, 0u, _1155);
            bool wasV = (_1155 & tvB) != 0u;
            s_rpMeta[sub] = float4(en, cd, float(wasV));
            s_rpNormal[sub] = pn;
            s_rpTan[sub] = ttan;
            s_rpBitan[sub] = tbit;
        }
        else
        {
            s_rpMeta[sub] = 0.0f.xxxx;
            s_rpNormal[sub] = float3(0.0f, 1.0f, 0.0f);
            s_rpTan[sub] = float3(1.0f, 0.0f, 0.0f);
            s_rpBitan[sub] = float3(0.0f, 0.0f, 1.0f);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint rays = irp_params.rays_per_probe;
    float centerDepth = s_rpMeta[sub].z;
    bool _1211 = inRange && (centerDepth > 0.0f);
    bool _1217;
    if (_1211)
    {
        _1217 = !isinf(centerDepth);
    }
    else
    {
        _1217 = _1211;
    }
    bool activeTrace = _1217;
    float3 laneRad = 0.0f.xxx;
    uint laneCur = 0u;
    uint laneMeas = 0u;
    if (activeTrace)
    {
        uint _1225;
        scgo.GetDimensions(_1225);
        _1225 = (_1225 - 0) / 4;
        SCGridParams _1228;
        if (int(_1225) >= 16)
        {
            uint4 param_1 = uint4(s_scResHdr[0], s_scResHdr[1], s_scResHdr[2], s_scResHdr[3]);
            uint4 param_2 = uint4(s_scResHdr[4], s_scResHdr[5], s_scResHdr[6], s_scResHdr[7]);
            uint4 param_3 = uint4(s_scResHdr[8], s_scResHdr[9], s_scResHdr[10], s_scResHdr[11]);
            _1228 = scGridDecode(param_1, param_2, param_3);
        }
        else
        {
            _1228 = _1267;
        }
        SCGridParams scGrid = _1228;
        float3 probe_normal = s_rpNormal[sub];
        float3 tileTangent = s_rpTan[sub];
        float3 tileBitangent = s_rpBitan[sub];
        bool ptOn = irp_params.page_table_enabled != 0u;
        uint ptPage = max(irp_params.sc_params.page_size, 1u);
        float hitBand = max(irp_params.hit_band, 0.1500000059604644775390625f);
        SurfaceCacheCard rawCard;
        SurfaceCacheCard _1498;
        float3 param_19;
        float param_20;
        SurfaceCacheCard rawCard_1;
        SurfaceCacheCard _1683;
        float3 param_31;
        float param_32;
        for (uint r = lane; r < rays; r += 32u)
        {
            uint hit_idx = (probe_idx * rays) + r;
            float3 hit_pos = asfloat(ray_hits.Load4(hit_idx * 32 + 0)).xyz;
            uint hit_identity = ray_hits.Load(hit_idx * 32 + 16);
            uint hit_type = hit_identity & 7u;
            if (hit_type >= 4u)
            {
                continue;
            }
            laneCur++;
            if (hit_type == 3u)
            {
                laneMeas++;
                continue;
            }
            uint param_4 = probe_idx;
            uint param_5 = r;
            uint param_6 = irp_params.frame_index;
            float2 xi = scTileRayXi(param_4, param_5, param_6);
            float r1 = xi.x;
            float r2 = (xi.y * 2.0f) * 3.1415927410125732421875f;
            float sin_t = sqrt(r1);
            float cos_t = sqrt(1.0f - r1);
            float3 local_dir = float3(cos_t * cos(r2), cos_t * sin(r2), sin_t);
            float3 tileRayDir = normalize(((tileTangent * local_dir.x) + (tileBitangent * local_dir.y)) + (probe_normal * local_dir.z));
            float3 radiance = 0.0f.xxx;
            if ((hit_type == 0u) || (hit_type == 1u))
            {
                bool found = false;
                float bestKey = 1000000015047466219876688855040.0f;
                if (scGrid.card_count > 0u)
                {
                    SCGridParams param_7 = scGrid;
                    float3 param_8 = hit_pos;
                    uint cell = scGridCellIndex(param_7, param_8);
                    if (cell != 4294967295u)
                    {
                        uint gBegin = scgo.Load((16u + cell) * 4 + 0);
                        uint gEnd = scgo.Load((17u + cell) * 4 + 0);
                        for (uint gi = gBegin; gi < gEnd; gi++)
                        {
                            uint ci = scgc.Load(gi * 4 + 0);
                            if (ci >= irp_params.card_count)
                            {
                                continue;
                            }
                            SurfaceCacheCard _1465;
                            _1465.center = asfloat(cards.Load4(ci * 64 + 0));
                            _1465.extent = asfloat(cards.Load4(ci * 64 + 16));
                            _1465.axis_direction = cards.Load(ci * 64 + 32);
                            _1465.resolution = cards.Load(ci * 64 + 36);
                            _1465.atlas_offset_x = cards.Load(ci * 64 + 40);
                            _1465.atlas_offset_y = cards.Load(ci * 64 + 44);
                            _1465.mesh_instance_id = cards.Load(ci * 64 + 48);
                            _1465.static_mesh_slot = cards.Load(ci * 64 + 52);
                            _1465.flags = cards.Load(ci * 64 + 56);
                            _1465.page_card = cards.Load(ci * 64 + 60);
                            rawCard.center = _1465.center;
                            rawCard.extent = _1465.extent;
                            rawCard.axis_direction = _1465.axis_direction;
                            rawCard.resolution = _1465.resolution;
                            rawCard.atlas_offset_x = _1465.atlas_offset_x;
                            rawCard.atlas_offset_y = _1465.atlas_offset_y;
                            rawCard.mesh_instance_id = _1465.mesh_instance_id;
                            rawCard.static_mesh_slot = _1465.static_mesh_slot;
                            rawCard.flags = _1465.flags;
                            rawCard.page_card = _1465.page_card;
                            SurfaceCacheCard param_9 = rawCard;
                            if (dot(scCardFaceNormal(param_9), -tileRayDir) >= 0.0f)
                            {
                                continue;
                            }
                            if (ptOn)
                            {
                                SurfaceCacheCard param_10 = rawCard;
                                bool param_11 = true;
                                uint param_12 = pageTable.Load(ci * 4 + 0);
                                uint param_13 = ptPage;
                                SurfaceCacheCard _1514 = scResolveCardOrigin(param_10, param_11, param_12, param_13);
                                _1498 = _1514;
                            }
                            else
                            {
                                _1498 = rawCard;
                            }
                            SurfaceCacheCard card = _1498;
                            SurfaceCacheCard param_14 = card;
                            float3 param_15 = hit_pos;
                            float3 param_16 = -tileRayDir;
                            float param_17 = hitBand;
                            float3 param_18 = 0.0f.xxx;
                            bool _1533 = scQueryCardCandidate(param_14, param_15, param_16, param_17, depth_atlas, prev_lighting, param_18, param_19, param_20);
                            float3 cand = param_19;
                            float key = param_20;
                            if (_1533)
                            {
                                if (key < bestKey)
                                {
                                    bestKey = key;
                                    radiance = cand;
                                    found = true;
                                }
                            }
                        }
                    }
                }
                else
                {
                    for (uint li = 0u; (li < irp_params.lookup_count) && (!found); li++)
                    {
                        float3 mn = asfloat(lookups.Load4(li * 48 + 0)).xyz;
                        float3 mx = asfloat(lookups.Load4(li * 48 + 16)).xyz;
                        bool _1580 = hit_pos.x < mn.x;
                        bool _1589;
                        if (!_1580)
                        {
                            _1589 = hit_pos.x > mx.x;
                        }
                        else
                        {
                            _1589 = _1580;
                        }
                        bool _1598;
                        if (!_1589)
                        {
                            _1598 = hit_pos.y < mn.y;
                        }
                        else
                        {
                            _1598 = _1589;
                        }
                        bool _1607;
                        if (!_1598)
                        {
                            _1607 = hit_pos.y > mx.y;
                        }
                        else
                        {
                            _1607 = _1598;
                        }
                        bool _1616;
                        if (!_1607)
                        {
                            _1616 = hit_pos.z < mn.z;
                        }
                        else
                        {
                            _1616 = _1607;
                        }
                        bool _1625;
                        if (!_1616)
                        {
                            _1625 = hit_pos.z > mx.z;
                        }
                        else
                        {
                            _1625 = _1616;
                        }
                        if (_1625)
                        {
                            continue;
                        }
                        for (uint ci_1 = lookups.Load(li * 48 + 32); ci_1 < (lookups.Load(li * 48 + 32) + lookups.Load(li * 48 + 36)); ci_1++)
                        {
                            SurfaceCacheCard _1650;
                            _1650.center = asfloat(cards.Load4(ci_1 * 64 + 0));
                            _1650.extent = asfloat(cards.Load4(ci_1 * 64 + 16));
                            _1650.axis_direction = cards.Load(ci_1 * 64 + 32);
                            _1650.resolution = cards.Load(ci_1 * 64 + 36);
                            _1650.atlas_offset_x = cards.Load(ci_1 * 64 + 40);
                            _1650.atlas_offset_y = cards.Load(ci_1 * 64 + 44);
                            _1650.mesh_instance_id = cards.Load(ci_1 * 64 + 48);
                            _1650.static_mesh_slot = cards.Load(ci_1 * 64 + 52);
                            _1650.flags = cards.Load(ci_1 * 64 + 56);
                            _1650.page_card = cards.Load(ci_1 * 64 + 60);
                            rawCard_1.center = _1650.center;
                            rawCard_1.extent = _1650.extent;
                            rawCard_1.axis_direction = _1650.axis_direction;
                            rawCard_1.resolution = _1650.resolution;
                            rawCard_1.atlas_offset_x = _1650.atlas_offset_x;
                            rawCard_1.atlas_offset_y = _1650.atlas_offset_y;
                            rawCard_1.mesh_instance_id = _1650.mesh_instance_id;
                            rawCard_1.static_mesh_slot = _1650.static_mesh_slot;
                            rawCard_1.flags = _1650.flags;
                            rawCard_1.page_card = _1650.page_card;
                            SurfaceCacheCard param_21 = rawCard_1;
                            if (dot(scCardFaceNormal(param_21), -tileRayDir) >= 0.0f)
                            {
                                continue;
                            }
                            if (ptOn)
                            {
                                SurfaceCacheCard param_22 = rawCard_1;
                                bool param_23 = true;
                                uint param_24 = pageTable.Load(ci_1 * 4 + 0);
                                uint param_25 = ptPage;
                                SurfaceCacheCard _1695 = scResolveCardOrigin(param_22, param_23, param_24, param_25);
                                _1683 = _1695;
                            }
                            else
                            {
                                _1683 = rawCard_1;
                            }
                            SurfaceCacheCard card_1 = _1683;
                            SurfaceCacheCard param_26 = card_1;
                            float3 param_27 = hit_pos;
                            float3 param_28 = -tileRayDir;
                            float param_29 = hitBand;
                            float3 param_30 = 0.0f.xxx;
                            bool _1713 = scQueryCardCandidate(param_26, param_27, param_28, param_29, depth_atlas, prev_lighting, param_30, param_31, param_32);
                            float3 cand_1 = param_31;
                            float key_1 = param_32;
                            if (_1713)
                            {
                                if (key_1 < bestKey)
                                {
                                    bestKey = key_1;
                                    radiance = cand_1;
                                    found = true;
                                }
                            }
                        }
                    }
                }
                if (!found)
                {
                    continue;
                }
            }
            else
            {
                if (irp_params.tile_sky_color.w > 0.5f)
                {
                    float3 param_33 = tileRayDir;
                    radiance = EvaluateSkyBase(param_33) * irp_params.tile_sky_color.xyz;
                }
                else
                {
                    radiance = irp_params.tile_sky_color.xyz;
                }
            }
            laneRad += radiance;
            laneMeas++;
        }
    }
    s_rpRad[sub][lane] = laneRad;
    s_rpCnt[sub][lane] = uint2(laneCur, laneMeas);
    GroupMemoryBarrierWithGroupSync();
    for (uint off = 16u; off > 0u; off = off >> 1u)
    {
        if (lane < off)
        {
            s_rpRad[sub][lane] += s_rpRad[sub][lane + off];
            s_rpCnt[sub][lane] += s_rpCnt[sub][lane + off];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float tw = clamp(irp_params.temporal_weight, 0.0f, 0.949999988079071044921875f);
    bool hasHistory = (irp_params.frame_index >= 2u) && (tw > 0.0f);
    if ((lane == 0u) && inRange)
    {
        uint px_1 = probe_idx % tiles_x;
        uint py_1 = probe_idx / tiles_x;
        float3 indirect = s_rpRad[sub][0];
        uint currentRayCount = s_rpCnt[sub][0].x;
        uint measurementCount = s_rpCnt[sub][0].y;
        bool tileWasValid = s_rpMeta[sub].w > 0.5f;
        uint tvWord = probe_idx >> 5u;
        uint tvBit = 1u << (probe_idx & 31u);
        uint minMeasurements = min(rays, 4u);
        bool currentEstimateValid = (currentRayCount == rays) && (measurementCount >= minMeasurements);
        if (currentEstimateValid)
        {
            indirect /= float(max(rays, 1u)).xxx;
        }
        else
        {
            indirect = 0.0f.xxx;
        }
        if (currentEstimateValid)
        {
            uint _1894;
            tile_valid.InterlockedOr(tvWord * 4 + 0, tvBit, _1894);
        }
        else
        {
            bool _1902;
            if (tileWasValid)
            {
                _1902 = irp_params.temporal_weight <= 0.0f;
            }
            else
            {
                _1902 = tileWasValid;
            }
            if (_1902)
            {
                uint _1909;
                tile_valid.InterlockedAnd(tvWord * 4 + 0, ~tvBit, _1909);
            }
        }
        if ((((irp_params.tile_growth_cap > 0.0f) && currentEstimateValid) && tileWasValid) && hasHistory)
        {
            float3 prevCap = prev_tile_grid.Load(int3(int2(int(px_1), int(py_1)), 0)).xyz;
            if (all(bool3(prevCap.x >= 0.0f.xxx.x, prevCap.y >= 0.0f.xxx.y, prevCap.z >= 0.0f.xxx.z)))
            {
                float3 cap = (prevCap * irp_params.tile_growth_cap) + 0.0199999995529651641845703125f.xxx;
                indirect = min(indirect, prevCap + cap);
            }
        }
        float3 tileValue = indirect;
        float tileValid;
        if (!currentEstimateValid)
        {
            tileValid = 0.0f;
            if (tileWasValid && hasHistory)
            {
                tileValue = prev_tile_grid.Load(int3(int2(int(px_1), int(py_1)), 0)).xyz;
                tileValid = 1.0f;
            }
        }
        else
        {
            if (hasHistory)
            {
                float3 prev = prev_tile_grid.Load(int3(int2(int(px_1), int(py_1)), 0)).xyz;
                tileValue = lerp(indirect, prev, tw.xxx);
                tileValid = 1.0f;
            }
            else
            {
                tileValid = 1.0f;
            }
        }
        tile_grid[int2(int(px_1), int(py_1))] = float4(tileValue, tileValid);
        uint foundCard = 4095u;
        uint _2011;
        tile_owners.GetDimensions(_2011);
        _2011 = (_2011 - 0) / 4;
        if (probe_idx < uint(int(_2011)))
        {
            uint ownerCard = tile_owners.Load(probe_idx * 4 + 0);
            if (ownerCard < irp_params.card_count)
            {
                foundCard = ownerCard;
            }
        }
        tile_aux[int2(int(px_1), int(py_1))] = float4(s_rpMeta[sub].x, s_rpMeta[sub].y, centerDepth, float(foundCard));
    }
    else
    {
        if (((stride > 1u) && (lane >= 1u)) && (lane < stride))
        {
            uint _2061;
            if (lane <= phase)
            {
                _2061 = lane - 1u;
            }
            else
            {
                _2061 = lane;
            }
            uint carryOffset = _2061;
            uint c_idx = baseTile + carryOffset;
            if ((tiles_x > 0u) && (c_idx < totalTiles))
            {
                uint cx = c_idx % tiles_x;
                uint cy = c_idx / tiles_x;
                uint tvW_1 = c_idx >> 5u;
                uint tvB_1 = 1u << (c_idx & 31u);
                uint _2099;
                tile_valid.InterlockedOr(tvW_1 * 4 + 0, 0u, _2099);
                bool wasV_1 = (_2099 & tvB_1) != 0u;
                bool _2109;
                if (wasV_1)
                {
                    _2109 = irp_params.temporal_weight <= 0.0f;
                }
                else
                {
                    _2109 = wasV_1;
                }
                if (_2109)
                {
                    uint _2116;
                    tile_valid.InterlockedAnd(tvW_1 * 4 + 0, ~tvB_1, _2116);
                }
                float3 tileValue_1 = 0.0f.xxx;
                float tileValid_1 = 0.0f;
                if (wasV_1 && hasHistory)
                {
                    tileValue_1 = prev_tile_grid.Load(int3(int2(int(cx), int(cy)), 0)).xyz;
                    tileValid_1 = 1.0f;
                }
                tile_grid[int2(int(cx), int(cy))] = float4(tileValue_1, tileValid_1);
                uint2 cTexel = uint2(cx * tile_size, cy * tile_size) + (tile_size / 2u).xx;
                float cDepth = depth_atlas.Load(int3(int2(cTexel), 0)).x;
                float2 cEncN = normal_atlas.Load(int3(int2(cTexel), 0)).xy;
                uint foundCard_1 = 4095u;
                uint _2170;
                tile_owners.GetDimensions(_2170);
                _2170 = (_2170 - 0) / 4;
                if (c_idx < uint(int(_2170)))
                {
                    uint ownerCard_1 = tile_owners.Load(c_idx * 4 + 0);
                    if (ownerCard_1 < irp_params.card_count)
                    {
                        foundCard_1 = ownerCard_1;
                    }
                }
                tile_aux[int2(int(cx), int(cy))] = float4(cEncN.x, cEncN.y, cDepth, float(foundCard_1));
            }
        }
    }
}

[numthreads(32, 2, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    comp_main();
}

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

struct SurfaceCacheCardLookup
{
    float4 aabb_min;
    float4 aabb_max;
    uint card_start;
    uint card_count;
    uint _pad0;
    uint _pad1;
};

struct ProbeRayHit
{
    float4 hit_position_dist;
    uint4 hit_type_pad;
};

static const uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);

static const SCGridParams _2643 = { 0.0f.xxx, 0.0f.xxx, uint3(0u, 0u, 0u), 1.0f, 0u };

cbuffer IndirectResolveParamsBlock : register(b5, space0)
{
    IndirectResolveParams irp_params : packoffset(c0);
};

ByteAddressBuffer lookups : register(t6, space0);
ByteAddressBuffer cards : register(t7, space0);
ByteAddressBuffer pageTable : register(t16, space0);
ByteAddressBuffer scgo : register(t19, space0);
RWByteAddressBuffer tile_valid : register(u10, space0);
ByteAddressBuffer ray_hits : register(t8, space0);
RWByteAddressBuffer ray_stats : register(u17, space0);
ByteAddressBuffer scgc : register(t20, space0);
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

Texture2D<float4> depth_atlas : register(t11, space0);
Texture2D<float4> normal_atlas : register(t12, space0);
Texture2D<float4> prev_lighting : register(t0, space0);
Texture2D<float4> prev_tile_grid : register(t15, space0);
RWTexture2D<float4> tile_grid : register(u13, space0);
RWTexture2D<float4> tile_aux : register(u14, space0);
Texture2D<float4> prev_indirect_out : register(t9, space0);
RWTexture2D<float4> indirect_out : register(u3, space0);
RWTexture2D<unorm float4> albedo_atlas : register(u1, space0);
Texture2D<float4> sky_cubemap : register(t2, space0);

static uint3 gl_LocalInvocationID;
static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

groupshared uint s_scResHdr[12];

float3 octDecode(inout float2 f)
{
    f = (f * 2.0f) - 1.0f.xx;
    float3 n = float3(f.x, f.y, (1.0f - abs(f.x)) - abs(f.y));
    float t = clamp(-n.z, 0.0f, 1.0f);
    float3 _854 = n;
    float3 _858 = n;
    float2 _860 = _858.xy + lerp(t.xx, (-t).xx, step(0.0f.xx, _854.xy));
    n.x = _860.x;
    n.y = _860.y;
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
    uint _907 = scTileHash32(param);
    uint param_1 = seed ^ 48610963u;
    uint _914 = scTileHash32(param_1);
    return float2(float(_907 >> 8u), float(_914 >> 8u)) * 5.9604644775390625e-08f;
}

bool scRayAabbInterval(float3 rayO, float3 invD, float3 bmin, float3 bmax, float t_min, float t_max, inout float t0, inout float t1)
{
    t0 = t_min;
    t1 = t_max;
    for (uint a = 0u; a < 3u; a++)
    {
        if (isinf(invD[a]))
        {
            bool _1872 = rayO[a] < bmin[a];
            bool _1883;
            if (!_1872)
            {
                _1883 = rayO[a] > bmax[a];
            }
            else
            {
                _1883 = _1872;
            }
            if (_1883)
            {
                return false;
            }
        }
        else
        {
            float ta = (bmin[a] - rayO[a]) * invD[a];
            float tb = (bmax[a] - rayO[a]) * invD[a];
            t0 = max(t0, min(ta, tb));
            t1 = min(t1, max(ta, tb));
        }
    }
    return t0 <= t1;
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

float3 scCardFaceNormal(SurfaceCacheCard card)
{
    uint axis = card.axis_direction & 255u;
    uint dir = (card.axis_direction >> 8u) & 255u;
    float s = (dir > 0u) ? 1.0f : (-1.0f);
    float3 _585;
    if (axis == 0u)
    {
        _585 = float3(s, 0.0f, 0.0f);
    }
    else
    {
        float3 _593;
        if (axis == 1u)
        {
            _593 = float3(0.0f, s, 0.0f);
        }
        else
        {
            _593 = float3(0.0f, 0.0f, s);
        }
        _585 = _593;
    }
    return _585;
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

bool scRayCardSurfaceDDA(SurfaceCacheCard card, float3 rayO, float3 rayD, float t_min, float t_max, float tol_band, Texture2D<float4> depthAtlas, out float out_t, out float3 out_pos, out float2 out_atlas_uv, out uint out_reject)
{
    out_t = 0.0f;
    out_pos = 0.0f.xxx;
    out_atlas_uv = 0.0f.xx;
    out_reject = 0u;
    bool _1022 = any(isnan(rayO));
    bool _1029;
    if (!_1022)
    {
        _1029 = any(isinf(rayO));
    }
    else
    {
        _1029 = _1022;
    }
    bool _1036;
    if (!_1029)
    {
        _1036 = any(isnan(rayD));
    }
    else
    {
        _1036 = _1029;
    }
    bool _1043;
    if (!_1036)
    {
        _1043 = any(isinf(rayD));
    }
    else
    {
        _1043 = _1036;
    }
    if (_1043)
    {
        out_reject = 6u;
        return false;
    }
    SurfaceCacheCard param = card;
    float3 fwd = scCardFaceNormal(param);
    float dn = dot(rayD, fwd);
    if (abs(dn) < 9.9999997473787516355514526367188e-06f)
    {
        out_reject = 1u;
        return false;
    }
    if (dn <= 0.0f)
    {
        out_reject = 2u;
        return false;
    }
    uint axis = card.axis_direction & 255u;
    uint ua = uint(axis == 0u);
    uint va = (axis == 2u) ? 1u : 2u;
    float2 extent = float2(card.extent[ua], card.extent[va]);
    bool _1089 = card.resolution == 0u;
    bool _1097;
    if (!_1089)
    {
        _1097 = any(bool2(extent.x <= 0.0f.xx.x, extent.y <= 0.0f.xx.y));
    }
    else
    {
        _1097 = _1089;
    }
    bool _1106;
    if (!_1097)
    {
        _1106 = any(isnan(card.center));
    }
    else
    {
        _1106 = _1097;
    }
    bool _1114;
    if (!_1106)
    {
        _1114 = any(isinf(card.center));
    }
    else
    {
        _1114 = _1106;
    }
    bool _1122;
    if (!_1114)
    {
        _1122 = any(isnan(card.extent));
    }
    else
    {
        _1122 = _1114;
    }
    bool _1130;
    if (!_1122)
    {
        _1130 = any(isinf(card.extent));
    }
    else
    {
        _1130 = _1122;
    }
    if (_1130)
    {
        out_reject = 6u;
        return false;
    }
    float plane = dot(card.center.xyz - rayO, fwd);
    float3 relative = rayO - card.center.xyz;
    float2 uvO = (float2(relative[ua], relative[va]) / (extent * 2.0f)) + 0.5f.xx;
    float2 uvD = float2(rayD[ua], rayD[va]) / (extent * 2.0f);
    float enter = max(t_min, plane / dn);
    float leave = min(t_max, ((plane + (2.0f * card.extent[axis])) + 0.5f) / dn);
    for (uint a = 0u; a < 2u; a++)
    {
        if (abs(uvD[a]) < 9.9999999600419720025001879548654e-13f)
        {
            bool _1209 = uvO[a] < 0.0f;
            bool _1217;
            if (!_1209)
            {
                _1217 = uvO[a] > 1.0f;
            }
            else
            {
                _1217 = _1209;
            }
            if (_1217)
            {
                out_reject = 4u;
                return false;
            }
        }
        else
        {
            float a0 = (0.0f - uvO[a]) / uvD[a];
            float a1 = (1.0f - uvO[a]) / uvD[a];
            enter = max(enter, min(a0, a1));
            leave = min(leave, max(a0, a1));
        }
    }
    if (enter > leave)
    {
        out_reject = 4u;
        return false;
    }
    int res = int(card.resolution);
    int2 cell = int2(clamp(floor((uvO + (uvD * enter)) * float(res)), 0.0f.xx, float(res - 1).xx));
    int2 _step = int2(sign(uvD));
    float2 nextBoundary = 1000000015047466219876688855040.0f.xx;
    float2 increment = 1000000015047466219876688855040.0f.xx;
    for (uint a_1 = 0u; a_1 < 2u; a_1++)
    {
        if (_step[a_1] != 0)
        {
            float boundary = float(cell[a_1] + int(_step[a_1] > 0)) / float(res);
            nextBoundary[a_1] = (boundary - uvO[a_1]) / uvD[a_1];
            increment[a_1] = 1.0f / (float(res) * abs(uvD[a_1]));
        }
    }
    float footprint = length(card.extent.xyz) / float(card.resolution);
    bool validSeen = false;
    for (uint iteration = 0u; iteration < ((2u * card.resolution) + 2u); iteration++)
    {
        bool _1363 = any(bool2(cell.x < int2(0, 0).x, cell.y < int2(0, 0).y));
        bool _1372;
        if (!_1363)
        {
            int2 _1369 = res.xx;
            _1372 = any(bool2(cell.x >= _1369.x, cell.y >= _1369.y));
        }
        else
        {
            _1372 = _1363;
        }
        if (_1372)
        {
            break;
        }
        float exitT = min(leave, min(nextBoundary.x, nextBoundary.y));
        uint2 texel = uint2(cell) + uint2(card.atlas_offset_x, card.atlas_offset_y);
        float depth = depthAtlas.Load(int3(int2(texel), 0)).x;
        bool _1401 = !isnan(depth);
        bool _1407;
        if (_1401)
        {
            _1407 = !isinf(depth);
        }
        else
        {
            _1407 = _1401;
        }
        if (_1407 && (depth >= 0.0f))
        {
            validSeen = true;
            float t = (plane + depth) / dn;
            bool _1422 = t >= (enter - 9.9999997473787516355514526367188e-06f);
            bool _1429;
            if (_1422)
            {
                _1429 = t <= (exitT + 9.9999997473787516355514526367188e-06f);
            }
            else
            {
                _1429 = _1422;
            }
            if ((_1429 && (t >= t_min)) && (t <= t_max))
            {
                uint2 param_1 = texel;
                float param_2 = depth;
                SurfaceCacheCard param_3 = card;
                float3 p = cardTexelToWorld(param_1, param_2, param_3);
                if (length(p - (rayO + (rayD * t))) <= max(footprint * 1.5f, 9.9999997473787516355514526367188e-05f))
                {
                    out_t = t;
                    out_pos = p;
                    out_atlas_uv = float2(texel) + 0.5f.xx;
                    return true;
                }
            }
        }
        if (exitT >= leave)
        {
            break;
        }
        bool crossX = nextBoundary.x <= (exitT + 9.9999999747524270787835121154785e-07f);
        bool crossY = nextBoundary.y <= (exitT + 9.9999999747524270787835121154785e-07f);
        if (crossX)
        {
            cell.x += _step.x;
            nextBoundary.x += increment.x;
        }
        if (crossY)
        {
            cell.y += _step.y;
            nextBoundary.y += increment.y;
        }
        enter = exitT;
    }
    out_reject = validSeen ? 6u : 5u;
    return false;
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
        float _428;
        if (axis == 0u)
        {
            _428 = card.extent.y;
        }
        else
        {
            float _436;
            if (axis == 1u)
            {
                _436 = card.extent.x;
            }
            else
            {
                _436 = card.extent.x;
            }
            _428 = _436;
        }
        float eu = _428;
        float _449;
        if (axis == 0u)
        {
            _449 = card.extent.z;
        }
        else
        {
            float _457;
            if (axis == 1u)
            {
                _457 = card.extent.z;
            }
            else
            {
                _457 = card.extent.y;
            }
            _449 = _457;
        }
        float ev = _449;
        float _470;
        if (eu > 9.9999997473787516355514526367188e-05f)
        {
            _470 = pad_m / (eu * 2.0f);
        }
        else
        {
            _470 = 0.0f;
        }
        padU = _470;
        float _481;
        if (ev > 9.9999997473787516355514526367188e-05f)
        {
            _481 = pad_m / (ev * 2.0f);
        }
        else
        {
            _481 = 0.0f;
        }
        padV = _481;
    }
    bool _495 = u < ((-margin_uv) - padU);
    bool _505;
    if (!_495)
    {
        _505 = u >= ((1.0f + margin_uv) + padU);
    }
    else
    {
        _505 = _495;
    }
    bool _515;
    if (!_505)
    {
        _515 = v < ((-margin_uv) - padV);
    }
    else
    {
        _515 = _505;
    }
    bool _525;
    if (!_515)
    {
        _525 = v >= ((1.0f + margin_uv) + padV);
    }
    else
    {
        _525 = _515;
    }
    if (_525)
    {
        return false;
    }
    u = clamp(u, 0.0f, 0.999998986721038818359375f);
    v = clamp(v, 0.0f, 0.999998986721038818359375f);
    out_uv.x = float(card.atlas_offset_x) + (u * float(card.resolution));
    out_uv.y = float(card.atlas_offset_y) + (v * float(card.resolution));
    return true;
}

bool worldToCardUVMargin(float3 world_pos, SurfaceCacheCard card, out float2 out_uv, float margin_uv)
{
    float3 param = world_pos;
    SurfaceCacheCard param_1 = card;
    float param_3 = margin_uv;
    float param_4 = 0.0f;
    float2 param_2;
    bool _565 = worldToCardUVMarginPad(param, param_1, param_2, param_3, param_4);
    out_uv = param_2;
    return _565;
}

bool scRayCardSurfaceT(SurfaceCacheCard card, float3 rayO, float3 rayD, float t_min, float t_max, float tol_band, Texture2D<float4> depthAtlas, out float out_t, out float3 out_pos, out float2 out_atlas_uv, out uint out_reject)
{
    out_t = 0.0f;
    out_pos = 0.0f.xxx;
    out_atlas_uv = 0.0f.xx;
    out_reject = 0u;
    bool _1527 = any(isnan(rayO));
    bool _1534;
    if (!_1527)
    {
        _1534 = any(isinf(rayO));
    }
    else
    {
        _1534 = _1527;
    }
    bool _1541;
    if (!_1534)
    {
        _1541 = any(isnan(rayD));
    }
    else
    {
        _1541 = _1534;
    }
    bool _1548;
    if (!_1541)
    {
        _1548 = any(isinf(rayD));
    }
    else
    {
        _1548 = _1541;
    }
    bool _1556;
    if (!_1548)
    {
        _1556 = any(isnan(card.center));
    }
    else
    {
        _1556 = _1548;
    }
    bool _1564;
    if (!_1556)
    {
        _1564 = any(isinf(card.center));
    }
    else
    {
        _1564 = _1556;
    }
    bool _1572;
    if (!_1564)
    {
        _1572 = any(isnan(card.extent));
    }
    else
    {
        _1572 = _1564;
    }
    bool _1580;
    if (!_1572)
    {
        _1580 = any(isinf(card.extent));
    }
    else
    {
        _1580 = _1572;
    }
    bool _1587;
    if (!_1580)
    {
        _1587 = card.resolution == 0u;
    }
    else
    {
        _1587 = _1580;
    }
    if (_1587)
    {
        out_reject = 6u;
        return false;
    }
    SurfaceCacheCard param = card;
    float3 fwd = scCardFaceNormal(param);
    float dn = dot(rayD, fwd);
    if (abs(dn) < 9.9999997473787516355514526367188e-06f)
    {
        out_reject = 1u;
        return false;
    }
    if (dn <= 0.0f)
    {
        out_reject = 2u;
        return false;
    }
    float plane = dot(card.center.xyz - rayO, fwd);
    float t = clamp(plane / dn, t_min, t_max);
    float footprint = length(card.extent.xyz) / float(card.resolution);
    bool converged = false;
    float2 param_3;
    for (uint iteration = 0u; iteration < 8u; iteration++)
    {
        float3 param_1 = rayO + (rayD * t);
        SurfaceCacheCard param_2 = card;
        float param_4 = 0.0f;
        bool _1654 = worldToCardUVMargin(param_1, param_2, param_3, param_4);
        float2 uv = param_3;
        if (!_1654)
        {
            out_reject = 4u;
            return false;
        }
        int2 texel = int2(clamp(uv, float2(float(card.atlas_offset_x), float(card.atlas_offset_y)), float2(float((card.atlas_offset_x + card.resolution) - 1u), float((card.atlas_offset_y + card.resolution) - 1u))));
        float depth = depthAtlas.Load(int3(texel, 0)).x;
        bool _1692 = isnan(depth);
        bool _1698;
        if (!_1692)
        {
            _1698 = isinf(depth);
        }
        else
        {
            _1698 = _1692;
        }
        if (_1698 || (depth < 0.0f))
        {
            out_reject = 5u;
            return false;
        }
        float nextT = (plane + depth) / dn;
        if ((nextT < t_min) || (nextT > t_max))
        {
            out_reject = 7u;
            return false;
        }
        if (abs(nextT - t) <= max(9.9999997473787516355514526367188e-05f, footprint * 0.25f))
        {
            t = nextT;
            converged = true;
            break;
        }
        t = nextT;
    }
    if (!converged)
    {
        out_reject = 6u;
        return false;
    }
    float3 param_5 = rayO + (rayD * t);
    SurfaceCacheCard param_6 = card;
    float param_8 = 0.0f;
    float2 param_7;
    bool _1752 = worldToCardUVMargin(param_5, param_6, param_7, param_8);
    float2 uv_1 = param_7;
    if (!_1752)
    {
        out_reject = 4u;
        return false;
    }
    uint2 texel_1 = uint2(clamp(uv_1, float2(float(card.atlas_offset_x), float(card.atlas_offset_y)), float2(float((card.atlas_offset_x + card.resolution) - 1u), float((card.atlas_offset_y + card.resolution) - 1u))));
    float depth_1 = depthAtlas.Load(int3(int2(texel_1), 0)).x;
    bool _1791 = isnan(depth_1);
    bool _1797;
    if (!_1791)
    {
        _1797 = isinf(depth_1);
    }
    else
    {
        _1797 = _1791;
    }
    if (_1797 || (depth_1 < 0.0f))
    {
        out_reject = 5u;
        return false;
    }
    if (abs(depth_1 - ((dn * t) - plane)) > max(9.9999997473787516355514526367188e-05f, footprint * 0.25f))
    {
        out_reject = 6u;
        return false;
    }
    uint2 param_9 = texel_1;
    float param_10 = depth_1;
    SurfaceCacheCard param_11 = card;
    float3 p = cardTexelToWorld(param_9, param_10, param_11);
    if (length(p - (rayO + (rayD * t))) > max(footprint * 1.5f, 9.9999997473787516355514526367188e-05f))
    {
        out_reject = 8u;
        return false;
    }
    out_t = t;
    out_pos = p;
    out_atlas_uv = float2(texel_1) + 0.5f.xx;
    return true;
}

bool findRaySurface(float3 rayO, float3 tileRayDir, inout float bestT, out float2 bestUV, inout uint rejectHist, out uint bestCard)
{
    float tMax = irp_params.ray_max_distance;
    float band = max(irp_params.hit_band, 0.1500000059604644775390625f);
    float3 invD = 1.0f.xxx / tileRayDir;
    bool ptOn2 = irp_params.page_table_enabled != 0u;
    uint ptPage2 = max(irp_params.sc_params.page_size, 1u);
    bool found = false;
    bestCard = 4294967295u;
    bestT = 1000000015047466219876688855040.0f;
    float3 bestPos = 0.0f.xxx;
    bestUV = 0.0f.xx;
    rejectHist = 0u;
    float param_6;
    float param_7;
    SurfaceCacheCard param_8;
    bool surfaceHit;
    float tS;
    float3 pS;
    float2 uvS;
    uint rej;
    float param_18;
    float3 param_19;
    float2 param_20;
    uint param_21;
    float param_28;
    float3 param_29;
    float2 param_30;
    uint param_31;
    for (uint li = 0u; li < irp_params.lookup_count; li++)
    {
        float3 param = rayO;
        float3 param_1 = invD;
        float3 param_2 = asfloat(lookups.Load4(li * 48 + 0)).xyz;
        float3 param_3 = asfloat(lookups.Load4(li * 48 + 16)).xyz;
        float param_4 = 0.0500000007450580596923828125f;
        float param_5 = tMax;
        bool _2020 = scRayAabbInterval(param, param_1, param_2, param_3, param_4, param_5, param_6, param_7);
        float t0 = param_6;
        float t1 = param_7;
        if (!_2020)
        {
            continue;
        }
        bool _2033;
        if (found)
        {
            _2033 = t0 > bestT;
        }
        else
        {
            _2033 = found;
        }
        if (_2033)
        {
            continue;
        }
        for (uint ci = lookups.Load(li * 48 + 32); ci < (lookups.Load(li * 48 + 32) + lookups.Load(li * 48 + 36)); ci++)
        {
            SurfaceCacheCard _2070;
            _2070.center = asfloat(cards.Load4(ci * 64 + 0));
            _2070.extent = asfloat(cards.Load4(ci * 64 + 16));
            _2070.axis_direction = cards.Load(ci * 64 + 32);
            _2070.resolution = cards.Load(ci * 64 + 36);
            _2070.atlas_offset_x = cards.Load(ci * 64 + 40);
            _2070.atlas_offset_y = cards.Load(ci * 64 + 44);
            _2070.mesh_instance_id = cards.Load(ci * 64 + 48);
            _2070.static_mesh_slot = cards.Load(ci * 64 + 52);
            _2070.flags = cards.Load(ci * 64 + 56);
            _2070.page_card = cards.Load(ci * 64 + 60);
            param_8.center = _2070.center;
            param_8.extent = _2070.extent;
            param_8.axis_direction = _2070.axis_direction;
            param_8.resolution = _2070.resolution;
            param_8.atlas_offset_x = _2070.atlas_offset_x;
            param_8.atlas_offset_y = _2070.atlas_offset_y;
            param_8.mesh_instance_id = _2070.mesh_instance_id;
            param_8.static_mesh_slot = _2070.static_mesh_slot;
            param_8.flags = _2070.flags;
            param_8.page_card = _2070.page_card;
            bool param_9 = ptOn2;
            uint param_10 = pageTable.Load(ci * 4 + 0);
            uint param_11 = ptPage2;
            SurfaceCacheCard _2101 = scResolveCardOrigin(param_8, param_9, param_10, param_11);
            SurfaceCacheCard card = _2101;
            if ((irp_params.ray_lookup & 4u) != 0u)
            {
                SurfaceCacheCard param_12 = card;
                float3 param_13 = rayO;
                float3 param_14 = tileRayDir;
                float param_15 = 0.0500000007450580596923828125f;
                float param_16 = tMax;
                float param_17 = band;
                bool _2130 = scRayCardSurfaceDDA(param_12, param_13, param_14, param_15, param_16, param_17, depth_atlas, param_18, param_19, param_20, param_21);
                tS = param_18;
                pS = param_19;
                uvS = param_20;
                rej = param_21;
                surfaceHit = _2130;
            }
            else
            {
                SurfaceCacheCard param_22 = card;
                float3 param_23 = rayO;
                float3 param_24 = tileRayDir;
                float param_25 = 0.0500000007450580596923828125f;
                float param_26 = tMax;
                float param_27 = band;
                bool _2151 = scRayCardSurfaceT(param_22, param_23, param_24, param_25, param_26, param_27, depth_atlas, param_28, param_29, param_30, param_31);
                tS = param_28;
                pS = param_29;
                uvS = param_30;
                rej = param_31;
                surfaceHit = _2151;
            }
            if (surfaceHit)
            {
                if (tS < bestT)
                {
                    bestT = tS;
                    bestPos = pS;
                    bestUV = uvS;
                    bestCard = ci;
                    found = true;
                }
            }
            else
            {
                if ((rej >= 1u) && (rej <= 8u))
                {
                    rejectHist |= (1u << (rej + 3u));
                }
            }
        }
    }
    return found;
}

uint rayTriangle(uint idx)
{
    return 4294967295u;
}

bool findGeometryCache(float3 hitPos, float3 rayO, float3 rayD, uint owner, uint _triangle, out float3 radiance, out float cacheT, inout uint bestCard, inout uint rejectMask)
{
    radiance = 0.0f.xxx;
    cacheT = -1.0f;
    bestCard = 4294967295u;
    rejectMask = 1u;
    float bestKey = 1000000015047466219876688855040.0f;
    bool ptOn = irp_params.page_table_enabled != 0u;
    uint ptPage = max(irp_params.sc_params.page_size, 1u);
    uint cardBegin = 0u;
    uint cardEnd = irp_params.sc_params.max_cards;
    if ((irp_params.ray_lookup & 2048u) != 0u)
    {
        bool direct = false;
        if ((irp_params.ray_lookup & 4096u) != 0u)
        {
            if (owner >= irp_params.lookup_count)
            {
                return false;
            }
            uint first = lookups.Load(owner * 48 + 40);
            uint last = lookups.Load(owner * 48 + 44);
            if ((first == 0u) && (last == 0u))
            {
                return false;
            }
            bool _2243 = first < last;
            bool _2250;
            if (_2243)
            {
                _2250 = last <= irp_params.sc_params.max_cards;
            }
            else
            {
                _2250 = _2243;
            }
            bool _2258;
            if (_2250)
            {
                _2258 = cards.Load(first * 64 + 48) == owner;
            }
            else
            {
                _2258 = _2250;
            }
            bool _2267;
            if (_2258)
            {
                _2267 = cards.Load((last - 1u) * 64 + 48) == owner;
            }
            else
            {
                _2267 = _2258;
            }
            if (_2267)
            {
                cardBegin = first;
                cardEnd = last;
                direct = true;
            }
        }
        if (!direct)
        {
            cardBegin = cardEnd;
            cardEnd = 0u;
            for (uint li = 0u; li < irp_params.lookup_count; li++)
            {
                uint first_1 = lookups.Load(li * 48 + 32);
                uint count = lookups.Load(li * 48 + 36);
                if (count == 0u)
                {
                    continue;
                }
                bool _2303 = first_1 >= irp_params.sc_params.max_cards;
                bool _2313;
                if (!_2303)
                {
                    _2313 = count > (irp_params.sc_params.max_cards - first_1);
                }
                else
                {
                    _2313 = _2303;
                }
                if (_2313)
                {
                    cardBegin = 0u;
                    cardEnd = irp_params.sc_params.max_cards;
                    break;
                }
                if (cards.Load(first_1 * 64 + 48) == owner)
                {
                    cardBegin = min(cardBegin, first_1);
                    cardEnd = max(cardEnd, (first_1 + count));
                }
            }
        }
        if (cardBegin >= cardEnd)
        {
            return false;
        }
    }
    SurfaceCacheCard param;
    float2 param_6;
    for (uint ci = cardBegin; ci < cardEnd; ci++)
    {
        bool _2356 = cards.Load(ci * 64 + 48) != owner;
        bool _2364;
        if (!_2356)
        {
            _2364 = cards.Load(ci * 64 + 36) == 0u;
        }
        else
        {
            _2364 = _2356;
        }
        if (_2364)
        {
            continue;
        }
        rejectMask &= 4294967294u;
        SurfaceCacheCard _2376;
        _2376.center = asfloat(cards.Load4(ci * 64 + 0));
        _2376.extent = asfloat(cards.Load4(ci * 64 + 16));
        _2376.axis_direction = cards.Load(ci * 64 + 32);
        _2376.resolution = cards.Load(ci * 64 + 36);
        _2376.atlas_offset_x = cards.Load(ci * 64 + 40);
        _2376.atlas_offset_y = cards.Load(ci * 64 + 44);
        _2376.mesh_instance_id = cards.Load(ci * 64 + 48);
        _2376.static_mesh_slot = cards.Load(ci * 64 + 52);
        _2376.flags = cards.Load(ci * 64 + 56);
        _2376.page_card = cards.Load(ci * 64 + 60);
        param.center = _2376.center;
        param.extent = _2376.extent;
        param.axis_direction = _2376.axis_direction;
        param.resolution = _2376.resolution;
        param.atlas_offset_x = _2376.atlas_offset_x;
        param.atlas_offset_y = _2376.atlas_offset_y;
        param.mesh_instance_id = _2376.mesh_instance_id;
        param.static_mesh_slot = _2376.static_mesh_slot;
        param.flags = _2376.flags;
        param.page_card = _2376.page_card;
        bool param_1 = ptOn;
        uint param_2 = pageTable.Load(ci * 4 + 0);
        uint param_3 = ptPage;
        SurfaceCacheCard _2404 = scResolveCardOrigin(param, param_1, param_2, param_3);
        SurfaceCacheCard card = _2404;
        float3 param_4 = hitPos;
        SurfaceCacheCard param_5 = card;
        float param_7 = 0.0f;
        float param_8 = 0.0f;
        bool _2413 = worldToCardUVMarginPad(param_4, param_5, param_6, param_7, param_8);
        float2 uv = param_6;
        bool _2415 = !_2413;
        bool _2426;
        if (!_2415)
        {
            SurfaceCacheCard param_9 = card;
            _2426 = dot(scCardFaceNormal(param_9), -rayD) >= 0.0f;
        }
        else
        {
            _2426 = _2415;
        }
        if (_2426)
        {
            rejectMask |= 2u;
            continue;
        }
    }
    return bestCard != 4294967295u;
}

uint scGridCellIndex(SCGridParams gp, float3 p)
{
    float3 g = (p - gp.grid_min) / gp.cell_size.xxx;
    bool _956 = g.x < 0.0f;
    bool _963;
    if (!_956)
    {
        _963 = g.y < 0.0f;
    }
    else
    {
        _963 = _956;
    }
    bool _970;
    if (!_963)
    {
        _970 = g.z < 0.0f;
    }
    else
    {
        _970 = _963;
    }
    if (_970)
    {
        return 4294967295u;
    }
    uint3 c = uint3(g);
    bool _982 = c.x >= gp.dims.x;
    bool _991;
    if (!_982)
    {
        _991 = c.y >= gp.dims.y;
    }
    else
    {
        _991 = _982;
    }
    bool _1000;
    if (!_991)
    {
        _1000 = c.z >= gp.dims.z;
    }
    else
    {
        _1000 = _991;
    }
    if (_1000)
    {
        return 4294967295u;
    }
    return c.x + (gp.dims.x * (c.y + (gp.dims.y * c.z)));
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
    bool _621 = worldToCardUVMarginPad(param, param_1, param_2, param_3, param_4);
    float2 atlasUV = param_2;
    if (!_621)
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
    bool _687 = isnan(depth);
    bool _693;
    if (!_687)
    {
        _693 = isinf(depth);
    }
    else
    {
        _693 = _687;
    }
    if (_693 || (depth < 0.0f))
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
    bool _774 = any(isnan(c));
    bool _781;
    if (!_774)
    {
        _781 = any(isinf(c));
    }
    else
    {
        _781 = _774;
    }
    if (_781)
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
    bool _820 = scQueryCardCandidateDbg(param, param_1, param_2, param_3, param_4, depthAtlas, lightingAtlas, param_5, param_6, param_7, param_8);
    outRadiance = param_6;
    outKey = param_7;
    uint rejectDummy = param_8;
    return _820;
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
    uint resTid = (gl_LocalInvocationID.y * 8u) + gl_LocalInvocationID.x;
    if (resTid < 12u)
    {
        uint _2461;
        scgo.GetDimensions(_2461);
        _2461 = (_2461 - 0) / 4;
        uint _2465;
        if (int(_2461) >= 16)
        {
            _2465 = scgo.Load(resTid * 4 + 0);
        }
        else
        {
            _2465 = 0u;
        }
        s_scResHdr[resTid] = _2465;
    }
    GroupMemoryBarrierWithGroupSync();
    uint probe_x = gl_GlobalInvocationID.x;
    uint probe_y = gl_GlobalInvocationID.y;
    uint tiles_x = irp_params.sc_params.atlas_size / irp_params.tile_size;
    uint probe_idx = (probe_y * tiles_x) + probe_x;
    uint rays = irp_params.rays_per_probe;
    uint tile_size = irp_params.tile_size;
    uint2 tile_origin = uint2(probe_x * tile_size, probe_y * tile_size);
    bool _2513 = tile_origin.x >= irp_params.sc_params.atlas_size;
    bool _2522;
    if (!_2513)
    {
        _2522 = tile_origin.y >= irp_params.sc_params.atlas_size;
    }
    else
    {
        _2522 = _2513;
    }
    if (_2522)
    {
        return;
    }
    bool _2529 = irp_params.refresh_stride <= 1u;
    bool _2540;
    if (!_2529)
    {
        _2540 = (probe_idx % irp_params.refresh_stride) == irp_params.refresh_phase;
    }
    else
    {
        _2540 = _2529;
    }
    bool refreshed = _2540;
    uint tvWord = probe_idx >> 5u;
    uint tvBit = 1u << (probe_idx & 31u);
    uint _2556;
    tile_valid.InterlockedOr(tvWord * 4 + 0, 0u, _2556);
    uint validityWord = _2556;
    bool tileWasValid = (validityWord & tvBit) != 0u;
    uint2 centerTexel = tile_origin + (tile_size / 2u).xx;
    float centerDepth = depth_atlas.Load(int3(int2(centerTexel), 0)).x;
    float2 enc_n = normal_atlas.Load(int3(int2(centerTexel), 0)).xy;
    float2 param = enc_n;
    float3 _2584 = octDecode(param);
    float3 probe_normal = _2584;
    float3 tileRayDir = float3(0.0f, -1.0f, 0.0f);
    float3 indirect = 0.0f.xxx;
    uint currentRayCount = 0u;
    uint measurementCount = 0u;
    bool _2593 = refreshed && (centerDepth > 0.0f);
    bool _2599;
    if (_2593)
    {
        _2599 = !isinf(centerDepth);
    }
    else
    {
        _2599 = _2593;
    }
    if (_2599)
    {
        uint _2603;
        scgo.GetDimensions(_2603);
        _2603 = (_2603 - 0) / 4;
        SCGridParams _2606;
        if (int(_2603) >= 16)
        {
            uint4 param_1 = uint4(s_scResHdr[0], s_scResHdr[1], s_scResHdr[2], s_scResHdr[3]);
            uint4 param_2 = uint4(s_scResHdr[4], s_scResHdr[5], s_scResHdr[6], s_scResHdr[7]);
            uint4 param_3 = uint4(s_scResHdr[8], s_scResHdr[9], s_scResHdr[10], s_scResHdr[11]);
            _2606 = scGridDecode(param_1, param_2, param_3);
        }
        else
        {
            _2606 = _2643;
        }
        SCGridParams scGrid = _2606;
        bool3 _2653 = (abs(probe_normal.y) < 0.999000012874603271484375f).xxx;
        float3 tileUp = float3(_2653.x ? float3(0.0f, 1.0f, 0.0f).x : float3(1.0f, 0.0f, 0.0f).x, _2653.y ? float3(0.0f, 1.0f, 0.0f).y : float3(1.0f, 0.0f, 0.0f).y, _2653.z ? float3(0.0f, 1.0f, 0.0f).z : float3(1.0f, 0.0f, 0.0f).z);
        float3 tileTangent = normalize(cross(tileUp, probe_normal));
        float3 tileBitangent = cross(probe_normal, tileTangent);
        float param_9;
        float2 param_10;
        uint param_11;
        uint param_12;
        float3 param_19;
        float param_20;
        uint param_21;
        uint param_22;
        float3 param_29;
        float param_30;
        uint param_31;
        uint param_32;
        float param_35;
        float2 param_36;
        uint param_37;
        uint param_38;
        SurfaceCacheCard rawCard;
        SurfaceCacheCard _3246;
        float3 param_51;
        float param_52;
        SurfaceCacheCard param_53;
        float3 param_62;
        float param_63;
        for (uint r = 0u; r < rays; r++)
        {
            uint hit_idx = (probe_idx * rays) + r;
            float3 hit_pos = asfloat(ray_hits.Load4(hit_idx * 32 + 0)).xyz;
            uint hit_identity = ray_hits.Load(hit_idx * 32 + 16);
            uint hit_type = hit_identity & 7u;
            float3 radiance = 0.0f.xxx;
            if (hit_type >= 4u)
            {
                continue;
            }
            currentRayCount++;
            if (hit_type == 3u)
            {
                measurementCount++;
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
            tileRayDir = normalize(((tileTangent * local_dir.x) + (tileBitangent * local_dir.y)) + (probe_normal * local_dir.z));
            bool _2765 = (irp_params.ray_lookup & 2u) != 0u;
            bool _2772;
            if (_2765)
            {
                _2772 = (hit_idx % 37u) == 0u;
            }
            else
            {
                _2772 = _2765;
            }
            bool _2779;
            if (_2772)
            {
                _2779 = (hit_idx / 37u) < 16384u;
            }
            else
            {
                _2779 = _2772;
            }
            if (_2779)
            {
                float3 origin = asfloat(ray_hits.Load4(hit_idx * 32 + 16).yzw);
                float3 param_7 = origin;
                float3 param_8 = tileRayDir;
                bool _2802 = findRaySurface(param_7, param_8, param_9, param_10, param_11, param_12);
                float bestT = param_9;
                float2 bestUV = param_10;
                uint rejects = param_11;
                uint bestCard = param_12;
                bool found = _2802;
                if ((irp_params.ray_lookup & 8u) != 0u)
                {
                    rejects = 0u;
                    bool _2817 = (hit_type == 0u) || (hit_type == 1u);
                    bool _2823;
                    if (_2817)
                    {
                        _2823 = (hit_identity >> 3u) != 0u;
                    }
                    else
                    {
                        _2823 = _2817;
                    }
                    bool _2850;
                    if (_2823)
                    {
                        uint param_13 = hit_idx;
                        float3 param_14 = hit_pos;
                        float3 param_15 = origin;
                        float3 param_16 = tileRayDir;
                        uint param_17 = (hit_identity >> 3u) - 1u;
                        uint param_18 = rayTriangle(param_13);
                        bool _2845 = findGeometryCache(param_14, param_15, param_16, param_17, param_18, param_19, param_20, param_21, param_22);
                        float3 cacheRadiance = param_19;
                        bestT = param_20;
                        bestCard = param_21;
                        rejects = param_22;
                        _2850 = _2845;
                    }
                    else
                    {
                        _2850 = _2823;
                    }
                    found = _2850;
                }
                uint at = 16u + ((hit_idx / 37u) * 16u);
                ray_stats.Store((at + 0u) * 4 + 0, asuint(origin.x));
                ray_stats.Store((at + 1u) * 4 + 0, asuint(origin.y));
                ray_stats.Store((at + 2u) * 4 + 0, asuint(origin.z));
                ray_stats.Store((at + 3u) * 4 + 0, asuint(0.0500000007450580596923828125f));
                ray_stats.Store((at + 4u) * 4 + 0, asuint(tileRayDir.x));
                ray_stats.Store((at + 5u) * 4 + 0, asuint(tileRayDir.y));
                ray_stats.Store((at + 6u) * 4 + 0, asuint(tileRayDir.z));
                ray_stats.Store((at + 7u) * 4 + 0, asuint(irp_params.ray_max_distance));
                ray_stats.Store((at + 8u) * 4 + 0, asuint(asfloat(ray_hits.Load(hit_idx * 32 + 12))));
                ray_stats.Store((at + 9u) * 4 + 0, asuint(found ? bestT : (-1.0f)));
                ray_stats.Store((at + 10u) * 4 + 0, hit_idx);
                ray_stats.Store((at + 11u) * 4 + 0, hit_type);
                ray_stats.Store((at + 12u) * 4 + 0, irp_params.frame_index + 1u);
                ray_stats.Store((at + 13u) * 4 + 0, uint(found));
                ray_stats.Store((at + 14u) * 4 + 0, rejects);
                ray_stats.Store((at + 15u) * 4 + 0, bestCard);
            }
            if ((hit_type == 0u) || (hit_type == 1u))
            {
                if ((irp_params.ray_lookup & 8u) != 0u)
                {
                    if ((hit_identity >> 3u) == 0u)
                    {
                        continue;
                    }
                    float3 origin_1 = asfloat(ray_hits.Load4(hit_idx * 32 + 16).yzw);
                    uint param_23 = hit_idx;
                    float3 param_24 = hit_pos;
                    float3 param_25 = origin_1;
                    float3 param_26 = tileRayDir;
                    uint param_27 = (hit_identity >> 3u) - 1u;
                    uint param_28 = rayTriangle(param_23);
                    bool _2998 = findGeometryCache(param_24, param_25, param_26, param_27, param_28, param_29, param_30, param_31, param_32);
                    radiance = param_29;
                    float cacheT = param_30;
                    uint bestCard_1 = param_31;
                    uint rejectMask = param_32;
                    if (!_2998)
                    {
                        continue;
                    }
                    indirect += radiance;
                    measurementCount++;
                    continue;
                }
                if ((irp_params.ray_lookup & 1u) != 0u)
                {
                    float band = max(irp_params.hit_band, 0.1500000059604644775390625f);
                    float sdfDist = asfloat(ray_hits.Load(hit_idx * 32 + 12));
                    float3 rayO = hit_pos - (tileRayDir * sdfDist);
                    float3 param_33 = rayO;
                    float3 param_34 = tileRayDir;
                    bool _3046 = findRaySurface(param_33, param_34, param_35, param_36, param_37, param_38);
                    float bestT_1 = param_35;
                    float2 bestUV_1 = param_36;
                    uint rejectHist = param_37;
                    uint bestCard_2 = param_38;
                    bool found_1 = _3046;
                    uint _3052;
                    ray_stats.InterlockedAdd(0, 1u, _3052);
                    if (rejectHist != 0u)
                    {
                        for (uint b = 0u; b < 8u; b++)
                        {
                            if ((rejectHist & (1u << (b + 4u))) != 0u)
                            {
                                uint _3076;
                                ray_stats.InterlockedAdd((b + 6u) * 4 + 0, 1u, _3076);
                            }
                        }
                    }
                    if (found_1)
                    {
                        float delta = abs(bestT_1 - sdfDist);
                        if (delta <= 0.0500000007450580596923828125f)
                        {
                            uint _3092;
                            ray_stats.InterlockedAdd(8, 1u, _3092);
                        }
                        else
                        {
                            if (delta <= 0.1500000059604644775390625f)
                            {
                                uint _3099;
                                ray_stats.InterlockedAdd(12, 1u, _3099);
                            }
                            else
                            {
                                if (delta <= 0.449999988079071044921875f)
                                {
                                    uint _3106;
                                    ray_stats.InterlockedAdd(16, 1u, _3106);
                                }
                                else
                                {
                                    uint _3109;
                                    ray_stats.InterlockedAdd(20, 1u, _3109);
                                }
                            }
                        }
                        uint _3111;
                        ray_stats.InterlockedAdd(4, 1u, _3111);
                        uint2 texel = uint2(clamp(bestUV_1, 0.0f.xx, float(irp_params.sc_params.atlas_size - 1u).xx));
                        float3 cand = prev_lighting.Load(int3(int2(texel), 0)).xyz;
                        bool _3130 = any(isnan(cand));
                        bool _3137;
                        if (!_3130)
                        {
                            _3137 = any(isinf(cand));
                        }
                        else
                        {
                            _3137 = _3130;
                        }
                        if (_3137)
                        {
                            continue;
                        }
                        radiance = cand;
                        measurementCount++;
                        indirect += cand;
                        continue;
                    }
                    continue;
                }
                bool found_2 = false;
                float bestKey = 1000000015047466219876688855040.0f;
                bool ptOn = irp_params.page_table_enabled != 0u;
                uint ptPage = max(irp_params.sc_params.page_size, 1u);
                if (scGrid.card_count > 0u)
                {
                    SCGridParams param_39 = scGrid;
                    float3 param_40 = hit_pos;
                    uint cell = scGridCellIndex(param_39, param_40);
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
                            SurfaceCacheCard _3213;
                            _3213.center = asfloat(cards.Load4(ci * 64 + 0));
                            _3213.extent = asfloat(cards.Load4(ci * 64 + 16));
                            _3213.axis_direction = cards.Load(ci * 64 + 32);
                            _3213.resolution = cards.Load(ci * 64 + 36);
                            _3213.atlas_offset_x = cards.Load(ci * 64 + 40);
                            _3213.atlas_offset_y = cards.Load(ci * 64 + 44);
                            _3213.mesh_instance_id = cards.Load(ci * 64 + 48);
                            _3213.static_mesh_slot = cards.Load(ci * 64 + 52);
                            _3213.flags = cards.Load(ci * 64 + 56);
                            _3213.page_card = cards.Load(ci * 64 + 60);
                            rawCard.center = _3213.center;
                            rawCard.extent = _3213.extent;
                            rawCard.axis_direction = _3213.axis_direction;
                            rawCard.resolution = _3213.resolution;
                            rawCard.atlas_offset_x = _3213.atlas_offset_x;
                            rawCard.atlas_offset_y = _3213.atlas_offset_y;
                            rawCard.mesh_instance_id = _3213.mesh_instance_id;
                            rawCard.static_mesh_slot = _3213.static_mesh_slot;
                            rawCard.flags = _3213.flags;
                            rawCard.page_card = _3213.page_card;
                            SurfaceCacheCard param_41 = rawCard;
                            if (dot(scCardFaceNormal(param_41), -tileRayDir) >= 0.0f)
                            {
                                continue;
                            }
                            if (ptOn)
                            {
                                SurfaceCacheCard param_42 = rawCard;
                                bool param_43 = true;
                                uint param_44 = pageTable.Load(ci * 4 + 0);
                                uint param_45 = ptPage;
                                SurfaceCacheCard _3258 = scResolveCardOrigin(param_42, param_43, param_44, param_45);
                                _3246 = _3258;
                            }
                            else
                            {
                                _3246 = rawCard;
                            }
                            SurfaceCacheCard card = _3246;
                            SurfaceCacheCard param_46 = card;
                            float3 param_47 = hit_pos;
                            float3 param_48 = -tileRayDir;
                            float param_49 = max(irp_params.hit_band, 0.1500000059604644775390625f);
                            float3 param_50 = 0.0f.xxx;
                            bool _3278 = scQueryCardCandidate(param_46, param_47, param_48, param_49, depth_atlas, prev_lighting, param_50, param_51, param_52);
                            float3 cand_1 = param_51;
                            float key = param_52;
                            if (_3278)
                            {
                                if (key < bestKey)
                                {
                                    bestKey = key;
                                    radiance = cand_1;
                                    found_2 = true;
                                }
                            }
                        }
                    }
                }
                else
                {
                    for (uint li = 0u; (li < irp_params.lookup_count) && (!found_2); li++)
                    {
                        float3 mn = asfloat(lookups.Load4(li * 48 + 0)).xyz;
                        float3 mx = asfloat(lookups.Load4(li * 48 + 16)).xyz;
                        bool _3320 = hit_pos.x < mn.x;
                        bool _3329;
                        if (!_3320)
                        {
                            _3329 = hit_pos.x > mx.x;
                        }
                        else
                        {
                            _3329 = _3320;
                        }
                        bool _3338;
                        if (!_3329)
                        {
                            _3338 = hit_pos.y < mn.y;
                        }
                        else
                        {
                            _3338 = _3329;
                        }
                        bool _3347;
                        if (!_3338)
                        {
                            _3347 = hit_pos.y > mx.y;
                        }
                        else
                        {
                            _3347 = _3338;
                        }
                        bool _3356;
                        if (!_3347)
                        {
                            _3356 = hit_pos.z < mn.z;
                        }
                        else
                        {
                            _3356 = _3347;
                        }
                        bool _3365;
                        if (!_3356)
                        {
                            _3365 = hit_pos.z > mx.z;
                        }
                        else
                        {
                            _3365 = _3356;
                        }
                        if (_3365)
                        {
                            continue;
                        }
                        for (uint ci_1 = lookups.Load(li * 48 + 32); ci_1 < (lookups.Load(li * 48 + 32) + lookups.Load(li * 48 + 36)); ci_1++)
                        {
                            SurfaceCacheCard _3392;
                            _3392.center = asfloat(cards.Load4(ci_1 * 64 + 0));
                            _3392.extent = asfloat(cards.Load4(ci_1 * 64 + 16));
                            _3392.axis_direction = cards.Load(ci_1 * 64 + 32);
                            _3392.resolution = cards.Load(ci_1 * 64 + 36);
                            _3392.atlas_offset_x = cards.Load(ci_1 * 64 + 40);
                            _3392.atlas_offset_y = cards.Load(ci_1 * 64 + 44);
                            _3392.mesh_instance_id = cards.Load(ci_1 * 64 + 48);
                            _3392.static_mesh_slot = cards.Load(ci_1 * 64 + 52);
                            _3392.flags = cards.Load(ci_1 * 64 + 56);
                            _3392.page_card = cards.Load(ci_1 * 64 + 60);
                            param_53.center = _3392.center;
                            param_53.extent = _3392.extent;
                            param_53.axis_direction = _3392.axis_direction;
                            param_53.resolution = _3392.resolution;
                            param_53.atlas_offset_x = _3392.atlas_offset_x;
                            param_53.atlas_offset_y = _3392.atlas_offset_y;
                            param_53.mesh_instance_id = _3392.mesh_instance_id;
                            param_53.static_mesh_slot = _3392.static_mesh_slot;
                            param_53.flags = _3392.flags;
                            param_53.page_card = _3392.page_card;
                            bool param_54 = ptOn;
                            uint param_55 = pageTable.Load(ci_1 * 4 + 0);
                            uint param_56 = ptPage;
                            SurfaceCacheCard _3420 = scResolveCardOrigin(param_53, param_54, param_55, param_56);
                            SurfaceCacheCard card_1 = _3420;
                            SurfaceCacheCard param_57 = card_1;
                            float3 param_58 = hit_pos;
                            float3 param_59 = -tileRayDir;
                            float param_60 = max(irp_params.hit_band, 0.1500000059604644775390625f);
                            float3 param_61 = 0.0f.xxx;
                            bool _3437 = scQueryCardCandidate(param_57, param_58, param_59, param_60, depth_atlas, prev_lighting, param_61, param_62, param_63);
                            float3 cand_2 = param_62;
                            float key_1 = param_63;
                            if (_3437)
                            {
                                if (key_1 < bestKey)
                                {
                                    bestKey = key_1;
                                    radiance = cand_2;
                                    found_2 = true;
                                }
                            }
                        }
                    }
                }
                if (!found_2)
                {
                    continue;
                }
            }
            else
            {
                if (irp_params.tile_sky_color.w > 0.5f)
                {
                    float3 param_64 = tileRayDir;
                    radiance = EvaluateSkyBase(param_64) * irp_params.tile_sky_color.xyz;
                }
                else
                {
                    radiance = irp_params.tile_sky_color.xyz;
                }
            }
            indirect += radiance;
            measurementCount++;
        }
    }
    uint minMeasurements = min(rays, 4u);
    bool currentEstimateValid = (refreshed && (currentRayCount == rays)) && (measurementCount >= minMeasurements);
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
        uint _3512;
        tile_valid.InterlockedOr(tvWord * 4 + 0, tvBit, _3512);
    }
    else
    {
        bool _3520;
        if (tileWasValid)
        {
            _3520 = irp_params.temporal_weight <= 0.0f;
        }
        else
        {
            _3520 = tileWasValid;
        }
        if (_3520)
        {
            uint _3527;
            tile_valid.InterlockedAnd(tvWord * 4 + 0, ~tvBit, _3527);
        }
    }
    float tw = clamp(irp_params.temporal_weight, 0.0f, 0.949999988079071044921875f);
    bool hasHistory = (irp_params.frame_index >= 2u) && (tw > 0.0f);
    bool _3542 = irp_params.recon_enabled != 0u;
    bool _3549;
    if (_3542)
    {
        _3549 = irp_params.tile_growth_cap > 0.0f;
    }
    else
    {
        _3549 = _3542;
    }
    if (((_3549 && currentEstimateValid) && tileWasValid) && hasHistory)
    {
        float3 prevCap = prev_tile_grid.Load(int3(int2(int(probe_x), int(probe_y)), 0)).xyz;
        if (all(bool3(prevCap.x >= 0.0f.xxx.x, prevCap.y >= 0.0f.xxx.y, prevCap.z >= 0.0f.xxx.z)))
        {
            float3 cap = (prevCap * irp_params.tile_growth_cap) + 0.0199999995529651641845703125f.xxx;
            indirect = min(indirect, prevCap + cap);
        }
    }
    if (irp_params.recon_enabled != 0u)
    {
        float3 tileValue = indirect;
        float tileValid;
        if (!currentEstimateValid)
        {
            tileValid = 0.0f;
            if (tileWasValid && hasHistory)
            {
                tileValue = prev_tile_grid.Load(int3(int2(int(probe_x), int(probe_y)), 0)).xyz;
                tileValid = 1.0f;
            }
        }
        else
        {
            if (hasHistory)
            {
                float3 prev = prev_tile_grid.Load(int3(int2(int(probe_x), int(probe_y)), 0)).xyz;
                tileValue = lerp(indirect, prev, tw.xxx);
                tileValid = 1.0f;
            }
            else
            {
                tileValid = 1.0f;
            }
        }
        tile_grid[int2(int(probe_x), int(probe_y))] = float4(tileValue, tileValid);
        uint foundCard = 4095u;
        uint _3652;
        tile_owners.GetDimensions(_3652);
        _3652 = (_3652 - 0) / 4;
        if (probe_idx < uint(int(_3652)))
        {
            uint ownerCard = tile_owners.Load(probe_idx * 4 + 0);
            if (ownerCard < irp_params.card_count)
            {
                foundCard = ownerCard;
            }
        }
        tile_aux[int2(int(probe_x), int(probe_y))] = float4(enc_n.x, enc_n.y, centerDepth, float(foundCard));
        return;
    }
    for (uint dy = 0u; dy < tile_size; dy++)
    {
        for (uint dx = 0u; dx < tile_size; dx++)
        {
            uint2 texel_1 = tile_origin + uint2(dx, dy);
            bool _3713 = texel_1.x >= irp_params.sc_params.atlas_size;
            bool _3722;
            if (!_3713)
            {
                _3722 = texel_1.y >= irp_params.sc_params.atlas_size;
            }
            else
            {
                _3722 = _3713;
            }
            if (_3722)
            {
                continue;
            }
            if (!currentEstimateValid)
            {
                if (tileWasValid && hasHistory)
                {
                    float3 prev_1 = prev_indirect_out.Load(int3(int2(texel_1), 0)).xyz;
                    indirect_out[int2(texel_1)] = float4(prev_1, 1.0f);
                }
                else
                {
                    indirect_out[int2(texel_1)] = 0.0f.xxxx;
                }
                continue;
            }
            float3 albedo = albedo_atlas[int2(texel_1)].xyz;
            float3 current = indirect * albedo;
            if (hasHistory)
            {
                float3 prev_2 = prev_indirect_out.Load(int3(int2(texel_1), 0)).xyz;
                current = lerp(current, prev_2, tw.xxx);
            }
            indirect_out[int2(texel_1)] = float4(current, 1.0f);
        }
    }
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

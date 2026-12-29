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

struct IndirectTraceParams
{
    SurfaceCacheParams sc_params;
    uint tile_size;
    uint rays_per_probe;
    uint frame_index;
    float near_distance;
    float max_ray_distance;
    uint refresh_stride;
    uint refresh_phase;
    float4 sdf_origins[3];
    float4 sdf_voxel_sizes[3];
    float4 sdf_extents[3];
    uint sdf_resolutions[3];
    uint4 sdf_cascade_count;
};

struct ProbeRayHit
{
    float4 hit_position_dist;
    uint4 hit_type_pad;
};

static const uint3 gl_WorkGroupSize = uint3(32u, 2u, 1u);

cbuffer IndirectTraceParamsBlock : register(b6, space0)
{
    IndirectTraceParams itp_params : packoffset(c0);
};

ByteAddressBuffer active_args : register(t14, space0);
ByteAddressBuffer active_trace_tiles : register(t13, space0);
ByteAddressBuffer owners : register(t12, space0);
ByteAddressBuffer cards : register(t7, space0);
RWByteAddressBuffer ray_hits : register(u8, space0);
cbuffer GDBlock : register(b5, space0)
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

cbuffer SPIRV_Cross_NumWorkgroups
{
    uint3 SPIRV_Cross_NumWorkgroups_1_count : packoffset(c0);
};

Texture3D<float4> sdf0 : register(t2, space0);
Texture3D<float4> sdf1 : register(t3, space0);
Texture3D<float4> sdf2 : register(t4, space0);
RWTexture2D<float> depth_atlas : register(u0, space0);
RWTexture2D<float2> normal_atlas : register(u1, space0);
Texture3D<float4> sdf0_mip0 : register(t9, space0);
Texture3D<float4> sdf0_mip1 : register(t10, space0);
Texture3D<float4> sdf0_mip2 : register(t11, space0);

static uint3 gl_WorkGroupID;
static uint3 gl_LocalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
};

groupshared uint s_tileOk[2];
groupshared float4 s_rayOriginDist[2];
groupshared float3 s_probeNormal[2];
groupshared float3 s_tileTangent[2];
groupshared float3 s_tileBitangent[2];

uint3 spvTextureSize(Texture3D<float4> Tex, uint Level, out uint Param)
{
    uint3 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, ret.z, Param);
    return ret;
}

float3 octDecode(inout float2 f)
{
    f = (f * 2.0f) - 1.0f.xx;
    float3 n = float3(f.x, f.y, (1.0f - abs(f.x)) - abs(f.y));
    float t = clamp(-n.z, 0.0f, 1.0f);
    float3 _233 = n;
    float3 _237 = n;
    float2 _239 = _237.xy + lerp(t.xx, (-t).xx, step(0.0f.xx, _233.xy));
    n.x = _239.x;
    n.y = _239.y;
    return normalize(n);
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

float sampleSDFNearest(Texture3D<float4> sdf, float3 uvw)
{
    uint _307_dummy_parameter;
    int3 size = int3(spvTextureSize(sdf, uint(0), _307_dummy_parameter));
    int3 coord = int3(clamp(uvw, 0.0f.xxx, 1.0f.xxx) * float3(size));
    return sdf.Load(int4(clamp(coord, int3(0, 0, 0), size - int3(1, 1, 1)), 0)).x;
}

float sampleSDF(float3 pos)
{
    if (itp_params.sdf_cascade_count.x > 0u)
    {
        float3 uvw = (pos - itp_params.sdf_origins[0].xyz) / itp_params.sdf_extents[0].xyz;
        bool _733 = uvw.x >= 0.0f;
        bool _739;
        if (_733)
        {
            _739 = uvw.x <= 1.0f;
        }
        else
        {
            _739 = _733;
        }
        bool _745;
        if (_739)
        {
            _745 = uvw.y >= 0.0f;
        }
        else
        {
            _745 = _739;
        }
        bool _751;
        if (_745)
        {
            _751 = uvw.y <= 1.0f;
        }
        else
        {
            _751 = _745;
        }
        bool _757;
        if (_751)
        {
            _757 = uvw.z >= 0.0f;
        }
        else
        {
            _757 = _751;
        }
        bool _763;
        if (_757)
        {
            _763 = uvw.z <= 1.0f;
        }
        else
        {
            _763 = _757;
        }
        if (_763)
        {
            float3 param = uvw;
            return sampleSDFNearest(sdf0, param);
        }
    }
    if (itp_params.sdf_cascade_count.x > 1u)
    {
        float3 uvw_1 = (pos - itp_params.sdf_origins[1].xyz) / itp_params.sdf_extents[1].xyz;
        bool _787 = uvw_1.x >= 0.0f;
        bool _793;
        if (_787)
        {
            _793 = uvw_1.x <= 1.0f;
        }
        else
        {
            _793 = _787;
        }
        bool _799;
        if (_793)
        {
            _799 = uvw_1.y >= 0.0f;
        }
        else
        {
            _799 = _793;
        }
        bool _805;
        if (_799)
        {
            _805 = uvw_1.y <= 1.0f;
        }
        else
        {
            _805 = _799;
        }
        bool _811;
        if (_805)
        {
            _811 = uvw_1.z >= 0.0f;
        }
        else
        {
            _811 = _805;
        }
        bool _817;
        if (_811)
        {
            _817 = uvw_1.z <= 1.0f;
        }
        else
        {
            _817 = _811;
        }
        if (_817)
        {
            float3 param_1 = uvw_1;
            return sampleSDFNearest(sdf1, param_1);
        }
    }
    if (itp_params.sdf_cascade_count.x > 2u)
    {
        float3 uvw_2 = (pos - itp_params.sdf_origins[2].xyz) / itp_params.sdf_extents[2].xyz;
        bool _842 = uvw_2.x >= 0.0f;
        bool _848;
        if (_842)
        {
            _848 = uvw_2.x <= 1.0f;
        }
        else
        {
            _848 = _842;
        }
        bool _854;
        if (_848)
        {
            _854 = uvw_2.y >= 0.0f;
        }
        else
        {
            _854 = _848;
        }
        bool _860;
        if (_854)
        {
            _860 = uvw_2.y <= 1.0f;
        }
        else
        {
            _860 = _854;
        }
        bool _866;
        if (_860)
        {
            _866 = uvw_2.z >= 0.0f;
        }
        else
        {
            _866 = _860;
        }
        bool _872;
        if (_866)
        {
            _872 = uvw_2.z <= 1.0f;
        }
        else
        {
            _872 = _866;
        }
        if (_872)
        {
            float3 param_2 = uvw_2;
            return sampleSDFNearest(sdf2, param_2);
        }
    }
    return 1000000.0f;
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
    uint _287 = scTileHash32(param);
    uint param_1 = seed ^ 48610963u;
    uint _295 = scTileHash32(param_1);
    return float2(float(_287 >> 8u), float(_295 >> 8u)) * 5.9604644775390625e-08f;
}

float coneMipLevelGLSL(float footprint, float voxelSize, float maxMip)
{
    return floor(clamp(log2(max(footprint / (voxelSize * 2.0f), 1.0f)), 0.0f, maxMip - 1.0f));
}

float sampleSDFCascadeMipGLSL(Texture3D<float4> mipTex, float3 worldPos, float3 cascadeOrigin, float3 cascadeExtent)
{
    float3 uvw = (worldPos - cascadeOrigin) / cascadeExtent;
    bool _337 = any(bool3(uvw.x < 0.0f.xxx.x, uvw.y < 0.0f.xxx.y, uvw.z < 0.0f.xxx.z));
    bool _344;
    if (!_337)
    {
        _344 = any(bool3(uvw.x > 1.0f.xxx.x, uvw.y > 1.0f.xxx.y, uvw.z > 1.0f.xxx.z));
    }
    else
    {
        _344 = _337;
    }
    if (_344)
    {
        return 10000000000.0f;
    }
    uint _351_dummy_parameter;
    int3 size = int3(spvTextureSize(mipTex, uint(0), _351_dummy_parameter));
    float3 p = (clamp(uvw, 0.0f.xxx, 1.0f.xxx) * float3(size)) - 0.5f.xxx;
    int3 base = int3(clamp(floor(p), 0.0f.xxx, float3(size) - 1.0f.xxx));
    float3 f = frac(p);
    int3 c1 = min((base + int3(1, 1, 1)), (size - int3(1, 1, 1)));
    float d000 = mipTex.Load(int4(int3(base.x, base.y, base.z), 0)).x;
    float d100 = mipTex.Load(int4(int3(c1.x, base.y, base.z), 0)).x;
    float d010 = mipTex.Load(int4(int3(base.x, c1.y, base.z), 0)).x;
    float d110 = mipTex.Load(int4(int3(c1.x, c1.y, base.z), 0)).x;
    float d001 = mipTex.Load(int4(int3(base.x, base.y, c1.z), 0)).x;
    float d101 = mipTex.Load(int4(int3(c1.x, base.y, c1.z), 0)).x;
    float d011 = mipTex.Load(int4(int3(base.x, c1.y, c1.z), 0)).x;
    float d111 = mipTex.Load(int4(int3(c1.x, c1.y, c1.z), 0)).x;
    return lerp(lerp(lerp(d000, d100, f.x), lerp(d010, d110, f.x), f.y), lerp(lerp(d001, d101, f.x), lerp(d011, d111, f.x), f.y), f.z);
}

bool coneHitOccluded(Texture3D<float4> mip0, Texture3D<float4> mip1, Texture3D<float4> mip2, float3 rayOrigin, float3 rayDir, float travelled, float maxDist, float rays)
{
    uint _513_dummy_parameter;
    int baseRes = int3(spvTextureSize(sdf0, uint(0), _513_dummy_parameter)).x;
    uint _517_dummy_parameter;
    int m0Res = int3(spvTextureSize(mip0, uint(0), _517_dummy_parameter)).x;
    if (((baseRes <= 0) || (m0Res <= 0)) || (m0Res >= baseRes))
    {
        return false;
    }
    float3 org = itp_params.sdf_origins[0].xyz;
    float3 ext = itp_params.sdf_extents[0].xyz;
    float3 _558 = 1.0f.xxx / rayDir;
    float3 _560 = abs(rayDir);
    bool3 _563 = bool3(_560.x > 9.9999999392252902907785028219223e-09f.xxx.x, _560.y > 9.9999999392252902907785028219223e-09f.xxx.y, _560.z > 9.9999999392252902907785028219223e-09f.xxx.z);
    float3 invD = float3(_563.x ? _558.x : 100000000.0f.xxx.x, _563.y ? _558.y : 100000000.0f.xxx.y, _563.z ? _558.z : 100000000.0f.xxx.z);
    float3 t0s = (org - rayOrigin) * invD;
    float3 t1s = ((org + ext) - rayOrigin) * invD;
    float3 tsm = min(t0s, t1s);
    float3 tbg = max(t0s, t1s);
    float tEnter = max(max(tsm.x, tsm.y), max(tsm.z, 0.0f));
    float tExit = min(min(tbg.x, tbg.y), tbg.z);
    if (tExit <= tEnter)
    {
        return false;
    }
    float sampleT = min(min(travelled, maxDist), tExit);
    if (sampleT <= tEnter)
    {
        return false;
    }
    float3 samplePos = rayOrigin + (rayDir * sampleT);
    float rayAngle = sqrt(12.56637096405029296875f / max(rays, 1.0f));
    float footprint = sampleT * rayAngle;
    if (footprint <= 0.0f)
    {
        return false;
    }
    float voxel0 = ext.x / float(baseRes);
    float param = footprint;
    float param_1 = voxel0;
    float param_2 = 3.0f;
    float level = coneMipLevelGLSL(param, param_1, param_2);
    float mipD;
    if (level < 0.5f)
    {
        float3 param_3 = samplePos;
        float3 param_4 = org;
        float3 param_5 = ext;
        mipD = sampleSDFCascadeMipGLSL(mip0, param_3, param_4, param_5);
    }
    else
    {
        if (level < 1.5f)
        {
            uint _678_dummy_parameter;
            if (int3(spvTextureSize(mip1, uint(0), _678_dummy_parameter)).x >= baseRes)
            {
                return false;
            }
            float3 param_6 = samplePos;
            float3 param_7 = org;
            float3 param_8 = ext;
            mipD = sampleSDFCascadeMipGLSL(mip1, param_6, param_7, param_8);
        }
        else
        {
            uint _694_dummy_parameter;
            if (int3(spvTextureSize(mip2, uint(0), _694_dummy_parameter)).x >= baseRes)
            {
                return false;
            }
            float3 param_9 = samplePos;
            float3 param_10 = org;
            float3 param_11 = ext;
            mipD = sampleSDFCascadeMipGLSL(mip2, param_9, param_10, param_11);
        }
    }
    return mipD < (footprint * 0.5f);
}

void comp_main()
{
    uint lane = gl_LocalInvocationID.x;
    uint sub = gl_LocalInvocationID.y;
    uint wgLinear = (gl_WorkGroupID.y * SPIRV_Cross_NumWorkgroups_1_count.x) + gl_WorkGroupID.x;
    uint activeIdx = (wgLinear * 2u) + sub;
    uint stride = max(itp_params.refresh_stride, 1u);
    uint _917;
    if (stride > 1u)
    {
        _917 = itp_params.refresh_phase;
    }
    else
    {
        _917 = 0u;
    }
    uint phase = _917;
    uint tileSize = itp_params.tile_size;
    uint _931;
    if (tileSize > 0u)
    {
        _931 = itp_params.sc_params.atlas_size / tileSize;
    }
    else
    {
        _931 = 0u;
    }
    uint tiles_x = _931;
    uint traceCount = active_args.Load(0);
    bool inRange = (tiles_x > 0u) && (activeIdx < traceCount);
    uint _956;
    if (inRange)
    {
        _956 = active_trace_tiles.Load(activeIdx * 4 + 0);
    }
    else
    {
        _956 = 0u;
    }
    uint probe_idx = _956;
    float voxel0 = itp_params.sdf_extents[0].x / max(float(itp_params.sdf_resolutions[0]), 1.0f);
    float hitThreshold = max(voxel0 * 1.25f, 0.300000011920928955078125f);
    float minStep = voxel0 * 0.25f;
    if (lane == 0u)
    {
        uint ok = 0u;
        float3 ray_origin = 0.0f.xxx;
        float originDistance = 1000000.0f;
        float3 probe_normal = float3(0.0f, 1.0f, 0.0f);
        float3 tileTangent = float3(1.0f, 0.0f, 0.0f);
        float3 tileBitangent = float3(0.0f, 0.0f, 1.0f);
        if (inRange)
        {
            uint probe_x = probe_idx % tiles_x;
            uint probe_y = probe_idx / tiles_x;
            uint2 tile_origin = uint2((probe_x * tileSize) + (tileSize / 2u), (probe_y * tileSize) + (tileSize / 2u));
            bool _1030 = tile_origin.x < itp_params.sc_params.atlas_size;
            bool _1038;
            if (_1030)
            {
                _1038 = tile_origin.y < itp_params.sc_params.atlas_size;
            }
            else
            {
                _1038 = _1030;
            }
            if (_1038)
            {
                float depth = depth_atlas[int2(tile_origin)].xxxx.x;
                bool _1052 = isnan(depth);
                bool _1058;
                if (!_1052)
                {
                    _1058 = isinf(depth);
                }
                else
                {
                    _1058 = _1052;
                }
                if (!(_1058 || (depth <= 0.0f)))
                {
                    float2 enc_n = normal_atlas[int2(tile_origin)].xyyy.xy;
                    float2 param = enc_n;
                    float3 _1076 = octDecode(param);
                    probe_normal = _1076;
                    uint card_idx = owners.Load(probe_idx * 4 + 0);
                    if (card_idx < itp_params.sc_params.max_cards)
                    {
                        uint2 param_1 = tile_origin;
                        float param_2 = depth;
                        SurfaceCacheCard _1105;
                        _1105.center = asfloat(cards.Load4(card_idx * 64 + 0));
                        _1105.extent = asfloat(cards.Load4(card_idx * 64 + 16));
                        _1105.axis_direction = cards.Load(card_idx * 64 + 32);
                        _1105.resolution = cards.Load(card_idx * 64 + 36);
                        _1105.atlas_offset_x = cards.Load(card_idx * 64 + 40);
                        _1105.atlas_offset_y = cards.Load(card_idx * 64 + 44);
                        _1105.mesh_instance_id = cards.Load(card_idx * 64 + 48);
                        _1105.static_mesh_slot = cards.Load(card_idx * 64 + 52);
                        _1105.flags = cards.Load(card_idx * 64 + 56);
                        _1105.page_card = cards.Load(card_idx * 64 + 60);
                        SurfaceCacheCard param_3;
                        param_3.center = _1105.center;
                        param_3.extent = _1105.extent;
                        param_3.axis_direction = _1105.axis_direction;
                        param_3.resolution = _1105.resolution;
                        param_3.atlas_offset_x = _1105.atlas_offset_x;
                        param_3.atlas_offset_y = _1105.atlas_offset_y;
                        param_3.mesh_instance_id = _1105.mesh_instance_id;
                        param_3.static_mesh_slot = _1105.static_mesh_slot;
                        param_3.flags = _1105.flags;
                        param_3.page_card = _1105.page_card;
                        float3 probe_pos = cardTexelToWorld(param_1, param_2, param_3);
                        bool _1130 = any(isnan(probe_pos));
                        bool _1137;
                        if (!_1130)
                        {
                            _1137 = any(isinf(probe_pos));
                        }
                        else
                        {
                            _1137 = _1130;
                        }
                        bool _1144;
                        if (!_1137)
                        {
                            _1144 = any(isnan(probe_normal));
                        }
                        else
                        {
                            _1144 = _1137;
                        }
                        bool _1151;
                        if (!_1144)
                        {
                            _1151 = any(isinf(probe_normal));
                        }
                        else
                        {
                            _1151 = _1144;
                        }
                        if (!_1151)
                        {
                            ray_origin = probe_pos + (probe_normal * (hitThreshold + 0.0500000007450580596923828125f));
                            float3 param_4 = ray_origin;
                            originDistance = sampleSDF(param_4);
                            bool3 _1171 = (abs(probe_normal.y) < 0.999000012874603271484375f).xxx;
                            float3 tileUp = float3(_1171.x ? float3(0.0f, 1.0f, 0.0f).x : float3(1.0f, 0.0f, 0.0f).x, _1171.y ? float3(0.0f, 1.0f, 0.0f).y : float3(1.0f, 0.0f, 0.0f).y, _1171.z ? float3(0.0f, 1.0f, 0.0f).z : float3(1.0f, 0.0f, 0.0f).z);
                            tileTangent = normalize(cross(tileUp, probe_normal));
                            tileBitangent = cross(probe_normal, tileTangent);
                            ok = 1u;
                        }
                    }
                }
            }
        }
        s_tileOk[sub] = ok;
        s_rayOriginDist[sub] = float4(ray_origin, originDistance);
        s_probeNormal[sub] = probe_normal;
        s_tileTangent[sub] = tileTangent;
        s_tileBitangent[sub] = tileBitangent;
    }
    GroupMemoryBarrierWithGroupSync();
    if (!inRange)
    {
        return;
    }
    uint rays = itp_params.rays_per_probe;
    if (s_tileOk[sub] == 0u)
    {
        for (uint r = lane; r < rays; r += 32u)
        {
            uint hit_idx = (activeIdx * rays) + r;
            ray_hits.Store4(hit_idx * 32 + 0, asuint(0.0f.xxxx));
            ray_hits.Store4(hit_idx * 32 + 16, uint4(4u, 0u, 0u, 0u));
        }
        return;
    }
    float3 ray_origin_1 = s_rayOriginDist[sub].xyz;
    float originDistance_1 = s_rayOriginDist[sub].w;
    float3 probe_normal_1 = s_probeNormal[sub];
    float3 tileTangent_1 = s_tileTangent[sub];
    float3 tileBitangent_1 = s_tileBitangent[sub];
    bool singleCascade = itp_params.sdf_cascade_count.x == 1u;
    float3 sdf0Org = itp_params.sdf_origins[0].xyz;
    float3 sdf0Ext = itp_params.sdf_extents[0].xyz;
    float3 sdf0Max = sdf0Org + sdf0Ext;
    float3 sdf0InvExt = 1.0f.xxx / sdf0Ext;
    uint _1306_dummy_parameter;
    int3 sdf0Size = int3(spvTextureSize(sdf0, uint(0), _1306_dummy_parameter));
    float3 sdf0SizeF = float3(sdf0Size);
    int3 sdf0MaxCoord = sdf0Size - int3(1, 1, 1);
    uint _1316_dummy_parameter;
    int m0Res = int3(spvTextureSize(sdf0_mip0, uint(0), _1316_dummy_parameter)).x;
    bool _1324 = (sdf0Size.x > 0) && (m0Res > 0);
    bool _1331;
    if (_1324)
    {
        _1331 = m0Res < sdf0Size.x;
    }
    else
    {
        _1331 = _1324;
    }
    bool hasMipChain = _1331;
    float maxDist = itp_params.max_ray_distance;
    float d;
    float _1518;
    float _1557;
    float _1601;
    for (uint r_1 = lane; r_1 < rays; r_1 += 32u)
    {
        uint param_5 = probe_idx;
        uint param_6 = r_1;
        uint param_7 = itp_params.frame_index;
        float2 xi = scTileRayXi(param_5, param_6, param_7);
        float r1 = xi.x;
        float r2 = (xi.y * 2.0f) * 3.1415927410125732421875f;
        float sin_t = sqrt(r1);
        float cos_t = sqrt(1.0f - r1);
        float3 local_dir = float3(cos_t * cos(r2), cos_t * sin(r2), sin_t);
        float3 ray_dir = normalize(((tileTangent_1 * local_dir.x) + (tileBitangent_1 * local_dir.y)) + (probe_normal_1 * local_dir.z));
        float t = 0.0f;
        bool hit = false;
        bool clearedOriginSkin = false;
        float3 hit_pos = 0.0f.xxx;
        if (singleCascade && (originDistance_1 < 100000.0f))
        {
            float3 _1411 = 1.0f.xxx / ray_dir;
            float3 _1413 = abs(ray_dir);
            bool3 _1414 = bool3(_1413.x > 9.9999999392252902907785028219223e-09f.xxx.x, _1413.y > 9.9999999392252902907785028219223e-09f.xxx.y, _1413.z > 9.9999999392252902907785028219223e-09f.xxx.z);
            float3 invD = float3(_1414.x ? _1411.x : 100000000.0f.xxx.x, _1414.y ? _1411.y : 100000000.0f.xxx.y, _1414.z ? _1411.z : 100000000.0f.xxx.z);
            float3 t0s = (sdf0Org - ray_origin_1) * invD;
            float3 t1s = (sdf0Max - ray_origin_1) * invD;
            float3 tbg = max(t0s, t1s);
            float tLimit = min(maxDist, min(min(tbg.x, tbg.y), tbg.z));
            for (uint _step = 0u; _step < 32u; _step++)
            {
                float3 p = ray_origin_1 + (ray_dir * t);
                if (_step == 0u)
                {
                    d = originDistance_1;
                }
                else
                {
                    float3 uvw = (p - sdf0Org) * sdf0InvExt;
                    int3 coord = clamp(int3(uvw * sdf0SizeF), int3(0, 0, 0), sdf0MaxCoord);
                    d = sdf0.Load(int4(coord, 0)).x;
                }
                if (d < hitThreshold)
                {
                    if (!clearedOriginSkin)
                    {
                        t += max(abs(d), max(minStep, 0.0500000007450580596923828125f));
                        if (t > tLimit)
                        {
                            break;
                        }
                        continue;
                    }
                    hit = true;
                    hit_pos = p;
                    break;
                }
                clearedOriginSkin = true;
                if (t > tLimit)
                {
                    break;
                }
                if (d > (hitThreshold * 4.0f))
                {
                    _1518 = d * 1.2000000476837158203125f;
                }
                else
                {
                    _1518 = max(d, minStep);
                }
                t += _1518;
                if (t > tLimit)
                {
                    break;
                }
            }
        }
        else
        {
            for (uint _step_1 = 0u; _step_1 < 32u; _step_1++)
            {
                float3 p_1 = ray_origin_1 + (ray_dir * t);
                if (_step_1 == 0u)
                {
                    _1557 = originDistance_1;
                }
                else
                {
                    float3 param_8 = p_1;
                    _1557 = sampleSDF(param_8);
                }
                float d_1 = _1557;
                if (d_1 < hitThreshold)
                {
                    if (!clearedOriginSkin)
                    {
                        t += max(abs(d_1), max(minStep, 0.0500000007450580596923828125f));
                        if (t > maxDist)
                        {
                            break;
                        }
                        continue;
                    }
                    hit = true;
                    hit_pos = p_1;
                    break;
                }
                clearedOriginSkin = true;
                if (t > maxDist)
                {
                    break;
                }
                if (d_1 > (hitThreshold * 4.0f))
                {
                    _1601 = d_1 * 1.2000000476837158203125f;
                }
                else
                {
                    _1601 = max(d_1, minStep);
                }
                t += _1601;
            }
        }
        uint hit_idx_1 = (activeIdx * rays) + r_1;
        bool _1627 = (hasMipChain && (!hit)) && clearedOriginSkin;
        bool _1644;
        if (_1627)
        {
            float3 param_9 = ray_origin_1;
            float3 param_10 = ray_dir;
            float param_11 = t;
            float param_12 = maxDist;
            float param_13 = float(rays);
            _1644 = coneHitOccluded(sdf0_mip0, sdf0_mip1, sdf0_mip2, param_9, param_10, param_11, param_12, param_13);
        }
        else
        {
            _1644 = _1627;
        }
        bool coneOccluded = _1644;
        uint3 _1647 = asuint(ray_origin_1);
        ray_hits.Store(hit_idx_1 * 32 + 20, _1647.x);
        ray_hits.Store(hit_idx_1 * 32 + 24, _1647.y);
        ray_hits.Store(hit_idx_1 * 32 + 28, _1647.z);
        ray_hits.Store(hit_idx_1 * 32 + 12, asuint(t));
        bool _1664;
        if (hit)
        {
            _1664 = t < itp_params.near_distance;
        }
        else
        {
            _1664 = hit;
        }
        if (_1664)
        {
            ray_hits.Store(hit_idx_1 * 32 + 16, 0u);
            ray_hits.Store(hit_idx_1 * 32 + 0, asuint(hit_pos.x));
            ray_hits.Store(hit_idx_1 * 32 + 4, asuint(hit_pos.y));
            ray_hits.Store(hit_idx_1 * 32 + 8, asuint(hit_pos.z));
        }
        else
        {
            if (hit)
            {
                ray_hits.Store(hit_idx_1 * 32 + 16, 1u);
                ray_hits.Store(hit_idx_1 * 32 + 0, asuint(hit_pos.x));
                ray_hits.Store(hit_idx_1 * 32 + 4, asuint(hit_pos.y));
                ray_hits.Store(hit_idx_1 * 32 + 8, asuint(hit_pos.z));
            }
            else
            {
                if (coneOccluded || (!clearedOriginSkin))
                {
                    ray_hits.Store(hit_idx_1 * 32 + 16, 3u);
                    ray_hits.Store(hit_idx_1 * 32 + 0, asuint(0.0f));
                    ray_hits.Store(hit_idx_1 * 32 + 4, asuint(0.0f));
                    ray_hits.Store(hit_idx_1 * 32 + 8, asuint(0.0f));
                }
                else
                {
                    ray_hits.Store(hit_idx_1 * 32 + 16, 2u);
                    ray_hits.Store(hit_idx_1 * 32 + 0, asuint(0.0f));
                    ray_hits.Store(hit_idx_1 * 32 + 4, asuint(0.0f));
                    ray_hits.Store(hit_idx_1 * 32 + 8, asuint(0.0f));
                }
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

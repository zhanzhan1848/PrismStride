struct SurfaceCacheParamsLite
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
    SurfaceCacheParamsLite sc_params;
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
    uint ray_lookup;
    float4 tile_sky_color;
    float tile_growth_cap;
    float ray_max_distance;
    float _pad_tail0;
    float _pad_tail1;
};

static const uint3 gl_WorkGroupSize = uint3(64u, 1u, 1u);

ByteAddressBuffer active_args : register(t9, space0);
cbuffer IndirectResolveParamsBlock : register(b0, space0)
{
    IndirectResolveParams irp_params : packoffset(c0);
};

ByteAddressBuffer active_carry_tiles : register(t8, space0);
RWByteAddressBuffer tile_valid : register(u6, space0);
ByteAddressBuffer tile_owners : register(t7, space0);
Texture2D<float4> prev_tile_grid : register(t3, space0);
RWTexture2D<float4> tile_grid : register(u4, space0);
Texture2D<float4> depth_atlas : register(t1, space0);
Texture2D<float4> normal_atlas : register(t2, space0);
RWTexture2D<float4> tile_aux : register(u5, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

void comp_main()
{
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= active_args.Load(4))
    {
        return;
    }
    uint tile_size = irp_params.tile_size;
    uint _46;
    if (tile_size > 0u)
    {
        _46 = irp_params.sc_params.atlas_size / tile_size;
    }
    else
    {
        _46 = 0u;
    }
    uint tiles_x = _46;
    if (tiles_x == 0u)
    {
        return;
    }
    uint c_idx = active_carry_tiles.Load(idx * 4 + 0);
    uint cx = c_idx % tiles_x;
    uint cy = c_idx / tiles_x;
    uint tvW = c_idx >> 5u;
    uint tvB = 1u << (c_idx & 31u);
    float tw = clamp(irp_params.temporal_weight, 0.0f, 0.949999988079071044921875f);
    bool hasHistory = (irp_params.frame_index >= 2u) && (tw > 0.0f);
    uint _111;
    tile_valid.InterlockedOr(tvW * 4 + 0, 0u, _111);
    bool wasV = (_111 & tvB) != 0u;
    bool _121;
    if (wasV)
    {
        _121 = irp_params.temporal_weight <= 0.0f;
    }
    else
    {
        _121 = wasV;
    }
    if (_121)
    {
        uint _128;
        tile_valid.InterlockedAnd(tvW * 4 + 0, ~tvB, _128);
    }
    float3 tileValue = 0.0f.xxx;
    float tileValid = 0.0f;
    if (wasV && hasHistory)
    {
        tileValue = prev_tile_grid.Load(int3(int2(int(cx), int(cy)), 0)).xyz;
        tileValid = 1.0f;
    }
    tile_grid[int2(int(cx), int(cy))] = float4(tileValue, tileValid);
    uint2 cTexel = uint2(cx * tile_size, cy * tile_size) + (tile_size / 2u).xx;
    float cDepth = depth_atlas.Load(int3(int2(cTexel), 0)).x;
    float2 cEncN = normal_atlas.Load(int3(int2(cTexel), 0)).xy;
    uint foundCard = 4095u;
    uint _204;
    tile_owners.GetDimensions(_204);
    _204 = (_204 - 0) / 4;
    if (c_idx < uint(int(_204)))
    {
        uint ownerCard = tile_owners.Load(c_idx * 4 + 0);
        if (ownerCard < irp_params.card_count)
        {
            foundCard = ownerCard;
        }
    }
    tile_aux[int2(int(cx), int(cy))] = float4(cEncN.x, cEncN.y, cDepth, float(foundCard));
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

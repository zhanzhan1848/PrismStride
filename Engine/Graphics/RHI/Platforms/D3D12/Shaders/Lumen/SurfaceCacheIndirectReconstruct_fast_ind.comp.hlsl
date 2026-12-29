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
};

static const uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);

cbuffer IndirectResolveParamsBlock : register(b0, space0)
{
    IndirectResolveParams irp_params : packoffset(c0);
};

ByteAddressBuffer active_args : register(t8, space0);
ByteAddressBuffer owned_tiles : register(t7, space0);
cbuffer SPIRV_Cross_NumWorkgroups
{
    uint3 SPIRV_Cross_NumWorkgroups_1_count : packoffset(c0);
};

Texture2D<float4> tile_grid : register(t4, space0);
Texture2D<float4> tile_aux : register(t5, space0);
RWTexture2D<float4> indirect_out : register(u6, space0);
Texture2D<float4> depth_atlas : register(t2, space0);
Texture2D<float4> normal_atlas : register(t3, space0);
RWTexture2D<unorm float4> albedo_atlas : register(u1, space0);

static uint3 gl_WorkGroupID;
static uint3 gl_LocalInvocationID;
static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

groupshared float4 sReconGrid[9];
groupshared float3 sReconNorm[9];
groupshared float sReconDepth[9];
groupshared uint sReconCard[9];

float3 octDecode(inout float2 f)
{
    f = (f * 2.0f) - 1.0f.xx;
    float3 n = float3(f.x, f.y, (1.0f - abs(f.x)) - abs(f.y));
    float t = clamp(-n.z, 0.0f, 1.0f);
    float3 _52 = n;
    float3 _56 = n;
    float2 _58 = _56.xy + lerp(t.xx, (-t).xx, step(0.0f.xx, _52.xy));
    n.x = _58.x;
    n.y = _58.y;
    return normalize(n);
}

void comp_main()
{
    uint2 texel = gl_GlobalInvocationID.xy;
    uint A = irp_params.sc_params.atlas_size;
    uint T = irp_params.tile_size;
    uint tilesX = A / T;
    if (T == 8u)
    {
        uint wgLinear = (gl_WorkGroupID.y * SPIRV_Cross_NumWorkgroups_1_count.x) + gl_WorkGroupID.x;
        if (wgLinear >= active_args.Load(8))
        {
            return;
        }
        uint tileIdx = owned_tiles.Load(wgLinear * 4 + 0);
        int2 wgTile = int2(int(tileIdx % tilesX), int(tileIdx / tilesX));
        texel = (uint2(wgTile) * uint2(8u, 8u)) + gl_LocalInvocationID.xy;
        int2 hi = int(tilesX - 1u).xx;
        uint lane = (gl_LocalInvocationID.y * 8u) + gl_LocalInvocationID.x;
        if (lane < 9u)
        {
            int2 ti = clamp(wgTile + int2(int(lane % 3u) - 1, int(lane / 3u) - 1), int2(0, 0), hi);
            sReconGrid[lane] = tile_grid.Load(int3(ti, 0));
            float4 aux = tile_aux.Load(int3(ti, 0));
            float2 param = aux.xy;
            float3 _211 = octDecode(param);
            sReconNorm[lane] = _211;
            sReconDepth[lane] = aux.z;
            sReconCard[lane] = uint(round(aux.w));
        }
        GroupMemoryBarrierWithGroupSync();
        bool _236 = texel.x >= A;
        bool _244;
        if (!_236)
        {
            _244 = texel.y >= A;
        }
        else
        {
            _244 = _236;
        }
        if (_244)
        {
            return;
        }
        float2 g = ((float2(texel) + 0.5f.xx) * 0.125f) - 0.5f.xx;
        int2 i0 = int2(floor(g));
        float2 f = frac(g);
        int bx = clamp((i0.x - wgTile.x) + 1, 0, 1);
        int by = clamp((i0.y - wgTile.y) + 1, 0, 1);
        uint id00 = uint((by * 3) + bx);
        uint id10 = id00 + 1u;
        uint id01 = id00 + 3u;
        uint id11 = id01 + 1u;
        float4 a = sReconGrid[id00];
        float4 b = sReconGrid[id10];
        float4 c = sReconGrid[id01];
        float4 d = sReconGrid[id11];
        float4 _322 = float4(a.w, b.w, c.w, d.w);
        if (all(bool4(_322.x <= 0.0f.xxxx.x, _322.y <= 0.0f.xxxx.y, _322.z <= 0.0f.xxxx.z, _322.w <= 0.0f.xxxx.w)))
        {
            indirect_out[int2(texel)] = 0.0f.xxxx;
            return;
        }
        float ownDepth = depth_atlas.Load(int3(int2(texel), 0)).x;
        float2 param_1 = normal_atlas.Load(int3(int2(texel), 0)).xy;
        float3 _351 = octDecode(param_1);
        float3 ownN = _351;
        uint ownCard = sReconCard[4];
        float maxDepthDiff = 2.0f * max(irp_params.hit_band, 0.300000011920928955078125f);
        float wsum = 0.0f;
        float3 incident = 0.0f.xxx;
        uint _375[4] = { id00, id10, id01, id11 };
        uint ids[4] = _375;
        float _403[4] = { (1.0f - f.x) * (1.0f - f.y), f.x * (1.0f - f.y), (1.0f - f.x) * f.y, f.x * f.y };
        float ws[4] = _403;
        for (int k = 0; k < 4; k++)
        {
            float w = ws[k];
            if (w <= 0.0f)
            {
                continue;
            }
            uint id = ids[k];
            float4 grid = sReconGrid[id];
            if (grid.w <= 0.0f)
            {
                continue;
            }
            if (sReconCard[id] != ownCard)
            {
                continue;
            }
            if (dot(sReconNorm[id], ownN) < 0.699999988079071044921875f)
            {
                continue;
            }
            if (abs(sReconDepth[id] - ownDepth) > maxDepthDiff)
            {
                continue;
            }
            incident += (grid.xyz * w);
            wsum += w;
        }
        float3 outRadiance = 0.0f.xxx;
        float outValid = 0.0f;
        if (wsum > 0.0f)
        {
            float3 albedo = albedo_atlas[int2(texel)].xyz;
            outRadiance = (incident / wsum.xxx) * albedo;
            outValid = 1.0f;
        }
        indirect_out[int2(texel)] = float4(outRadiance, outValid);
        return;
    }
    bool _509 = texel.x >= A;
    bool _517;
    if (!_509)
    {
        _517 = texel.y >= A;
    }
    else
    {
        _517 = _509;
    }
    if (_517)
    {
        return;
    }
    float2 g_1 = ((float2(texel) + 0.5f.xx) / float(T).xx) - 0.5f.xx;
    int2 i0_1 = int2(floor(g_1));
    float2 f_1 = frac(g_1);
    int2 hi_1 = int(tilesX - 1u).xx;
    int2 loTap = clamp(i0_1, int2(0, 0), hi_1);
    int2 hiTap = clamp(i0_1 + int2(1, 1), int2(0, 0), hi_1);
    float4 a_1 = tile_grid.Load(int3(loTap, 0));
    float4 b_1 = tile_grid.Load(int3(int2(hiTap.x, loTap.y), 0));
    float4 c_1 = tile_grid.Load(int3(int2(loTap.x, hiTap.y), 0));
    float4 d_1 = tile_grid.Load(int3(hiTap, 0));
    float4 _586 = float4(a_1.w, b_1.w, c_1.w, d_1.w);
    if (all(bool4(_586.x <= 0.0f.xxxx.x, _586.y <= 0.0f.xxxx.y, _586.z <= 0.0f.xxxx.z, _586.w <= 0.0f.xxxx.w)))
    {
        indirect_out[int2(texel)] = 0.0f.xxxx;
        return;
    }
    float ownDepth_1 = depth_atlas.Load(int3(int2(texel), 0)).x;
    float2 ownEnc = normal_atlas.Load(int3(int2(texel), 0)).xy;
    float2 param_2 = ownEnc;
    float3 _610 = octDecode(param_2);
    float3 ownN_1 = _610;
    uint2 ownTile = texel / T.xx;
    float4 ownAux = tile_aux.Load(int3(int2(ownTile), 0));
    uint ownCard_1 = uint(round(ownAux.w));
    float wsum_1 = 0.0f;
    float3 incident_1 = 0.0f.xxx;
    float _659;
    float _671;
    float4 _690;
    for (int dy = 0; dy < 2; dy++)
    {
        for (int dx = 0; dx < 2; dx++)
        {
            int2 ti_1 = clamp(i0_1 + int2(dx, dy), int2(0, 0), int(tilesX - 1u).xx);
            if (dx == 0)
            {
                _659 = 1.0f - f_1.x;
            }
            else
            {
                _659 = f_1.x;
            }
            if (dy == 0)
            {
                _671 = 1.0f - f_1.y;
            }
            else
            {
                _671 = f_1.y;
            }
            float w_1 = _659 * _671;
            if (w_1 <= 0.0f)
            {
                continue;
            }
            if (dy == 0)
            {
                bool4 _697 = (dx == 0).xxxx;
                _690 = float4(_697.x ? a_1.x : b_1.x, _697.y ? a_1.y : b_1.y, _697.z ? a_1.z : b_1.z, _697.w ? a_1.w : b_1.w);
            }
            else
            {
                bool4 _704 = (dx == 0).xxxx;
                _690 = float4(_704.x ? c_1.x : d_1.x, _704.y ? c_1.y : d_1.y, _704.z ? c_1.z : d_1.z, _704.w ? c_1.w : d_1.w);
            }
            float4 grid_1 = _690;
            if (grid_1.w <= 0.0f)
            {
                continue;
            }
            float4 aux_1 = tile_aux.Load(int3(ti_1, 0));
            uint card = uint(round(aux_1.w));
            if (card != ownCard_1)
            {
                continue;
            }
            float2 param_3 = aux_1.xy;
            float3 _732 = octDecode(param_3);
            float3 tapN = _732;
            if (dot(tapN, ownN_1) < 0.699999988079071044921875f)
            {
                continue;
            }
            float tapDepth = aux_1.z;
            float dDepth = abs(tapDepth - ownDepth_1);
            if (dDepth > (2.0f * max(irp_params.hit_band, 0.300000011920928955078125f)))
            {
                continue;
            }
            incident_1 += (grid_1.xyz * w_1);
            wsum_1 += w_1;
        }
    }
    float3 outRadiance_1 = 0.0f.xxx;
    float outValid_1 = 0.0f;
    if (wsum_1 > 0.0f)
    {
        float3 albedo_1 = albedo_atlas[int2(texel)].xyz;
        outRadiance_1 = (incident_1 / wsum_1.xxx) * albedo_1;
        outValid_1 = 1.0f;
    }
    indirect_out[int2(texel)] = float4(outRadiance_1, outValid_1);
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

struct CompactParams
{
    uint owned_tile_count;
    uint atlas_size;
    uint tile_size;
    uint refresh_stride;
    uint refresh_phase;
    uint has_dirty_mask;
    uint clear_all_valid;
    uint _pad;
};

static const uint3 gl_WorkGroupSize = uint3(64u, 1u, 1u);

cbuffer CompactParamsBlock : register(b0, space0)
{
    CompactParams cp_p : packoffset(c0);
};

ByteAddressBuffer owned_tiles : register(t2, space0);
ByteAddressBuffer dirty_mask : register(t3, space0);
RWByteAddressBuffer tile_valid : register(u4, space0);
RWByteAddressBuffer active_counts : register(u7, space0);
RWByteAddressBuffer active_trace_tiles : register(u5, space0);
RWByteAddressBuffer active_carry_tiles : register(u6, space0);
RWByteAddressBuffer indirect_args : register(u8, space0);
RWTexture2D<float> depth_atlas : register(u1, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

void comp_main()
{
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= cp_p.owned_tile_count)
    {
        return;
    }
    uint tileSize = cp_p.tile_size;
    uint _38;
    if (tileSize > 0u)
    {
        _38 = cp_p.atlas_size / tileSize;
    }
    else
    {
        _38 = 0u;
    }
    uint tilesX = _38;
    if (tilesX == 0u)
    {
        return;
    }
    uint tileIdx = owned_tiles.Load(idx * 4 + 0);
    uint wordIdx = tileIdx >> 5u;
    uint bitMask = 1u << (tileIdx & 31u);
    bool isDirty = false;
    bool _77 = cp_p.has_dirty_mask != 0u;
    bool _89;
    if (_77)
    {
        uint _85;
        dirty_mask.GetDimensions(_85);
        _85 = (_85 - 0) / 4;
        _89 = wordIdx < uint(int(_85));
    }
    else
    {
        _89 = _77;
    }
    if (_89)
    {
        isDirty = (dirty_mask.Load(wordIdx * 4 + 0) & bitMask) != 0u;
    }
    bool _106;
    if (!isDirty)
    {
        _106 = cp_p.clear_all_valid != 0u;
    }
    else
    {
        _106 = isDirty;
    }
    bool _118;
    if (_106)
    {
        uint _114;
        tile_valid.GetDimensions(_114);
        _114 = (_114 - 0) / 4;
        _118 = wordIdx < uint(int(_114));
    }
    else
    {
        _118 = _106;
    }
    if (_118)
    {
        uint _125;
        tile_valid.InterlockedAnd(wordIdx * 4 + 0, ~bitMask, _125);
        if (isDirty)
        {
            uint _135;
            active_counts.InterlockedAdd(12, 1u, _135);
        }
    }
    uint tx = tileIdx % tilesX;
    uint ty = tileIdx / tilesX;
    int2 centerTexel = int2(int((tx * tileSize) + (tileSize / 2u)), int((ty * tileSize) + (tileSize / 2u)));
    float depth = depth_atlas[centerTexel].xxxx.x;
    bool _177 = depth > 0.0f;
    bool _183;
    if (_177)
    {
        _183 = !isinf(depth);
    }
    else
    {
        _183 = _177;
    }
    bool _189;
    if (_183)
    {
        _189 = !isnan(depth);
    }
    else
    {
        _189 = _183;
    }
    bool validSurf = _189;
    uint stride = max(cp_p.refresh_stride, 1u);
    uint _198;
    if (stride > 1u)
    {
        _198 = cp_p.refresh_phase;
    }
    else
    {
        _198 = 0u;
    }
    uint phase = _198;
    bool _208 = stride <= 1u;
    bool _217;
    if (!_208)
    {
        _217 = (tileIdx % stride) == phase;
    }
    else
    {
        _217 = _208;
    }
    bool inPhase = _217;
    bool _224;
    if (validSurf)
    {
        _224 = inPhase || isDirty;
    }
    else
    {
        _224 = validSurf;
    }
    if (_224)
    {
        uint _229;
        active_counts.InterlockedAdd(0, 1u, _229);
        uint slot = _229;
        active_trace_tiles.Store(slot * 4 + 0, tileIdx);
    }
    else
    {
        uint _240;
        active_counts.InterlockedAdd(4, 1u, _240);
        uint slot_1 = _240;
        active_carry_tiles.Store(slot_1 * 4 + 0, tileIdx);
    }
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

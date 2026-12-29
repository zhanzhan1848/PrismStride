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

static const uint3 gl_WorkGroupSize = uint3(1u, 1u, 1u);

RWByteAddressBuffer active_counts : register(u7, space0);
RWByteAddressBuffer indirect_args : register(u8, space0);
cbuffer CompactParamsBlock : register(b0, space0)
{
    CompactParams cp_p : packoffset(c0);
};

ByteAddressBuffer owned_tiles : register(t2, space0);
ByteAddressBuffer dirty_mask : register(t3, space0);
RWByteAddressBuffer tile_valid : register(u4, space0);
RWByteAddressBuffer active_trace_tiles : register(u5, space0);
RWByteAddressBuffer active_carry_tiles : register(u6, space0);
RWTexture2D<float> depth_atlas : register(u1, space0);

void comp_main()
{
    uint tc = active_counts.Load(0);
    uint tWGs = (tc + 1u) / 2u;
    uint _29;
    if (tWGs > 0u)
    {
        _29 = min(tWGs, 1024u);
    }
    else
    {
        _29 = 1u;
    }
    uint tGx = _29;
    uint _40;
    if (tWGs > 0u)
    {
        _40 = ((tWGs + tGx) - 1u) / tGx;
    }
    else
    {
        _40 = 1u;
    }
    uint tGy = _40;
    indirect_args.Store4(0, uint4(tGx, tGy, 1u, 0u));
    uint cc = active_counts.Load(4);
    uint cWGs = (cc + 63u) / 64u;
    indirect_args.Store4(16, uint4(max(cWGs, 1u), 1u, 1u, 0u));
    uint oc = cp_p.owned_tile_count;
    active_counts.Store(8, oc);
    uint _85;
    if (oc > 0u)
    {
        _85 = min(oc, 1024u);
    }
    else
    {
        _85 = 1u;
    }
    uint rGx = _85;
    uint _95;
    if (oc > 0u)
    {
        _95 = ((oc + rGx) - 1u) / rGx;
    }
    else
    {
        _95 = 1u;
    }
    uint rGy = _95;
    indirect_args.Store4(32, uint4(rGx, rGy, 1u, 0u));
}

[numthreads(1, 1, 1)]
void main()
{
    comp_main();
}

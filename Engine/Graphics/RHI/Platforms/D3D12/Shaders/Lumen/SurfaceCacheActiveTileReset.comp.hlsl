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
cbuffer CompactParamsBlock : register(b0, space0)
{
    CompactParams cp_p : packoffset(c0);
};

RWByteAddressBuffer indirect_args : register(u8, space0);
ByteAddressBuffer owned_tiles : register(t2, space0);
ByteAddressBuffer dirty_mask : register(t3, space0);
RWByteAddressBuffer tile_valid : register(u4, space0);
RWByteAddressBuffer active_trace_tiles : register(u5, space0);
RWByteAddressBuffer active_carry_tiles : register(u6, space0);
RWTexture2D<float> depth_atlas : register(u1, space0);

void comp_main()
{
    active_counts.Store4(0, uint4(0u, 0u, cp_p.owned_tile_count, 0u));
    indirect_args.Store4(0, uint4(1u, 1u, 1u, 0u));
    indirect_args.Store4(16, uint4(1u, 1u, 1u, 0u));
    indirect_args.Store4(32, uint4(1u, 1u, 1u, 0u));
}

[numthreads(1, 1, 1)]
void main()
{
    comp_main();
}

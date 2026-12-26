// One 64-lane group, matching the stable Metal and Vulkan entries. Stage 4
// packs rows in scene order. Preserve that order for equal-depth fragments.
cbuffer CullingUniforms : register(b2)
{
    uint cluster_count : packoffset(c15.z);
    uint global_cluster_base : packoffset(c16.w);
};
RWByteAddressBuffer cluster_visibility : register(u4);
RWByteAddressBuffer visible_counter : register(u5);
RWByteAddressBuffer visible_cluster_list : register(u6);
RWByteAddressBuffer cluster_visibility_counter : register(u9);
groupshared uint offsets[64];

uint visibleId(uint row)
{
    uint2 entry = cluster_visibility.Load2(row * 48u);
    return entry.x != 0u ? entry.y : 0xffffffffu;
}

[numthreads(64, 1, 1)]
void main(uint lane : SV_GroupIndex)
{
    uint total = min(cluster_visibility_counter.Load(0), cluster_count);
    uint width = (total + 63u) / 64u;
    uint first = lane * width;
    uint limit = min(first + width, total);
    uint count = 0;
    for (uint i = first; i < limit; ++i)
        if (visibleId(i) < cluster_count) ++count;

    offsets[lane] = count;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        uint prefix = 0;
        for (uint j = 0; j < 64; ++j) {
            uint size = offsets[j];
            offsets[j] = prefix;
            prefix += size;
        }
        visible_counter.Store(0, prefix);
    }
    GroupMemoryBarrierWithGroupSync();

    uint dst = offsets[lane];
    for (uint i = first; i < limit; ++i) {
        uint id = visibleId(i);
        if (id < cluster_count)
            visible_cluster_list.Store(4u * dst++, global_cluster_base + id);
    }
}

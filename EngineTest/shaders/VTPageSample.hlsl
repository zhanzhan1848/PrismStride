Texture2D<float4> atlas0 : register(t0);
Texture2D<float4> atlas1 : register(t1);
Texture2D<float4> atlas2 : register(t2);
Texture2D<float4> atlas3 : register(t3);
cbuffer Mapping : register(b4) { uint4 pairs[43]; };
RWByteAddressBuffer samples : register(u5);

[numthreads(32,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint page = tid.x;
    if (page >= 85u) return;
    uint side = page < 64u ? 8u : page < 80u ? 4u : page < 84u ? 2u : 1u;
    uint base = page < 64u ? 0u : page < 80u ? 64u : page < 84u ? 80u : 84u;
    uint2 xy = uint2((page-base) % side, (page-base) / side);
    uint2 pixel = uint2(37u,83u);
    uint id = page;
    uint2 entry;
    for (;;) {
        uint4 pair = pairs[id >> 1u];
        entry = (id & 1u) == 0u ? pair.xy : pair.zw;
        if (entry.x != 0u || side == 1u) break;
        pixel = (pixel + (xy & 1u) * 128u) >> 1u;
        xy >>= 1u;
        base += side * side;
        side >>= 1u;
        id = base + xy.y * side + xy.x;
    }
    uint slot = entry.x - 1u;
    int3 texel = int3(uint2(slot & 3u, (slot >> 2u) & 3u) * 136u + 4u + pixel,0);
    float4 rgba = 0;
    switch (slot >> 4u) {
        case 0u: rgba = atlas0.Load(texel); break;
        case 1u: rgba = atlas1.Load(texel); break;
        case 2u: rgba = atlas2.Load(texel); break;
        case 3u: rgba = atlas3.Load(texel); break;
    }
    uint4 q = uint4(round(rgba * 255.0f));
    uint color = q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
    samples.Store4(page * 16u, uint4(color, id, slot, entry.y));
}

// Exercise the production decoder on the CPU-built interval grid. The light
// table is unused. Slot 6 carries the entire SunInfo + bounds upload.
#define WORLD_TABLE_REG       t7
#define WORLD_GEOM_TOP_REG    t2
#define WORLD_GEOM_BOTTOM_REG t3
#define WORLD_GEOM_TRIS_REG   t4
#define WORLD_GEOM_INST_REG   t5
#define WORLD_CSM_REG         t6
#include "../Lumen/WorldLightsCommon.hlsli"

ByteAddressBuffer queries : register(t0, space0);
RWByteAddressBuffer results : register(u1, space0);

[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= byteSize(queries) / 16u) return;
    float3 receiver = asfloat(queries.Load3(tid.x * 16u));
    int visibility = wlSunBoundVisibility(receiver, float3(0, 0, 1));
    results.Store(tid.x * 4u, asuint(visibility));
}

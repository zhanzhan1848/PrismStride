// Vulkan reference: Nanite/GPUCullingPipeline.spv (stage5_occlusion_culling).
#include "../Common/TextureDimensions.hlsli"

struct InstanceData
{
    row_major float4x4 world_matrix;
    row_major float4x4 inverse_world_matrix;
    uint4 meta0;
    uint4 meta1;
    float bounds_center_x;
    float bounds_center_y;
    float bounds_center_z;
    uint _pad_after_center;
    float bounds_radius;
    uint _pad_br0;
    uint _pad_br1;
    uint _pad_br2;
};

struct MeshletData
{
    uint4 header;
    float4 cone0;
    float4 cone1;
    float4 cone2;
};

struct ClusterRef
{
    uint geometry_id;
    uint cluster_index;
    uint meshlet_id;
    uint _pad;
};

struct ClusterMapEntry
{
    uint globalMeshletIndex;
    uint instanceIndex;
    uint materialID;
    uint _pad;
};

struct CullingUniforms
{
    row_major float4x4 view_matrix;
    row_major float4x4 projection_matrix;
    row_major float4x4 view_projection_matrix;
    float4 camera_position;
    float near_plane;
    float far_plane;
    uint frame_index;
    uint enable_occlusion_culling;
    uint enable_lod_selection;
    uint enable_small_object_culling;
    float small_object_threshold;
    float lod_bias;
    uint max_lod_levels;
    uint instance_count;
    uint cluster_count;
    uint force_pass_all;
    uint enable_debug_output;
    uint total_meshlet_count;
    uint _pad_cm0;
    uint _pad_cm1;
    uint _pad_cm2;
};

struct ClusterVisibility
{
    uint is_visible;
    uint cluster_index;
    uint instance_index;
    uint lod_level;
    uint frame_index;
    float center_x;
    float center_y;
    float center_z;
    float cluster_radius;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct InstanceVis
{
    uint is_visible;
    uint instance_index;
    uint lod_level;
    uint distance_rank;
};

static const float4 _100[6] = { 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx };
static const InstanceVis _140 = { 0u, 0u, 0u, 0u };
static const InstanceVis _292 = { 0u, 0u, 0u, 0u };
static const InstanceVis _356 = { 0u, 0u, 0u, 0u };
static const InstanceVis _358 = { 0u, 0u, 0u, 0u };
static const InstanceVis _360 = { 0u, 0u, 0u, 0u };
static const InstanceVis _442 = { 0u, 0u, 0u, 0u };
static const InstanceVis _490 = { 0u, 0u, 0u, 0u };
static const InstanceVis _494 = { 0u, 0u, 0u, 0u };

ByteAddressBuffer instances : register(t0, space0);
RWByteAddressBuffer instance_visibility : register(u1, space0);
cbuffer uniforms : register(b2, space0)
{
    CullingUniforms uniforms_1_m0 : packoffset(c0);
};

ByteAddressBuffer cluster_refs : register(t3, space0);
RWByteAddressBuffer cluster_visibility : register(u4, space0);
RWByteAddressBuffer visible_counter : register(u5, space0);
RWByteAddressBuffer visible_cluster_list : register(u6, space0);
RWByteAddressBuffer indirect_commands : register(u7, space0);
RWByteAddressBuffer cluster_visibility_counter : register(u9, space0);
ByteAddressBuffer meshlets : register(t11, space0);
ByteAddressBuffer cluster_map : register(t12, space0);
Texture2D<float4> hzb_texture : register(t8, space0);

struct StageInput
{
    uint3 dispatchThreadID : SV_DispatchThreadID;
};

[numthreads(64, 1, 1)]
void main(StageInput input)
{
    uint total;
    cluster_visibility_counter.InterlockedAdd(0, 0, total);
    const uint index = input.dispatchThreadID.x;
    if (index >= total) return;

    const uint base = index * 48u;
    if (cluster_visibility.Load(base) == 0u || uniforms_1_m0.enable_occlusion_culling == 0u) return;

    const float3 center = asfloat(cluster_visibility.Load3(base + 20u));
    const float radius = asfloat(cluster_visibility.Load(base + 32u));
    // The row-vector multiplication below stores each clip-space axis in a column.
    const float4 clip = mul(float4(center, 1.0f), uniforms_1_m0.view_projection_matrix);
    const float4x4 rows = transpose(uniforms_1_m0.view_projection_matrix);
    const float3 rw = rows[3].xyz;
    const float minW = clip.w - radius * length(rw);
    if (!(radius > 0.0f && minW > 1e-5f)) return;

    // Bound the perspective divide over the sphere, keeping z and w correlated.
    const float3 ndc = clip.xyz / clip.w;
    const float3 extent = (radius / minW) * float3(
        length(rows[0].xyz - ndc.x * rw),
        length(rows[1].xyz - ndc.y * rw),
        length(rows[2].xyz - ndc.z * rw));
    const float nearest = ndc.z - extent.z - 1e-5f;
    if (!(nearest > 0.0f && nearest < 1.0f)) return;

    const float2 uv = ndc.xy * float2(0.5f, -0.5f) + 0.5f;
    const float2 uvMin = uv - extent.xy * 0.5f;
    const float2 uvMax = uv + extent.xy * 0.5f;
    if (!(all(uvMin >= 0.0f) && all(uvMax <= 1.0f))) return;

    // Include one pixel of raster jitter. Coarser min-depth mips cannot prove
    // full coverage, so keep large footprints and test smaller ones at mip 0.
    const int2 dims = int2(textureDimensions(hzb_texture, 0u));
    const int2 lo = max(int2(floor(uvMin * dims)) - 1, 0);
    const int2 hi = min(int2(ceil(uvMax * dims)) + 1, dims);
    const int2 size = hi - lo;
    if (size.x * size.y > 2048) return;

    const int2 mid = min(int2(uv * dims), dims - 1);
    if (!(hzb_texture.Load(int3(mid, 0)).r < nearest)) return;
    for (int y = lo.y; y < hi.y; ++y)
        for (int x = lo.x; x < hi.x; ++x)
            if (!(hzb_texture.Load(int3(x, y, 0)).r < nearest)) return;

    cluster_visibility.Store(base, 0u);
}

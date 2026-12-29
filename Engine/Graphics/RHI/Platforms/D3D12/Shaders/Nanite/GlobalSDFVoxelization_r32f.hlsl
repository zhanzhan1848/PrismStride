struct InstanceData
{
    float4 world_col0;
    float4 world_col1;
    float4 world_col2;
    float4 world_col3;
    float4 inv_col0;
    float4 inv_col1;
    float4 inv_col2;
    float4 inv_col3;
    uint4 meta0;
    uint4 meta1;
    float4 bounds_center;
    float4 bounds_meta;
};

struct ClusterMap
{
    uint4 data;
};

struct MeshletData
{
    uint4 header;
    float4 cone0;
    float4 cone1;
    float4 cone2;
};

static const uint3 gl_WorkGroupSize = uint3(4u, 4u, 4u);

cbuffer Cascade : register(b1, space0)
{
    float4 _258_origin : packoffset(c0);
    uint4 _258_params : packoffset(c1);
    uint4 _258_region_min : packoffset(c2);
    uint4 _258_region_extent : packoffset(c3);
};

ByteAddressBuffer _394 : register(t7, space0);
ByteAddressBuffer _524 : register(t6, space0);
ByteAddressBuffer _535 : register(t3, space0);
ByteAddressBuffer _624 : register(t5, space0);
ByteAddressBuffer _659 : register(t4, space0);
ByteAddressBuffer _681 : register(t2, space0);
RWTexture3D<float> sdf_output : register(u0, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

float pointToTriangleDistance(float3 p, float3 a, float3 b, float3 c)
{
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if ((d1 <= 0.0f) && (d2 <= 0.0f))
    {
        return length(p - a);
    }
    float3 bp = p - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if ((d3 >= 0.0f) && (d4 <= d3))
    {
        return length(p - b);
    }
    float vc = (d1 * d4) - (d3 * d2);
    if (((vc <= 0.0f) && (d1 >= 0.0f)) && (d3 <= 0.0f))
    {
        float v = d1 / (d1 - d3);
        return length(p - (a + (ab * v)));
    }
    float3 cp = p - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if ((d6 >= 0.0f) && (d5 <= d6))
    {
        return length(p - c);
    }
    float vb = (d5 * d2) - (d1 * d6);
    if (((vb <= 0.0f) && (d2 >= 0.0f)) && (d6 <= 0.0f))
    {
        float w = d2 / (d2 - d6);
        return length(p - (a + (ac * w)));
    }
    float va = (d3 * d6) - (d5 * d4);
    bool _176 = va <= 0.0f;
    bool _183;
    if (_176)
    {
        _183 = (d4 - d3) >= 0.0f;
    }
    else
    {
        _183 = _176;
    }
    bool _190;
    if (_183)
    {
        _190 = (d5 - d6) >= 0.0f;
    }
    else
    {
        _190 = _183;
    }
    if (_190)
    {
        float w_1 = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return length(p - (b + ((c - b) * w_1)));
    }
    float denom = 1.0f / ((va + vb) + vc);
    float v_1 = vb * denom;
    float w_2 = vc * denom;
    return length(p - ((a + (ab * v_1)) + (ac * w_2)));
}

void comp_main()
{
    uint3 local_tid = gl_GlobalInvocationID;
    uint3 resolution = _258_params.xyz;
    if (all(bool3(resolution.x == uint3(0u, 0u, 0u).x, resolution.y == uint3(0u, 0u, 0u).y, resolution.z == uint3(0u, 0u, 0u).z)))
    {
        if (all(bool3(local_tid.x == uint3(0u, 0u, 0u).x, local_tid.y == uint3(0u, 0u, 0u).y, local_tid.z == uint3(0u, 0u, 0u).z)))
        {
            sdf_output[int3(0, 0, 0)] = float4(-1.0f, 0.0f, 0.0f, 0.0f).x;
        }
        return;
    }
    bool _293 = _258_region_extent.x == 0u;
    bool _301;
    if (!_293)
    {
        _301 = _258_region_extent.y == 0u;
    }
    else
    {
        _301 = _293;
    }
    bool _309;
    if (!_301)
    {
        _309 = _258_region_extent.z == 0u;
    }
    else
    {
        _309 = _301;
    }
    uint3 _310;
    if (_309)
    {
        _310 = resolution;
    }
    else
    {
        _310 = _258_region_extent.xyz;
    }
    uint3 reg_ext = _310;
    if (any(bool3(local_tid.x >= reg_ext.x, local_tid.y >= reg_ext.y, local_tid.z >= reg_ext.z)))
    {
        return;
    }
    uint3 tid = _258_region_min.xyz + local_tid;
    if (any(bool3(tid.x >= resolution.x, tid.y >= resolution.y, tid.z >= resolution.z)))
    {
        return;
    }
    float3 cascade_origin = _258_origin.xyz;
    float voxel_size = _258_origin.w;
    uint num_instances = _258_params.w;
    float3 voxel_pos = cascade_origin + ((float3(tid) + 0.5f.xxx) * voxel_size);
    float min_dist = 32768.0f;
    float cull_range = (voxel_size * float(resolution.x)) * 0.5f;
    InstanceData inst;
    MeshletData meshlet;
    for (uint inst_idx = 0u; inst_idx < num_instances; inst_idx++)
    {
        if (min_dist <= 0.0f)
        {
            break;
        }
        InstanceData _398;
        _398.world_col0 = asfloat(_394.Load4(inst_idx * 192 + 0));
        _398.world_col1 = asfloat(_394.Load4(inst_idx * 192 + 16));
        _398.world_col2 = asfloat(_394.Load4(inst_idx * 192 + 32));
        _398.world_col3 = asfloat(_394.Load4(inst_idx * 192 + 48));
        _398.inv_col0 = asfloat(_394.Load4(inst_idx * 192 + 64));
        _398.inv_col1 = asfloat(_394.Load4(inst_idx * 192 + 80));
        _398.inv_col2 = asfloat(_394.Load4(inst_idx * 192 + 96));
        _398.inv_col3 = asfloat(_394.Load4(inst_idx * 192 + 112));
        _398.meta0 = _394.Load4(inst_idx * 192 + 128);
        _398.meta1 = _394.Load4(inst_idx * 192 + 144);
        _398.bounds_center = asfloat(_394.Load4(inst_idx * 192 + 160));
        _398.bounds_meta = asfloat(_394.Load4(inst_idx * 192 + 176));
        inst.world_col0 = _398.world_col0;
        inst.world_col1 = _398.world_col1;
        inst.world_col2 = _398.world_col2;
        inst.world_col3 = _398.world_col3;
        inst.inv_col0 = _398.inv_col0;
        inst.inv_col1 = _398.inv_col1;
        inst.inv_col2 = _398.inv_col2;
        inst.inv_col3 = _398.inv_col3;
        inst.meta0 = _398.meta0;
        inst.meta1 = _398.meta1;
        inst.bounds_center = _398.bounds_center;
        inst.bounds_meta = _398.bounds_meta;
        float3 inst_center = inst.bounds_center.xyz;
        float dist_to_bounds = length(voxel_pos - inst_center) - inst.bounds_meta.x;
        if (dist_to_bounds > min(cull_range, min_dist))
        {
            continue;
        }
        float4x4 world_matrix = float4x4(float4(inst.world_col0), float4(inst.world_col1), float4(inst.world_col2), float4(inst.world_col3));
        uint cluster_start = inst.meta0.z;
        uint cluster_count = inst.meta0.w;
        float inst_max_scale = max(max(length(inst.world_col0.xyz), length(inst.world_col1.xyz)), length(inst.world_col2.xyz));
        for (uint c = 0u; c < cluster_count; c++)
        {
            uint global_cluster_idx = cluster_start + c;
            uint meshlet_idx = _524.Load(global_cluster_idx * 16 + 0);
            MeshletData _539;
            _539.header = _535.Load4(meshlet_idx * 64 + 0);
            _539.cone0 = asfloat(_535.Load4(meshlet_idx * 64 + 16));
            _539.cone1 = asfloat(_535.Load4(meshlet_idx * 64 + 32));
            _539.cone2 = asfloat(_535.Load4(meshlet_idx * 64 + 48));
            meshlet.header = _539.header;
            meshlet.cone0 = _539.cone0;
            meshlet.cone1 = _539.cone1;
            meshlet.cone2 = _539.cone2;
            float3 meshlet_center = float3(meshlet.cone1.w, meshlet.cone2.x, meshlet.cone2.y);
            float meshlet_radius = meshlet.cone2.z * inst_max_scale;
            float3 world_center = mul(float4(meshlet_center, 1.0f), world_matrix).xyz;
            float dist_to_meshlet = length(voxel_pos - world_center) - meshlet_radius;
            if (dist_to_meshlet > min(cull_range, min_dist))
            {
                continue;
            }
            uint tri_offset = meshlet.header.y;
            uint tri_count = meshlet.header.w;
            uint vert_offset = meshlet.header.x;
            for (uint t = 0u; t < tri_count; t++)
            {
                uint base_byte = tri_offset + (t * 3u);
                uint w0 = base_byte / 4u;
                uint w1 = (base_byte + 1u) / 4u;
                uint w2 = (base_byte + 2u) / 4u;
                uint i0 = (_624.Load(w0 * 4 + 0) >> ((base_byte % 4u) * 8u)) & 255u;
                uint i1 = (_624.Load(w1 * 4 + 0) >> (((base_byte + 1u) % 4u) * 8u)) & 255u;
                uint i2 = (_624.Load(w2 * 4 + 0) >> (((base_byte + 2u) % 4u) * 8u)) & 255u;
                uint gi0 = _659.Load((vert_offset + i0) * 4 + 0);
                uint gi1 = _659.Load((vert_offset + i1) * 4 + 0);
                uint gi2 = _659.Load((vert_offset + i2) * 4 + 0);
                float3 lp0 = float3(asfloat(_681.Load((gi0 * 3u) * 4 + 0)), asfloat(_681.Load(((gi0 * 3u) + 1u) * 4 + 0)), asfloat(_681.Load(((gi0 * 3u) + 2u) * 4 + 0)));
                float3 lp1 = float3(asfloat(_681.Load((gi1 * 3u) * 4 + 0)), asfloat(_681.Load(((gi1 * 3u) + 1u) * 4 + 0)), asfloat(_681.Load(((gi1 * 3u) + 2u) * 4 + 0)));
                float3 lp2 = float3(asfloat(_681.Load((gi2 * 3u) * 4 + 0)), asfloat(_681.Load(((gi2 * 3u) + 1u) * 4 + 0)), asfloat(_681.Load(((gi2 * 3u) + 2u) * 4 + 0)));
                float3 wp0 = mul(float4(lp0, 1.0f), world_matrix).xyz;
                float3 wp1 = mul(float4(lp1, 1.0f), world_matrix).xyz;
                float3 wp2 = mul(float4(lp2, 1.0f), world_matrix).xyz;
                float3 param = voxel_pos;
                float3 param_1 = wp0;
                float3 param_2 = wp1;
                float3 param_3 = wp2;
                float d = pointToTriangleDistance(param, param_1, param_2, param_3);
                min_dist = min(min_dist, d);
            }
        }
    }
    sdf_output[int3(tid)] = float4(min(min_dist, 32768.0f), 0.0f, 0.0f, 0.0f).x;
}

[numthreads(4, 4, 4)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

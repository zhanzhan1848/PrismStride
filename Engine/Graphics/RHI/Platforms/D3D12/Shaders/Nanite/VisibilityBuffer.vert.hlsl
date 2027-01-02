struct InstanceData
{
    row_major float4x4 world_matrix;
    row_major float4x4 inverse_world_matrix;
    uint4 meta0;
    uint4 meta1;
    float bounds_center_x;
    float bounds_center_y;
    float bounds_center_z;
    float _pad_after_center;
    float bounds_radius;
    uint bounds_padding0;
    uint bounds_padding1;
    uint bounds_padding2;
};

struct Meshlet
{
    uint4 header;
    float4 cone0;
    float4 cone1;
    float4 cone2;
};

struct VSOut
{
    float4 position;
    float depth;
    uint cluster_id;
    uint primitive_id;
};

struct DrawConstants
{
    row_major float4x4 view_matrix;
    row_major float4x4 proj_matrix;
    row_major float4x4 world_matrix;
    uint view_width;
    uint view_height;
    uint meshlet_count;
    uint surface_word_count;
};

ByteAddressBuffer ccib : register(t5, space0);
ByteAddressBuffer idb : register(t7, space0);
ByteAddressBuffer mb : register(t1, space0);
ByteAddressBuffer mtb : register(t3, space0);
ByteAddressBuffer mvb : register(t2, space0);
ByteAddressBuffer pb : register(t4, space0);
cbuffer ConstantsBlock : register(b0, space0)
{
    DrawConstants dc_constants : packoffset(c0);
};


static float4 gl_Position;
static int gl_VertexIndex;
static int gl_InstanceIndex;
static VSOut OUT;

struct SPIRV_Cross_Input
{
    uint gl_VertexIndex : SV_VertexID;
    uint gl_InstanceIndex : SV_InstanceID;
};

struct SPIRV_Cross_Output
{
    float4 VSOut_position : TEXCOORD0;
    float VSOut_depth : TEXCOORD1;
    nointerpolation uint VSOut_cluster_id : TEXCOORD2;
    nointerpolation uint VSOut_primitive_id : TEXCOORD3;
    float4 gl_Position : SV_Position;
};

void vert_main()
{
    uint vid = uint(gl_VertexIndex);
    uint instance_id = uint(gl_InstanceIndex);
    uint instance_index = ccib.Load(((instance_id * 2u) + 0u) * 4 + 0);
    uint global_meshlet_index = ccib.Load(((instance_id * 2u) + 1u) * 4 + 0);
    InstanceData _54;
    _54.world_matrix = asfloat(uint4x4(idb.Load4(instance_index * 192 + 0), idb.Load4(instance_index * 192 + 16), idb.Load4(instance_index * 192 + 32), idb.Load4(instance_index * 192 + 48)));
    _54.inverse_world_matrix = asfloat(uint4x4(idb.Load4(instance_index * 192 + 64), idb.Load4(instance_index * 192 + 80), idb.Load4(instance_index * 192 + 96), idb.Load4(instance_index * 192 + 112)));
    _54.meta0 = idb.Load4(instance_index * 192 + 128);
    _54.meta1 = idb.Load4(instance_index * 192 + 144);
    _54.bounds_center_x = asfloat(idb.Load(instance_index * 192 + 160));
    _54.bounds_center_y = asfloat(idb.Load(instance_index * 192 + 164));
    _54.bounds_center_z = asfloat(idb.Load(instance_index * 192 + 168));
    _54._pad_after_center = asfloat(idb.Load(instance_index * 192 + 172));
    _54.bounds_radius = asfloat(idb.Load(instance_index * 192 + 176));
    _54.bounds_padding0 = idb.Load(instance_index * 192 + 180);
    _54.bounds_padding1 = idb.Load(instance_index * 192 + 184);
    _54.bounds_padding2 = idb.Load(instance_index * 192 + 188);
    InstanceData inst;
    inst.world_matrix = _54.world_matrix;
    inst.inverse_world_matrix = _54.inverse_world_matrix;
    inst.meta0 = _54.meta0;
    inst.meta1 = _54.meta1;
    inst.bounds_center_x = _54.bounds_center_x;
    inst.bounds_center_y = _54.bounds_center_y;
    inst.bounds_center_z = _54.bounds_center_z;
    inst._pad_after_center = _54._pad_after_center;
    inst.bounds_radius = _54.bounds_radius;
    inst.bounds_padding0 = _54.bounds_padding0;
    inst.bounds_padding1 = _54.bounds_padding1;
    inst.bounds_padding2 = _54.bounds_padding2;
    Meshlet _104;
    _104.header = mb.Load4(global_meshlet_index * 64 + 0);
    _104.cone0 = asfloat(mb.Load4(global_meshlet_index * 64 + 16));
    _104.cone1 = asfloat(mb.Load4(global_meshlet_index * 64 + 32));
    _104.cone2 = asfloat(mb.Load4(global_meshlet_index * 64 + 48));
    Meshlet meshlet;
    meshlet.header = _104.header;
    meshlet.cone0 = _104.cone0;
    meshlet.cone1 = _104.cone1;
    meshlet.cone2 = _104.cone2;
    uint triangle_count = meshlet.header.w;
    uint actual_vertex_count = triangle_count * 3u;
    if (vid >= actual_vertex_count)
    {
        OUT.position = 0.0f.xxxx;
        OUT.depth = 0.0f;
        OUT.cluster_id = 0u;
        OUT.primitive_id = 0u;
        gl_Position = 0.0f.xxxx;
        return;
    }
    uint tri_offset = meshlet.header.y;
    uint base_byte = tri_offset + vid;
    uint word_idx = base_byte / 4u;
    uint byte_shift = (base_byte % 4u) * 8u;
    uint local_vertex_idx = (mtb.Load(word_idx * 4 + 0) >> byte_shift) & 255u;
    uint vert_offset = meshlet.header.x;
    uint vert_idx = mvb.Load((vert_offset + local_vertex_idx) * 4 + 0);
    float3 pos = float3(asfloat(pb.Load(((vert_idx * 3u) + 0u) * 4 + 0)), asfloat(pb.Load(((vert_idx * 3u) + 1u) * 4 + 0)), asfloat(pb.Load(((vert_idx * 3u) + 2u) * 4 + 0)));
    float4 world_pos = mul(float4(pos, 1.0f), inst.world_matrix);
    float4 view_pos = mul(world_pos, dc_constants.view_matrix);
    float4 clip_pos = mul(view_pos, dc_constants.proj_matrix);
    OUT.position = clip_pos;
    OUT.depth = clip_pos.z / clip_pos.w;
    OUT.cluster_id = inst.meta0.z + (global_meshlet_index - inst.meta1.y);
    OUT.primitive_id = vid / 3u;
    gl_Position = clip_pos;
    gl_Position.y = -gl_Position.y;
}

SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
{
    gl_VertexIndex = int(stage_input.gl_VertexIndex);
    gl_InstanceIndex = int(stage_input.gl_InstanceIndex);
    vert_main();
    SPIRV_Cross_Output stage_output;
    stage_output.gl_Position = gl_Position;
    stage_output.VSOut_position = OUT.position;
    stage_output.VSOut_depth = OUT.depth;
    stage_output.VSOut_cluster_id = OUT.cluster_id;
    stage_output.VSOut_primitive_id = OUT.primitive_id;
    return stage_output;
}

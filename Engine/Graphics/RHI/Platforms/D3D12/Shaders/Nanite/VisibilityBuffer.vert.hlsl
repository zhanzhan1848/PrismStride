// Vulkan reference: Nanite/VisibilityBuffer.vert (visibility_vertex_shader).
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
    uint _pad;
};

ByteAddressBuffer ccib : register(t5, space0);
ByteAddressBuffer cmb : register(t6, space0);
ByteAddressBuffer idb : register(t7, space0);
ByteAddressBuffer mb : register(t1, space0);
ByteAddressBuffer mtb : register(t3, space0);
ByteAddressBuffer mvb : register(t2, space0);
ByteAddressBuffer pb : register(t4, space0);
cbuffer ConstantsBlock : register(b0, space0)
{
    DrawConstants dc_constants : packoffset(c0);
};

static VSOut OUT;

struct StageInput
{
    uint vertexID : SV_VertexID;
    uint instanceID : SV_InstanceID;
};

struct StageOutput
{
    float4 VSOut_position : TEXCOORD0;
    float VSOut_depth : TEXCOORD1;
    nointerpolation uint VSOut_cluster_id : TEXCOORD2;
    nointerpolation uint VSOut_primitive_id : TEXCOORD3;
    float4 positionCS : SV_Position;
};

StageOutput main(StageInput input)
{
    StageOutput output = (StageOutput)0;
    uint vid = uint(int(input.vertexID));
    uint instance_id = uint(int(input.instanceID));
    uint global_cluster_id = ccib.Load(instance_id * 4);
    uint4 cmap = cmb.Load4(global_cluster_id * 16);
    uint global_meshlet_index = cmap.x;
    uint instance_index = cmap.y;
    // graphics::InstanceData and the std430 mirror both use 192-byte records.
    // Stage 2 only consumes the leading world transform.
    uint base = instance_index * 192u;
    float4x4 world = asfloat(uint4x4(idb.Load4(base), idb.Load4(base + 16u),
                                     idb.Load4(base + 32u), idb.Load4(base + 48u)));
    Meshlet _109;
    _109.header = mb.Load4(global_meshlet_index * 64);
    _109.cone0 = asfloat(mb.Load4(global_meshlet_index * 64 + 16));
    _109.cone1 = asfloat(mb.Load4(global_meshlet_index * 64 + 32));
    _109.cone2 = asfloat(mb.Load4(global_meshlet_index * 64 + 48));
    Meshlet meshlet;
    meshlet.header = _109.header;
    meshlet.cone0 = _109.cone0;
    meshlet.cone1 = _109.cone1;
    meshlet.cone2 = _109.cone2;
    uint triangle_count = meshlet.header.w;
    uint actual_vertex_count = triangle_count * 3u;
    if (vid >= actual_vertex_count)
    {
        OUT.position = 0.0f.xxxx;
        OUT.depth = 0.0f;
        OUT.cluster_id = 0u;
        OUT.primitive_id = 0u;
        output.positionCS = 0.0f.xxxx;
        { output.VSOut_position = OUT.position; output.VSOut_depth = OUT.depth; output.VSOut_cluster_id = OUT.cluster_id; output.VSOut_primitive_id = OUT.primitive_id; return output; }
    }
    uint tri_offset = meshlet.header.y;
    uint base_byte = tri_offset + vid;
    uint word_idx = base_byte / 4u;
    uint byte_shift = (base_byte % 4u) * 8u;
    uint local_vertex_idx = (mtb.Load(word_idx * 4) >> byte_shift) & 255u;
    uint vert_offset = meshlet.header.x;
    uint vert_idx = mvb.Load((vert_offset + local_vertex_idx) * 4);
    float3 pos = float3(asfloat(pb.Load(((vert_idx * 3u) + 0u) * 4)), asfloat(pb.Load(((vert_idx * 3u) + 1u) * 4)), asfloat(pb.Load(((vert_idx * 3u) + 2u) * 4)));
    float4 world_pos = mul(float4(pos, 1.0f), world);
    float4 view_pos = mul(world_pos, dc_constants.view_matrix);
    float4 clip_pos = mul(view_pos, dc_constants.proj_matrix);
    OUT.position = clip_pos;
    OUT.depth = clip_pos.z / clip_pos.w;
    OUT.cluster_id = global_cluster_id;
    OUT.primitive_id = vid / 3u;
    output.positionCS = clip_pos;
    // Match the Stage 3 vertex shader on the shared negative-height viewport.
    output.positionCS.y = -output.positionCS.y;
    output.VSOut_position = OUT.position;
    output.VSOut_depth = OUT.depth;
    output.VSOut_cluster_id = OUT.cluster_id;
    output.VSOut_primitive_id = OUT.primitive_id;
    return output;
}

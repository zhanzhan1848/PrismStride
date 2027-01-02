struct InstanceData
{
    row_major float4x4 world_matrix;
    row_major float4x4 inverse_world_matrix;
    uint4 meta0;
    uint4 meta1;
    float bounds_center_x;
    float bounds_center_y;
    float bounds_center_z;
    float _pad1;
    float bounds_radius;
    uint _pad2;
    uint _pad3;
    uint _pad4;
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
    float2 uv;
    float3 normal;
    uint material_id;
    float3 world_pos;
};

ByteAddressBuffer cib : register(t5, space0);
ByteAddressBuffer idb : register(t7, space0);
ByteAddressBuffer mb : register(t1, space0);
ByteAddressBuffer mtb : register(t3, space0);
ByteAddressBuffer mvb : register(t2, space0);
ByteAddressBuffer pb : register(t4, space0);
ByteAddressBuffer eb : register(t8, space0);
cbuffer CardParams : register(b0, space0)
{
    row_major float4x4 cb_view : packoffset(c0);
    row_major float4x4 cb_proj : packoffset(c4);
    float4 cb_center : packoffset(c8);
    float4 cb_fwd : packoffset(c9);
    float4 cb_misc : packoffset(c10);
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
    float2 VSOut_uv : TEXCOORD0;
    float3 VSOut_normal : TEXCOORD1;
    nointerpolation uint VSOut_material_id : TEXCOORD2;
    float3 VSOut_world_pos : TEXCOORD3;
    float4 gl_Position : SV_Position;
};

float3 unpack_normal(uint _packed, uint color_t_sign)
{
    float hi = float((_packed >> 16u) & 65535u);
    float lo = float(_packed & 65535u);
    float inv = 3.05180437862873077392578125e-05f;
    float2 f = float2((hi * inv) - 1.0f, (lo * inv) - 1.0f);
    float d = dot(f, f);
    if (d > 1.0f)
    {
        return float3(0.0f, 0.0f, 1.0f);
    }
    float z = sqrt(max(0.0f, 1.0f - d));
    uint signs = (color_t_sign >> 24u) & 255u;
    float nSign = float(signs & 2u) - 1.0f;
    return float3(f.x, f.y, z * nSign);
}

void vert_main()
{
    uint vid = uint(gl_VertexIndex);
    uint instance_id = uint(gl_InstanceIndex);
    uint instance_index = cib.Load(((instance_id * 2u) + 0u) * 4 + 0);
    uint global_meshlet_index = cib.Load(((instance_id * 2u) + 1u) * 4 + 0);
    InstanceData _125;
    _125.world_matrix = asfloat(uint4x4(idb.Load4(instance_index * 192 + 0), idb.Load4(instance_index * 192 + 16), idb.Load4(instance_index * 192 + 32), idb.Load4(instance_index * 192 + 48)));
    _125.inverse_world_matrix = asfloat(uint4x4(idb.Load4(instance_index * 192 + 64), idb.Load4(instance_index * 192 + 80), idb.Load4(instance_index * 192 + 96), idb.Load4(instance_index * 192 + 112)));
    _125.meta0 = idb.Load4(instance_index * 192 + 128);
    _125.meta1 = idb.Load4(instance_index * 192 + 144);
    _125.bounds_center_x = asfloat(idb.Load(instance_index * 192 + 160));
    _125.bounds_center_y = asfloat(idb.Load(instance_index * 192 + 164));
    _125.bounds_center_z = asfloat(idb.Load(instance_index * 192 + 168));
    _125._pad1 = asfloat(idb.Load(instance_index * 192 + 172));
    _125.bounds_radius = asfloat(idb.Load(instance_index * 192 + 176));
    _125._pad2 = idb.Load(instance_index * 192 + 180);
    _125._pad3 = idb.Load(instance_index * 192 + 184);
    _125._pad4 = idb.Load(instance_index * 192 + 188);
    InstanceData inst;
    inst.world_matrix = _125.world_matrix;
    inst.inverse_world_matrix = _125.inverse_world_matrix;
    inst.meta0 = _125.meta0;
    inst.meta1 = _125.meta1;
    inst.bounds_center_x = _125.bounds_center_x;
    inst.bounds_center_y = _125.bounds_center_y;
    inst.bounds_center_z = _125.bounds_center_z;
    inst._pad1 = _125._pad1;
    inst.bounds_radius = _125.bounds_radius;
    inst._pad2 = _125._pad2;
    inst._pad3 = _125._pad3;
    inst._pad4 = _125._pad4;
    uint _168;
    if (inst.meta0.y == 4294967295u)
    {
        _168 = 0u;
    }
    else
    {
        _168 = inst.meta0.y;
    }
    uint material_id = _168;
    Meshlet _186;
    _186.header = mb.Load4(global_meshlet_index * 64 + 0);
    _186.cone0 = asfloat(mb.Load4(global_meshlet_index * 64 + 16));
    _186.cone1 = asfloat(mb.Load4(global_meshlet_index * 64 + 32));
    _186.cone2 = asfloat(mb.Load4(global_meshlet_index * 64 + 48));
    Meshlet meshlet;
    meshlet.header = _186.header;
    meshlet.cone0 = _186.cone0;
    meshlet.cone1 = _186.cone1;
    meshlet.cone2 = _186.cone2;
    uint triangle_count = meshlet.header.w;
    uint actual_vertex_count = triangle_count * 3u;
    if (vid >= actual_vertex_count)
    {
        OUT.uv = 0.0f.xx;
        OUT.normal = float3(0.0f, 1.0f, 0.0f);
        OUT.material_id = material_id;
        OUT.world_pos = 0.0f.xxx;
        gl_Position = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }
    uint tri_offset = meshlet.header.y;
    uint byte_index = tri_offset + vid;
    uint local_vertex_idx = (mtb.Load((byte_index >> 2u) * 4 + 0) >> ((byte_index & 3u) * 8u)) & 255u;
    uint vert_offset = meshlet.header.x;
    uint vert_idx = mvb.Load((vert_offset + local_vertex_idx) * 4 + 0);
    float3 p = float3(asfloat(pb.Load(((vert_idx * 3u) + 0u) * 4 + 0)), asfloat(pb.Load(((vert_idx * 3u) + 1u) * 4 + 0)), asfloat(pb.Load(((vert_idx * 3u) + 2u) * 4 + 0)));
    uint elem_base = vert_idx * 6u;
    uint color_t_sign = eb.Load((elem_base + 0u) * 4 + 0);
    uint packed_normal = eb.Load((elem_base + 1u) * 4 + 0);
    float2 uv = float2(asfloat(eb.Load((elem_base + 4u) * 4 + 0)), asfloat(eb.Load((elem_base + 5u) * 4 + 0)));
    uint param = packed_normal;
    uint param_1 = color_t_sign;
    float3 normal = unpack_normal(param, param_1);
    float4 world_pos = mul(float4(p, 1.0f), inst.world_matrix);
    float3x3 normal_matrix = float3x3(float3(inst.world_matrix[0].xyz), float3(inst.world_matrix[1].xyz), float3(inst.world_matrix[2].xyz));
    float3 world_normal = normalize(mul(normal, normal_matrix));
    uv.y = 1.0f - uv.y;
    OUT.uv = uv;
    OUT.normal = world_normal;
    OUT.material_id = material_id;
    OUT.world_pos = world_pos.xyz;
    gl_Position = mul(mul(world_pos, cb_view), cb_proj);
    gl_Position.y = -gl_Position.y;
}

SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
{
    gl_VertexIndex = int(stage_input.gl_VertexIndex);
    gl_InstanceIndex = int(stage_input.gl_InstanceIndex);
    vert_main();
    SPIRV_Cross_Output stage_output;
    stage_output.gl_Position = gl_Position;
    stage_output.VSOut_uv = OUT.uv;
    stage_output.VSOut_normal = OUT.normal;
    stage_output.VSOut_material_id = OUT.material_id;
    stage_output.VSOut_world_pos = OUT.world_pos;
    return stage_output;
}

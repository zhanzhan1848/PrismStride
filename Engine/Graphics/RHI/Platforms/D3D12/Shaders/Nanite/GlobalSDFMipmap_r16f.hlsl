static const uint3 gl_WorkGroupSize = uint3(4u, 4u, 4u);

cbuffer MipRegion : register(b2, space0)
{
    uint4 _28_region_min : packoffset(c0);
    uint4 _28_region_extent : packoffset(c1);
};

RWTexture3D<float> mip_dst : register(u1, space0);
RWTexture3D<float> mip_src : register(u0, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

uint3 spvImageSize(RWTexture3D<float> Tex, out uint Param)
{
    uint3 ret;
    Tex.GetDimensions(ret.x, ret.y, ret.z);
    Param = 0u;
    return ret;
}

void comp_main()
{
    uint3 local_tid = gl_GlobalInvocationID;
    uint _21_dummy_parameter;
    uint3 dstDims = uint3(int3(spvImageSize(mip_dst, _21_dummy_parameter)));
    bool _34 = _28_region_extent.x == 0u;
    bool _42;
    if (!_34)
    {
        _42 = _28_region_extent.y == 0u;
    }
    else
    {
        _42 = _34;
    }
    bool _50;
    if (!_42)
    {
        _50 = _28_region_extent.z == 0u;
    }
    else
    {
        _50 = _42;
    }
    uint3 _51;
    if (_50)
    {
        _51 = dstDims;
    }
    else
    {
        _51 = _28_region_extent.xyz;
    }
    uint3 reg_ext = _51;
    if (any(bool3(local_tid.x >= reg_ext.x, local_tid.y >= reg_ext.y, local_tid.z >= reg_ext.z)))
    {
        return;
    }
    uint3 tid = _28_region_min.xyz + local_tid;
    if (any(bool3(tid.x >= dstDims.x, tid.y >= dstDims.y, tid.z >= dstDims.z)))
    {
        return;
    }
    uint _86_dummy_parameter;
    uint3 srcDims = uint3(int3(spvImageSize(mip_src, _86_dummy_parameter)));
    uint3 c = tid * uint3(2u, 2u, 2u);
    float best = 32768.0f;
    for (uint z = 0u; z < 2u; z++)
    {
        for (uint y = 0u; y < 2u; y++)
        {
            for (uint x = 0u; x < 2u; x++)
            {
                uint3 sc = min((c + uint3(x, y, z)), (srcDims - uint3(1u, 1u, 1u)));
                best = min(best, mip_src[int3(sc)].xxxx.x);
            }
        }
    }
    mip_dst[int3(tid)] = float4(min(best, 32768.0f), 0.0f, 0.0f, 0.0f).x;
}

[numthreads(4, 4, 4)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

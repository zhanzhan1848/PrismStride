struct _7
{
    row_major float4x4 _m0;
    row_major float4x4 _m1;
    row_major float4x4 _m2;
    float4 _m3;
    float _m4;
    float _m5;
    float _m6;
    float _m7;
    uint _m8;
    uint _m9;
    uint _m10;
    uint _m11;
    uint _m12;
    uint _m13;
    uint _m14;
    uint _m15;
    uint _m16;
    uint _m17;
    uint _m18;
    uint _m19;
    uint _m20;
    uint _m21;
    uint _m22;
    float _m23;
    row_major float4x4 _m24;
    row_major float4x4 _m25;
};

struct _9
{
    row_major float4x4 _m0;
    row_major float4x4 _m1;
    uint4 _m2;
    uint4 _m3;
    float _m4;
    float _m5;
    float _m6;
    float _m7;
    float _m8;
    uint _m9;
    uint _m10;
    uint _m11;
};

struct _10
{
    uint4 _m0;
    float4 _m1;
    float4 _m2;
    float4 _m3;
};

static const float4 _129[6] = { 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx };

ByteAddressBuffer _32 : register(t0, space0);
ByteAddressBuffer _35 : register(t1, space0);
cbuffer _39_38 : register(b2, space0)
{
    _7 _38_m0 : packoffset(c0);
};

ByteAddressBuffer _41 : register(t3, space0);
ByteAddressBuffer _44 : register(t4, space0);
RWByteAddressBuffer _47 : register(u5, space0);
RWByteAddressBuffer _50 : register(u6, space0);
RWByteAddressBuffer _53 : register(u7, space0);
RWByteAddressBuffer _56 : register(u8, space0);
RWByteAddressBuffer _59 : register(u9, space0);
Texture2D<float4> _62 : register(t10, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

uint _971(uint _973, uint _974)
{
    return _973 / ((_974 == 0u) ? 1u : _974);
}

void comp_main()
{
    if (gl_GlobalInvocationID.x == 0u)
    {
        uint _2188;
        _47.InterlockedAdd(24, 0, _2188);
        _59.Store(16, _971(min(_2188, min(_38_m0._m9, (_38_m0._m20 >> 1u))) + 63u, 64u));
        _59.Store(20, 1u);
        _59.Store(24, 1u);
        return;
    }
    else
    {
        return;
    }
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

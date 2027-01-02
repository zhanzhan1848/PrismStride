struct _9
{
    row_major float4x4 _m0;
    row_major float4x4 _m1;
    uint4 _m2;
    uint4 _m3;
    float3 _m4;
    float _m5;
    uint4 _m6;
};

struct _10
{
    uint4 _m0;
    float4 _m1;
    float4 _m2;
    float4 _m3;
};

struct _11
{
    row_major float4x4 _m0;
    uint4 _m1;
};

struct _17
{
    float4 _m0;
    float2 _m1;
    uint _m2;
};

static const _17 _381 = { 0.0f.xxxx, 0.0f.xx, 0u };

cbuffer _22_21 : register(b0, space0)
{
    _11 _21_m0 : packoffset(c0);
};

ByteAddressBuffer _24 : register(t1, space0);
ByteAddressBuffer _27 : register(t3, space0);
ByteAddressBuffer _30 : register(t4, space0);
ByteAddressBuffer _33 : register(t5, space0);
ByteAddressBuffer _36 : register(t6, space0);
ByteAddressBuffer _39 : register(t7, space0);
ByteAddressBuffer _42 : register(t8, space0);
ByteAddressBuffer _45 : register(t9, space0);

static float4 gl_Position;
static int gl_VertexIndex;
static int gl_InstanceIndex;
static float2 _355;
static uint _357;

struct SPIRV_Cross_Input
{
    uint gl_VertexIndex : SV_VertexID;
    uint gl_InstanceIndex : SV_InstanceID;
};

struct SPIRV_Cross_Output
{
    float2 _355 : TEXCOORD0;
    nointerpolation uint _357 : TEXCOORD1;
    float4 gl_Position : SV_Position;
};

uint _332(uint _334, uint _335)
{
    return _334 / ((_335 == 0u) ? 1u : _335);
}

uint _340(uint _341, uint _342)
{
    return _341 % ((_342 == 0u) ? 1u : _342);
}

void vert_main()
{
    _17 _379 = _381;
    float4 _382 = 0.0f.xxxx;
    uint _386 = _332(uint(gl_VertexIndex), 3u);
    _9 _398;
    _398._m0 = asfloat(uint4x4(_27.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 0), _27.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 16), _27.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 32), _27.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 48)));
    _398._m1 = asfloat(uint4x4(_27.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 64), _27.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 80), _27.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 96), _27.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 112)));
    _398._m2 = _27.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 128);
    _398._m3 = _27.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 144);
    _398._m4 = asfloat(_27.Load3(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 160));
    _398._m5 = asfloat(_27.Load(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 172));
    _398._m6 = _27.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 176);
    _10 _401;
    _401._m0 = _30.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 1u) * 4 + 0) * 64 + 0);
    _401._m1 = asfloat(_30.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 1u) * 4 + 0) * 64 + 16));
    _401._m2 = asfloat(_30.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 1u) * 4 + 0) * 64 + 32));
    _401._m3 = asfloat(_30.Load4(_24.Load(((uint(gl_InstanceIndex) * 2u) + 1u) * 4 + 0) * 64 + 48));
    if (_386 >= _401._m0.w)
    {
        _379._m0 = float4(0.0f, 0.0f, 2.0f, 1.0f);
        gl_Position = _379._m0;
        gl_Position.y = -gl_Position.y;
        _355 = _379._m1;
        _357 = _379._m2;
        return;
    }
    uint _420 = (_401._m0.y + (_386 * 3u)) + _340(uint(gl_VertexIndex), 3u);
    uint _430 = _401._m0.x + ((_36.Load(_332(_420, 4u) * 4 + 0) >> (_340(_420, 4u) * 8u)) & 255u);
    _382 = mul(mul(float4(float3(asfloat(_39.Load((_33.Load(_430 * 4 + 0) * 3u) * 4 + 0)), asfloat(_39.Load(((_33.Load(_430 * 4 + 0) * 3u) + 1u) * 4 + 0)), asfloat(_39.Load(((_33.Load(_430 * 4 + 0) * 3u) + 2u) * 4 + 0))), 1.0f), _398._m0), _21_m0._m0);
    _382.z += 0.001000000047497451305389404296875f;
    _379._m0 = _382;
    uint _461 = (_33.Load(_430 * 4 + 0) * 6u) + 4u;
    _379._m1 = float2(asfloat(_42.Load(_461 * 4 + 0)), 1.0f - asfloat(_42.Load((_461 + 1u) * 4 + 0)));
    _379._m2 = (_398._m2.y == 4294967295u) ? 0u : _398._m2.y;
    gl_Position = _379._m0;
    gl_Position.y = -gl_Position.y;
    _355 = _379._m1;
    _357 = _379._m2;
}

SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
{
    gl_VertexIndex = int(stage_input.gl_VertexIndex);
    gl_InstanceIndex = int(stage_input.gl_InstanceIndex);
    vert_main();
    SPIRV_Cross_Output stage_output;
    stage_output.gl_Position = gl_Position;
    stage_output._355 = _355;
    stage_output._357 = _357;
    return stage_output;
}

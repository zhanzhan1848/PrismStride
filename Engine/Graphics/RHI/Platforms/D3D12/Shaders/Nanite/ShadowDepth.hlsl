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

struct _16
{
    float4 _m0;
};

static const _16 _90 = { 0.0f.xxxx };

cbuffer _18_17 : register(b0, space0)
{
    _11 _17_m0 : packoffset(c0);
};

ByteAddressBuffer _20 : register(t1, space0);
ByteAddressBuffer _23 : register(t3, space0);
ByteAddressBuffer _26 : register(t4, space0);
ByteAddressBuffer _29 : register(t5, space0);
ByteAddressBuffer _32 : register(t6, space0);
ByteAddressBuffer _35 : register(t7, space0);

static float4 gl_Position;
static int gl_VertexIndex;
static int gl_InstanceIndex;
struct SPIRV_Cross_Input
{
    uint gl_VertexIndex : SV_VertexID;
    uint gl_InstanceIndex : SV_InstanceID;
};

struct SPIRV_Cross_Output
{
    float4 gl_Position : SV_Position;
};

uint _38(uint _40, uint _41)
{
    return _40 / ((_41 == 0u) ? 1u : _41);
}

uint _49(uint _50, uint _51)
{
    return _50 % ((_51 == 0u) ? 1u : _51);
}

void vert_main()
{
    _16 _88 = _90;
    float4 _91 = 0.0f.xxxx;
    uint _95 = _38(uint(gl_VertexIndex), 3u);
    _9 _108;
    _108._m0 = asfloat(uint4x4(_23.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 0), _23.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 16), _23.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 32), _23.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 48)));
    _108._m1 = asfloat(uint4x4(_23.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 64), _23.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 80), _23.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 96), _23.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 112)));
    _108._m2 = _23.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 128);
    _108._m3 = _23.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 144);
    _108._m4 = asfloat(_23.Load3(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 160));
    _108._m5 = asfloat(_23.Load(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 172));
    _108._m6 = _23.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 0u) * 4 + 0) * 192 + 176);
    _10 _111;
    _111._m0 = _26.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 1u) * 4 + 0) * 64 + 0);
    _111._m1 = asfloat(_26.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 1u) * 4 + 0) * 64 + 16));
    _111._m2 = asfloat(_26.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 1u) * 4 + 0) * 64 + 32));
    _111._m3 = asfloat(_26.Load4(_20.Load(((uint(gl_InstanceIndex) * 2u) + 1u) * 4 + 0) * 64 + 48));
    if (_95 >= _111._m0.w)
    {
        _88._m0 = float4(0.0f, 0.0f, 2.0f, 1.0f);
        gl_Position = _88._m0;
        gl_Position.y = -gl_Position.y;
        return;
    }
    uint _128 = (_111._m0.y + (_95 * 3u)) + _49(uint(gl_VertexIndex), 3u);
    uint _138 = _111._m0.x + ((_32.Load(_38(_128, 4u) * 4 + 0) >> (_49(_128, 4u) * 8u)) & 255u);
    _91 = mul(mul(float4(float3(asfloat(_35.Load((_29.Load(_138 * 4 + 0) * 3u) * 4 + 0)), asfloat(_35.Load(((_29.Load(_138 * 4 + 0) * 3u) + 1u) * 4 + 0)), asfloat(_35.Load(((_29.Load(_138 * 4 + 0) * 3u) + 2u) * 4 + 0))), 1.0f), _108._m0), _17_m0._m0);
    _91.z += 0.001000000047497451305389404296875f;
    _88._m0 = _91;
    gl_Position = _88._m0;
    gl_Position.y = -gl_Position.y;
}

SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
{
    gl_VertexIndex = int(stage_input.gl_VertexIndex);
    gl_InstanceIndex = int(stage_input.gl_InstanceIndex);
    vert_main();
    SPIRV_Cross_Output stage_output;
    stage_output.gl_Position = gl_Position;
    return stage_output;
}

struct _8
{
    row_major float4x4 _m0;
    row_major float4x4 _m1;
    row_major float4x4 _m2;
    uint _m3;
    uint _m4;
    uint _m5;
    uint _m6;
    row_major float4x4 _m7;
    row_major float4x4 _m8;
    uint _m9;
    uint _m10;
    uint _m11;
    uint _m12;
    float2 _m13;
    float2 _m14;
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
    row_major float4x4 _m1;
    uint4 _m2;
    uint4 _m3;
    float _m4;
    float _m5;
    float _m6;
    uint _m7;
    float _m8;
    uint _m9;
    uint _m10;
    uint _m11;
};

struct _18
{
    uint _m0;
    uint _m1;
    uint _m2;
    float2 _m3;
};

struct _20
{
    uint _m0;
    uint _m1;
    uint _m2;
    float3 _m3;
    float _m4;
    float _m5;
    float _m6;
    float2 _m7;
    uint _m8;
};

struct _21
{
    float4 _m0;
    float2 _m1;
    float3 _m2;
    float3 _m3;
    float3 _m4;
    uint _m5;
    uint _m6;
    uint _m7;
    uint _m8;
    float4 _m9;
    float4 _m10;
    float3 _m11;
    float3 _m12;
};

struct _23
{
    float4 _m0;
    float4 _m1;
    float4 _m2;
    float2 _m3;
};

static const _18 _72 = { 0u, 0u, 0u, 0.0f.xx };
static const _20 _115 = { 0u, 0u, 0u, 0.0f.xxx, 0.0f, 0.0f, 0.0f, 0.0f.xx, 0u };
static const _21 _328 = { 0.0f.xxxx, 0.0f.xx, 0.0f.xxx, 0.0f.xxx, 0.0f.xxx, 0u, 0u, 0u, 0u, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxx, 0.0f.xxx };
static const _23 _639 = { 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xx };

cbuffer _26_25 : register(b0, space0)
{
    _8 _25_m0 : packoffset(c0);
};

ByteAddressBuffer _28 : register(t1, space0);
ByteAddressBuffer _31 : register(t2, space0);
ByteAddressBuffer _34 : register(t3, space0);
ByteAddressBuffer _37 : register(t4, space0);
ByteAddressBuffer _40 : register(t5, space0);
ByteAddressBuffer _43 : register(t7, space0);
ByteAddressBuffer _46 : register(t8, space0);
ByteAddressBuffer _49 : register(t9, space0);
Texture2DArray<float4> _52 : register(t10, space0);
Texture2DArray<float4> _54 : register(t11, space0);
Texture2DArray<float4> _55 : register(t12, space0);
SamplerState _56 : register(s13, space0);

static float4 gl_FragCoord;
static bool gl_FrontFacing;
static float2 _582;
static float3 _585;
static float3 _588;
static float3 _590;
static uint _592;
static uint _594;
static uint _596;
static uint _598;
static float4 _600;
static float4 _602;
static float3 _604;
static float3 _606;
static float4 _611;
static float4 _612;
static float4 _613;
static float2 _614;

struct SPIRV_Cross_Input
{
    float2 _582 : TEXCOORD0;
    float3 _585 : TEXCOORD1;
    float3 _588 : TEXCOORD2;
    float3 _590 : TEXCOORD3;
    nointerpolation uint _592 : TEXCOORD4;
    nointerpolation uint _594 : TEXCOORD5;
    nointerpolation uint _596 : TEXCOORD6;
    nointerpolation uint _598 : TEXCOORD7;
    float4 _600 : TEXCOORD8;
    float4 _602 : TEXCOORD9;
    float3 _604 : TEXCOORD10;
    float3 _606 : TEXCOORD11;
    float4 gl_FragCoord : SV_Position;
    bool gl_FrontFacing : SV_IsFrontFace;
};

struct SPIRV_Cross_Output
{
    float4 _611 : SV_Target0;
    float4 _612 : SV_Target1;
    float4 _613 : SV_Target2;
    float2 _614 : SV_Target3;
};

uint3 spvTextureSize(Texture2DArray<float4> Tex, uint Level, out uint Param)
{
    uint3 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, ret.z, Param);
    return ret;
}

_20 _104(uint _103)
{
    _20 _113 = _115;
    uint _117 = _103 * 12u;
    _113._m0 = _49.Load((_117 + 0u) * 4 + 0);
    _113._m1 = _49.Load((_117 + 1u) * 4 + 0);
    _113._m2 = _49.Load((_117 + 2u) * 4 + 0);
    _113._m3 = float3(asfloat(_49.Load((_117 + 3u) * 4 + 0)), asfloat(_49.Load((_117 + 4u) * 4 + 0)), asfloat(_49.Load((_117 + 5u) * 4 + 0)));
    _113._m4 = asfloat(_49.Load((_117 + 6u) * 4 + 0));
    _113._m5 = asfloat(_49.Load((_117 + 7u) * 4 + 0));
    _113._m6 = asfloat(_49.Load((_117 + 8u) * 4 + 0));
    _113._m7 = float2(asfloat(_49.Load((_117 + 9u) * 4 + 0)), asfloat(_49.Load((_117 + 10u) * 4 + 0)));
    _113._m8 = _49.Load((_117 + 11u) * 4 + 0);
    return _113;
}

float3 _224(uint _223)
{
    uint _231 = 0u;
    _231 = _223 * 2654435761u;
    _231 ^= (_231 >> 16u);
    _231 *= 2246822507u;
    _231 ^= (_231 >> 13u);
    _231 *= 3266489909u;
    _231 ^= (_231 >> 16u);
    return float3(float(_231 & 255u) / 255.0f, float((_231 >> 8u) & 255u) / 255.0f, float((_231 >> 16u) & 255u) / 255.0f);
}

void frag_main()
{
    float _655 = 0.0f;
    float3x3 _650 = float3x3(0.0f.xxx, 0.0f.xxx, 0.0f.xxx);
    bool _643 = false;
    _23 _637 = _639;
    float _657 = 0.0f;
    bool _652 = false;
    float3 _646 = 0.0f.xxx;
    float3 _640 = 0.0f.xxx;
    bool _659 = false;
    float _654 = 1.0f;
    bool _648 = false;
    float4 _642 = 1.0f.xxxx;
    _21 _578 = { gl_FragCoord, _582, _585, _588, _590, _592, _594, _596, _598, _600, _602, _604, _606 };
    if (_578._m5 == 4294967295u)
    {
        _637._m0 = float4(1.0f, 0.0f, 1.0f, 1.0f);
        _637._m1 = float4((_578._m2 * 0.5f) + 0.5f.xxx, 1.0f);
        _637._m2 = float4(1.0f, 0.5f, 0.0f, 1.0f);
        _637._m3 = 0.0f.xx;
        _611 = _637._m0;
        _612 = _637._m1;
        _613 = _637._m2;
        _614 = _637._m3;
        return;
    }
    _640 = normalize(_578._m2);
    if (dot(_640, normalize(cross(ddy(_578._m12), ddx(_578._m12)))) < 0.0f)
    {
        _640 = -_640;
    }
    float3 _695 = normalize(_578._m3);
    _20 _700 = _104(_578._m5);
    float2 _703 = _578._m1 * _700._m7;
    float2 _704 = ddx(_703);
    float2 _705 = ddy(_703);
    float2 _706 = frac(_703);
    uint _708_dummy_parameter;
    uint _710_dummy_parameter;
    uint _712_dummy_parameter;
    if (_700._m0 != 4294967295u)
    {
        _643 = _700._m0 < spvTextureSize(_52, 0u, _708_dummy_parameter).z;
    }
    else
    {
        _643 = false;
    }
    if (_643)
    {
        _642 = _52.SampleGrad(_56, float3(_706, float(_700._m0)), _704, _705);
    }
    else
    {
        _642 = float4(1.0f, 0.0f, 0.0f, 1.0f);
    }
    _637._m0 = float4(_642.xyz * _700._m3, 1.0f);
    _646 = _640;
    if (_700._m1 != 4294967295u)
    {
        _648 = _700._m1 < spvTextureSize(_54, 0u, _710_dummy_parameter).z;
    }
    else
    {
        _648 = false;
    }
    if (_648)
    {
        float3 _753 = _54.SampleLevel(_56, float3(_706, float(_700._m1)), 0.0f).xyz;
        if (length(_753) > 0.100000001490116119384765625f)
        {
            _650[0u] = _695;
            _650[1u] = normalize(cross(_640, _695));
            _650[2u] = _640;
            _646 = normalize(mul((_753 * 2.0f) - 1.0f.xxx, _650));
        }
    }
    if ((_700._m8 & 4u) != 0u)
    {
        _652 = _642.w < 0.5f;
    }
    else
    {
        _652 = false;
    }
    if (_652)
    {
        discard;
    }
    _637._m1 = float4((_646 * 0.5f) + 0.5f.xxx, ((_700._m8 & 2u) != 0u) ? _642.w : 1.0f);
    _655 = max(_700._m5, 0.039999999105930328369140625f);
    _657 = _700._m4;
    if (_700._m2 != 4294967295u)
    {
        _659 = _700._m2 < spvTextureSize(_55, 0u, _712_dummy_parameter).z;
    }
    else
    {
        _659 = false;
    }
    if (_659)
    {
        float4 _807 = _55.SampleLevel(_56, float3(_706, float(_700._m2)), 0.0f);
        _654 = _807.x;
        _655 = _807.y;
        _657 = _807.z;
    }
    _637._m2 = float4(_654, _655, _657, float((_700._m8 >> 8u) & 255u) / 255.0f);
    if (_25_m0._m9 != 0u)
    {
        _637._m3 = (_578._m9.xy / _578._m9.w.xx) - (_578._m10.xy / _578._m10.w.xx);
    }
    else
    {
        _637._m3 = 0.0f.xx;
    }
    if (_25_m0._m10 != 0u)
    {
        if (_25_m0._m10 == 4u)
        {
            _637._m0 = float4((_640 * 0.5f) + 0.5f.xxx, 1.0f);
            _637._m1 = float4(0.5f, 0.5f, 1.0f, 1.0f);
            _637._m2 = float4(1.0f, 1.0f, 0.0f, 1.0f);
        }
        else
        {
            if (_25_m0._m10 == 5u)
            {
                _637._m0 = float4((normalize(_578._m11) * 0.5f) + 0.5f.xxx, 1.0f);
                _637._m1 = float4(0.5f, 0.5f, 1.0f, 1.0f);
                _637._m2 = float4(1.0f, 1.0f, 0.0f, 1.0f);
            }
            else
            {
                _637._m0 = float4(_224((_25_m0._m10 != 1u) ? ((_25_m0._m10 == 3u) ? _578._m8 : _578._m7) : _578._m6), 1.0f);
                _637._m1 = float4(0.5f, 0.5f, 1.0f, 1.0f);
                _637._m2 = float4(1.0f, 0.89999997615814208984375f, 0.0f, 1.0f);
            }
        }
    }
    _611 = _637._m0;
    _612 = _637._m1;
    _613 = _637._m2;
    _614 = _637._m3;
}

SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
{
    gl_FragCoord = stage_input.gl_FragCoord;
    gl_FragCoord.w = 1.0 / gl_FragCoord.w;
    gl_FrontFacing = stage_input.gl_FrontFacing;
    _582 = stage_input._582;
    _585 = stage_input._585;
    _588 = stage_input._588;
    _590 = stage_input._590;
    _592 = stage_input._592;
    _594 = stage_input._594;
    _596 = stage_input._596;
    _598 = stage_input._598;
    _600 = stage_input._600;
    _602 = stage_input._602;
    _604 = stage_input._604;
    _606 = stage_input._606;
    frag_main();
    SPIRV_Cross_Output stage_output;
    stage_output._611 = _611;
    stage_output._612 = _612;
    stage_output._613 = _613;
    stage_output._614 = _614;
    return stage_output;
}

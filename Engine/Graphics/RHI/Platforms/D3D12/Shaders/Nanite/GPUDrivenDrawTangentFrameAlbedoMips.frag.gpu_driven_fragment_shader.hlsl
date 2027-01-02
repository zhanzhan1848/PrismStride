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
static const _21 _349 = { 0.0f.xxxx, 0.0f.xx, 0.0f.xxx, 0.0f.xxx, 0.0f.xxx, 0u, 0u, 0u, 0u, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxx, 0.0f.xxx };
static const _23 _660 = { 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xx };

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
static float2 _603;
static float3 _606;
static float3 _609;
static float3 _611;
static uint _613;
static uint _615;
static uint _617;
static uint _619;
static float4 _621;
static float4 _623;
static float3 _625;
static float3 _627;
static float4 _632;
static float4 _633;
static float4 _634;
static float2 _635;

struct SPIRV_Cross_Input
{
    float2 _603 : TEXCOORD0;
    float3 _606 : TEXCOORD1;
    float3 _609 : TEXCOORD2;
    float3 _611 : TEXCOORD3;
    nointerpolation uint _613 : TEXCOORD4;
    nointerpolation uint _615 : TEXCOORD5;
    nointerpolation uint _617 : TEXCOORD6;
    nointerpolation uint _619 : TEXCOORD7;
    float4 _621 : TEXCOORD8;
    float4 _623 : TEXCOORD9;
    float3 _625 : TEXCOORD10;
    float3 _627 : TEXCOORD11;
    float4 gl_FragCoord : SV_Position;
    bool gl_FrontFacing : SV_IsFrontFace;
};

struct SPIRV_Cross_Output
{
    float4 _632 : SV_Target0;
    float4 _633 : SV_Target1;
    float4 _634 : SV_Target2;
    float2 _635 : SV_Target3;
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

float3 _245(uint _244)
{
    uint _252 = 0u;
    _252 = _244 * 2654435761u;
    _252 ^= (_252 >> 16u);
    _252 *= 2246822507u;
    _252 ^= (_252 >> 13u);
    _252 *= 3266489909u;
    _252 ^= (_252 >> 16u);
    return float3(float(_252 & 255u) / 255.0f, float((_252 >> 8u) & 255u) / 255.0f, float((_252 >> 16u) & 255u) / 255.0f);
}

void frag_main()
{
    float _676 = 0.0f;
    float3x3 _671 = float3x3(0.0f.xxx, 0.0f.xxx, 0.0f.xxx);
    bool _664 = false;
    _23 _658 = _660;
    bool _678 = false;
    float _673 = 1.0f;
    float3 _667 = 0.0f.xxx;
    float3 _661 = 0.0f.xxx;
    float _674 = 0.0f;
    bool _669 = false;
    float4 _663 = 1.0f.xxxx;
    _21 _599 = { gl_FragCoord, _603, _606, _609, _611, _613, _615, _617, _619, _621, _623, _625, _627 };
    if (_599._m5 == 4294967295u)
    {
        _658._m0 = float4(1.0f, 0.0f, 1.0f, 1.0f);
        _658._m1 = float4((_599._m2 * 0.5f) + 0.5f.xxx, 1.0f);
        _658._m2 = float4(1.0f, 0.5f, 0.0f, 1.0f);
        _658._m3 = 0.0f.xx;
        _632 = _658._m0;
        _633 = _658._m1;
        _634 = _658._m2;
        _635 = _658._m3;
        return;
    }
    _661 = normalize(_599._m2);
    if (dot(_661, normalize(cross(ddy(_599._m12), ddx(_599._m12)))) < 0.0f)
    {
        _661 = -_661;
    }
    float3 _714 = normalize(_599._m3);
    _20 _727 = _104(_599._m5);
    float2 _730 = _599._m1 * _727._m7;
    float2 _731 = ddx(_730);
    float2 _732 = ddy(_730);
    float2 _733 = frac(_730);
    uint _735_dummy_parameter;
    uint _737_dummy_parameter;
    uint _739_dummy_parameter;
    if (_727._m0 != 4294967295u)
    {
        _664 = _727._m0 < spvTextureSize(_52, 0u, _735_dummy_parameter).z;
    }
    else
    {
        _664 = false;
    }
    if (_664)
    {
        _663 = _52.SampleGrad(_56, float3(_733, float(_727._m0)), _731, _732);
    }
    else
    {
        _663 = float4(1.0f, 0.0f, 0.0f, 1.0f);
    }
    _658._m0 = float4(_663.xyz * _727._m3, 1.0f);
    _667 = _661;
    if (_727._m1 != 4294967295u)
    {
        _669 = _727._m1 < spvTextureSize(_54, 0u, _737_dummy_parameter).z;
    }
    else
    {
        _669 = false;
    }
    if (_669)
    {
        float3 _780 = _54.SampleLevel(_56, float3(_733, float(_727._m1)), 0.0f).xyz;
        if (length(_780) > 0.100000001490116119384765625f)
        {
            _671[0u] = _714;
            _671[1u] = normalize(cross(_661, _714)) * ((dot(cross(normalize(_599._m2), _714), _599._m4) >= 0.0f) ? 1.0f : (-1.0f));
            _671[2u] = _661;
            _667 = normalize(mul((_780 * 2.0f) - 1.0f.xxx, _671));
        }
    }
    _658._m1 = float4((_667 * 0.5f) + 0.5f.xxx, 1.0f);
    _674 = max(_727._m5, 0.039999999105930328369140625f);
    _676 = _727._m4;
    if (_727._m2 != 4294967295u)
    {
        _678 = _727._m2 < spvTextureSize(_55, 0u, _739_dummy_parameter).z;
    }
    else
    {
        _678 = false;
    }
    if (_678)
    {
        float4 _816 = _55.SampleLevel(_56, float3(_733, float(_727._m2)), 0.0f);
        _673 = _816.x;
        _674 = _816.y;
        _676 = _816.z;
    }
    _658._m2 = float4(_673, _674, _676, float((_727._m8 >> 8u) & 255u) / 255.0f);
    if (_25_m0._m9 != 0u)
    {
        _658._m3 = (_599._m9.xy / _599._m9.w.xx) - (_599._m10.xy / _599._m10.w.xx);
    }
    else
    {
        _658._m3 = 0.0f.xx;
    }
    if (_25_m0._m10 != 0u)
    {
        if (_25_m0._m10 == 4u)
        {
            _658._m0 = float4((_661 * 0.5f) + 0.5f.xxx, 1.0f);
            _658._m1 = float4(0.5f, 0.5f, 1.0f, 1.0f);
            _658._m2 = float4(1.0f, 1.0f, 0.0f, 1.0f);
        }
        else
        {
            if (_25_m0._m10 == 5u)
            {
                _658._m0 = float4((normalize(_599._m11) * 0.5f) + 0.5f.xxx, 1.0f);
                _658._m1 = float4(0.5f, 0.5f, 1.0f, 1.0f);
                _658._m2 = float4(1.0f, 1.0f, 0.0f, 1.0f);
            }
            else
            {
                _658._m0 = float4(_245((_25_m0._m10 != 1u) ? ((_25_m0._m10 == 3u) ? _599._m8 : _599._m7) : _599._m6), 1.0f);
                _658._m1 = float4(0.5f, 0.5f, 1.0f, 1.0f);
                _658._m2 = float4(1.0f, 0.89999997615814208984375f, 0.0f, 1.0f);
            }
        }
    }
    _632 = _658._m0;
    _633 = _658._m1;
    _634 = _658._m2;
    _635 = _658._m3;
}

SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
{
    gl_FragCoord = stage_input.gl_FragCoord;
    gl_FragCoord.w = 1.0 / gl_FragCoord.w;
    gl_FrontFacing = stage_input.gl_FrontFacing;
    _603 = stage_input._603;
    _606 = stage_input._606;
    _609 = stage_input._609;
    _611 = stage_input._611;
    _613 = stage_input._613;
    _615 = stage_input._615;
    _617 = stage_input._617;
    _619 = stage_input._619;
    _621 = stage_input._621;
    _623 = stage_input._623;
    _625 = stage_input._625;
    _627 = stage_input._627;
    frag_main();
    SPIRV_Cross_Output stage_output;
    stage_output._632 = _632;
    stage_output._633 = _633;
    stage_output._634 = _634;
    stage_output._635 = _635;
    return stage_output;
}

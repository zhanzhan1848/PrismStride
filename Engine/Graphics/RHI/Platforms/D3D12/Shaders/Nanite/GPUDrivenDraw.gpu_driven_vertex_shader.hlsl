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

static float4 gl_Position;
static int gl_VertexIndex;
static int gl_InstanceIndex;
static float2 _289;
static float3 _291;
static float3 _293;
static float3 _294;
static uint _295;
static uint _297;
static uint _298;
static uint _299;
static float4 _300;
static float4 _301;
static float3 _302;
static float3 _303;

struct SPIRV_Cross_Input
{
    uint gl_VertexIndex : SV_VertexID;
    uint gl_InstanceIndex : SV_InstanceID;
};

struct SPIRV_Cross_Output
{
    float2 _289 : TEXCOORD0;
    float3 _291 : TEXCOORD1;
    float3 _293 : TEXCOORD2;
    float3 _294 : TEXCOORD3;
    nointerpolation uint _295 : TEXCOORD4;
    nointerpolation uint _297 : TEXCOORD5;
    nointerpolation uint _298 : TEXCOORD6;
    nointerpolation uint _299 : TEXCOORD7;
    float4 _300 : TEXCOORD8;
    float4 _301 : TEXCOORD9;
    float3 _302 : TEXCOORD10;
    float3 _303 : TEXCOORD11;
    float4 gl_Position : SV_Position;
};

uint _266(uint _268, uint _269)
{
    return _268 / ((_269 == 0u) ? 1u : _269);
}

uint _274(uint _275, uint _276)
{
    return _275 % ((_276 == 0u) ? 1u : _276);
}

_18 _60(uint _59)
{
    _18 _70 = _72;
    uint _74 = _59 * 6u;
    _70._m0 = _46.Load((_74 + 0u) * 4 + 0);
    _70._m1 = _46.Load((_74 + 1u) * 4 + 0);
    _70._m2 = _46.Load((_74 + 2u) * 4 + 0);
    _70._m3 = float2(asfloat(_46.Load((_74 + 4u) * 4 + 0)), asfloat(_46.Load((_74 + 5u) * 4 + 0)));
    return _70;
}

float3 _179(uint _177, uint _178)
{
    float2 _189 = 0.0f.xx;
    _189 = float2((float((_177 >> 16u) & 65535u) * 3.05180437862873077392578125e-05f) - 1.0f, (float(_177 & 65535u) * 3.05180437862873077392578125e-05f) - 1.0f);
    float _204 = dot(_189, _189);
    if (_204 > 1.0f)
    {
        return float3(0.0f, 0.0f, 1.0f);
    }
    return float3(_189.x, _189.y, sqrt(max(0.0f, 1.0f - _204)) * (float(((_178 >> 24u) & 255u) & 2u) - 1.0f));
}

void vert_main()
{
    float3x3 _329 = float3x3(0.0f.xxx, 0.0f.xxx, 0.0f.xxx);
    float3 _334 = 0.0f.xxx;
    _21 _326 = _328;
    float3 _332 = 0.0f.xxx;
    uint _338 = (uint(gl_InstanceIndex) * 2u) + 0u;
    uint _342 = (uint(gl_InstanceIndex) * 2u) + 1u;
    _11 _347;
    _347._m0 = asfloat(uint4x4(_43.Load4(_40.Load(_338 * 4 + 0) * 192 + 0), _43.Load4(_40.Load(_338 * 4 + 0) * 192 + 16), _43.Load4(_40.Load(_338 * 4 + 0) * 192 + 32), _43.Load4(_40.Load(_338 * 4 + 0) * 192 + 48)));
    _347._m1 = asfloat(uint4x4(_43.Load4(_40.Load(_338 * 4 + 0) * 192 + 64), _43.Load4(_40.Load(_338 * 4 + 0) * 192 + 80), _43.Load4(_40.Load(_338 * 4 + 0) * 192 + 96), _43.Load4(_40.Load(_338 * 4 + 0) * 192 + 112)));
    _347._m2 = _43.Load4(_40.Load(_338 * 4 + 0) * 192 + 128);
    _347._m3 = _43.Load4(_40.Load(_338 * 4 + 0) * 192 + 144);
    _347._m4 = asfloat(_43.Load(_40.Load(_338 * 4 + 0) * 192 + 160));
    _347._m5 = asfloat(_43.Load(_40.Load(_338 * 4 + 0) * 192 + 164));
    _347._m6 = asfloat(_43.Load(_40.Load(_338 * 4 + 0) * 192 + 168));
    _347._m7 = _43.Load(_40.Load(_338 * 4 + 0) * 192 + 172);
    _347._m8 = asfloat(_43.Load(_40.Load(_338 * 4 + 0) * 192 + 176));
    _347._m9 = _43.Load(_40.Load(_338 * 4 + 0) * 192 + 180);
    _347._m10 = _43.Load(_40.Load(_338 * 4 + 0) * 192 + 184);
    _347._m11 = _43.Load(_40.Load(_338 * 4 + 0) * 192 + 188);
    uint _353 = (_347._m2.y == 4294967295u) ? 0u : _347._m2.y;
    _10 _356;
    _356._m0 = _28.Load4(_40.Load(_342 * 4 + 0) * 64 + 0);
    _356._m1 = asfloat(_28.Load4(_40.Load(_342 * 4 + 0) * 64 + 16));
    _356._m2 = asfloat(_28.Load4(_40.Load(_342 * 4 + 0) * 64 + 32));
    _356._m3 = asfloat(_28.Load4(_40.Load(_342 * 4 + 0) * 64 + 48));
    if (uint(gl_VertexIndex) >= (_356._m0.w * 3u))
    {
        _326._m0 = 0.0f.xxxx;
        _326._m1 = 0.0f.xx;
        _326._m2 = float3(0.0f, 0.0f, 1.0f);
        _326._m3 = float3(1.0f, 0.0f, 0.0f);
        _326._m4 = float3(0.0f, 1.0f, 0.0f);
        _326._m5 = _353;
        _326._m6 = _40.Load(_342 * 4 + 0);
        _326._m7 = 0u;
        _326._m8 = _40.Load(_338 * 4 + 0);
        _326._m9 = _326._m0;
        _326._m10 = _326._m0;
        _326._m11 = float3(0.0f, 1.0f, 0.0f);
        gl_Position = _326._m0;
        gl_Position.y = -gl_Position.y;
        _289 = _326._m1;
        _291 = _326._m2;
        _293 = _326._m3;
        _294 = _326._m4;
        _295 = _326._m5;
        _297 = _326._m6;
        _298 = _326._m7;
        _299 = _326._m8;
        _300 = _326._m9;
        _301 = _326._m10;
        _302 = _326._m11;
        _303 = _326._m12;
        return;
    }
    uint _400 = _356._m0.y + uint(gl_VertexIndex);
    uint _410 = _356._m0.x + ((_34.Load(_266(_400, 4u) * 4 + 0) >> (_274(_400, 4u) * 8u)) & 255u);
    _18 _426 = _60(_31.Load(_410 * 4 + 0));
    float3 _429 = _179(_426._m1, _426._m0);
    float4 _445 = mul(float4(float3(asfloat(_37.Load((_31.Load(_410 * 4 + 0) * 3u) * 4 + 0)), asfloat(_37.Load(((_31.Load(_410 * 4 + 0) * 3u) + 1u) * 4 + 0)), asfloat(_37.Load(((_31.Load(_410 * 4 + 0) * 3u) + 2u) * 4 + 0))), 1.0f), _347._m0);
    _326._m0 = mul(mul(_445, _25_m0._m0), _25_m0._m1);
    _326._m0 = float4(_326._m0.xy + (_25_m0._m13 * _326._m0.w), _326._m0.zw);
    _326._m9 = _326._m0;
    if (_25_m0._m9 != 0u)
    {
        float4 _484 = mul(mul(_445, _25_m0._m7), _25_m0._m8);
        _326._m10 = float4(_484.xy + (_25_m0._m14 * _484.w), _484.zw);
    }
    else
    {
        _326._m10 = _326._m9;
    }
    _326._m12 = _445.xyz;
    _329[0u] = _347._m0[0].xyz;
    _329[1u] = _347._m0[1].xyz;
    _329[2u] = _347._m0[2].xyz;
    _326._m11 = _429;
    _332 = normalize(mul(_429, _329));
    _334 = normalize(mul(_179(_426._m2, _426._m0), _329));
    if (abs(dot(_334, _332)) > 0.999000012874603271484375f)
    {
        bool3 _533 = (abs(_332.y) < 0.999000012874603271484375f).xxx;
        _334 = normalize(cross(float3(_533.x ? float3(1.0f, 0.0f, 0.0f).x : float3(0.0f, 1.0f, 0.0f).x, _533.y ? float3(1.0f, 0.0f, 0.0f).y : float3(0.0f, 1.0f, 0.0f).y, _533.z ? float3(1.0f, 0.0f, 0.0f).z : float3(0.0f, 1.0f, 0.0f).z), _332));
    }
    else
    {
        _334 = normalize(_334 - (_332 * dot(_334, _332)));
    }
    _326._m1 = float2(_426._m3.x, 1.0f - _426._m3.y);
    _326._m2 = _332;
    _326._m3 = _334;
    _326._m4 = cross(_332, _334) * (((_426._m0 & 4278190080u) != 0u) ? (-1.0f) : 1.0f);
    _326._m5 = _353;
    _326._m6 = _40.Load(_342 * 4 + 0);
    _326._m7 = _266(uint(gl_VertexIndex), 3u);
    _326._m8 = _40.Load(_338 * 4 + 0);
    gl_Position = _326._m0;
    gl_Position.y = -gl_Position.y;
    _289 = _326._m1;
    _291 = _326._m2;
    _293 = _326._m3;
    _294 = _326._m4;
    _295 = _326._m5;
    _297 = _326._m6;
    _298 = _326._m7;
    _299 = _326._m8;
    _300 = _326._m9;
    _301 = _326._m10;
    _302 = _326._m11;
    _303 = _326._m12;
}

SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
{
    gl_VertexIndex = int(stage_input.gl_VertexIndex);
    gl_InstanceIndex = int(stage_input.gl_InstanceIndex);
    vert_main();
    SPIRV_Cross_Output stage_output;
    stage_output.gl_Position = gl_Position;
    stage_output._289 = _289;
    stage_output._291 = _291;
    stage_output._293 = _293;
    stage_output._294 = _294;
    stage_output._295 = _295;
    stage_output._297 = _297;
    stage_output._298 = _298;
    stage_output._299 = _299;
    stage_output._300 = _300;
    stage_output._301 = _301;
    stage_output._302 = _302;
    stage_output._303 = _303;
    return stage_output;
}

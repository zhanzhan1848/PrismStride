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

static float4 gl_Position;
static int gl_VertexIndex;
static int gl_InstanceIndex;
static float2 _310;
static float3 _312;
static float3 _314;
static float3 _315;
static uint _316;
static uint _318;
static uint _319;
static uint _320;
static float4 _321;
static float4 _322;
static float3 _323;
static float3 _324;

struct SPIRV_Cross_Input
{
    uint gl_VertexIndex : SV_VertexID;
    uint gl_InstanceIndex : SV_InstanceID;
};

struct SPIRV_Cross_Output
{
    float2 _310 : TEXCOORD0;
    float3 _312 : TEXCOORD1;
    float3 _314 : TEXCOORD2;
    float3 _315 : TEXCOORD3;
    nointerpolation uint _316 : TEXCOORD4;
    nointerpolation uint _318 : TEXCOORD5;
    nointerpolation uint _319 : TEXCOORD6;
    nointerpolation uint _320 : TEXCOORD7;
    float4 _321 : TEXCOORD8;
    float4 _322 : TEXCOORD9;
    float3 _323 : TEXCOORD10;
    float3 _324 : TEXCOORD11;
    float4 gl_Position : SV_Position;
};

uint _287(uint _289, uint _290)
{
    return _289 / ((_290 == 0u) ? 1u : _290);
}

uint _295(uint _296, uint _297)
{
    return _296 % ((_297 == 0u) ? 1u : _297);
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

float3 _225(uint _223, uint _224)
{
    float2 _234 = (float2(float(_223 >> 16u), float(_223 & 65535u)) * 3.05180437862873077392578125e-05f) - 1.0f.xx;
    if (dot(_234, _234) > 1.0f)
    {
        return normalize(float3(_234, 0.0f));
    }
    return _179(_223, _224 >> 1u);
}

void vert_main()
{
    float3x3 _350 = float3x3(0.0f.xxx, 0.0f.xxx, 0.0f.xxx);
    float3 _355 = 0.0f.xxx;
    _21 _347 = _349;
    float3 _353 = 0.0f.xxx;
    uint _359 = (uint(gl_InstanceIndex) * 2u) + 0u;
    uint _363 = (uint(gl_InstanceIndex) * 2u) + 1u;
    _11 _368;
    _368._m0 = asfloat(uint4x4(_43.Load4(_40.Load(_359 * 4 + 0) * 192 + 0), _43.Load4(_40.Load(_359 * 4 + 0) * 192 + 16), _43.Load4(_40.Load(_359 * 4 + 0) * 192 + 32), _43.Load4(_40.Load(_359 * 4 + 0) * 192 + 48)));
    _368._m1 = asfloat(uint4x4(_43.Load4(_40.Load(_359 * 4 + 0) * 192 + 64), _43.Load4(_40.Load(_359 * 4 + 0) * 192 + 80), _43.Load4(_40.Load(_359 * 4 + 0) * 192 + 96), _43.Load4(_40.Load(_359 * 4 + 0) * 192 + 112)));
    _368._m2 = _43.Load4(_40.Load(_359 * 4 + 0) * 192 + 128);
    _368._m3 = _43.Load4(_40.Load(_359 * 4 + 0) * 192 + 144);
    _368._m4 = asfloat(_43.Load(_40.Load(_359 * 4 + 0) * 192 + 160));
    _368._m5 = asfloat(_43.Load(_40.Load(_359 * 4 + 0) * 192 + 164));
    _368._m6 = asfloat(_43.Load(_40.Load(_359 * 4 + 0) * 192 + 168));
    _368._m7 = _43.Load(_40.Load(_359 * 4 + 0) * 192 + 172);
    _368._m8 = asfloat(_43.Load(_40.Load(_359 * 4 + 0) * 192 + 176));
    _368._m9 = _43.Load(_40.Load(_359 * 4 + 0) * 192 + 180);
    _368._m10 = _43.Load(_40.Load(_359 * 4 + 0) * 192 + 184);
    _368._m11 = _43.Load(_40.Load(_359 * 4 + 0) * 192 + 188);
    uint _374 = (_368._m2.y == 4294967295u) ? 0u : _368._m2.y;
    _10 _377;
    _377._m0 = _28.Load4(_40.Load(_363 * 4 + 0) * 64 + 0);
    _377._m1 = asfloat(_28.Load4(_40.Load(_363 * 4 + 0) * 64 + 16));
    _377._m2 = asfloat(_28.Load4(_40.Load(_363 * 4 + 0) * 64 + 32));
    _377._m3 = asfloat(_28.Load4(_40.Load(_363 * 4 + 0) * 64 + 48));
    if (uint(gl_VertexIndex) >= (_377._m0.w * 3u))
    {
        _347._m0 = 0.0f.xxxx;
        _347._m1 = 0.0f.xx;
        _347._m2 = float3(0.0f, 0.0f, 1.0f);
        _347._m3 = float3(1.0f, 0.0f, 0.0f);
        _347._m4 = float3(0.0f, 1.0f, 0.0f);
        _347._m5 = _374;
        _347._m6 = _40.Load(_363 * 4 + 0);
        _347._m7 = 0u;
        _347._m8 = _40.Load(_359 * 4 + 0);
        _347._m9 = _347._m0;
        _347._m10 = _347._m0;
        _347._m11 = float3(0.0f, 1.0f, 0.0f);
        gl_Position = _347._m0;
        gl_Position.y = -gl_Position.y;
        _310 = _347._m1;
        _312 = _347._m2;
        _314 = _347._m3;
        _315 = _347._m4;
        _316 = _347._m5;
        _318 = _347._m6;
        _319 = _347._m7;
        _320 = _347._m8;
        _321 = _347._m9;
        _322 = _347._m10;
        _323 = _347._m11;
        _324 = _347._m12;
        return;
    }
    uint _421 = _377._m0.y + uint(gl_VertexIndex);
    uint _431 = _377._m0.x + ((_34.Load(_287(_421, 4u) * 4 + 0) >> (_295(_421, 4u) * 8u)) & 255u);
    _18 _447 = _60(_31.Load(_431 * 4 + 0));
    float3 _450 = _179(_447._m1, _447._m0);
    float4 _466 = mul(float4(float3(asfloat(_37.Load((_31.Load(_431 * 4 + 0) * 3u) * 4 + 0)), asfloat(_37.Load(((_31.Load(_431 * 4 + 0) * 3u) + 1u) * 4 + 0)), asfloat(_37.Load(((_31.Load(_431 * 4 + 0) * 3u) + 2u) * 4 + 0))), 1.0f), _368._m0);
    _347._m0 = mul(mul(_466, _25_m0._m0), _25_m0._m1);
    _347._m0 = float4(_347._m0.xy + (_25_m0._m13 * _347._m0.w), _347._m0.zw);
    _347._m9 = _347._m0;
    if (_25_m0._m9 != 0u)
    {
        float4 _505 = mul(mul(_466, _25_m0._m7), _25_m0._m8);
        _347._m10 = float4(_505.xy + (_25_m0._m14 * _505.w), _505.zw);
    }
    else
    {
        _347._m10 = _347._m9;
    }
    _347._m12 = _466.xyz;
    _350[0u] = _368._m0[0].xyz;
    _350[1u] = _368._m0[1].xyz;
    _350[2u] = _368._m0[2].xyz;
    _347._m11 = _450;
    _353 = normalize(mul(_450, _350));
    _355 = normalize(mul(_225(_447._m2, _447._m0), _350));
    if (abs(dot(_355, _353)) > 0.999000012874603271484375f)
    {
        bool3 _554 = (abs(_353.y) < 0.999000012874603271484375f).xxx;
        _355 = normalize(cross(float3(_554.x ? float3(1.0f, 0.0f, 0.0f).x : float3(0.0f, 1.0f, 0.0f).x, _554.y ? float3(1.0f, 0.0f, 0.0f).y : float3(0.0f, 1.0f, 0.0f).y, _554.z ? float3(1.0f, 0.0f, 0.0f).z : float3(0.0f, 1.0f, 0.0f).z), _353));
    }
    else
    {
        _355 = normalize(_355 - (_353 * dot(_355, _353)));
    }
    _347._m1 = float2(_447._m3.x, 1.0f - _447._m3.y);
    _347._m2 = _353;
    _347._m3 = _355;
    _347._m4 = cross(_353, _355) * (((_447._m0 & 16777216u) != 0u) ? (-1.0f) : 1.0f);
    _347._m5 = _374;
    _347._m6 = _40.Load(_363 * 4 + 0);
    _347._m7 = _287(uint(gl_VertexIndex), 3u);
    _347._m8 = _40.Load(_359 * 4 + 0);
    gl_Position = _347._m0;
    gl_Position.y = -gl_Position.y;
    _310 = _347._m1;
    _312 = _347._m2;
    _314 = _347._m3;
    _315 = _347._m4;
    _316 = _347._m5;
    _318 = _347._m6;
    _319 = _347._m7;
    _320 = _347._m8;
    _321 = _347._m9;
    _322 = _347._m10;
    _323 = _347._m11;
    _324 = _347._m12;
}

SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
{
    gl_VertexIndex = int(stage_input.gl_VertexIndex);
    gl_InstanceIndex = int(stage_input.gl_InstanceIndex);
    vert_main();
    SPIRV_Cross_Output stage_output;
    stage_output.gl_Position = gl_Position;
    stage_output._310 = _310;
    stage_output._312 = _312;
    stage_output._314 = _314;
    stage_output._315 = _315;
    stage_output._316 = _316;
    stage_output._318 = _318;
    stage_output._319 = _319;
    stage_output._320 = _320;
    stage_output._321 = _321;
    stage_output._322 = _322;
    stage_output._323 = _323;
    stage_output._324 = _324;
    return stage_output;
}

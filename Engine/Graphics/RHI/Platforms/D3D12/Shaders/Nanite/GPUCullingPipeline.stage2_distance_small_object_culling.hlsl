struct _8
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

struct _9
{
    uint4 _m0;
    float4 _m1;
    float4 _m2;
    float4 _m3;
};

struct _10
{
    uint _m0;
    uint _m1;
    uint _m2;
    uint _m3;
};

struct _11
{
    uint _m0;
    uint _m1;
    uint _m2;
    uint _m3;
};

struct _13
{
    row_major float4x4 _m0;
    row_major float4x4 _m1;
    row_major float4x4 _m2;
    float4 _m3;
    float _m4;
    float _m5;
    uint _m6;
    uint _m7;
    uint _m8;
    uint _m9;
    float _m10;
    float _m11;
    uint _m12;
    uint _m13;
    uint _m14;
    uint _m15;
    uint _m16;
    uint _m17;
    uint _m18;
    float _m19;
    uint _m20;
    uint _m21;
    uint _m22;
    uint _m23;
    float _m24;
    float _m25;
    uint2 _m26;
};

struct _14
{
    uint _m0;
    uint _m1;
    uint _m2;
    uint _m3;
    uint _m4;
    float _m5;
    float _m6;
    float _m7;
    float _m8;
    uint _m9;
    uint _m10;
    uint _m11;
};

struct _25
{
    uint _m0;
    uint _m1;
    uint _m2;
    uint _m3;
};

static const float4 _119[6] = { 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx };
static const _25 _265 = { 0u, 0u, 0u, 0u };
static const _25 _923 = { 0u, 0u, 0u, 0u };
static const _25 _1017 = { 0u, 0u, 0u, 0u };
static const _25 _1019 = { 0u, 0u, 0u, 0u };
static const _25 _1024 = { 0u, 0u, 0u, 0u };
static const _25 _1123 = { 0u, 0u, 0u, 0u };
static const _25 _1173 = { 0u, 0u, 0u, 0u };
static const _25 _1177 = { 0u, 0u, 0u, 0u };
static const uint _2963[5] = { 24u, 48u, 96u, 192u, 384u };

ByteAddressBuffer _39 : register(t0, space0);
RWByteAddressBuffer _42 : register(u1, space0);
cbuffer _46_45 : register(b2, space0)
{
    _13 _45_m0 : packoffset(c0);
};

ByteAddressBuffer _48 : register(t3, space0);
RWByteAddressBuffer _51 : register(u4, space0);
RWByteAddressBuffer _54 : register(u5, space0);
RWByteAddressBuffer _57 : register(u6, space0);
RWByteAddressBuffer _60 : register(u7, space0);
RWByteAddressBuffer _65 : register(u9, space0);
ByteAddressBuffer _68 : register(t11, space0);
Texture2D<float4> _63 : register(t8, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

_25 _259(uint _258)
{
    _25 _263 = _265;
    uint _267 = _258 * 4u;
    _263._m0 = _42.Load((_267 + 0u) * 4 + 0);
    _263._m1 = _42.Load((_267 + 1u) * 4 + 0);
    _263._m2 = _42.Load((_267 + 2u) * 4 + 0);
    _263._m3 = _42.Load((_267 + 3u) * 4 + 0);
    return _263;
}

void _288(uint _286, _25 _287)
{
    uint _292 = _286 * 4u;
    _42.Store((_292 + 0u) * 4 + 0, _287._m0);
    _42.Store((_292 + 1u) * 4 + 0, _287._m1);
    _42.Store((_292 + 2u) * 4 + 0, _287._m2);
    _42.Store((_292 + 3u) * 4 + 0, _287._m3);
}

void comp_main()
{
    bool _1120 = false;
    _25 _1122 = _1123;
    if (!(gl_GlobalInvocationID.x >= _45_m0._m13))
    {
        _1120 = gl_GlobalInvocationID.x >= 100000u;
    }
    else
    {
        _1120 = true;
    }
    if (_1120)
    {
        return;
    }
    _25 _1137 = _259(gl_GlobalInvocationID.x);
    if (_1137._m0 == 0u)
    {
        return;
    }
    _8 _1143;
    _1143._m0 = asfloat(uint4x4(_39.Load4(gl_GlobalInvocationID.x * 192 + 0), _39.Load4(gl_GlobalInvocationID.x * 192 + 16), _39.Load4(gl_GlobalInvocationID.x * 192 + 32), _39.Load4(gl_GlobalInvocationID.x * 192 + 48)));
    _1143._m1 = asfloat(uint4x4(_39.Load4(gl_GlobalInvocationID.x * 192 + 64), _39.Load4(gl_GlobalInvocationID.x * 192 + 80), _39.Load4(gl_GlobalInvocationID.x * 192 + 96), _39.Load4(gl_GlobalInvocationID.x * 192 + 112)));
    _1143._m2 = _39.Load4(gl_GlobalInvocationID.x * 192 + 128);
    _1143._m3 = _39.Load4(gl_GlobalInvocationID.x * 192 + 144);
    _1143._m4 = asfloat(_39.Load(gl_GlobalInvocationID.x * 192 + 160));
    _1143._m5 = asfloat(_39.Load(gl_GlobalInvocationID.x * 192 + 164));
    _1143._m6 = asfloat(_39.Load(gl_GlobalInvocationID.x * 192 + 168));
    _1143._m7 = _39.Load(gl_GlobalInvocationID.x * 192 + 172);
    _1143._m8 = asfloat(_39.Load(gl_GlobalInvocationID.x * 192 + 176));
    _1143._m9 = _39.Load(gl_GlobalInvocationID.x * 192 + 180);
    _1143._m10 = _39.Load(gl_GlobalInvocationID.x * 192 + 184);
    _1143._m11 = _39.Load(gl_GlobalInvocationID.x * 192 + 188);
    _1122 = _1137;
    _1122._m3 = uint(clamp(max(0.0f, mul(float4(_1143._m4, _1143._m5, _1143._m6, 1.0f), _45_m0._m0).z * _45_m0._m19) * 10.0f, 0.0f, 4294967040.0f));
    _288(gl_GlobalInvocationID.x, _1122);
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

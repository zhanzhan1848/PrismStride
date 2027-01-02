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

void _288(uint _286, _25 _287)
{
    uint _292 = _286 * 4u;
    _42.Store((_292 + 0u) * 4 + 0, _287._m0);
    _42.Store((_292 + 1u) * 4 + 0, _287._m1);
    _42.Store((_292 + 2u) * 4 + 0, _287._m2);
    _42.Store((_292 + 3u) * 4 + 0, _287._m3);
}

float4 _85(float4 _84)
{
    float _104 = sqrt(((_84.xyz.x * _84.xyz.x) + (_84.xyz.y * _84.xyz.y)) + (_84.xyz.z * _84.xyz.z));
    if (_104 > 9.9999999747524270787835121154785e-07f)
    {
        return float4(_84.xyz / _104.xxx, _84.w / _104);
    }
    return float4(0.0f, 0.0f, 0.0f, 1.0f);
}

void _115(out float4 spvReturnValue[6], float4x4 _114)
{
    float4 _117[6] = _119;
    float4 _129 = float4(_114[0].x, _114[1].x, _114[2].x, _114[3].x);
    float4 _138 = float4(_114[0].y, _114[1].y, _114[2].y, _114[3].y);
    float4 _147 = float4(_114[0].z, _114[1].z, _114[2].z, _114[3].z);
    float4 _156 = float4(_114[0].w, _114[1].w, _114[2].w, _114[3].w);
    _117[0u] = _85(_156 + _129);
    _117[1u] = _85(_156 - _129);
    _117[2u] = _85(_156 + _138);
    _117[3u] = _85(_156 - _138);
    _117[4u] = _85(_147);
    _117[5u] = _85(_156 - _147);
    spvReturnValue = _117;
}

bool _181(float3 _178, float _179, float4 _180[6])
{
    uint _186 = 0u;
    uint2 _198 = uint2(4294967295u, 4294967295u);
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _198.x, uint2(0u, 0u).y == _198.y)))
        {
            break;
        }
        _198 -= uint2(uint(_198.y == 0u), 1u);
        if (!(_186 < 6u))
        {
            break;
        }
        float4 _216[6] = _180;
        if (dot(_216[_186].xyz, _216[_186].xyz) > 0.25f)
        {
            if ((dot(_216[_186].xyz, _178) + _216[_186].w) < (-_179))
            {
                return false;
            }
        }
        _186++;
        continue;
    }
    return true;
}

void comp_main()
{
    bool _1021 = false;
    _25 _1016 = _1017;
    bool _1020 = false;
    bool _1014 = false;
    _25 _1023 = _1024;
    _25 _1018 = _1019;
    if (!(gl_GlobalInvocationID.x >= _45_m0._m13))
    {
        _1014 = gl_GlobalInvocationID.x >= 100000u;
    }
    else
    {
        _1014 = true;
    }
    if (_1014)
    {
        return;
    }
    _8 _1039;
    _1039._m0 = asfloat(uint4x4(_39.Load4(gl_GlobalInvocationID.x * 192 + 0), _39.Load4(gl_GlobalInvocationID.x * 192 + 16), _39.Load4(gl_GlobalInvocationID.x * 192 + 32), _39.Load4(gl_GlobalInvocationID.x * 192 + 48)));
    _1039._m1 = asfloat(uint4x4(_39.Load4(gl_GlobalInvocationID.x * 192 + 64), _39.Load4(gl_GlobalInvocationID.x * 192 + 80), _39.Load4(gl_GlobalInvocationID.x * 192 + 96), _39.Load4(gl_GlobalInvocationID.x * 192 + 112)));
    _1039._m2 = _39.Load4(gl_GlobalInvocationID.x * 192 + 128);
    _1039._m3 = _39.Load4(gl_GlobalInvocationID.x * 192 + 144);
    _1039._m4 = asfloat(_39.Load(gl_GlobalInvocationID.x * 192 + 160));
    _1039._m5 = asfloat(_39.Load(gl_GlobalInvocationID.x * 192 + 164));
    _1039._m6 = asfloat(_39.Load(gl_GlobalInvocationID.x * 192 + 168));
    _1039._m7 = _39.Load(gl_GlobalInvocationID.x * 192 + 172);
    _1039._m8 = asfloat(_39.Load(gl_GlobalInvocationID.x * 192 + 176));
    _1039._m9 = _39.Load(gl_GlobalInvocationID.x * 192 + 180);
    _1039._m10 = _39.Load(gl_GlobalInvocationID.x * 192 + 184);
    _1039._m11 = _39.Load(gl_GlobalInvocationID.x * 192 + 188);
    float3 _1043 = float3(_1039._m4, _1039._m5, _1039._m6);
    float _1052 = mul(float4(_1043, 1.0f), _45_m0._m0).z * _45_m0._m19;
    if ((_1052 + _1039._m8) < 0.0f)
    {
        _1016._m0 = 0u;
        _1016._m1 = gl_GlobalInvocationID.x;
        _1016._m2 = 0u;
        _1016._m3 = 0u;
        _288(gl_GlobalInvocationID.x, _1016);
        return;
    }
    if (_1052 > (_45_m0._m5 + _1039._m8))
    {
        _1018._m0 = 0u;
        _1018._m1 = gl_GlobalInvocationID.x;
        _1018._m2 = 0u;
        _1018._m3 = 0u;
        _288(gl_GlobalInvocationID.x, _1018);
        return;
    }
    if (_45_m0._m15 == 0u)
    {
        _1021 = (_45_m0._m20 & 1u) != 0u;
    }
    else
    {
        _1021 = false;
    }
    if (_1021)
    {
        float4 _1090[6];
        _115(_1090, _45_m0._m2);
        if (!_181(_1043, _1039._m8, _1090))
        {
            _1020 = true;
        }
    }
    _1023._m1 = gl_GlobalInvocationID.x;
    _1023._m2 = 0u;
    if (_1020)
    {
        _1023._m0 = 0u;
        _1023._m3 = 0u;
    }
    else
    {
        _1023._m0 = 1u;
        _1023._m3 = uint(clamp(max(0.0f, _1052) * 100.0f, 0.0f, 4294967040.0f));
    }
    _288(gl_GlobalInvocationID.x, _1023);
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

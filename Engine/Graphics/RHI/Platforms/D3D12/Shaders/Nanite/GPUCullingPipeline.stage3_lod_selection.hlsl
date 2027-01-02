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
    float _m18;
    uint _m19;
    uint _m20;
    float _m21;
    float _m22;
};

struct _12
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

struct _21
{
    uint _m0;
    uint _m1;
    uint _m2;
    uint _m3;
};

static const float4 _95[6] = { 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx };
static const _21 _134 = { 0u, 0u, 0u, 0u };
static const _21 _357 = { 0u, 0u, 0u, 0u };
static const _21 _432 = { 0u, 0u, 0u, 0u };
static const _21 _434 = { 0u, 0u, 0u, 0u };
static const _21 _436 = { 0u, 0u, 0u, 0u };
static const _21 _518 = { 0u, 0u, 0u, 0u };
static const _21 _568 = { 0u, 0u, 0u, 0u };
static const _21 _572 = { 0u, 0u, 0u, 0u };

ByteAddressBuffer _30 : register(t0, space0);
RWByteAddressBuffer _33 : register(u1, space0);
cbuffer _37_36 : register(b2, space0)
{
    _11 _36_m0 : packoffset(c0);
};

ByteAddressBuffer _39 : register(t3, space0);
RWByteAddressBuffer _42 : register(u4, space0);
RWByteAddressBuffer _45 : register(u5, space0);
RWByteAddressBuffer _48 : register(u6, space0);
RWByteAddressBuffer _51 : register(u7, space0);
RWByteAddressBuffer _56 : register(u9, space0);
ByteAddressBuffer _59 : register(t11, space0);
Texture2D<float4> _54 : register(t8, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

_21 _128(uint _127)
{
    _21 _132 = _134;
    uint _136 = _127 * 4u;
    _132._m0 = _33.Load((_136 + 0u) * 4 + 0);
    _132._m1 = _33.Load((_136 + 1u) * 4 + 0);
    _132._m2 = _33.Load((_136 + 2u) * 4 + 0);
    _132._m3 = _33.Load((_136 + 3u) * 4 + 0);
    return _132;
}

void _159(uint _157, _21 _158)
{
    uint _163 = _157 * 4u;
    _33.Store((_163 + 0u) * 4 + 0, _158._m0);
    _33.Store((_163 + 1u) * 4 + 0, _158._m1);
    _33.Store((_163 + 2u) * 4 + 0, _158._m2);
    _33.Store((_163 + 3u) * 4 + 0, _158._m3);
}

uint _181(float _177, float _178, float _179, uint _180)
{
    float _184 = 0.0f;
    uint _187 = 0u;
    uint2 _199 = uint2(4294967295u, 4294967295u);
    _184 = _179;
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _199.x, uint2(0u, 0u).y == _199.y)))
        {
            break;
        }
        _199 -= uint2(uint(_199.y == 0u), 1u);
        if (!(_187 < (_180 - 1u)))
        {
            break;
        }
        if (_178 < _184)
        {
            return _187;
        }
        _184 *= 2.0f;
        _187++;
        continue;
    }
    return _180 - 1u;
}

void comp_main()
{
    _21 _567 = _568;
    _21 _571 = _572;
    bool _565 = false;
    uint _569 = 0u;
    if (!(gl_GlobalInvocationID.x >= _36_m0._m13))
    {
        _565 = gl_GlobalInvocationID.x >= 100000u;
    }
    else
    {
        _565 = true;
    }
    if (_565)
    {
        return;
    }
    if (_36_m0._m8 == 0u)
    {
        _567 = _128(gl_GlobalInvocationID.x);
        _567._m2 = 0u;
        _159(gl_GlobalInvocationID.x, _567);
        return;
    }
    _21 _595 = _128(gl_GlobalInvocationID.x);
    if (_595._m0 == 0u)
    {
        return;
    }
    _8 _601;
    _601._m0 = asfloat(uint4x4(_30.Load4(gl_GlobalInvocationID.x * 192 + 0), _30.Load4(gl_GlobalInvocationID.x * 192 + 16), _30.Load4(gl_GlobalInvocationID.x * 192 + 32), _30.Load4(gl_GlobalInvocationID.x * 192 + 48)));
    _601._m1 = asfloat(uint4x4(_30.Load4(gl_GlobalInvocationID.x * 192 + 64), _30.Load4(gl_GlobalInvocationID.x * 192 + 80), _30.Load4(gl_GlobalInvocationID.x * 192 + 96), _30.Load4(gl_GlobalInvocationID.x * 192 + 112)));
    _601._m2 = _30.Load4(gl_GlobalInvocationID.x * 192 + 128);
    _601._m3 = _30.Load4(gl_GlobalInvocationID.x * 192 + 144);
    _601._m4 = asfloat(_30.Load(gl_GlobalInvocationID.x * 192 + 160));
    _601._m5 = asfloat(_30.Load(gl_GlobalInvocationID.x * 192 + 164));
    _601._m6 = asfloat(_30.Load(gl_GlobalInvocationID.x * 192 + 168));
    _601._m7 = _30.Load(gl_GlobalInvocationID.x * 192 + 172);
    _601._m8 = asfloat(_30.Load(gl_GlobalInvocationID.x * 192 + 176));
    _601._m9 = _30.Load(gl_GlobalInvocationID.x * 192 + 180);
    _601._m10 = _30.Load(gl_GlobalInvocationID.x * 192 + 184);
    _601._m11 = _30.Load(gl_GlobalInvocationID.x * 192 + 188);
    float _611 = length(float3(_601._m4, _601._m5, _601._m6) - _36_m0._m3.xyz);
    _569 = _181(_611, 100.0f / max(_611, 0.001000000047497451305389404296875f), _36_m0._m11, _36_m0._m12);
    if (_569 >= _36_m0._m12)
    {
        _569 = _36_m0._m12 - 1u;
    }
    _571 = _595;
    _571._m2 = _569;
    _159(gl_GlobalInvocationID.x, _571);
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

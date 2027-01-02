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

void _159(uint _157, _21 _158)
{
    uint _163 = _157 * 4u;
    _33.Store((_163 + 0u) * 4 + 0, _158._m0);
    _33.Store((_163 + 1u) * 4 + 0, _158._m1);
    _33.Store((_163 + 2u) * 4 + 0, _158._m2);
    _33.Store((_163 + 3u) * 4 + 0, _158._m3);
}

void comp_main()
{
    _21 _431 = _432;
    _21 _435 = _436;
    bool _429 = false;
    _21 _433 = _434;
    if (!(gl_GlobalInvocationID.x >= _36_m0._m13))
    {
        _429 = gl_GlobalInvocationID.x >= 100000u;
    }
    else
    {
        _429 = true;
    }
    if (_429)
    {
        return;
    }
    _8 _452;
    _452._m0 = asfloat(uint4x4(_30.Load4(gl_GlobalInvocationID.x * 192 + 0), _30.Load4(gl_GlobalInvocationID.x * 192 + 16), _30.Load4(gl_GlobalInvocationID.x * 192 + 32), _30.Load4(gl_GlobalInvocationID.x * 192 + 48)));
    _452._m1 = asfloat(uint4x4(_30.Load4(gl_GlobalInvocationID.x * 192 + 64), _30.Load4(gl_GlobalInvocationID.x * 192 + 80), _30.Load4(gl_GlobalInvocationID.x * 192 + 96), _30.Load4(gl_GlobalInvocationID.x * 192 + 112)));
    _452._m2 = _30.Load4(gl_GlobalInvocationID.x * 192 + 128);
    _452._m3 = _30.Load4(gl_GlobalInvocationID.x * 192 + 144);
    _452._m4 = asfloat(_30.Load(gl_GlobalInvocationID.x * 192 + 160));
    _452._m5 = asfloat(_30.Load(gl_GlobalInvocationID.x * 192 + 164));
    _452._m6 = asfloat(_30.Load(gl_GlobalInvocationID.x * 192 + 168));
    _452._m7 = _30.Load(gl_GlobalInvocationID.x * 192 + 172);
    _452._m8 = asfloat(_30.Load(gl_GlobalInvocationID.x * 192 + 176));
    _452._m9 = _30.Load(gl_GlobalInvocationID.x * 192 + 180);
    _452._m10 = _30.Load(gl_GlobalInvocationID.x * 192 + 184);
    _452._m11 = _30.Load(gl_GlobalInvocationID.x * 192 + 188);
    float _468 = mul(float4(float3(_452._m4, _452._m5, _452._m6), 1.0f), _36_m0._m0).z * _36_m0._m18;
    if ((_468 + _452._m8) < 0.0f)
    {
        _431._m0 = 0u;
        _431._m1 = gl_GlobalInvocationID.x;
        _431._m2 = 0u;
        _431._m3 = 0u;
        _159(gl_GlobalInvocationID.x, _431);
        return;
    }
    if (_468 > (_36_m0._m5 + _452._m8))
    {
        _433._m0 = 0u;
        _433._m1 = gl_GlobalInvocationID.x;
        _433._m2 = 0u;
        _433._m3 = 0u;
        _159(gl_GlobalInvocationID.x, _433);
        return;
    }
    _435._m1 = gl_GlobalInvocationID.x;
    _435._m2 = 0u;
    if (false)
    {
        _435._m0 = 0u;
        _435._m3 = 0u;
    }
    else
    {
        _435._m0 = 1u;
        _435._m3 = uint(clamp(max(0.0f, _468) * 100.0f, 0.0f, 4294967040.0f));
    }
    _159(gl_GlobalInvocationID.x, _435);
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

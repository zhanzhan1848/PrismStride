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
    uint _164 = _163 + 0u;
    _33.Store(_164 * 4 + 0, _158._m0);
    uint _167 = _163 + 1u;
    _33.Store(_167 * 4 + 0, _158._m1);
    uint _170 = _163 + 2u;
    _33.Store(_170 * 4 + 0, _158._m2);
    uint _173 = _163 + 3u;
    _33.Store(_173 * 4 + 0, _158._m3);
}

void comp_main()
{
    bool _354 = false;
    _21 _356 = _357;
    uint _359 = gl_GlobalInvocationID.x;
    bool _360 = _359 == 0u;
    if (_360)
    {
        uint _1715;
        _45.InterlockedExchange(0, 0u, _1715);
        uint _1716;
        _56.InterlockedExchange(0, 0u, _1716);
    }
    uint _366 = _36_m0._m13;
    bool _367 = _359 < _366;
    if (_367)
    {
        bool _371 = _359 < 100000u;
        _354 = _371;
    }
    else
    {
        _354 = false;
    }
    if (_354)
    {
        _356._m0 = 0u;
        _356._m1 = 0u;
        _356._m2 = 0u;
        _356._m3 = 0u;
        _159(_359, _356);
    }
    uint _383 = _36_m0._m14;
    bool _384 = _359 < _383;
    if (_384)
    {
        uint _387 = _359 * 12u;
        uint _388 = _387 + 0u;
        _42.Store(_388 * 4 + 0, 0u);
        uint _390 = _387 + 1u;
        _42.Store(_390 * 4 + 0, 4294967295u);
        uint _392 = _387 + 2u;
        _42.Store(_392 * 4 + 0, 0u);
        uint _394 = _387 + 3u;
        _42.Store(_394 * 4 + 0, 0u);
        uint _396 = _387 + 4u;
        _42.Store(_396 * 4 + 0, 4294967295u);
        uint _400 = _36_m0._m20;
        uint _401 = _400 >> 2u;
        bool _402 = _401 != 0u;
        if (_402)
        {
            uint _405 = _387 + 11u;
            _42.Store(_405 * 4 + 0, 0u);
        }
    }
    uint _408 = _36_m0._m14;
    bool _409 = _359 < _408;
    if (_409)
    {
        uint _413 = 2u * _359;
        _48.Store(_413 * 4 + 0, 0u);
        uint _415 = 2u * _359;
        uint _416 = _415 + 1u;
        _48.Store(_416 * 4 + 0, 0u);
        return;
    }
    else
    {
        return;
    }
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

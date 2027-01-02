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

void _74(uint _72, uint _73)
{
    uint _3189;
    _54.InterlockedExchange(_72 * 4 + 0, _73, _3189);
}

void _288(uint _286, _25 _287)
{
    uint _292 = _286 * 4u;
    uint _293 = _292 + 0u;
    _42.Store(_293 * 4 + 0, _287._m0);
    uint _296 = _292 + 1u;
    _42.Store(_296 * 4 + 0, _287._m1);
    uint _299 = _292 + 2u;
    _42.Store(_299 * 4 + 0, _287._m2);
    uint _302 = _292 + 3u;
    _42.Store(_302 * 4 + 0, _287._m3);
}

void comp_main()
{
    uint _919 = 1u;
    bool _920 = false;
    _25 _922 = _923;
    uint2 _941 = uint2(4294967295u, 4294967295u);
    uint _925 = gl_GlobalInvocationID.x;
    bool _926 = _925 == 0u;
    if (_926)
    {
        _74(0u, 0u);
        uint _3190;
        _65.InterlockedExchange(0, 0u, _3190);
        uint _932 = _45_m0._m20;
        uint _933 = _932 & 2u;
        bool _934 = _933 != 0u;
        if (_934)
        {
            for (;;)
            {
                bool2 _944 = bool2(uint2(0u, 0u).x == _941.x, uint2(0u, 0u).y == _941.y);
                bool _945 = all(_944);
                if (_945)
                {
                    break;
                }
                uint _947 = _941.y;
                bool _948 = _947 == 0u;
                uint _949 = uint(_948);
                uint2 _950 = uint2(_949, 1u);
                uint2 _951 = _941 - _950;
                _941 = _951;
                bool _953 = _919 < 12u;
                if (!_953)
                {
                    break;
                }
                _74(_919, 0u);
                uint _961 = _919 + 1u;
                _919 = _961;
                continue;
            }
        }
    }
    uint _963 = _45_m0._m13;
    bool _964 = _925 < _963;
    if (_964)
    {
        bool _968 = _925 < 100000u;
        _920 = _968;
    }
    else
    {
        _920 = false;
    }
    if (_920)
    {
        _922._m0 = 0u;
        _922._m1 = 0u;
        _922._m2 = 0u;
        _922._m3 = 0u;
        _288(_925, _922);
    }
    uint _979 = _45_m0._m14;
    bool _980 = _925 < _979;
    if (_980)
    {
        uint _983 = _925 * 12u;
        uint _984 = _983 + 0u;
        _51.Store(_984 * 4 + 0, 0u);
        uint _986 = _983 + 1u;
        _51.Store(_986 * 4 + 0, 4294967295u);
        uint _988 = _983 + 2u;
        _51.Store(_988 * 4 + 0, 0u);
        uint _990 = _983 + 3u;
        _51.Store(_990 * 4 + 0, 0u);
        uint _992 = _983 + 4u;
        _51.Store(_992 * 4 + 0, 4294967295u);
    }
    uint _995 = _45_m0._m14;
    bool _996 = _925 < _995;
    if (_996)
    {
        uint _1000 = _925 * 2u;
        uint _1001 = _1000 + 0u;
        _57.Store(_1001 * 4 + 0, 0u);
        uint _1003 = _925 * 2u;
        uint _1004 = _1003 + 1u;
        _57.Store(_1004 * 4 + 0, 0u);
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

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

uint _471(uint _472, uint _473)
{
    bool _475 = _473 == 0u;
    uint _476 = _475 ? 1u : _473;
    uint _477 = _472 / _476;
    return _477;
}

void _74(uint _72, uint _73)
{
    uint _3189;
    _54.InterlockedExchange(_72 * 4 + 0, _73, _3189);
}

void comp_main()
{
    uint _2973 = 0u;
    uint _2968 = 0u;
    uint _2974 = 0u;
    uint _2966 = 0u;
    uint _2967 = 0u;
    uint2 _2997 = uint2(4294967295u, 4294967295u);
    uint2 _3019 = uint2(4294967295u, 4294967295u);
    uint2 _3094 = uint2(4294967295u, 4294967295u);
    uint _2977 = gl_GlobalInvocationID.x;
    bool _2978 = _2977 != 0u;
    if (_2978)
    {
        return;
    }
    uint _2982 = _45_m0._m20;
    uint _2983 = _2982 & 8u;
    bool _2984 = _2983 != 0u;
    if (_2984)
    {
        uint _2988 = _45_m0._m14;
        uint _2989 = _2988 + 63u;
        uint _2990 = _471(_2989, 64u);
        uint _2991 = max(1u, _2990);
        uint _2992 = min(256u, _2991);
        for (;;)
        {
            bool2 _3000 = bool2(uint2(0u, 0u).x == _2997.x, uint2(0u, 0u).y == _2997.y);
            bool _3001 = all(_3000);
            if (_3001)
            {
                break;
            }
            uint _3003 = _2997.y;
            bool _3004 = _3003 == 0u;
            uint _3005 = uint(_3004);
            uint2 _3006 = uint2(_3005, 1u);
            uint2 _3007 = _2997 - _3006;
            _2997 = _3007;
            bool _3009 = _2967 < 5u;
            if (!_3009)
            {
                break;
            }
            _2968 = 0u;
            uint _2970 = 0u;
            for (;;)
            {
                bool2 _3022 = bool2(uint2(0u, 0u).x == _3019.x, uint2(0u, 0u).y == _3019.y);
                bool _3023 = all(_3022);
                if (_3023)
                {
                    break;
                }
                uint _3025 = _3019.y;
                bool _3026 = _3025 == 0u;
                uint _3027 = uint(_3026);
                uint2 _3028 = uint2(_3027, 1u);
                uint2 _3029 = _3019 - _3028;
                _3019 = _3029;
                bool _3031 = _2970 < _2992;
                if (!_3031)
                {
                    break;
                }
                uint _3037 = _2970 * 5u;
                uint _3038 = 16u + _3037;
                uint _3040 = _3038 + _2967;
                uint _3042;
                _54.InterlockedAdd(_3040 * 4 + 0, 0, _3042);
                uint _3044 = _2966 + _2968;
                _74(_3040, _3044);
                uint _3047 = _2968 + _3042;
                _2968 = _3047;
                uint _3049 = _2970 + 1u;
                _2970 = _3049;
                continue;
            }
            uint _3051 = _45_m0._m14;
            uint _3052 = min(_2966, _3051);
            uint _3055 = _45_m0._m14;
            uint _3056 = _3055 - _3052;
            uint _3057 = min(_2968, _3056);
            uint _3059 = 1u + _2967;
            _74(_3059, _3057);
            uint _3062 = 6u + _2967;
            _74(_3062, _3052);
            uint _3065 = _2967 * 4u;
            uint _3066 = _3065 + 0u;
            uint _3069 = _2963[_2967];
            _60.Store(_3066 * 4 + 0, _3069);
            uint _3071 = _3065 + 1u;
            _60.Store(_3071 * 4 + 0, _3057);
            uint _3073 = _3065 + 2u;
            _60.Store(_3073 * 4 + 0, 0u);
            uint _3075 = _3065 + 3u;
            _60.Store(_3075 * 4 + 0, _3052);
            uint _3078 = _2966 + _3057;
            _2966 = _3078;
            uint _3080 = _2967 + 1u;
            _2967 = _3080;
            continue;
        }
        _74(0u, _2966);
        _74(11u, 1u);
        return;
    }
    uint _3085 = _45_m0._m20;
    uint _3086 = _3085 & 2u;
    bool _3087 = _3086 != 0u;
    if (_3087)
    {
        for (;;)
        {
            bool2 _3097 = bool2(uint2(0u, 0u).x == _3094.x, uint2(0u, 0u).y == _3094.y);
            bool _3098 = all(_3097);
            if (_3098)
            {
                break;
            }
            uint _3100 = _3094.y;
            bool _3101 = _3100 == 0u;
            uint _3102 = uint(_3101);
            uint2 _3103 = uint2(_3102, 1u);
            uint2 _3104 = _3094 - _3103;
            _3094 = _3104;
            bool _3106 = _2973 < 5u;
            if (!_3106)
            {
                break;
            }
            uint _3112 = 6u + _2973;
            uint _3114;
            _54.InterlockedAdd(_3112 * 4 + 0, 0, _3114);
            uint _3116 = _45_m0._m14;
            uint _3117 = min(_3114, _3116);
            uint _3119 = 1u + _2973;
            uint _3121;
            _54.InterlockedAdd(_3119 * 4 + 0, 0, _3121);
            uint _3123 = _45_m0._m14;
            uint _3124 = _3123 - _3117;
            uint _3125 = min(_3121, _3124);
            uint _3127 = _2973 * 4u;
            uint _3128 = _3127 + 0u;
            uint _3131 = _2963[_2973];
            _60.Store(_3128 * 4 + 0, _3131);
            uint _3133 = _3127 + 1u;
            _60.Store(_3133 * 4 + 0, _3125);
            uint _3135 = _3127 + 2u;
            _60.Store(_3135 * 4 + 0, 0u);
            uint _3137 = _3127 + 3u;
            _60.Store(_3137 * 4 + 0, _3117);
            uint _3140 = _2973 + 1u;
            _2973 = _3140;
            continue;
        }
        return;
    }
    uint _3142;
    _54.InterlockedAdd(0, 0, _3142);
    _2974 = _3142;
    uint _3145 = _45_m0._m14;
    bool _3146 = _2974 > _3145;
    if (_3146)
    {
        uint _3150 = _45_m0._m14;
        _2974 = _3150;
    }
    _60.Store(0, 384u);
    _60.Store(4, _2974);
    _60.Store(8, 0u);
    _60.Store(12, 0u);
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

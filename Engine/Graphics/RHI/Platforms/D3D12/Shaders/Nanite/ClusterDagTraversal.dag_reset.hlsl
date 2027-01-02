struct _7
{
    row_major float4x4 _m0;
    row_major float4x4 _m1;
    row_major float4x4 _m2;
    float4 _m3;
    float _m4;
    float _m5;
    float _m6;
    float _m7;
    uint _m8;
    uint _m9;
    uint _m10;
    uint _m11;
    uint _m12;
    uint _m13;
    uint _m14;
    uint _m15;
    uint _m16;
    uint _m17;
    uint _m18;
    uint _m19;
    uint _m20;
    uint _m21;
    uint _m22;
    float _m23;
    row_major float4x4 _m24;
    row_major float4x4 _m25;
};

struct _9
{
    row_major float4x4 _m0;
    row_major float4x4 _m1;
    uint4 _m2;
    uint4 _m3;
    float _m4;
    float _m5;
    float _m6;
    float _m7;
    float _m8;
    uint _m9;
    uint _m10;
    uint _m11;
};

struct _10
{
    uint4 _m0;
    float4 _m1;
    float4 _m2;
    float4 _m3;
};

static const float4 _129[6] = { 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx };

ByteAddressBuffer _32 : register(t0, space0);
ByteAddressBuffer _35 : register(t1, space0);
cbuffer _39_38 : register(b2, space0)
{
    _7 _38_m0 : packoffset(c0);
};

ByteAddressBuffer _41 : register(t3, space0);
ByteAddressBuffer _44 : register(t4, space0);
RWByteAddressBuffer _47 : register(u5, space0);
RWByteAddressBuffer _50 : register(u6, space0);
RWByteAddressBuffer _53 : register(u7, space0);
RWByteAddressBuffer _56 : register(u8, space0);
RWByteAddressBuffer _59 : register(u9, space0);
Texture2D<float4> _62 : register(t10, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

uint _971(uint _973, uint _974)
{
    bool _976 = _974 == 0u;
    uint _977 = _976 ? 1u : _974;
    uint _978 = _973 / _977;
    return _978;
}

void comp_main()
{
    uint _990 = 0u;
    uint _991 = 10u;
    uint _992 = 0u;
    uint2 _1022 = uint2(4294967295u, 4294967295u);
    uint2 _1050 = uint2(4294967295u, 4294967295u);
    uint2 _1086 = uint2(4294967295u, 4294967295u);
    uint _994 = gl_GlobalInvocationID.x;
    bool _995 = _994 == 0u;
    if (_995)
    {
        uint _1000 = _38_m0._m15;
        uint _1001 = _1000 & 32u;
        bool _1002 = _1001 != 0u;
        if (_1002)
        {
            uint _1008;
            _47.InterlockedAdd(52, 0, _1008);
            uint _1011 = _38_m0._m10;
            uint _1012 = min(_1008, _1011);
            uint _1014;
            _47.InterlockedAdd(56, 0, _1014);
            uint _1016 = _38_m0._m10;
            uint _1017 = min(_1014, _1016);
            for (;;)
            {
                bool2 _1025 = bool2(uint2(0u, 0u).x == _1022.x, uint2(0u, 0u).y == _1022.y);
                bool _1026 = all(_1025);
                if (_1026)
                {
                    break;
                }
                uint _1028 = _1022.y;
                bool _1029 = _1028 == 0u;
                uint _1030 = uint(_1029);
                uint2 _1031 = uint2(_1030, 1u);
                uint2 _1032 = _1022 - _1031;
                _1022 = _1032;
                bool _1034 = _990 < 8u;
                if (!_1034)
                {
                    break;
                }
                uint _2475;
                _47.InterlockedExchange(_990 * 4 + 0, 0u, _2475);
                uint _1042 = _990 + 1u;
                _990 = _1042;
                continue;
            }
            uint _2476;
            _47.InterlockedExchange(32, _1012, _2476);
            uint _2477;
            _47.InterlockedExchange(36, _1017, _2477);
            for (;;)
            {
                bool2 _1053 = bool2(uint2(0u, 0u).x == _1050.x, uint2(0u, 0u).y == _1050.y);
                bool _1054 = all(_1053);
                if (_1054)
                {
                    break;
                }
                uint _1056 = _1050.y;
                bool _1057 = _1056 == 0u;
                uint _1058 = uint(_1057);
                uint2 _1059 = uint2(_1058, 1u);
                uint2 _1060 = _1050 - _1059;
                _1050 = _1060;
                bool _1062 = _991 < 16u;
                if (!_1062)
                {
                    break;
                }
                uint _2478;
                _47.InterlockedExchange(_991 * 4 + 0, 0u, _2478);
                uint _1070 = _991 + 1u;
                _991 = _1070;
                continue;
            }
            uint _1071 = max(_1012, _1017);
            uint _1072 = _1071 + 63u;
            uint _1073 = _971(_1072, 64u);
            _59.Store(0, _1073);
            _59.Store(4, 1u);
            _59.Store(8, 1u);
            _59.Store(12, 0u);
            _59.Store(16, 0u);
            _59.Store(20, 1u);
            _59.Store(24, 1u);
            _59.Store(28, 0u);
            return;
        }
        else
        {
            for (;;)
            {
                bool2 _1089 = bool2(uint2(0u, 0u).x == _1086.x, uint2(0u, 0u).y == _1086.y);
                bool _1090 = all(_1089);
                if (_1090)
                {
                    break;
                }
                uint _1092 = _1086.y;
                bool _1093 = _1092 == 0u;
                uint _1094 = uint(_1093);
                uint2 _1095 = uint2(_1094, 1u);
                uint2 _1096 = _1086 - _1095;
                _1086 = _1096;
                bool _1098 = _992 < 16u;
                if (!_1098)
                {
                    break;
                }
                uint _2479;
                _47.InterlockedExchange(_992 * 4 + 0, 0u, _2479);
                uint _1106 = _992 + 1u;
                _992 = _1106;
                continue;
            }
            _59.Store(0, 0u);
            _59.Store(4, 1u);
            _59.Store(8, 1u);
            _59.Store(12, 0u);
            _59.Store(16, 0u);
            _59.Store(20, 1u);
            _59.Store(24, 1u);
            _59.Store(28, 0u);
            return;
        }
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

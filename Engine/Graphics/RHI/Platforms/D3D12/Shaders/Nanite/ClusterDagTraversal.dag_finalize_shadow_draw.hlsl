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

void comp_main()
{
    uint _2108 = gl_GlobalInvocationID.x;
    bool _2109 = _2108 == 0u;
    if (_2109)
    {
        uint _2114 = _38_m0._m15;
        uint _2115 = _2114 & 4u;
        bool _2116 = _2115 != 0u;
        if (_2116)
        {
            uint _2121;
            _47.InterlockedAdd(32, 0, _2121);
            uint _2123;
            _47.InterlockedAdd(36, 0, _2123);
            uint _2125;
            _47.InterlockedAdd(40, 0, _2125);
            uint _2127;
            _47.InterlockedAdd(44, 0, _2127);
            uint _2129;
            _47.InterlockedAdd(48, 0, _2129);
            uint _2130 = 0u + _2121;
            uint _2131 = _2130 + _2123;
            uint _2132 = _2131 + _2125;
            uint _2133 = _2132 + _2127;
            uint _2475;
            _47.InterlockedExchange(32, 0u, _2475);
            uint _2476;
            _47.InterlockedExchange(36, _2130, _2476);
            uint _2477;
            _47.InterlockedExchange(40, _2131, _2477);
            uint _2478;
            _47.InterlockedExchange(44, _2132, _2478);
            uint _2479;
            _47.InterlockedExchange(48, _2133, _2479);
            _59.Store(0, 24u);
            _59.Store(4, _2121);
            _59.Store(8, 0u);
            _59.Store(12, 0u);
            _59.Store(16, 48u);
            _59.Store(20, _2123);
            _59.Store(24, 0u);
            _59.Store(28, _2130);
            _59.Store(32, 96u);
            _59.Store(36, _2125);
            _59.Store(40, 0u);
            _59.Store(44, _2131);
            _59.Store(48, 192u);
            _59.Store(52, _2127);
            _59.Store(56, 0u);
            _59.Store(60, _2132);
            _59.Store(64, 384u);
            _59.Store(68, _2129);
            _59.Store(72, 0u);
            _59.Store(76, _2133);
            return;
        }
        else
        {
            uint _2160;
            _47.InterlockedAdd(24, 0, _2160);
            uint _2162 = _38_m0._m9;
            uint _2163 = min(_2160, _2162);
            _59.Store(0, 384u);
            _59.Store(4, _2163);
            _59.Store(8, 0u);
            _59.Store(12, 0u);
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

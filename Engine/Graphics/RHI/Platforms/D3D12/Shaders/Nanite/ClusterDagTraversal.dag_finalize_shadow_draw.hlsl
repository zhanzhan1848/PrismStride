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

static const float4 _130[6] = { 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx };

ByteAddressBuffer _33 : register(t0, space0);
ByteAddressBuffer _36 : register(t1, space0);
cbuffer _40_39 : register(b2, space0)
{
    _7 _39_m0 : packoffset(c0);
};

ByteAddressBuffer _42 : register(t3, space0);
ByteAddressBuffer _45 : register(t4, space0);
RWByteAddressBuffer _48 : register(u5, space0);
RWByteAddressBuffer _51 : register(u6, space0);
RWByteAddressBuffer _54 : register(u7, space0);
RWByteAddressBuffer _57 : register(u8, space0);
RWByteAddressBuffer _60 : register(u9, space0);
Texture2D<float4> _63 : register(t10, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

void comp_main()
{
    uint _2120 = gl_GlobalInvocationID.x;
    bool _2121 = _2120 == 0u;
    if (_2121)
    {
        uint _2126 = _39_m0._m15;
        uint _2127 = _2126 & 4u;
        bool _2128 = _2127 != 0u;
        if (_2128)
        {
            uint _2133;
            _48.InterlockedAdd(32, 0, _2133);
            uint _2135;
            _48.InterlockedAdd(36, 0, _2135);
            uint _2137;
            _48.InterlockedAdd(40, 0, _2137);
            uint _2139;
            _48.InterlockedAdd(44, 0, _2139);
            uint _2141;
            _48.InterlockedAdd(48, 0, _2141);
            uint _2142 = 0u + _2133;
            uint _2143 = _2142 + _2135;
            uint _2144 = _2143 + _2137;
            uint _2145 = _2144 + _2139;
            uint _2487;
            _48.InterlockedExchange(32, 0u, _2487);
            uint _2488;
            _48.InterlockedExchange(36, _2142, _2488);
            uint _2489;
            _48.InterlockedExchange(40, _2143, _2489);
            uint _2490;
            _48.InterlockedExchange(44, _2144, _2490);
            uint _2491;
            _48.InterlockedExchange(48, _2145, _2491);
            _60.Store(0, 24u);
            _60.Store(4, _2133);
            _60.Store(8, 0u);
            _60.Store(12, 0u);
            _60.Store(16, 48u);
            _60.Store(20, _2135);
            _60.Store(24, 0u);
            _60.Store(28, _2142);
            _60.Store(32, 96u);
            _60.Store(36, _2137);
            _60.Store(40, 0u);
            _60.Store(44, _2143);
            _60.Store(48, 192u);
            _60.Store(52, _2139);
            _60.Store(56, 0u);
            _60.Store(60, _2144);
            _60.Store(64, 384u);
            _60.Store(68, _2141);
            _60.Store(72, 0u);
            _60.Store(76, _2145);
            return;
        }
        else
        {
            uint _2172;
            _48.InterlockedAdd(24, 0, _2172);
            uint _2174 = _39_m0._m9;
            uint _2175 = min(_2172, _2174);
            _60.Store(0, 384u);
            _60.Store(4, _2175);
            _60.Store(8, 0u);
            _60.Store(12, 0u);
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

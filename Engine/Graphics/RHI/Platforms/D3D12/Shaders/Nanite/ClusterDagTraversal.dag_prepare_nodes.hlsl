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

uint _971(uint _973, uint _974)
{
    bool _976 = _974 == 0u;
    uint _977 = _976 ? 1u : _974;
    uint _978 = _973 / _977;
    return _978;
}

void comp_main()
{
    uint _1298 = gl_GlobalInvocationID.x;
    bool _1299 = _1298 == 0u;
    if (_1299)
    {
        uint _1304;
        _48.InterlockedAdd(20, 0, _1304);
        uint _1305 = _1304 & 1u;
        uint _2487;
        _48.InterlockedExchange(16, _1305, _2487);
        uint _1307 = _1304 + 1u;
        uint _2488;
        _48.InterlockedExchange(20, _1307, _2488);
        uint _1310;
        _48.InterlockedAdd(_1305 * 4 + 0, 0, _1310);
        uint _1312 = _39_m0._m10;
        uint _1313 = min(_1310, _1312);
        uint _1314 = 1u - _1305;
        uint _2489;
        _48.InterlockedExchange(_1314 * 4 + 0, 0u, _2489);
        uint _1316 = _1313 * 4u;
        uint _1317 = _1316 + 63u;
        uint _1318 = _971(_1317, 64u);
        _60.Store(0, _1318);
        _60.Store(4, 1u);
        _60.Store(8, 1u);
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

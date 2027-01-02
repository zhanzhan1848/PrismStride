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

uint _378(uint _377)
{
    if (_377 <= 8u)
    {
        return 0u;
    }
    if (_377 <= 16u)
    {
        return 1u;
    }
    if (_377 <= 32u)
    {
        return 2u;
    }
    if (_377 <= 64u)
    {
        return 3u;
    }
    return 4u;
}

void comp_main()
{
    uint _2224;
    _48.InterlockedAdd(24, 0, _2224);
    if (gl_GlobalInvocationID.x >= min(_2224, min(_39_m0._m9, (_39_m0._m20 >> 1u))))
    {
        return;
    }
    uint _2233 = _51.Load(((gl_GlobalInvocationID.x * 2u) + 0u) * 4 + 0);
    uint _2235 = (gl_GlobalInvocationID.x * 2u) + 1u;
    uint _2237 = _51.Load(_2235 * 4 + 0);
    if (_2237 >= _39_m0._m14)
    {
        return;
    }
    uint _2248;
    _48.InterlockedAdd((8u + _378(_45.Load(_2237 * 64 + 12))) * 4 + 0, 1u, _2248);
    if (_2248 < _39_m0._m9)
    {
        _54.Store(((_2248 * 2u) + 0u) * 4 + 0, _2233);
        _54.Store(((_2248 * 2u) + 1u) * 4 + 0, _2237);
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

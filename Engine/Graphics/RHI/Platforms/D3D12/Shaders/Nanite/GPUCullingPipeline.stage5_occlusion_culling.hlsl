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

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

void comp_main()
{
    bool _1077 = false;
    bool _1081 = false;
    bool _1075 = false;
    bool _1079 = false;
    uint2 _1250 = uint2(4294967295u, 4294967295u);
    uint2 _1273 = uint2(4294967295u, 4294967295u);
    uint _1090;
    _56.InterlockedAdd(0, 0, _1090);
    if (gl_GlobalInvocationID.x >= _1090)
    {
        return;
    }
    uint _1094 = gl_GlobalInvocationID.x * 12u;
    if (!(_42.Load((_1094 + 0u) * 4 + 0) == 0u))
    {
        _1075 = _36_m0._m7 == 0u;
    }
    else
    {
        _1075 = true;
    }
    if (_1075)
    {
        return;
    }
    float _1125 = asfloat(_42.Load((_1094 + 8u) * 4 + 0));
    float4 _1129 = mul(float4(float3(asfloat(_42.Load((_1094 + 5u) * 4 + 0)), asfloat(_42.Load((_1094 + 6u) * 4 + 0)), asfloat(_42.Load((_1094 + 7u) * 4 + 0))), 1.0f), _36_m0._m2);
    float4x4 _1132 = transpose(_36_m0._m2);
    float3 _1134 = _1132[3].xyz;
    float _1138 = _1129.w - (_1125 * length(_1134));
    if (_1125 > 0.0f)
    {
        _1077 = _1138 > 9.9999997473787516355514526367188e-06f;
    }
    else
    {
        _1077 = false;
    }
    if (!_1077)
    {
        return;
    }
    float3 _1151 = _1129.xyz / _1129.w.xxx;
    float3 _1172 = float3(length(_1132[0].xyz - (_1134 * _1151.x)), length(_1132[1].xyz - (_1134 * _1151.y)), length(_1132[2].xyz - (_1134 * _1151.z))) * (_1125 / _1138);
    float _1176 = (_1151.z - _1172.z) - 9.9999997473787516355514526367188e-06f;
    if (_1176 > 0.0f)
    {
        _1079 = _1176 < 1.0f;
    }
    else
    {
        _1079 = false;
    }
    if (!_1079)
    {
        return;
    }
    float2 _1188 = (_1151.xy * float2(0.5f, -0.5f)) + 0.5f.xx;
    float2 _1191 = _1188 - (_1172.xy * 0.5f);
    float2 _1194 = _1188 + (_1172.xy * 0.5f);
    if (all(bool2(_1191.x >= 0.0f.xx.x, _1191.y >= 0.0f.xx.y)))
    {
        _1081 = all(bool2(_1194.x <= 1.0f.xx.x, _1194.y <= 1.0f.xx.y));
    }
    else
    {
        _1081 = false;
    }
    if (!_1081)
    {
        return;
    }
    uint _1206_dummy_parameter;
    int2 _1207 = int2(spvTextureSize(_54, uint(0), _1206_dummy_parameter));
    int2 _1218 = max((int2(clamp(floor(_1191 * float2(_1207)), (-2147483648.0f).xx, 2147483520.0f.xx)) - int2(1, 1)), int2(0, 0));
    int2 _1225 = min((int2(clamp(ceil(_1194 * float2(_1207)), (-2147483648.0f).xx, 2147483520.0f.xx)) + int2(1, 1)), _1207);
    int2 _1226 = _1225 - _1218;
    if ((_1226.x * _1226.y) > 2048)
    {
        return;
    }
    if (!(_54.Load(int3(min(int2(clamp(_1188 * float2(_1207), (-2147483648.0f).xx, 2147483520.0f.xx)), (_1207 - int2(1, 1))), 0)).x < _1176))
    {
        return;
    }
    int _1245 = _1218.y;
    int _1083 = _1245;
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _1250.x, uint2(0u, 0u).y == _1250.y)))
        {
            break;
        }
        _1250 -= uint2(uint(_1250.y == 0u), 1u);
        if (!(_1083 < _1225.y))
        {
            break;
        }
        int _1268 = _1218.x;
        int _1086 = _1268;
        for (;;)
        {
            if (all(bool2(uint2(0u, 0u).x == _1273.x, uint2(0u, 0u).y == _1273.y)))
            {
                break;
            }
            _1273 -= uint2(uint(_1273.y == 0u), 1u);
            if (!(_1086 < _1225.x))
            {
                break;
            }
            if (!(_54.Load(int3(int2(_1086, _1083), 0)).x < _1176))
            {
                return;
            }
            _1086++;
            continue;
        }
        _1083++;
        continue;
    }
    _42.Store(_1094 * 4 + 0, 0u);
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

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

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

void comp_main()
{
    float _1499 = 1.0f;
    bool _1493 = false;
    bool _1487 = false;
    uint2 _1481 = uint2(0u, 0u);
    uint _1475 = 0u;
    bool _1469 = false;
    uint _1464 = 0u;
    float2 _1460 = 1000000015047466219876688855040.0f.xx;
    bool _1501 = false;
    int _1497 = 0;
    bool _1491 = false;
    bool _1485 = false;
    uint2 _1479 = uint2(0u, 0u);
    bool _1473 = false;
    float2 _1467 = 0.0f.xx;
    float _1463 = 1.0f;
    bool _1458 = false;
    float _1500 = 0.100000001490116119384765625f;
    bool _1495 = false;
    bool _1489 = false;
    uint2 _1483 = uint2(0u, 0u);
    uint2 _1477 = uint2(0u, 0u);
    bool _1471 = false;
    float2 _1465 = 0.0f.xx;
    float2 _1462 = (-1000000015047466219876688855040.0f).xx;
    uint2 _1567 = uint2(4294967295u, 4294967295u);
    uint _1505;
    _65.InterlockedAdd(0, 0, _1505);
    if (gl_GlobalInvocationID.x >= _1505)
    {
        return;
    }
    uint _1509 = gl_GlobalInvocationID.x * 12u;
    if (!(_51.Load((_1509 + 0u) * 4 + 0) == 0u))
    {
        _1458 = _45_m0._m7 == 0u;
    }
    else
    {
        _1458 = true;
    }
    if (_1458)
    {
        return;
    }
    uint _1526 = _51.Load((_1509 + 5u) * 4 + 0);
    uint _1530 = _51.Load((_1509 + 6u) * 4 + 0);
    uint _1534 = _51.Load((_1509 + 7u) * 4 + 0);
    float3 _1536 = float3(asfloat(_1526), asfloat(_1530), asfloat(_1534));
    uint _1539 = _51.Load((_1509 + 8u) * 4 + 0);
    float _1540 = asfloat(_1539);
    if ((_45_m0._m20 & 4u) != 0u)
    {
        float3 _1551 = mul(float4(_1536, 1.0f), _45_m0._m0).xyz;
        if (((_1551.z * _45_m0._m19) - _1540) <= max(_45_m0._m4, 9.9999997473787516355514526367188e-05f))
        {
            return;
        }
        for (;;)
        {
            if (all(bool2(uint2(0u, 0u).x == _1567.x, uint2(0u, 0u).y == _1567.y)))
            {
                break;
            }
            _1567 -= uint2(uint(_1567.y == 0u), 1u);
            if (!(_1464 < 8u))
            {
                break;
            }
            float4 _1604 = mul(float4(_1551 + float3(((_1464 & 1u) != 0u) ? _1540 : (-_1540), ((_1464 & 2u) != 0u) ? _1540 : (-_1540), ((_1464 & 4u) != 0u) ? _1540 : (-_1540)), 1.0f), _45_m0._m1);
            if (_1604.w <= 9.9999997473787516355514526367188e-06f)
            {
                return;
            }
            float3 _1612 = _1604.xyz * (1.0f / _1604.w);
            _1460 = min(_1460, _1612.xy);
            _1462 = max(_1462, _1612.xy);
            _1463 = min(_1463, _1612.z);
            _1464++;
            continue;
        }
        _1465 = float2((_1460.x * 0.5f) + 0.5f, 0.5f - (_1462.y * 0.5f));
        _1467 = float2((_1462.x * 0.5f) + 0.5f, 0.5f - (_1460.y * 0.5f));
        if (!(_1467.x < 0.0f))
        {
            _1469 = _1465.x > 1.0f;
        }
        else
        {
            _1469 = true;
        }
        if (!_1469)
        {
            _1471 = _1467.y < 0.0f;
        }
        else
        {
            _1471 = true;
        }
        if (!_1471)
        {
            _1473 = _1465.y > 1.0f;
        }
        else
        {
            _1473 = true;
        }
        if (_1473)
        {
            return;
        }
        _1465 = clamp(_1465, 0.0f.xx, 1.0f.xx);
        _1467 = clamp(_1467, 0.0f.xx, 1.0f.xx);
        uint _1675;
        spvTextureSize(_63, 0u, _1675);
        if (_1675 == 0u)
        {
            return;
        }
        uint _1679 = _1675 - 1u;
        uint _1680_dummy_parameter;
        float2 _1681 = float2(spvTextureSize(_63, uint(0), _1680_dummy_parameter));
        float _1685 = float(_45_m0._m21);
        float2 _1686 = _1465;
        float2 _1691 = max(0.0f.xx, floor(_1686 * _1681) - _1685.xx);
        float2 _1693 = _1467;
        float2 _1698 = min(_1681 - 1.0f.xx, floor(_1693 * _1681) + _1685.xx);
        _1465 = _1691 / _1681;
        _1467 = (_1698 + 0.999000012874603271484375f.xx) / _1681;
        float _1710 = max((_1698.x - _1691.x) + 1.0f, (_1698.y - _1691.y) + 1.0f);
        _1475 = (_1710 > 1.0f) ? uint(clamp(floor(log2(_1710 - 1.0f)), 0.0f, 4294967040.0f)) : 0u;
        _1475 = min(_1475, _1679);
        uint _1722_dummy_parameter;
        _1477 = spvTextureSize(_63, uint(int(_1475)), _1722_dummy_parameter);
        _1479 = uint2((_1477.x > 0u) ? (_1477.x - 1u) : 0u, (_1477.y > 0u) ? (_1477.y - 1u) : 0u);
        _1481 = min(uint2(clamp(floor(_1465 * float2(_1477)), 0.0f.xx, 4294967040.0f.xx)), _1479);
        _1483 = min(uint2(clamp(floor(_1467 * float2(_1477)), 0.0f.xx, 4294967040.0f.xx)), _1479);
        if (!((_1483.x - _1481.x) > 1u))
        {
            _1485 = (_1483.y - _1481.y) > 1u;
        }
        else
        {
            _1485 = true;
        }
        if (_1485)
        {
            _1487 = _1475 < _1679;
        }
        else
        {
            _1487 = false;
        }
        if (_1487)
        {
            _1475++;
            uint _1786_dummy_parameter;
            _1477 = spvTextureSize(_63, uint(int(_1475)), _1786_dummy_parameter);
            _1479 = uint2((_1477.x > 0u) ? (_1477.x - 1u) : 0u, (_1477.y > 0u) ? (_1477.y - 1u) : 0u);
            _1481 = min(uint2(clamp(floor(_1465 * float2(_1477)), 0.0f.xx, 4294967040.0f.xx)), _1479);
            _1483 = min(uint2(clamp(floor(_1467 * float2(_1477)), 0.0f.xx, 4294967040.0f.xx)), _1479);
        }
        if (!((_1483.x - _1481.x) > 1u))
        {
            _1489 = (_1483.y - _1481.y) > 1u;
        }
        else
        {
            _1489 = true;
        }
        if (_1489)
        {
            return;
        }
        if (_1463 > (max(max(_63.Load(int3(int2(int(_1481.x), int(_1481.y)), int(_1475))).x, _63.Load(int3(int2(int(_1483.x), int(_1481.y)), int(_1475))).x), max(_63.Load(int3(int2(int(_1481.x), int(_1483.y)), int(_1475))).x, _63.Load(int3(int2(int(_1483.x), int(_1483.y)), int(_1475))).x)) + 9.9999997473787516355514526367188e-06f))
        {
            _51.Store((_1509 + 0u) * 4 + 0, 0u);
        }
        return;
    }
    float4 _1896 = mul(float4(_1536, 1.0f), _45_m0._m2);
    if (_1896.w <= 0.0f)
    {
        return;
    }
    float2 _1904 = _1896.xy / _1896.w.xx;
    float2 _1911 = float2((_1904.x * 0.5f) + 0.5f, 0.5f - (_1904.y * 0.5f));
    if (!(_1911.x < 0.0f))
    {
        _1491 = _1911.x > 1.0f;
    }
    else
    {
        _1491 = true;
    }
    if (!_1491)
    {
        _1493 = _1911.y < 0.0f;
    }
    else
    {
        _1493 = true;
    }
    if (!_1493)
    {
        _1495 = _1911.y > 1.0f;
    }
    else
    {
        _1495 = true;
    }
    if (_1495)
    {
        return;
    }
    if ((_1540 / _1896.w) < 0.07999999821186065673828125f)
    {
        return;
    }
    float _1946 = length(_1536 - _45_m0._m3.xyz);
    if (_1946 < 5.0f)
    {
        _1497 = 0;
    }
    else
    {
        if (_1946 < 15.0f)
        {
            _1497 = 1;
        }
        else
        {
            if (_1946 < 30.0f)
            {
                _1497 = 2;
            }
            else
            {
                _1497 = 3;
            }
        }
    }
    uint _1960_dummy_parameter;
    uint2 _1960 = spvTextureSize(_63, uint(_1497), _1960_dummy_parameter);
    float4 _1976 = _63.Load(int3(int2(uint2(uint(clamp(_1911.x * float(_1960.x), 0.0f, 4294967040.0f)), uint(clamp(_1911.y * float(_1960.y), 0.0f, 4294967040.0f)))), _1497));
    float _1977 = _1976.x;
    float _1980 = _1896.z / _1896.w;
    if (_1946 < 10.0f)
    {
        _1499 = 2.0f;
    }
    else
    {
        if (_1946 < 25.0f)
        {
            _1499 = 1.5f;
        }
    }
    if (_1977 < (_1980 - (((0.0199999995529651641845703125f * _1499) * (1.0f + (float(_1497) * 0.20000000298023223876953125f))) + (_1540 * 0.1500000059604644775390625f))))
    {
        if (_1946 < 8.0f)
        {
            _1500 = 0.300000011920928955078125f;
        }
        else
        {
            if (_1946 < 20.0f)
            {
                _1500 = 0.20000000298023223876953125f;
            }
        }
        if ((_1980 - _1977) > _1500)
        {
            if (_1946 < 5.0f)
            {
                _1501 = _1497 > 0;
            }
            else
            {
                _1501 = false;
            }
            if (_1501)
            {
                return;
            }
            _51.Store((_1509 + 0u) * 4 + 0, 0u);
            return;
        }
        else
        {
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

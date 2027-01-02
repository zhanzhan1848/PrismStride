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

static uint3 gl_WorkGroupID;
static uint gl_LocalInvocationIndex;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint gl_LocalInvocationIndex : SV_GroupIndex;
};

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

float _301(float4x4 _300)
{
    return max(max(length(_300[0].xyz), length(_300[1].xyz)), length(_300[2].xyz));
}

float4 _95(float4 _94)
{
    float _114 = sqrt(((_94.xyz.x * _94.xyz.x) + (_94.xyz.y * _94.xyz.y)) + (_94.xyz.z * _94.xyz.z));
    if (_114 > 9.9999999747524270787835121154785e-07f)
    {
        return float4(_94.xyz / _114.xxx, _94.w / _114);
    }
    return float4(0.0f, 0.0f, 0.0f, 1.0f);
}

void _125(out float4 spvReturnValue[6], float4x4 _124)
{
    float4 _127[6] = _129;
    float4 _139 = float4(_124[0].x, _124[1].x, _124[2].x, _124[3].x);
    float4 _148 = float4(_124[0].y, _124[1].y, _124[2].y, _124[3].y);
    float4 _157 = float4(_124[0].z, _124[1].z, _124[2].z, _124[3].z);
    float4 _166 = float4(_124[0].w, _124[1].w, _124[2].w, _124[3].w);
    _127[0u] = _95(_166 + _139);
    _127[1u] = _95(_166 - _139);
    _127[2u] = _95(_166 + _148);
    _127[3u] = _95(_166 - _148);
    _127[4u] = _95(_157);
    _127[5u] = _95(_166 - _157);
    spvReturnValue = _127;
}

bool _66(uint _65)
{
    uint _84 = (_38_m0._m18 + (_38_m0._m14 * 4u)) + _65;
    uint _85;
    _41.GetDimensions(_85);
    _85 = (_85 - 0) / 4;
    if (_84 >= _85)
    {
        return true;
    }
    return _41.Load(_84 * 4 + 0) != 0u;
}

float _321(float3 _316, float _317, float _318, float4x4 _319, float _320)
{
    bool _328 = false;
    if (_318 >= 1000000015047466219876688855040.0f)
    {
        return 9.9999996802856924650656260769173e+37f;
    }
    if (!(_318 <= 0.0f))
    {
        _328 = _320 <= 0.0f;
    }
    else
    {
        _328 = true;
    }
    if (_328)
    {
        return 0.0f;
    }
    float _344 = _318 * _320;
    if (_38_m0._m23 > 0.0f)
    {
        return _344 / max(_38_m0._m23, 1.0000000116860974230803549289703e-07f);
    }
    return (_344 / max(length(mul(float4(_316, 1.0f), _319).xyz - _38_m0._m3.xyz) - (_317 * _320), _38_m0._m4)) * (_38_m0._m3.w * 0.5f);
}

uint _377(uint _376)
{
    if (_376 <= 8u)
    {
        return 0u;
    }
    if (_376 <= 16u)
    {
        return 1u;
    }
    if (_376 <= 32u)
    {
        return 2u;
    }
    if (_376 <= 64u)
    {
        return 3u;
    }
    return 4u;
}

bool _192(float3 _189, float _190, float4 _191[6])
{
    uint _196 = 0u;
    uint2 _207 = uint2(4294967295u, 4294967295u);
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _207.x, uint2(0u, 0u).y == _207.y)))
        {
            break;
        }
        _207 -= uint2(uint(_207.y == 0u), 1u);
        if (!(_196 < 6u))
        {
            break;
        }
        float4 _225[6] = _191;
        if (dot(_225[_196].xyz, _225[_196].xyz) > 0.25f)
        {
            if ((dot(_225[_196].xyz, _189) + _225[_196].w) < (-_190))
            {
                return false;
            }
        }
        _196++;
        continue;
    }
    return true;
}

bool _694()
{
    return (_38_m0._m15 & 16u) != 0u;
}

float4x4 _704()
{
    if (_694())
    {
        return _38_m0._m24;
    }
    return _38_m0._m0;
}

float4x4 _718()
{
    if (_694())
    {
        return _38_m0._m25;
    }
    return _38_m0._m1;
}

bool _398(float2 _394, float2 _395, float _396, uint _397)
{
    bool _432 = false;
    uint2 _426 = uint2(0u, 0u);
    uint2 _420 = uint2(0u, 0u);
    bool _414 = false;
    float2 _407 = 0.0f.xx;
    bool _428 = false;
    uint2 _422 = uint2(0u, 0u);
    bool _416 = false;
    float2 _410 = 0.0f.xx;
    bool _430 = false;
    uint2 _424 = uint2(0u, 0u);
    uint _418 = 0u;
    bool _412 = false;
    _407 = float2((_394.x * 0.5f) + 0.5f, 0.5f - (_395.y * 0.5f));
    _410 = float2((_395.x * 0.5f) + 0.5f, 0.5f - (_394.y * 0.5f));
    if (!(_410.x < 0.0f))
    {
        _412 = _407.x > 1.0f;
    }
    else
    {
        _412 = true;
    }
    if (!_412)
    {
        _414 = _410.y < 0.0f;
    }
    else
    {
        _414 = true;
    }
    if (!_414)
    {
        _416 = _407.y > 1.0f;
    }
    else
    {
        _416 = true;
    }
    if (_416)
    {
        return false;
    }
    _407 = clamp(_407, 0.0f.xx, 1.0f.xx);
    _410 = clamp(_410, 0.0f.xx, 1.0f.xx);
    uint _482;
    spvTextureSize(_62, 0u, _482);
    if (_482 == 0u)
    {
        return false;
    }
    uint _486 = _482 - 1u;
    uint _487_dummy_parameter;
    float2 _488 = float2(spvTextureSize(_62, uint(0), _487_dummy_parameter));
    float _489 = float(_397);
    float2 _490 = _407;
    float2 _495 = max(0.0f.xx, floor(_490 * _488) - _489.xx);
    float2 _497 = _410;
    float2 _502 = min(_488 - 1.0f.xx, floor(_497 * _488) + _489.xx);
    _407 = _495 / _488;
    _410 = (_502 + 0.999000012874603271484375f.xx) / _488;
    float _514 = max((_502.x - _495.x) + 1.0f, (_502.y - _495.y) + 1.0f);
    _418 = (_514 > 1.0f) ? uint(clamp(floor(log2(_514 - 1.0f)), 0.0f, 4294967040.0f)) : 0u;
    _418 = min(_418, _486);
    uint _527_dummy_parameter;
    _420 = spvTextureSize(_62, uint(int(_418)), _527_dummy_parameter);
    _422 = uint2((_420.x > 0u) ? (_420.x - 1u) : 0u, (_420.y > 0u) ? (_420.y - 1u) : 0u);
    _424 = min(uint2(clamp(floor(_407 * float2(_420)), 0.0f.xx, 4294967040.0f.xx)), _422);
    _426 = min(uint2(clamp(floor(_410 * float2(_420)), 0.0f.xx, 4294967040.0f.xx)), _422);
    if (!((_426.x - _424.x) > 1u))
    {
        _428 = (_426.y - _424.y) > 1u;
    }
    else
    {
        _428 = true;
    }
    if (_428)
    {
        _430 = _418 < _486;
    }
    else
    {
        _430 = false;
    }
    if (_430)
    {
        _418++;
        uint _591_dummy_parameter;
        _420 = spvTextureSize(_62, uint(int(_418)), _591_dummy_parameter);
        _422 = uint2((_420.x > 0u) ? (_420.x - 1u) : 0u, (_420.y > 0u) ? (_420.y - 1u) : 0u);
        _424 = min(uint2(clamp(floor(_407 * float2(_420)), 0.0f.xx, 4294967040.0f.xx)), _422);
        _426 = min(uint2(clamp(floor(_410 * float2(_420)), 0.0f.xx, 4294967040.0f.xx)), _422);
    }
    if (!((_426.x - _424.x) > 1u))
    {
        _432 = (_426.y - _424.y) > 1u;
    }
    else
    {
        _432 = true;
    }
    if (_432)
    {
        return false;
    }
    return _396 > (max(max(_62.Load(int3(int2(int(_424.x), int(_424.y)), int(_418))).x, _62.Load(int3(int2(int(_426.x), int(_424.y)), int(_418))).x), max(_62.Load(int3(int2(int(_424.x), int(_426.y)), int(_418))).x, _62.Load(int3(int2(int(_426.x), int(_426.y)), int(_418))).x)) + 9.9999997473787516355514526367188e-06f);
}

bool _839(float3 _836, float _837, uint _838)
{
    float2 _844 = (-1000000015047466219876688855040.0f).xx;
    uint _846 = 0u;
    float2 _843 = 1000000015047466219876688855040.0f.xx;
    float _845 = 1.0f;
    uint2 _868 = uint2(4294967295u, 4294967295u);
    float4x4 _849 = _718();
    float3 _852 = mul(float4(_836, 1.0f), _704()).xyz;
    if (((_852.z * _38_m0._m7) - _837) <= max(_38_m0._m4, 9.9999997473787516355514526367188e-05f))
    {
        return false;
    }
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _868.x, uint2(0u, 0u).y == _868.y)))
        {
            break;
        }
        _868 -= uint2(uint(_868.y == 0u), 1u);
        if (!(_846 < 8u))
        {
            break;
        }
        float4 _903 = mul(float4(_852 + float3(((_846 & 1u) != 0u) ? _837 : (-_837), ((_846 & 2u) != 0u) ? _837 : (-_837), ((_846 & 4u) != 0u) ? _837 : (-_837)), 1.0f), _849);
        if (_903.w <= 9.9999997473787516355514526367188e-06f)
        {
            return false;
        }
        float3 _911 = _903.xyz / _903.w.xxx;
        _843 = min(_843, _911.xy);
        _844 = max(_844, _911.xy);
        _845 = min(_845, _911.z);
        _846++;
        continue;
    }
    return _398(_843, _844, _845, _838);
}

void _937(uint _928, uint _929, uint _930, uint _931, uint _932, uint _933, float3 _934, float _935, uint _936)
{
    uint _943 = _928 * 12u;
    _53.Store((_943 + 0u) * 4 + 0, _929);
    _53.Store((_943 + 1u) * 4 + 0, _930);
    _53.Store((_943 + 2u) * 4 + 0, _931);
    _53.Store((_943 + 3u) * 4 + 0, _932);
    _53.Store((_943 + 4u) * 4 + 0, _933);
    _53.Store((_943 + 5u) * 4 + 0, asuint(_934.x));
    _53.Store((_943 + 6u) * 4 + 0, asuint(_934.y));
    _53.Store((_943 + 7u) * 4 + 0, asuint(_934.z));
    _53.Store((_943 + 8u) * 4 + 0, asuint(_935));
    _53.Store((_943 + 10u) * 4 + 0, _936);
}

void comp_main()
{
    bool _1671 = false;
    bool _1665 = false;
    bool _1659 = false;
    bool _1653 = false;
    uint _1647 = 0u;
    bool _1673 = false;
    bool _1667 = false;
    bool _1661 = false;
    bool _1655 = false;
    bool _1649 = false;
    bool _1669 = false;
    bool _1663 = false;
    bool _1657 = false;
    uint _1651 = 0u;
    uint2 _1739 = uint2(4294967295u, 4294967295u);
    uint _1677;
    _47.InterlockedAdd(8, 0, _1677);
    if (gl_WorkGroupID.x >= min(_1677, _38_m0._m11))
    {
        return;
    }
    uint _1688 = _38_m0._m20 + (gl_WorkGroupID.x * 4u);
    uint _1689 = _1688 + 0u;
    uint _1691 = _50.Load(_1689 * 4 + 0);
    uint _1692 = _1688 + 1u;
    uint _1694 = _50.Load(_1692 * 4 + 0);
    uint _1695 = _1688 + 2u;
    uint _1698 = _1688 + 3u;
    _9 _1702;
    _1702._m0 = asfloat(uint4x4(_32.Load4(_1691 * 192 + 0), _32.Load4(_1691 * 192 + 16), _32.Load4(_1691 * 192 + 32), _32.Load4(_1691 * 192 + 48)));
    _1702._m1 = asfloat(uint4x4(_32.Load4(_1691 * 192 + 64), _32.Load4(_1691 * 192 + 80), _32.Load4(_1691 * 192 + 96), _32.Load4(_1691 * 192 + 112)));
    _1702._m2 = _32.Load4(_1691 * 192 + 128);
    _1702._m3 = _32.Load4(_1691 * 192 + 144);
    _1702._m4 = asfloat(_32.Load(_1691 * 192 + 160));
    _1702._m5 = asfloat(_32.Load(_1691 * 192 + 164));
    _1702._m6 = asfloat(_32.Load(_1691 * 192 + 168));
    _1702._m7 = asfloat(_32.Load(_1691 * 192 + 172));
    _1702._m8 = asfloat(_32.Load(_1691 * 192 + 176));
    _1702._m9 = _32.Load(_1691 * 192 + 180);
    _1702._m10 = _32.Load(_1691 * 192 + 184);
    _1702._m11 = _32.Load(_1691 * 192 + 188);
    float _1704 = _301(_1702._m0);
    bool _1707 = _38_m0._m13 != 0u;
    bool _1711 = (_38_m0._m15 & 1u) != 0u;
    bool _1715 = (_38_m0._m15 & 2u) != 0u;
    bool _1719 = (_38_m0._m15 & 4u) != 0u;
    bool _1723 = (_38_m0._m15 & 8u) != 0u;
    uint _1727 = (_38_m0._m15 >> 8u) & 255u;
    uint _1729 = (_1691 * 8u) + 2u;
    float4 _1734[6];
    _125(_1734, _38_m0._m2);
    _1647 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _1739.x, uint2(0u, 0u).y == _1739.y)))
        {
            break;
        }
        _1739 -= uint2(uint(_1739.y == 0u), 1u);
        if (!(_1647 < _50.Load(_1695 * 4 + 0)))
        {
            break;
        }
        uint _1756 = _1647;
        uint _1757 = _1694 + _1756;
        _1647 += 64u;
        if (_1757 >= _38_m0._m14)
        {
            continue;
        }
        _1649 = true;
        _1651 = 0u;
        if (_50.Load(_1698 * 4 + 0) != 0u)
        {
            uint _1771 = _38_m0._m18 + (_1757 * 4u);
            uint _1772 = _1771 + 0u;
            uint _1775 = _1771 + 1u;
            if (!(_41.Load(_1775 * 4 + 0) == 4294967295u))
            {
                _1653 = _66(_41.Load(_1729 * 4 + 0) + _41.Load(_1775 * 4 + 0));
            }
            else
            {
                _1653 = true;
            }
            if (!_66(_41.Load(_1729 * 4 + 0) + _41.Load(_1772 * 4 + 0)))
            {
                _1649 = false;
            }
            else
            {
                if (_1707)
                {
                    _1649 = true;
                }
                else
                {
                    if (_1715)
                    {
                        if (!((_41.Load((_1771 + 2u) * 4 + 0) & 1u) != 0u))
                        {
                            if (_41.Load(_1775 * 4 + 0) != 4294967295u)
                            {
                                _1657 = !_1653;
                            }
                            else
                            {
                                _1657 = false;
                            }
                            _1655 = _1657;
                        }
                        else
                        {
                            _1655 = true;
                        }
                        _1649 = _1655;
                    }
                    else
                    {
                        uint _1819 = _38_m0._m17 + ((_41.Load(_1729 * 4 + 0) + _41.Load(_1772 * 4 + 0)) * 8u);
                        _1651 = _41.Load((_1819 + 5u) * 4 + 0);
                        if (_321(float3(asfloat(_41.Load((_1819 + 0u) * 4 + 0)), asfloat(_41.Load((_1819 + 1u) * 4 + 0)), asfloat(_41.Load((_1819 + 2u) * 4 + 0))), asfloat(_41.Load((_1819 + 3u) * 4 + 0)), asfloat(_41.Load((_1819 + 4u) * 4 + 0)), _1702._m0, _1704) <= _38_m0._m6)
                        {
                            _1649 = false;
                        }
                        else
                        {
                            if (_41.Load(_1775 * 4 + 0) != 4294967295u)
                            {
                                _1659 = _1653;
                            }
                            else
                            {
                                _1659 = false;
                            }
                            if (_1659)
                            {
                                uint _1863 = _38_m0._m17 + ((_41.Load(_1729 * 4 + 0) + _41.Load(_1775 * 4 + 0)) * 8u);
                                if (_321(float3(asfloat(_41.Load((_1863 + 0u) * 4 + 0)), asfloat(_41.Load((_1863 + 1u) * 4 + 0)), asfloat(_41.Load((_1863 + 2u) * 4 + 0))), asfloat(_41.Load((_1863 + 3u) * 4 + 0)), asfloat(_41.Load((_1863 + 4u) * 4 + 0)), _1702._m0, _1704) > _38_m0._m6)
                                {
                                    _1649 = false;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!_1649)
        {
            continue;
        }
        _10 _1898;
        _1898._m0 = _44.Load4(_1757 * 64 + 0);
        _1898._m1 = asfloat(_44.Load4(_1757 * 64 + 16));
        _1898._m2 = asfloat(_44.Load4(_1757 * 64 + 32));
        _1898._m3 = asfloat(_44.Load4(_1757 * 64 + 48));
        float3 _1909 = mul(float4(float3(_1898._m2.w, _1898._m3.x, _1898._m3.y), 1.0f), _1702._m0).xyz;
        float _1912 = _1898._m3.z * _1704;
        uint _1915 = _377(_1898._m0.w);
        if (!_1707)
        {
            _1661 = _38_m0._m21 != 0u;
        }
        else
        {
            _1661 = false;
        }
        if (_1661)
        {
            if (!_192(_1909, _1912, _1734))
            {
                _1649 = false;
            }
        }
        if (_1649)
        {
            _1663 = !_1707;
        }
        else
        {
            _1663 = false;
        }
        if (_1663)
        {
            _1665 = _38_m0._m22 != 0u;
        }
        else
        {
            _1665 = false;
        }
        if (_1665)
        {
            if (_1898._m2.z < 0.999000012874603271484375f)
            {
                float3 _1959 = float3(_1898._m1.w, _1898._m2.x, _1898._m2.y);
                if (length(_1959) > 9.9999997473787516355514526367188e-05f)
                {
                    float3 _1971 = mul(float4(_1959, 0.0f), _1702._m0).xyz;
                    float _1972 = length(_1971);
                    if (_1972 > 9.9999997473787516355514526367188e-06f)
                    {
                        float3 _1981 = mul(float4(_1898._m1.xyz, 1.0f), _1702._m0).xyz - _38_m0._m3.xyz;
                        float _1982 = length(_1981);
                        if (_1982 > 9.9999997473787516355514526367188e-05f)
                        {
                            if (dot(_1981 / _1982.xxx, _1971 / _1972.xxx) >= _1898._m2.z)
                            {
                                _1649 = false;
                            }
                        }
                    }
                }
            }
        }
        if (_1649)
        {
            _1667 = !_1707;
        }
        else
        {
            _1667 = false;
        }
        if (_1667)
        {
            _1669 = !_1711;
        }
        else
        {
            _1669 = false;
        }
        if (_1669)
        {
            _1671 = _1723;
        }
        else
        {
            _1671 = false;
        }
        if (_1671)
        {
            if (_839(_1909, _1912, _1727))
            {
                uint _2012;
                _47.InterlockedAdd(56, 1u, _2012);
                if ((_38_m0._m15 & 16u) != 0u)
                {
                    _1673 = _2012 < _38_m0._m10;
                }
                else
                {
                    _1673 = false;
                }
                if (_1673)
                {
                    uint _2036 = (_38_m0._m20 + (_38_m0._m11 * 4u)) + (_38_m0._m10 * 2u);
                    _50.Store(((_2036 + (_2012 * 2u)) + 0u) * 4 + 0, _1691);
                    _50.Store(((_2036 + (_2012 * 2u)) + 1u) * 4 + 0, _1757);
                }
                _1649 = false;
            }
        }
        if (_1649)
        {
            if (_1711)
            {
                if (_1719)
                {
                    uint _2060;
                    _47.InterlockedAdd(24, 1u, _2060);
                    if (_2060 < min(_38_m0._m9, (_38_m0._m20 >> 1u)))
                    {
                        uint _2066;
                        _47.InterlockedAdd((8u + _1915) * 4 + 0, 1u, _2066);
                        _50.Store(((_2060 * 2u) + 0u) * 4 + 0, _1691);
                        _50.Store(((_2060 * 2u) + 1u) * 4 + 0, _1757);
                    }
                }
                else
                {
                    uint _2074;
                    _47.InterlockedAdd(24, 1u, _2074);
                    if (_2074 < _38_m0._m9)
                    {
                        _53.Store(((_2074 * 2u) + 0u) * 4 + 0, _1691);
                        _53.Store(((_2074 * 2u) + 1u) * 4 + 0, _1757);
                    }
                }
            }
            else
            {
                uint _2087;
                _56.InterlockedAdd(0, 1u, _2087);
                if (_2087 < _38_m0._m9)
                {
                    _937(_2087, 1u, _1757, _1691, _1651, _38_m0._m12, _1909, _1912, _1915);
                }
            }
        }
        continue;
    }
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationIndex = stage_input.gl_LocalInvocationIndex;
    comp_main();
}

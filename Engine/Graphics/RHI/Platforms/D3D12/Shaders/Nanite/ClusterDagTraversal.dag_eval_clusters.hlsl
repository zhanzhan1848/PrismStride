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

float _302(float4x4 _301)
{
    return max(max(length(_301[0].xyz), length(_301[1].xyz)), length(_301[2].xyz));
}

float4 _96(float4 _95)
{
    float _115 = sqrt(((_95.xyz.x * _95.xyz.x) + (_95.xyz.y * _95.xyz.y)) + (_95.xyz.z * _95.xyz.z));
    if (_115 > 9.9999999747524270787835121154785e-07f)
    {
        return float4(_95.xyz / _115.xxx, _95.w / _115);
    }
    return float4(0.0f, 0.0f, 0.0f, 1.0f);
}

void _126(out float4 spvReturnValue[6], float4x4 _125)
{
    float4 _128[6] = _130;
    float4 _140 = float4(_125[0].x, _125[1].x, _125[2].x, _125[3].x);
    float4 _149 = float4(_125[0].y, _125[1].y, _125[2].y, _125[3].y);
    float4 _158 = float4(_125[0].z, _125[1].z, _125[2].z, _125[3].z);
    float4 _167 = float4(_125[0].w, _125[1].w, _125[2].w, _125[3].w);
    _128[0u] = _96(_167 + _140);
    _128[1u] = _96(_167 - _140);
    _128[2u] = _96(_167 + _149);
    _128[3u] = _96(_167 - _149);
    _128[4u] = _96(_158);
    _128[5u] = _96(_167 - _158);
    spvReturnValue = _128;
}

bool _67(uint _66)
{
    uint _85 = (_39_m0._m18 + (_39_m0._m14 * 4u)) + _66;
    uint _86;
    _42.GetDimensions(_86);
    _86 = (_86 - 0) / 4;
    if (_85 >= _86)
    {
        return true;
    }
    return _42.Load(_85 * 4 + 0) != 0u;
}

float _322(float3 _317, float _318, float _319, float4x4 _320, float _321)
{
    bool _329 = false;
    if (_319 >= 1000000015047466219876688855040.0f)
    {
        return 9.9999996802856924650656260769173e+37f;
    }
    if (!(_319 <= 0.0f))
    {
        _329 = _321 <= 0.0f;
    }
    else
    {
        _329 = true;
    }
    if (_329)
    {
        return 0.0f;
    }
    float _345 = _319 * _321;
    if (_39_m0._m23 > 0.0f)
    {
        return _345 / max(_39_m0._m23, 1.0000000116860974230803549289703e-07f);
    }
    return (_345 / max(length(mul(float4(_317, 1.0f), _320).xyz - _39_m0._m3.xyz) - (_318 * _321), _39_m0._m4)) * (_39_m0._m3.w * 0.5f);
}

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

bool _193(float3 _190, float _191, float4 _192[6])
{
    uint _197 = 0u;
    uint2 _208 = uint2(4294967295u, 4294967295u);
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _208.x, uint2(0u, 0u).y == _208.y)))
        {
            break;
        }
        _208 -= uint2(uint(_208.y == 0u), 1u);
        if (!(_197 < 6u))
        {
            break;
        }
        float4 _226[6] = _192;
        if (dot(_226[_197].xyz, _226[_197].xyz) > 0.25f)
        {
            if ((dot(_226[_197].xyz, _190) + _226[_197].w) < (-_191))
            {
                return false;
            }
        }
        _197++;
        continue;
    }
    return true;
}

bool _694()
{
    return (_39_m0._m15 & 16u) != 0u;
}

float4x4 _704()
{
    if (_694())
    {
        return _39_m0._m24;
    }
    return _39_m0._m0;
}

float4x4 _718()
{
    if (_694())
    {
        return _39_m0._m25;
    }
    return _39_m0._m1;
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
    spvTextureSize(_63, 0u, _482);
    if (_482 == 0u)
    {
        return false;
    }
    uint _486 = _482 - 1u;
    uint _487_dummy_parameter;
    float2 _488 = float2(spvTextureSize(_63, uint(0), _487_dummy_parameter));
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
    _420 = spvTextureSize(_63, uint(int(_418)), _527_dummy_parameter);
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
        _420 = spvTextureSize(_63, uint(int(_418)), _591_dummy_parameter);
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
    return _396 > (max(max(_63.Load(int3(int2(int(_424.x), int(_424.y)), int(_418))).x, _63.Load(int3(int2(int(_426.x), int(_424.y)), int(_418))).x), max(_63.Load(int3(int2(int(_424.x), int(_426.y)), int(_418))).x, _63.Load(int3(int2(int(_426.x), int(_426.y)), int(_418))).x)) + 9.9999997473787516355514526367188e-06f);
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
    if (((_852.z * _39_m0._m7) - _837) <= max(_39_m0._m4, 9.9999997473787516355514526367188e-05f))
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
    _54.Store((_943 + 0u) * 4 + 0, _929);
    _54.Store((_943 + 1u) * 4 + 0, _930);
    _54.Store((_943 + 2u) * 4 + 0, _931);
    _54.Store((_943 + 3u) * 4 + 0, _932);
    _54.Store((_943 + 4u) * 4 + 0, _933);
    _54.Store((_943 + 5u) * 4 + 0, asuint(_934.x));
    _54.Store((_943 + 6u) * 4 + 0, asuint(_934.y));
    _54.Store((_943 + 7u) * 4 + 0, asuint(_934.z));
    _54.Store((_943 + 8u) * 4 + 0, asuint(_935));
    _54.Store((_943 + 10u) * 4 + 0, _936);
}

void comp_main()
{
    bool _1683 = false;
    bool _1677 = false;
    bool _1671 = false;
    bool _1665 = false;
    uint _1659 = 0u;
    bool _1685 = false;
    bool _1679 = false;
    bool _1673 = false;
    bool _1667 = false;
    bool _1661 = false;
    bool _1681 = false;
    bool _1675 = false;
    bool _1669 = false;
    uint _1663 = 0u;
    uint2 _1751 = uint2(4294967295u, 4294967295u);
    uint _1689;
    _48.InterlockedAdd(8, 0, _1689);
    if (gl_WorkGroupID.x >= min(_1689, _39_m0._m11))
    {
        return;
    }
    uint _1700 = _39_m0._m20 + (gl_WorkGroupID.x * 4u);
    uint _1701 = _1700 + 0u;
    uint _1703 = _51.Load(_1701 * 4 + 0);
    uint _1704 = _1700 + 1u;
    uint _1706 = _51.Load(_1704 * 4 + 0);
    uint _1707 = _1700 + 2u;
    uint _1710 = _1700 + 3u;
    _9 _1714;
    _1714._m0 = asfloat(uint4x4(_33.Load4(_1703 * 192 + 0), _33.Load4(_1703 * 192 + 16), _33.Load4(_1703 * 192 + 32), _33.Load4(_1703 * 192 + 48)));
    _1714._m1 = asfloat(uint4x4(_33.Load4(_1703 * 192 + 64), _33.Load4(_1703 * 192 + 80), _33.Load4(_1703 * 192 + 96), _33.Load4(_1703 * 192 + 112)));
    _1714._m2 = _33.Load4(_1703 * 192 + 128);
    _1714._m3 = _33.Load4(_1703 * 192 + 144);
    _1714._m4 = asfloat(_33.Load(_1703 * 192 + 160));
    _1714._m5 = asfloat(_33.Load(_1703 * 192 + 164));
    _1714._m6 = asfloat(_33.Load(_1703 * 192 + 168));
    _1714._m7 = asfloat(_33.Load(_1703 * 192 + 172));
    _1714._m8 = asfloat(_33.Load(_1703 * 192 + 176));
    _1714._m9 = _33.Load(_1703 * 192 + 180);
    _1714._m10 = _33.Load(_1703 * 192 + 184);
    _1714._m11 = _33.Load(_1703 * 192 + 188);
    float _1716 = _302(_1714._m0);
    bool _1719 = _39_m0._m13 != 0u;
    bool _1723 = (_39_m0._m15 & 1u) != 0u;
    bool _1727 = (_39_m0._m15 & 2u) != 0u;
    bool _1731 = (_39_m0._m15 & 4u) != 0u;
    bool _1735 = (_39_m0._m15 & 8u) != 0u;
    uint _1739 = (_39_m0._m15 >> 8u) & 255u;
    uint _1741 = (_1703 * 8u) + 2u;
    float4 _1746[6];
    _126(_1746, _39_m0._m2);
    _1659 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _1751.x, uint2(0u, 0u).y == _1751.y)))
        {
            break;
        }
        _1751 -= uint2(uint(_1751.y == 0u), 1u);
        if (!(_1659 < _51.Load(_1707 * 4 + 0)))
        {
            break;
        }
        uint _1768 = _1659;
        uint _1769 = _1706 + _1768;
        _1659 += 64u;
        if (_1769 >= _39_m0._m14)
        {
            continue;
        }
        _1661 = true;
        _1663 = 0u;
        if (_51.Load(_1710 * 4 + 0) != 0u)
        {
            uint _1783 = _39_m0._m18 + (_1769 * 4u);
            uint _1784 = _1783 + 0u;
            uint _1787 = _1783 + 1u;
            if (!(_42.Load(_1787 * 4 + 0) == 4294967295u))
            {
                _1665 = _67(_42.Load(_1741 * 4 + 0) + _42.Load(_1787 * 4 + 0));
            }
            else
            {
                _1665 = true;
            }
            if (!_67(_42.Load(_1741 * 4 + 0) + _42.Load(_1784 * 4 + 0)))
            {
                _1661 = false;
            }
            else
            {
                if (_1719)
                {
                    _1661 = true;
                }
                else
                {
                    if (_1727)
                    {
                        if (!((_42.Load((_1783 + 2u) * 4 + 0) & 1u) != 0u))
                        {
                            if (_42.Load(_1787 * 4 + 0) != 4294967295u)
                            {
                                _1669 = !_1665;
                            }
                            else
                            {
                                _1669 = false;
                            }
                            _1667 = _1669;
                        }
                        else
                        {
                            _1667 = true;
                        }
                        _1661 = _1667;
                    }
                    else
                    {
                        uint _1831 = _39_m0._m17 + ((_42.Load(_1741 * 4 + 0) + _42.Load(_1784 * 4 + 0)) * 8u);
                        _1663 = _42.Load((_1831 + 5u) * 4 + 0);
                        if (_322(float3(asfloat(_42.Load((_1831 + 0u) * 4 + 0)), asfloat(_42.Load((_1831 + 1u) * 4 + 0)), asfloat(_42.Load((_1831 + 2u) * 4 + 0))), asfloat(_42.Load((_1831 + 3u) * 4 + 0)), asfloat(_42.Load((_1831 + 4u) * 4 + 0)), _1714._m0, _1716) <= _39_m0._m6)
                        {
                            _1661 = false;
                        }
                        else
                        {
                            if (_42.Load(_1787 * 4 + 0) != 4294967295u)
                            {
                                _1671 = _1665;
                            }
                            else
                            {
                                _1671 = false;
                            }
                            if (_1671)
                            {
                                uint _1875 = _39_m0._m17 + ((_42.Load(_1741 * 4 + 0) + _42.Load(_1787 * 4 + 0)) * 8u);
                                if (_322(float3(asfloat(_42.Load((_1875 + 0u) * 4 + 0)), asfloat(_42.Load((_1875 + 1u) * 4 + 0)), asfloat(_42.Load((_1875 + 2u) * 4 + 0))), asfloat(_42.Load((_1875 + 3u) * 4 + 0)), asfloat(_42.Load((_1875 + 4u) * 4 + 0)), _1714._m0, _1716) > _39_m0._m6)
                                {
                                    _1661 = false;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!_1661)
        {
            continue;
        }
        _10 _1910;
        _1910._m0 = _45.Load4(_1769 * 64 + 0);
        _1910._m1 = asfloat(_45.Load4(_1769 * 64 + 16));
        _1910._m2 = asfloat(_45.Load4(_1769 * 64 + 32));
        _1910._m3 = asfloat(_45.Load4(_1769 * 64 + 48));
        float3 _1921 = mul(float4(float3(_1910._m2.w, _1910._m3.x, _1910._m3.y), 1.0f), _1714._m0).xyz;
        float _1924 = _1910._m3.z * _1716;
        uint _1927 = _378(_1910._m0.w);
        if (!_1719)
        {
            _1673 = _39_m0._m21 != 0u;
        }
        else
        {
            _1673 = false;
        }
        if (_1673)
        {
            if (!_193(_1921, _1924, _1746))
            {
                _1661 = false;
            }
        }
        if (_1661)
        {
            _1675 = !_1719;
        }
        else
        {
            _1675 = false;
        }
        if (_1675)
        {
            _1677 = _39_m0._m22 != 0u;
        }
        else
        {
            _1677 = false;
        }
        if (_1677)
        {
            if (_1910._m2.z < 0.999000012874603271484375f)
            {
                float3 _1971 = float3(_1910._m1.w, _1910._m2.x, _1910._m2.y);
                if (length(_1971) > 9.9999997473787516355514526367188e-05f)
                {
                    float3 _1983 = mul(float4(_1971, 0.0f), _1714._m0).xyz;
                    float _1984 = length(_1983);
                    if (_1984 > 9.9999997473787516355514526367188e-06f)
                    {
                        float3 _1993 = mul(float4(_1910._m1.xyz, 1.0f), _1714._m0).xyz - _39_m0._m3.xyz;
                        float _1994 = length(_1993);
                        if (_1994 > 9.9999997473787516355514526367188e-05f)
                        {
                            if (dot(_1993 / _1994.xxx, _1983 / _1984.xxx) >= _1910._m2.z)
                            {
                                _1661 = false;
                            }
                        }
                    }
                }
            }
        }
        if (_1661)
        {
            _1679 = !_1719;
        }
        else
        {
            _1679 = false;
        }
        if (_1679)
        {
            _1681 = !_1723;
        }
        else
        {
            _1681 = false;
        }
        if (_1681)
        {
            _1683 = _1735;
        }
        else
        {
            _1683 = false;
        }
        if (_1683)
        {
            if (_839(_1921, _1924, _1739))
            {
                uint _2024;
                _48.InterlockedAdd(56, 1u, _2024);
                if ((_39_m0._m15 & 16u) != 0u)
                {
                    _1685 = _2024 < _39_m0._m10;
                }
                else
                {
                    _1685 = false;
                }
                if (_1685)
                {
                    uint _2048 = (_39_m0._m20 + (_39_m0._m11 * 4u)) + (_39_m0._m10 * 2u);
                    _51.Store(((_2048 + (_2024 * 2u)) + 0u) * 4 + 0, _1703);
                    _51.Store(((_2048 + (_2024 * 2u)) + 1u) * 4 + 0, _1769);
                }
                _1661 = false;
            }
        }
        if (_1661)
        {
            if (_1723)
            {
                if (_1731)
                {
                    uint _2072;
                    _48.InterlockedAdd(24, 1u, _2072);
                    if (_2072 < min(_39_m0._m9, (_39_m0._m20 >> 1u)))
                    {
                        uint _2078;
                        _48.InterlockedAdd((8u + _1927) * 4 + 0, 1u, _2078);
                        _51.Store(((_2072 * 2u) + 0u) * 4 + 0, _1703);
                        _51.Store(((_2072 * 2u) + 1u) * 4 + 0, _1769);
                    }
                }
                else
                {
                    uint _2086;
                    _48.InterlockedAdd(24, 1u, _2086);
                    if (_2086 < _39_m0._m9)
                    {
                        _54.Store(((_2086 * 2u) + 0u) * 4 + 0, _1703);
                        _54.Store(((_2086 * 2u) + 1u) * 4 + 0, _1769);
                    }
                }
            }
            else
            {
                uint _2099;
                _57.InterlockedAdd(0, 1u, _2099);
                if (_2099 < _39_m0._m9)
                {
                    _937(_2099, 1u, _1769, _1703, _1663, _39_m0._m12, _1921, _1924, _1927);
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

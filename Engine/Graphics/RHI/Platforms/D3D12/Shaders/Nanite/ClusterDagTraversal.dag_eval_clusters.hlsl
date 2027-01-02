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
    bool _1694 = false;
    bool _1688 = false;
    bool _1682 = false;
    bool _1676 = false;
    uint _1670 = 0u;
    bool _1692 = false;
    bool _1686 = false;
    bool _1680 = false;
    uint _1674 = 0u;
    bool _1668 = false;
    bool _1696 = false;
    bool _1690 = false;
    bool _1684 = false;
    bool _1678 = false;
    bool _1672 = false;
    uint2 _1769 = uint2(4294967295u, 4294967295u);
    uint _1700;
    _48.InterlockedAdd(8, 0, _1700);
    if (gl_WorkGroupID.x >= min(_1700, _39_m0._m11))
    {
        return;
    }
    uint _1711 = _39_m0._m20 + (gl_WorkGroupID.x * 4u);
    uint _1712 = _1711 + 0u;
    uint _1714 = _51.Load(_1712 * 4 + 0);
    uint _1715 = _1711 + 1u;
    uint _1717 = _51.Load(_1715 * 4 + 0);
    uint _1718 = _1711 + 2u;
    uint _1721 = _1711 + 3u;
    _9 _1725;
    _1725._m0 = asfloat(uint4x4(_33.Load4(_1714 * 192 + 0), _33.Load4(_1714 * 192 + 16), _33.Load4(_1714 * 192 + 32), _33.Load4(_1714 * 192 + 48)));
    _1725._m1 = asfloat(uint4x4(_33.Load4(_1714 * 192 + 64), _33.Load4(_1714 * 192 + 80), _33.Load4(_1714 * 192 + 96), _33.Load4(_1714 * 192 + 112)));
    _1725._m2 = _33.Load4(_1714 * 192 + 128);
    _1725._m3 = _33.Load4(_1714 * 192 + 144);
    _1725._m4 = asfloat(_33.Load(_1714 * 192 + 160));
    _1725._m5 = asfloat(_33.Load(_1714 * 192 + 164));
    _1725._m6 = asfloat(_33.Load(_1714 * 192 + 168));
    _1725._m7 = asfloat(_33.Load(_1714 * 192 + 172));
    _1725._m8 = asfloat(_33.Load(_1714 * 192 + 176));
    _1725._m9 = _33.Load(_1714 * 192 + 180);
    _1725._m10 = _33.Load(_1714 * 192 + 184);
    _1725._m11 = _33.Load(_1714 * 192 + 188);
    float _1727 = _302(_1725._m0);
    bool _1730 = _39_m0._m13 != 0u;
    bool _1734 = (_39_m0._m15 & 1u) != 0u;
    bool _1738 = (_39_m0._m15 & 2u) != 0u;
    bool _1742 = (_39_m0._m15 & 4u) != 0u;
    if ((_39_m0._m15 & 8u) != 0u)
    {
        _1668 = (_1725._m9 & 2u) == 0u;
    }
    else
    {
        _1668 = false;
    }
    uint _1757 = (_39_m0._m15 >> 8u) & 255u;
    uint _1759 = (_1714 * 8u) + 2u;
    float4 _1764[6];
    _126(_1764, _39_m0._m2);
    _1670 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _1769.x, uint2(0u, 0u).y == _1769.y)))
        {
            break;
        }
        _1769 -= uint2(uint(_1769.y == 0u), 1u);
        if (!(_1670 < _51.Load(_1718 * 4 + 0)))
        {
            break;
        }
        uint _1786 = _1670;
        uint _1787 = _1717 + _1786;
        _1670 += 64u;
        if (_1787 >= _39_m0._m14)
        {
            continue;
        }
        _1672 = true;
        _1674 = 0u;
        if (_51.Load(_1721 * 4 + 0) != 0u)
        {
            uint _1801 = _39_m0._m18 + (_1787 * 4u);
            uint _1802 = _1801 + 0u;
            uint _1805 = _1801 + 1u;
            if (!(_42.Load(_1805 * 4 + 0) == 4294967295u))
            {
                _1676 = _67(_42.Load(_1759 * 4 + 0) + _42.Load(_1805 * 4 + 0));
            }
            else
            {
                _1676 = true;
            }
            if (!_67(_42.Load(_1759 * 4 + 0) + _42.Load(_1802 * 4 + 0)))
            {
                _1672 = false;
            }
            else
            {
                if (_1730)
                {
                    _1672 = true;
                }
                else
                {
                    if (_1738)
                    {
                        if (!((_42.Load((_1801 + 2u) * 4 + 0) & 1u) != 0u))
                        {
                            if (_42.Load(_1805 * 4 + 0) != 4294967295u)
                            {
                                _1680 = !_1676;
                            }
                            else
                            {
                                _1680 = false;
                            }
                            _1678 = _1680;
                        }
                        else
                        {
                            _1678 = true;
                        }
                        _1672 = _1678;
                    }
                    else
                    {
                        uint _1849 = _39_m0._m17 + ((_42.Load(_1759 * 4 + 0) + _42.Load(_1802 * 4 + 0)) * 8u);
                        _1674 = _42.Load((_1849 + 5u) * 4 + 0);
                        if (_322(float3(asfloat(_42.Load((_1849 + 0u) * 4 + 0)), asfloat(_42.Load((_1849 + 1u) * 4 + 0)), asfloat(_42.Load((_1849 + 2u) * 4 + 0))), asfloat(_42.Load((_1849 + 3u) * 4 + 0)), asfloat(_42.Load((_1849 + 4u) * 4 + 0)), _1725._m0, _1727) <= _39_m0._m6)
                        {
                            _1672 = false;
                        }
                        else
                        {
                            if (_42.Load(_1805 * 4 + 0) != 4294967295u)
                            {
                                _1682 = _1676;
                            }
                            else
                            {
                                _1682 = false;
                            }
                            if (_1682)
                            {
                                uint _1893 = _39_m0._m17 + ((_42.Load(_1759 * 4 + 0) + _42.Load(_1805 * 4 + 0)) * 8u);
                                if (_322(float3(asfloat(_42.Load((_1893 + 0u) * 4 + 0)), asfloat(_42.Load((_1893 + 1u) * 4 + 0)), asfloat(_42.Load((_1893 + 2u) * 4 + 0))), asfloat(_42.Load((_1893 + 3u) * 4 + 0)), asfloat(_42.Load((_1893 + 4u) * 4 + 0)), _1725._m0, _1727) > _39_m0._m6)
                                {
                                    _1672 = false;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!_1672)
        {
            continue;
        }
        _10 _1928;
        _1928._m0 = _45.Load4(_1787 * 64 + 0);
        _1928._m1 = asfloat(_45.Load4(_1787 * 64 + 16));
        _1928._m2 = asfloat(_45.Load4(_1787 * 64 + 32));
        _1928._m3 = asfloat(_45.Load4(_1787 * 64 + 48));
        float3 _1939 = mul(float4(float3(_1928._m2.w, _1928._m3.x, _1928._m3.y), 1.0f), _1725._m0).xyz;
        float _1942 = _1928._m3.z * _1727;
        uint _1945 = _378(_1928._m0.w);
        if (!_1730)
        {
            _1684 = _39_m0._m21 != 0u;
        }
        else
        {
            _1684 = false;
        }
        if (_1684)
        {
            if (!_193(_1939, _1942, _1764))
            {
                _1672 = false;
            }
        }
        if (_1672)
        {
            _1686 = !_1730;
        }
        else
        {
            _1686 = false;
        }
        if (_1686)
        {
            _1688 = _39_m0._m22 != 0u;
        }
        else
        {
            _1688 = false;
        }
        if (_1688)
        {
            if (_1928._m2.z < 0.999000012874603271484375f)
            {
                float3 _1989 = float3(_1928._m1.w, _1928._m2.x, _1928._m2.y);
                if (length(_1989) > 9.9999997473787516355514526367188e-05f)
                {
                    float3 _2001 = mul(float4(_1989, 0.0f), _1725._m0).xyz;
                    float _2002 = length(_2001);
                    if (_2002 > 9.9999997473787516355514526367188e-06f)
                    {
                        float3 _2011 = mul(float4(_1928._m1.xyz, 1.0f), _1725._m0).xyz - _39_m0._m3.xyz;
                        float _2012 = length(_2011);
                        if (_2012 > 9.9999997473787516355514526367188e-05f)
                        {
                            if (dot(_2011 / _2012.xxx, _2001 / _2002.xxx) >= _1928._m2.z)
                            {
                                _1672 = false;
                            }
                        }
                    }
                }
            }
        }
        if (_1672)
        {
            _1690 = !_1730;
        }
        else
        {
            _1690 = false;
        }
        if (_1690)
        {
            _1692 = !_1734;
        }
        else
        {
            _1692 = false;
        }
        if (_1692)
        {
            _1694 = _1668;
        }
        else
        {
            _1694 = false;
        }
        if (_1694)
        {
            if (_839(_1939, _1942, _1757))
            {
                uint _2042;
                _48.InterlockedAdd(56, 1u, _2042);
                if ((_39_m0._m15 & 16u) != 0u)
                {
                    _1696 = _2042 < _39_m0._m10;
                }
                else
                {
                    _1696 = false;
                }
                if (_1696)
                {
                    uint _2066 = (_39_m0._m20 + (_39_m0._m11 * 4u)) + (_39_m0._m10 * 2u);
                    _51.Store(((_2066 + (_2042 * 2u)) + 0u) * 4 + 0, _1714);
                    _51.Store(((_2066 + (_2042 * 2u)) + 1u) * 4 + 0, _1787);
                }
                _1672 = false;
            }
        }
        if (_1672)
        {
            if (_1734)
            {
                if (_1742)
                {
                    uint _2090;
                    _48.InterlockedAdd(24, 1u, _2090);
                    if (_2090 < min(_39_m0._m9, (_39_m0._m20 >> 1u)))
                    {
                        uint _2096;
                        _48.InterlockedAdd((8u + _1945) * 4 + 0, 1u, _2096);
                        _51.Store(((_2090 * 2u) + 0u) * 4 + 0, _1714);
                        _51.Store(((_2090 * 2u) + 1u) * 4 + 0, _1787);
                    }
                }
                else
                {
                    uint _2104;
                    _48.InterlockedAdd(24, 1u, _2104);
                    if (_2104 < _39_m0._m9)
                    {
                        _54.Store(((_2104 * 2u) + 0u) * 4 + 0, _1714);
                        _54.Store(((_2104 * 2u) + 1u) * 4 + 0, _1787);
                    }
                }
            }
            else
            {
                uint _2117;
                _57.InterlockedAdd(0, 1u, _2117);
                if (_2117 < _39_m0._m9)
                {
                    _937(_2117, 1u, _1787, _1714, _1674, _39_m0._m12, _1939, _1942, _1945);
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

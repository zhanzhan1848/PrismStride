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

bool _251(float3 _248, float3 _249, float4 _250[6])
{
    uint _253 = 0u;
    uint2 _259 = uint2(4294967295u, 4294967295u);
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _259.x, uint2(0u, 0u).y == _259.y)))
        {
            break;
        }
        _259 -= uint2(uint(_259.y == 0u), 1u);
        if (!(_253 < 6u))
        {
            break;
        }
        float4 _277[6] = _250;
        if (dot(_277[_253].xyz, _277[_253].xyz) > 0.25f)
        {
            if ((dot(_277[_253].xyz, _248) + _277[_253].w) < (-dot(abs(_277[_253].xyz), _249)))
            {
                return false;
            }
        }
        _253++;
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

bool _734(float3 _730, float3 _731, float4x4 _732, uint _733)
{
    float2 _743 = (-1000000015047466219876688855040.0f).xx;
    uint _745 = 0u;
    float2 _742 = 1000000015047466219876688855040.0f.xx;
    float _744 = 1.0f;
    uint2 _756 = uint2(4294967295u, 4294967295u);
    float _749 = max(_39_m0._m4, 9.9999997473787516355514526367188e-05f);
    float4x4 _750 = _704();
    float4x4 _751 = _718();
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _756.x, uint2(0u, 0u).y == _756.y)))
        {
            break;
        }
        _756 -= uint2(uint(_756.y == 0u), 1u);
        if (!(_745 < 8u))
        {
            break;
        }
        float3 _801 = mul(float4(mul(float4(_730 + float3(((_745 & 1u) != 0u) ? _731.x : (-_731.x), ((_745 & 2u) != 0u) ? _731.y : (-_731.y), ((_745 & 4u) != 0u) ? _731.z : (-_731.z)), 1.0f), _732).xyz, 1.0f), _750).xyz;
        if ((_801.z * _39_m0._m7) <= _749)
        {
            return false;
        }
        float4 _811 = mul(float4(_801, 1.0f), _751);
        if (_811.w <= 9.9999997473787516355514526367188e-06f)
        {
            return false;
        }
        float3 _819 = _811.xyz / _811.w.xxx;
        _742 = min(_742, _819.xy);
        _743 = max(_743, _819.xy);
        _744 = min(_744, _819.z);
        _745++;
        continue;
    }
    return _398(_742, _743, _744, _733);
}

void comp_main()
{
    bool _1345 = false;
    bool _1339 = false;
    bool _1343 = false;
    bool _1337 = false;
    bool _1341 = false;
    uint _1349;
    _48.InterlockedAdd(16, 0, _1349);
    uint _1351;
    _48.InterlockedAdd(_1349 * 4 + 0, 0, _1351);
    uint _1356 = gl_GlobalInvocationID.x >> 2u;
    uint _1358 = gl_GlobalInvocationID.x & 3u;
    if (_1356 >= min(_1351, _39_m0._m10))
    {
        return;
    }
    uint _1366 = (_1349 != 0u) ? _39_m0._m19 : 0u;
    uint _1369 = (_1366 + (_1356 * 2u)) + 0u;
    uint _1371 = _51.Load(_1369 * 4 + 0);
    uint _1376 = _51.Load(((_1366 + (_1356 * 2u)) + 1u) * 4 + 0);
    if (_1358 == 0u)
    {
        uint _1380;
        _48.InterlockedAdd(12, 1u, _1380);
    }
    uint _1387 = (_39_m0._m16 + (_1376 * 48u)) + (_1358 * 12u);
    uint _1388 = _1387 + 11u;
    uint _1390 = _42.Load(_1388 * 4 + 0);
    if (_1390 == 4294967295u)
    {
        return;
    }
    _9 _1395;
    _1395._m0 = asfloat(uint4x4(_33.Load4(_1371 * 192 + 0), _33.Load4(_1371 * 192 + 16), _33.Load4(_1371 * 192 + 32), _33.Load4(_1371 * 192 + 48)));
    _1395._m1 = asfloat(uint4x4(_33.Load4(_1371 * 192 + 64), _33.Load4(_1371 * 192 + 80), _33.Load4(_1371 * 192 + 96), _33.Load4(_1371 * 192 + 112)));
    _1395._m2 = _33.Load4(_1371 * 192 + 128);
    _1395._m3 = _33.Load4(_1371 * 192 + 144);
    _1395._m4 = asfloat(_33.Load(_1371 * 192 + 160));
    _1395._m5 = asfloat(_33.Load(_1371 * 192 + 164));
    _1395._m6 = asfloat(_33.Load(_1371 * 192 + 168));
    _1395._m7 = asfloat(_33.Load(_1371 * 192 + 172));
    _1395._m8 = asfloat(_33.Load(_1371 * 192 + 176));
    _1395._m9 = _33.Load(_1371 * 192 + 180);
    _1395._m10 = _33.Load(_1371 * 192 + 184);
    _1395._m11 = _33.Load(_1371 * 192 + 188);
    bool _1400 = _39_m0._m13 != 0u;
    if (!_1400)
    {
        _1337 = !((_39_m0._m15 & 2u) != 0u);
    }
    else
    {
        _1337 = false;
    }
    if (_1337)
    {
        if (_322(float3(asfloat(_42.Load((_1387 + 0u) * 4 + 0)), asfloat(_42.Load((_1387 + 1u) * 4 + 0)), asfloat(_42.Load((_1387 + 2u) * 4 + 0))), asfloat(_42.Load((_1387 + 3u) * 4 + 0)), asfloat(_42.Load((_1387 + 7u) * 4 + 0)), _1395._m0, _302(_1395._m0)) <= _39_m0._m6)
        {
            return;
        }
    }
    if ((_39_m0._m15 & 8u) != 0u)
    {
        _1339 = (_1395._m9 & 2u) == 0u;
    }
    else
    {
        _1339 = false;
    }
    if (!_1400)
    {
        if (!(_39_m0._m21 != 0u))
        {
            _1343 = _1339;
        }
        else
        {
            _1343 = true;
        }
        _1341 = _1343;
    }
    else
    {
        _1341 = false;
    }
    if (_1341)
    {
        float3 _1479 = float3(asfloat(_42.Load((_1387 + 4u) * 4 + 0)), asfloat(_42.Load((_1387 + 5u) * 4 + 0)), asfloat(_42.Load((_1387 + 6u) * 4 + 0)));
        float3 _1492 = float3(asfloat(_42.Load((_1387 + 8u) * 4 + 0)), asfloat(_42.Load((_1387 + 9u) * 4 + 0)), asfloat(_42.Load((_1387 + 10u) * 4 + 0)));
        if (_39_m0._m21 != 0u)
        {
            float4 _1524[6];
            _126(_1524, _39_m0._m2);
            if (!_251(mul(float4(_1479, 1.0f), _1395._m0).xyz, ((abs(_1395._m0[0].xyz) * _1492.x) + (abs(_1395._m0[1].xyz) * _1492.y)) + (abs(_1395._m0[2].xyz) * _1492.z), _1524))
            {
                return;
            }
        }
        if (_1339)
        {
            if (_734(_1479, _1492, _1395._m0, (_39_m0._m15 >> 8u) & 255u))
            {
                uint _1539;
                _48.InterlockedAdd(52, 1u, _1539);
                if ((_39_m0._m15 & 16u) != 0u)
                {
                    _1345 = _1539 < _39_m0._m10;
                }
                else
                {
                    _1345 = false;
                }
                if (_1345)
                {
                    uint _1559 = _39_m0._m20 + (_39_m0._m11 * 4u);
                    _51.Store(((_1559 + (_1539 * 2u)) + 0u) * 4 + 0, _1371);
                    _51.Store(((_1559 + (_1539 * 2u)) + 1u) * 4 + 0, _1390);
                }
                return;
            }
        }
    }
    uint _1568 = _1371 * 8u;
    if ((_1390 & 2147483648u) != 0u)
    {
        uint _1576 = _42.Load((_1568 + 3u) * 4 + 0);
        uint _1579 = (_1390 >> 24u) & 127u;
        if (_1579 == 0u)
        {
            return;
        }
        uint _1583;
        _48.InterlockedAdd(8, 1u, _1583);
        if (_1583 < _39_m0._m11)
        {
            uint _1594 = _39_m0._m20 + (_1583 * 4u);
            _51.Store((_1594 + 0u) * 4 + 0, _1371);
            _51.Store((_1594 + 1u) * 4 + 0, _1576 + (_1390 & 16777215u));
            _51.Store((_1594 + 2u) * 4 + 0, _1579);
            _51.Store((_1594 + 3u) * 4 + 0, 1u);
            return;
        }
        else
        {
            return;
        }
    }
    else
    {
        uint _1606 = _42.Load((_1568 + 1u) * 4 + 0);
        uint _1609;
        _48.InterlockedAdd((1u - _1349) * 4 + 0, 1u, _1609);
        if (_1609 < _39_m0._m10)
        {
            uint _1620 = ((1u - _1349) != 0u) ? _39_m0._m19 : 0u;
            _51.Store(((_1620 + (_1609 * 2u)) + 0u) * 4 + 0, _1371);
            _51.Store(((_1620 + (_1609 * 2u)) + 1u) * 4 + 0, _1606 + (_1390 & 16777215u));
            return;
        }
        else
        {
            return;
        }
    }
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

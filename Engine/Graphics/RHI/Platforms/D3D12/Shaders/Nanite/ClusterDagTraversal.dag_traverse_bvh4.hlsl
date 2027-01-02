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

bool _250(float3 _247, float3 _248, float4 _249[6])
{
    uint _252 = 0u;
    uint2 _258 = uint2(4294967295u, 4294967295u);
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _258.x, uint2(0u, 0u).y == _258.y)))
        {
            break;
        }
        _258 -= uint2(uint(_258.y == 0u), 1u);
        if (!(_252 < 6u))
        {
            break;
        }
        float4 _276[6] = _249;
        if (dot(_276[_252].xyz, _276[_252].xyz) > 0.25f)
        {
            if ((dot(_276[_252].xyz, _247) + _276[_252].w) < (-dot(abs(_276[_252].xyz), _248)))
            {
                return false;
            }
        }
        _252++;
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

bool _734(float3 _730, float3 _731, float4x4 _732, uint _733)
{
    float2 _743 = (-1000000015047466219876688855040.0f).xx;
    uint _745 = 0u;
    float2 _742 = 1000000015047466219876688855040.0f.xx;
    float _744 = 1.0f;
    uint2 _756 = uint2(4294967295u, 4294967295u);
    float _749 = max(_38_m0._m4, 9.9999997473787516355514526367188e-05f);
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
        if ((_801.z * _38_m0._m7) <= _749)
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
    bool _1327 = false;
    bool _1331 = false;
    bool _1325 = false;
    bool _1329 = false;
    uint _1335;
    _47.InterlockedAdd(16, 0, _1335);
    uint _1337;
    _47.InterlockedAdd(_1335 * 4 + 0, 0, _1337);
    uint _1342 = gl_GlobalInvocationID.x >> 2u;
    uint _1344 = gl_GlobalInvocationID.x & 3u;
    if (_1342 >= min(_1337, _38_m0._m10))
    {
        return;
    }
    uint _1352 = (_1335 != 0u) ? _38_m0._m19 : 0u;
    uint _1355 = (_1352 + (_1342 * 2u)) + 0u;
    uint _1357 = _50.Load(_1355 * 4 + 0);
    uint _1362 = _50.Load(((_1352 + (_1342 * 2u)) + 1u) * 4 + 0);
    if (_1344 == 0u)
    {
        uint _1366;
        _47.InterlockedAdd(12, 1u, _1366);
    }
    uint _1373 = (_38_m0._m16 + (_1362 * 48u)) + (_1344 * 12u);
    uint _1374 = _1373 + 11u;
    uint _1376 = _41.Load(_1374 * 4 + 0);
    if (_1376 == 4294967295u)
    {
        return;
    }
    _9 _1381;
    _1381._m0 = asfloat(uint4x4(_32.Load4(_1357 * 192 + 0), _32.Load4(_1357 * 192 + 16), _32.Load4(_1357 * 192 + 32), _32.Load4(_1357 * 192 + 48)));
    _1381._m1 = asfloat(uint4x4(_32.Load4(_1357 * 192 + 64), _32.Load4(_1357 * 192 + 80), _32.Load4(_1357 * 192 + 96), _32.Load4(_1357 * 192 + 112)));
    _1381._m2 = _32.Load4(_1357 * 192 + 128);
    _1381._m3 = _32.Load4(_1357 * 192 + 144);
    _1381._m4 = asfloat(_32.Load(_1357 * 192 + 160));
    _1381._m5 = asfloat(_32.Load(_1357 * 192 + 164));
    _1381._m6 = asfloat(_32.Load(_1357 * 192 + 168));
    _1381._m7 = asfloat(_32.Load(_1357 * 192 + 172));
    _1381._m8 = asfloat(_32.Load(_1357 * 192 + 176));
    _1381._m9 = _32.Load(_1357 * 192 + 180);
    _1381._m10 = _32.Load(_1357 * 192 + 184);
    _1381._m11 = _32.Load(_1357 * 192 + 188);
    bool _1386 = _38_m0._m13 != 0u;
    if (!_1386)
    {
        _1325 = !((_38_m0._m15 & 2u) != 0u);
    }
    else
    {
        _1325 = false;
    }
    if (_1325)
    {
        if (_321(float3(asfloat(_41.Load((_1373 + 0u) * 4 + 0)), asfloat(_41.Load((_1373 + 1u) * 4 + 0)), asfloat(_41.Load((_1373 + 2u) * 4 + 0))), asfloat(_41.Load((_1373 + 3u) * 4 + 0)), asfloat(_41.Load((_1373 + 7u) * 4 + 0)), _1381._m0, _301(_1381._m0)) <= _38_m0._m6)
        {
            return;
        }
    }
    bool _1430 = (_38_m0._m15 & 8u) != 0u;
    if (!_1386)
    {
        if (!(_38_m0._m21 != 0u))
        {
            _1329 = _1430;
        }
        else
        {
            _1329 = true;
        }
        _1327 = _1329;
    }
    else
    {
        _1327 = false;
    }
    if (_1327)
    {
        float3 _1458 = float3(asfloat(_41.Load((_1373 + 4u) * 4 + 0)), asfloat(_41.Load((_1373 + 5u) * 4 + 0)), asfloat(_41.Load((_1373 + 6u) * 4 + 0)));
        float3 _1471 = float3(asfloat(_41.Load((_1373 + 8u) * 4 + 0)), asfloat(_41.Load((_1373 + 9u) * 4 + 0)), asfloat(_41.Load((_1373 + 10u) * 4 + 0)));
        if (_38_m0._m21 != 0u)
        {
            float4 _1503[6];
            _125(_1503, _38_m0._m2);
            if (!_250(mul(float4(_1458, 1.0f), _1381._m0).xyz, ((abs(_1381._m0[0].xyz) * _1471.x) + (abs(_1381._m0[1].xyz) * _1471.y)) + (abs(_1381._m0[2].xyz) * _1471.z), _1503))
            {
                return;
            }
        }
        if (_1430)
        {
            if (_734(_1458, _1471, _1381._m0, (_38_m0._m15 >> 8u) & 255u))
            {
                uint _1518;
                _47.InterlockedAdd(52, 1u, _1518);
                if ((_38_m0._m15 & 16u) != 0u)
                {
                    _1331 = _1518 < _38_m0._m10;
                }
                else
                {
                    _1331 = false;
                }
                if (_1331)
                {
                    uint _1538 = _38_m0._m20 + (_38_m0._m11 * 4u);
                    _50.Store(((_1538 + (_1518 * 2u)) + 0u) * 4 + 0, _1357);
                    _50.Store(((_1538 + (_1518 * 2u)) + 1u) * 4 + 0, _1376);
                }
                return;
            }
        }
    }
    uint _1547 = _1357 * 8u;
    if ((_1376 & 2147483648u) != 0u)
    {
        uint _1555 = _41.Load((_1547 + 3u) * 4 + 0);
        uint _1558 = (_1376 >> 24u) & 127u;
        if (_1558 == 0u)
        {
            return;
        }
        uint _1562;
        _47.InterlockedAdd(8, 1u, _1562);
        if (_1562 < _38_m0._m11)
        {
            uint _1573 = _38_m0._m20 + (_1562 * 4u);
            _50.Store((_1573 + 0u) * 4 + 0, _1357);
            _50.Store((_1573 + 1u) * 4 + 0, _1555 + (_1376 & 16777215u));
            _50.Store((_1573 + 2u) * 4 + 0, _1558);
            _50.Store((_1573 + 3u) * 4 + 0, 1u);
            return;
        }
        else
        {
            return;
        }
    }
    else
    {
        uint _1585 = _41.Load((_1547 + 1u) * 4 + 0);
        uint _1588;
        _47.InterlockedAdd((1u - _1335) * 4 + 0, 1u, _1588);
        if (_1588 < _38_m0._m10)
        {
            uint _1599 = ((1u - _1335) != 0u) ? _38_m0._m19 : 0u;
            _50.Store(((_1599 + (_1588 * 2u)) + 0u) * 4 + 0, _1357);
            _50.Store(((_1599 + (_1588 * 2u)) + 1u) * 4 + 0, _1585 + (_1376 & 16777215u));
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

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
    bool _2282 = true;
    bool _2277 = false;
    uint _2281 = 0u;
    bool _2275 = false;
    bool _2279 = false;
    uint _2286;
    _48.InterlockedAdd(32, 0, _2286);
    uint _2288;
    _48.InterlockedAdd(36, 0, _2288);
    uint _2294 = _39_m0._m20 + (_39_m0._m11 * 4u);
    uint _2298 = _2294 + (_39_m0._m10 * 2u);
    if (gl_GlobalInvocationID.x < _2286)
    {
        uint _2304 = (_2294 + (gl_GlobalInvocationID.x * 2u)) + 0u;
        uint _2306 = _51.Load(_2304 * 4 + 0);
        uint _2309 = (_2294 + (gl_GlobalInvocationID.x * 2u)) + 1u;
        uint _2311 = _51.Load(_2309 * 4 + 0);
        if (_2306 < _39_m0._m8)
        {
            _2275 = _2311 != 4294967295u;
        }
        else
        {
            _2275 = false;
        }
        if (_2275)
        {
            uint _2322 = _2306 * 8u;
            if ((_2311 & 2147483648u) != 0u)
            {
                uint _2330 = _42.Load((_2322 + 3u) * 4 + 0);
                uint _2333 = (_2311 >> 24u) & 127u;
                if (_2333 > 0u)
                {
                    uint _2337;
                    _48.InterlockedAdd(8, 1u, _2337);
                    if (_2337 < _39_m0._m11)
                    {
                        uint _2347 = _39_m0._m20 + (_2337 * 4u);
                        _51.Store((_2347 + 0u) * 4 + 0, _2306);
                        _51.Store((_2347 + 1u) * 4 + 0, _2330 + (_2311 & 16777215u));
                        _51.Store((_2347 + 2u) * 4 + 0, _2333);
                        _51.Store((_2347 + 3u) * 4 + 0, 1u);
                    }
                }
            }
            else
            {
                uint _2359 = _42.Load((_2322 + 1u) * 4 + 0);
                uint _2361;
                _48.InterlockedAdd(0, 1u, _2361);
                if (_2361 < _39_m0._m10)
                {
                    _51.Store(((_2361 * 2u) + 0u) * 4 + 0, _2306);
                    _51.Store(((_2361 * 2u) + 1u) * 4 + 0, _2359 + (_2311 & 16777215u));
                }
            }
        }
    }
    if (gl_GlobalInvocationID.x < _2288)
    {
        uint _2381 = (_2298 + (gl_GlobalInvocationID.x * 2u)) + 0u;
        uint _2383 = _51.Load(_2381 * 4 + 0);
        uint _2386 = (_2298 + (gl_GlobalInvocationID.x * 2u)) + 1u;
        uint _2388 = _51.Load(_2386 * 4 + 0);
        if (_2383 < _39_m0._m8)
        {
            _2277 = _2388 < _39_m0._m14;
        }
        else
        {
            _2277 = false;
        }
        if (_2277)
        {
            _9 _2403;
            _2403._m0 = asfloat(uint4x4(_33.Load4(_2383 * 192 + 0), _33.Load4(_2383 * 192 + 16), _33.Load4(_2383 * 192 + 32), _33.Load4(_2383 * 192 + 48)));
            _2403._m1 = asfloat(uint4x4(_33.Load4(_2383 * 192 + 64), _33.Load4(_2383 * 192 + 80), _33.Load4(_2383 * 192 + 96), _33.Load4(_2383 * 192 + 112)));
            _2403._m2 = _33.Load4(_2383 * 192 + 128);
            _2403._m3 = _33.Load4(_2383 * 192 + 144);
            _2403._m4 = asfloat(_33.Load(_2383 * 192 + 160));
            _2403._m5 = asfloat(_33.Load(_2383 * 192 + 164));
            _2403._m6 = asfloat(_33.Load(_2383 * 192 + 168));
            _2403._m7 = asfloat(_33.Load(_2383 * 192 + 172));
            _2403._m8 = asfloat(_33.Load(_2383 * 192 + 176));
            _2403._m9 = _33.Load(_2383 * 192 + 180);
            _2403._m10 = _33.Load(_2383 * 192 + 184);
            _2403._m11 = _33.Load(_2383 * 192 + 188);
            _10 _2407;
            _2407._m0 = _45.Load4(_2388 * 64 + 0);
            _2407._m1 = asfloat(_45.Load4(_2388 * 64 + 16));
            _2407._m2 = asfloat(_45.Load4(_2388 * 64 + 32));
            _2407._m3 = asfloat(_45.Load4(_2388 * 64 + 48));
            float3 _2418 = mul(float4(float3(_2407._m2.w, _2407._m3.x, _2407._m3.y), 1.0f), _2403._m0).xyz;
            float _2421 = _2407._m3.z * _302(_2403._m0);
            if ((_39_m0._m15 & 8u) != 0u)
            {
                _2279 = _839(_2418, _2421, (_39_m0._m15 >> 8u) & 255u);
            }
            else
            {
                _2279 = false;
            }
            if (_2279)
            {
                uint _2438;
                _48.InterlockedAdd(56, 1u, _2438);
                return;
            }
            else
            {
                uint _2440 = _2383 * 8u;
                if ((_42.Load((_2440 + 7u) * 4 + 0) & 1u) != 0u)
                {
                    uint _2448 = _2440 + 2u;
                    uint _2455 = (_39_m0._m18 + (_2388 * 4u)) + 0u;
                    _2282 = _67(_42.Load(_2448 * 4 + 0) + _42.Load(_2455 * 4 + 0));
                    _2281 = _42.Load(((_39_m0._m17 + ((_42.Load(_2448 * 4 + 0) + _42.Load(_2455 * 4 + 0)) * 8u)) + 5u) * 4 + 0);
                }
                if (_2282)
                {
                    uint _2475;
                    _57.InterlockedAdd(0, 1u, _2475);
                    if (_2475 < _39_m0._m9)
                    {
                        _937(_2475, 1u, _2388, _2383, _2281, _39_m0._m12, _2418, _2421, _378(_2407._m0.w));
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

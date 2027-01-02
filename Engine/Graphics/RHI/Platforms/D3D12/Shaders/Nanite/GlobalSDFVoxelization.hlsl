struct _7
{
    float4 _m0;
    uint4 _m1;
    uint4 _m2;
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
    uint _m7;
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

cbuffer _22_21 : register(b1, space0)
{
    _7 _21_m0 : packoffset(c0);
};

ByteAddressBuffer _24 : register(t2, space0);
ByteAddressBuffer _27 : register(t3, space0);
ByteAddressBuffer _30 : register(t4, space0);
ByteAddressBuffer _33 : register(t5, space0);
ByteAddressBuffer _36 : register(t7, space0);
ByteAddressBuffer _39 : register(t8, space0);
RWByteAddressBuffer _42 : register(u9, space0);
cbuffer SPIRV_Cross_NumWorkgroups
{
    uint3 SPIRV_Cross_NumWorkgroups_1_count : packoffset(c0);
};

RWTexture3D<float> _19 : register(u0, space0);

static uint3 gl_GlobalInvocationID;
static uint gl_LocalInvocationIndex;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
    uint gl_LocalInvocationIndex : SV_GroupIndex;
};

groupshared uint _45;

uint _195(uint _197, uint _198)
{
    bool _201 = _198 == 0u;
    uint _203 = _201 ? 1u : _198;
    uint _204 = _197 / _203;
    return _204;
}

uint3 _593(uint3 _595, uint3 _596)
{
    bool3 _600 = bool3(_596.x == uint3(0u, 0u, 0u).x, _596.y == uint3(0u, 0u, 0u).y, _596.z == uint3(0u, 0u, 0u).z);
    uint3 _602 = uint3(_600.x ? uint3(1u, 1u, 1u).x : _596.x, _600.y ? uint3(1u, 1u, 1u).y : _596.y, _600.z ? uint3(1u, 1u, 1u).z : _596.z);
    uint3 _603 = _595 % _602;
    return _603;
}

uint _205(uint _206, uint _207)
{
    bool _209 = _207 == 0u;
    uint _210 = _209 ? 1u : _207;
    uint _211 = _206 % _210;
    return _211;
}

float _52(float3 _48, float3 _49, float3 _50, float3 _51)
{
    bool _70 = false;
    bool _64 = false;
    bool _57 = false;
    bool _72 = false;
    bool _66 = false;
    bool _60 = false;
    bool _74 = false;
    bool _68 = false;
    bool _62 = false;
    float3 _77 = _50 - _49;
    float3 _78 = _51 - _49;
    float3 _79 = _48 - _49;
    float _80 = dot(_77, _79);
    float _81 = dot(_78, _79);
    bool _82 = _80 <= 0.0f;
    if (_82)
    {
        bool _86 = _81 <= 0.0f;
        _57 = _86;
    }
    else
    {
        _57 = false;
    }
    if (_57)
    {
        float _90 = length(_79);
        return _90;
    }
    float3 _91 = _48 - _50;
    float _92 = dot(_77, _91);
    float _93 = dot(_78, _91);
    bool _94 = _92 >= 0.0f;
    if (_94)
    {
        bool _98 = _93 <= _92;
        _60 = _98;
    }
    else
    {
        _60 = false;
    }
    if (_60)
    {
        float _102 = length(_91);
        return _102;
    }
    float _103 = _80 * _93;
    float _104 = _92 * _81;
    float _105 = _103 - _104;
    bool _106 = _105 <= 0.0f;
    if (_106)
    {
        bool _110 = _80 >= 0.0f;
        _62 = _110;
    }
    else
    {
        _62 = false;
    }
    if (_62)
    {
        bool _115 = _92 <= 0.0f;
        _64 = _115;
    }
    else
    {
        _64 = false;
    }
    if (_64)
    {
        float _119 = _80 - _92;
        float _120 = _80 / _119;
        float3 _121 = _77 * _120;
        float3 _122 = _79 - _121;
        float _123 = length(_122);
        return _123;
    }
    float3 _124 = _48 - _51;
    float _125 = dot(_77, _124);
    float _126 = dot(_78, _124);
    bool _127 = _126 >= 0.0f;
    if (_127)
    {
        bool _131 = _125 <= _126;
        _66 = _131;
    }
    else
    {
        _66 = false;
    }
    if (_66)
    {
        float _135 = length(_124);
        return _135;
    }
    float _136 = _125 * _81;
    float _137 = _80 * _126;
    float _138 = _136 - _137;
    bool _139 = _138 <= 0.0f;
    if (_139)
    {
        bool _143 = _81 >= 0.0f;
        _68 = _143;
    }
    else
    {
        _68 = false;
    }
    if (_68)
    {
        bool _148 = _126 <= 0.0f;
        _70 = _148;
    }
    else
    {
        _70 = false;
    }
    if (_70)
    {
        float _152 = _81 - _126;
        float _153 = _81 / _152;
        float3 _154 = _78 * _153;
        float3 _155 = _79 - _154;
        float _156 = length(_155);
        return _156;
    }
    float _157 = _92 * _126;
    float _158 = _125 * _93;
    float _159 = _157 - _158;
    bool _160 = _159 <= 0.0f;
    if (_160)
    {
        float _164 = _93 - _92;
        bool _165 = _164 >= 0.0f;
        _72 = _165;
    }
    else
    {
        _72 = false;
    }
    if (_72)
    {
        float _170 = _125 - _126;
        bool _171 = _170 >= 0.0f;
        _74 = _171;
    }
    else
    {
        _74 = false;
    }
    if (_74)
    {
        float _175 = _93 - _92;
        float _176 = _93 - _92;
        float _177 = _125 - _126;
        float _178 = _176 + _177;
        float _179 = _175 / _178;
        float3 _181 = (_51 - _50) * _179;
        float3 _182 = _50 + _181;
        float3 _183 = _182 - _48;
        float _184 = length(_183);
        return _184;
    }
    float _185 = _159 + _138;
    float _186 = _185 + _105;
    float _187 = 1.0f / _186;
    float _188 = _138 * _187;
    float _189 = _105 * _187;
    float3 _190 = _77 * _188;
    float3 _191 = _79 - _190;
    float3 _192 = _78 * _189;
    float3 _193 = _191 - _192;
    float _194 = length(_193);
    return _194;
}

float _219(uint _213, _9 _214, float _215, float3 _216, float _217, float _218)
{
    float _234 = 0.0f;
    uint _237 = 0u;
    uint2 _281 = uint2(4294967295u, 4294967295u);
    _234 = _218;
    _10 _242;
    _242._m0 = _27.Load4(_213 * 64 + 0);
    _242._m1 = asfloat(_27.Load4(_213 * 64 + 16));
    _242._m2 = asfloat(_27.Load4(_213 * 64 + 32));
    _242._m3 = asfloat(_27.Load4(_213 * 64 + 48));
    float4 _243 = _242._m2;
    float _244 = _243.w;
    float4 _245 = _242._m3;
    float _246 = _245.x;
    float4 _247 = _242._m3;
    float _248 = _247.y;
    float3 _249 = float3(_244, _246, _248);
    float4 _250 = _242._m3;
    float _251 = _250.z;
    float _252 = _251 * _215;
    float4 _254 = float4(_249, 1.0f);
    float4 _255 = mul(_254, _214._m0);
    float3 _256 = _255.xyz;
    float3 _257 = _216 - _256;
    float _258 = length(_257);
    float _259 = _258 - _252;
    float _260 = _217 * 2.0f;
    bool _261 = _259 > _260;
    if (_261)
    {
        return _234;
    }
    uint4 _265 = _242._m0;
    uint _266 = _265.y;
    uint4 _267 = _242._m0;
    uint _268 = _267.w;
    uint4 _269 = _242._m0;
    uint _270 = _269.x;
    for (;;)
    {
        bool2 _284 = bool2(uint2(0u, 0u).x == _281.x, uint2(0u, 0u).y == _281.y);
        bool _285 = all(_284);
        if (_285)
        {
            break;
        }
        uint _287 = _281.y;
        bool _288 = _287 == 0u;
        uint _289 = uint(_288);
        uint2 _290 = uint2(_289, 1u);
        uint2 _291 = _281 - _290;
        _281 = _291;
        bool _293 = _237 < _268;
        if (!_293)
        {
            break;
        }
        uint _299 = _237 * 3u;
        uint _300 = _266 + _299;
        uint _301 = _195(_300, 4u);
        uint _302 = _300 + 1u;
        uint _303 = _195(_302, 4u);
        uint _304 = _300 + 2u;
        uint _305 = _195(_304, 4u);
        uint _308 = _33.Load(_301 * 4 + 0);
        uint _309 = _205(_300, 4u);
        uint _310 = _309 * 8u;
        uint _311 = _308 >> _310;
        uint _312 = _311 & 255u;
        uint _314 = _33.Load(_303 * 4 + 0);
        uint _315 = _300 + 1u;
        uint _316 = _205(_315, 4u);
        uint _317 = _316 * 8u;
        uint _318 = _314 >> _317;
        uint _319 = _318 & 255u;
        uint _321 = _33.Load(_305 * 4 + 0);
        uint _322 = _300 + 2u;
        uint _323 = _205(_322, 4u);
        uint _324 = _323 * 8u;
        uint _325 = _321 >> _324;
        uint _326 = _325 & 255u;
        uint _327 = _270 + _312;
        uint _329 = _30.Load(_327 * 4 + 0);
        uint _330 = _270 + _319;
        uint _332 = _30.Load(_330 * 4 + 0);
        uint _333 = _270 + _326;
        uint _335 = _30.Load(_333 * 4 + 0);
        uint _336 = _329 * 3u;
        float _339 = asfloat(_24.Load(_336 * 4 + 0));
        uint _340 = _329 * 3u;
        uint _341 = _340 + 1u;
        float _343 = asfloat(_24.Load(_341 * 4 + 0));
        uint _344 = _329 * 3u;
        uint _345 = _344 + 2u;
        float _347 = asfloat(_24.Load(_345 * 4 + 0));
        float3 _348 = float3(_339, _343, _347);
        uint _349 = _332 * 3u;
        float _351 = asfloat(_24.Load(_349 * 4 + 0));
        uint _352 = _332 * 3u;
        uint _353 = _352 + 1u;
        float _355 = asfloat(_24.Load(_353 * 4 + 0));
        uint _356 = _332 * 3u;
        uint _357 = _356 + 2u;
        float _359 = asfloat(_24.Load(_357 * 4 + 0));
        float3 _360 = float3(_351, _355, _359);
        uint _361 = _335 * 3u;
        float _363 = asfloat(_24.Load(_361 * 4 + 0));
        uint _364 = _335 * 3u;
        uint _365 = _364 + 1u;
        float _367 = asfloat(_24.Load(_365 * 4 + 0));
        uint _368 = _335 * 3u;
        uint _369 = _368 + 2u;
        float _371 = asfloat(_24.Load(_369 * 4 + 0));
        float3 _372 = float3(_363, _367, _371);
        float4 _374 = float4(_348, 1.0f);
        float4 _375 = mul(_374, _214._m0);
        float3 _376 = _375.xyz;
        float4 _378 = float4(_360, 1.0f);
        float4 _379 = mul(_378, _214._m0);
        float3 _380 = _379.xyz;
        float4 _382 = float4(_372, 1.0f);
        float4 _383 = mul(_382, _214._m0);
        float3 _384 = _383.xyz;
        float _385 = _52(_216, _376, _380, _384);
        float _387 = min(_234, _385);
        _234 = _387;
        uint _389 = _237 + 1u;
        _237 = _389;
        continue;
    }
    return _234;
}

float _401(uint _392, float3 _393, float _394, float _395, bool _396, uint _397, uint _398, uint _399, uint _400)
{
    uint _426 = 0u;
    bool _424 = false;
    float _418 = 0.0f;
    uint _422 = 0u;
    uint2 _465 = uint2(4294967295u, 4294967295u);
    uint2 _565 = uint2(4294967295u, 4294967295u);
    _418 = _395;
    _9 _430;
    _430._m0 = asfloat(uint4x4(_36.Load4(_392 * 192 + 0), _36.Load4(_392 * 192 + 16), _36.Load4(_392 * 192 + 32), _36.Load4(_392 * 192 + 48)));
    _430._m1 = asfloat(uint4x4(_36.Load4(_392 * 192 + 64), _36.Load4(_392 * 192 + 80), _36.Load4(_392 * 192 + 96), _36.Load4(_392 * 192 + 112)));
    _430._m2 = _36.Load4(_392 * 192 + 128);
    _430._m3 = _36.Load4(_392 * 192 + 144);
    _430._m4 = asfloat(_36.Load(_392 * 192 + 160));
    _430._m5 = asfloat(_36.Load(_392 * 192 + 164));
    _430._m6 = asfloat(_36.Load(_392 * 192 + 168));
    _430._m7 = _36.Load(_392 * 192 + 172);
    _430._m8 = asfloat(_36.Load(_392 * 192 + 176));
    _430._m9 = _36.Load(_392 * 192 + 180);
    _430._m10 = _36.Load(_392 * 192 + 184);
    _430._m11 = _36.Load(_392 * 192 + 188);
    float _431 = _430._m4;
    float _432 = _430._m5;
    float _433 = _430._m6;
    float3 _434 = float3(_431, _432, _433);
    float3 _435 = _393 - _434;
    float _436 = length(_435);
    float _437 = _430._m8;
    float _438 = _436 - _437;
    float _439 = _394 * 4.0f;
    bool _440 = _438 > _439;
    if (_440)
    {
        return _418;
    }
    float4x4 _444 = _430._m0;
    float4 _445 = _444[0];
    float3 _446 = _445.xyz;
    float _447 = length(_446);
    float4x4 _448 = _430._m0;
    float4 _449 = _448[1];
    float3 _450 = _449.xyz;
    float _451 = length(_450);
    float _452 = max(_447, _451);
    float4x4 _453 = _430._m0;
    float4 _454 = _453[2];
    float3 _455 = _454.xyz;
    float _456 = length(_455);
    float _457 = max(_452, _456);
    if (_396)
    {
        uint _420 = _399;
        for (;;)
        {
            bool2 _468 = bool2(uint2(0u, 0u).x == _465.x, uint2(0u, 0u).y == _465.y);
            bool _469 = all(_468);
            if (_469)
            {
                break;
            }
            uint _471 = _465.y;
            bool _472 = _471 == 0u;
            uint _473 = uint(_472);
            uint2 _474 = uint2(_473, 1u);
            uint2 _475 = _465 - _474;
            _465 = _475;
            bool _477 = _420 < _398;
            if (!_477)
            {
                break;
            }
            uint _483 = _397 + _420;
            uint _485 = _39.Load(_483 * 4 + 0);
            _422 = _485;
            uint _489 = _21_m0._m2.x;
            uint _491 = _21_m0._m2.x;
            uint _492 = _489 * _491;
            uint _494 = _21_m0._m2.x;
            uint _495 = _492 * _494;
            uint _496 = _495 + 1u;
            bool _497 = _400 == 64u;
            if (_497)
            {
                uint _502 = _39.Load(0);
                bool _503 = _502 > _496;
                _424 = _503;
            }
            else
            {
                _424 = false;
            }
            if (_424)
            {
                uint _508 = _21_m0._m1.x;
                uint _510 = _21_m0._m1.y;
                uint _511 = _508 * _510;
                uint _513 = _21_m0._m1.z;
                uint _514 = _511 * _513;
                uint _516 = _514 + _422;
                uint _517 = 6u * _516;
                uint _519 = _42.Load(_517 * 4 + 0);
                uint _520 = _517 + 1u;
                uint _522 = _42.Load(_520 * 4 + 0);
                uint _523 = _517 + 2u;
                uint _525 = _42.Load(_523 * 4 + 0);
                uint3 _526 = uint3(_519, _522, _525);
                float3 _527 = asfloat(_526);
                uint _528 = _517 + 3u;
                uint _530 = _42.Load(_528 * 4 + 0);
                uint _531 = _517 + 4u;
                uint _533 = _42.Load(_531 * 4 + 0);
                uint _534 = _517 + 5u;
                uint _536 = _42.Load(_534 * 4 + 0);
                uint3 _537 = uint3(_530, _533, _536);
                float3 _538 = asfloat(_537);
                float3 _539 = _527 - _393;
                float3 _540 = _393 - _538;
                float3 _541 = max(_539, _540);
                float3 _542 = max(_541, 0.0f.xxx);
                float _543 = dot(_542, _542);
                float _546 = _418 * _418;
                bool _547 = _543 > _546;
                if (_547)
                {
                    uint _559 = _420;
                    uint _560 = _559 + _400;
                    _420 = _560;
                    continue;
                }
                uint _551 = 2u * _422;
                uint _552 = _496 + _551;
                uint _553 = _552 + 1u;
                uint _555 = _39.Load(_553 * 4 + 0);
                _422 = _555;
            }
            float _558 = _219(_422, _430, _457, _393, _394, _418);
            _418 = _558;
            uint _559 = _420;
            uint _560 = _559 + _400;
            _420 = _560;
            continue;
        }
    }
    else
    {
        for (;;)
        {
            bool2 _568 = bool2(uint2(0u, 0u).x == _565.x, uint2(0u, 0u).y == _565.y);
            bool _569 = all(_568);
            if (_569)
            {
                break;
            }
            uint _571 = _565.y;
            bool _572 = _571 == 0u;
            uint _573 = uint(_572);
            uint2 _574 = uint2(_573, 1u);
            uint2 _575 = _565 - _574;
            _565 = _575;
            uint4 _577 = _430._m2;
            uint _578 = _577.w;
            bool _579 = _426 < _578;
            if (!_579)
            {
                break;
            }
            uint4 _584 = _430._m3;
            uint _585 = _584.y;
            uint _587 = _585 + _426;
            float _589 = _219(_587, _430, _457, _393, _394, _418);
            _418 = _589;
            uint _591 = _426 + 1u;
            _426 = _591;
            continue;
        }
    }
    return _418;
}

uint3 _604(uint3 _605, uint3 _606)
{
    bool3 _608 = bool3(_606.x == uint3(0u, 0u, 0u).x, _606.y == uint3(0u, 0u, 0u).y, _606.z == uint3(0u, 0u, 0u).z);
    uint3 _609 = uint3(_608.x ? uint3(1u, 1u, 1u).x : _606.x, _608.y ? uint3(1u, 1u, 1u).y : _606.y, _608.z ? uint3(1u, 1u, 1u).z : _606.z);
    uint3 _610 = _605 / _609;
    return _610;
}

void comp_main()
{
    bool _675 = false;
    uint _670 = 0u;
    uint _667 = 4294967295u;
    float _664 = 1000000.0f;
    uint _659 = 0u;
    float _655 = 1000000.0f;
    float3 _651 = 0.0f.xxx;
    uint3 _644 = uint3(0u, 0u, 0u);
    bool _679 = false;
    bool _673 = false;
    uint _669 = 4294967295u;
    float _666 = 1000000.0f;
    uint _663 = 4294967295u;
    uint _657 = 0u;
    uint _654 = 0u;
    float3 _649 = 1000000015047466219876688855040.0f.xxx;
    bool _642 = false;
    bool _677 = false;
    bool _671 = false;
    uint _668 = 4294967295u;
    float _665 = 1000000.0f;
    bool _661 = false;
    uint _656 = 0u;
    uint _653 = 0u;
    bool _647 = false;
    uint2 _744 = uint2(4294967295u, 4294967295u);
    uint2 _808 = uint2(4294967295u, 4294967295u);
    uint2 _910 = uint2(4294967295u, 4294967295u);
    uint2 _1002 = uint2(4294967295u, 4294967295u);
    uint2 _1052 = uint2(4294967295u, 4294967295u);
    bool _683 = gl_LocalInvocationIndex == 0u;
    if (_683)
    {
        _45 = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint _689 = _21_m0._m2.y;
    bool _690 = _689 != 0u;
    if (_690)
    {
        uint _694 = SPIRV_Cross_NumWorkgroups_1_count.y;
        bool _695 = _694 == 64u;
        _642 = _695;
    }
    else
    {
        _642 = false;
    }
    _644 = gl_GlobalInvocationID;
    uint _698 = _21_m0._m2.x;
    uint _700 = _21_m0._m2.y;
    bool _701 = _700 != 0u;
    if (_701)
    {
        uint _705 = SPIRV_Cross_NumWorkgroups_1_count.y;
        bool _706 = _705 == 2u;
        _647 = _706;
    }
    else
    {
        _647 = false;
    }
    if (_647)
    {
        uint _710 = gl_GlobalInvocationID.x;
        uint _711 = _195(_710, 4u);
        uint _712 = _711 * 2u;
        uint _713 = gl_GlobalInvocationID.y;
        uint _714 = _195(_713, 4u);
        uint _715 = _712 + _714;
        uint _716 = _715 * 64u;
        uint _717 = _716 + gl_LocalInvocationIndex;
        uint _718 = _698 * _698;
        uint _719 = _718 * _698;
        uint _720 = _719 + 1u;
        uint _721 = 2u * _717;
        uint _722 = _720 + _721;
        uint _724 = _39.Load(0);
        bool _725 = _722 >= _724;
        if (_725)
        {
            return;
        }
        uint _729 = _39.Load(_722 * 4 + 0);
        float4x4 _732 = asfloat(uint4x4(_36.Load4(_729 * 192 + 0), _36.Load4(_729 * 192 + 16), _36.Load4(_729 * 192 + 32), _36.Load4(_729 * 192 + 48)));
        uint _733 = _722 + 1u;
        uint _735 = _39.Load(_733 * 4 + 0);
        _10 _737;
        _737._m0 = _27.Load4(_735 * 64 + 0);
        _737._m1 = asfloat(_27.Load4(_735 * 64 + 16));
        _737._m2 = asfloat(_27.Load4(_735 * 64 + 32));
        _737._m3 = asfloat(_27.Load4(_735 * 64 + 48));
        float3 _739 = -_649;
        _651 = _739;
        for (;;)
        {
            bool2 _747 = bool2(uint2(0u, 0u).x == _744.x, uint2(0u, 0u).y == _744.y);
            bool _748 = all(_747);
            if (_748)
            {
                break;
            }
            uint _750 = _744.y;
            bool _751 = _750 == 0u;
            uint _752 = uint(_751);
            uint2 _753 = uint2(_752, 1u);
            uint2 _754 = _744 - _753;
            _744 = _754;
            uint4 _756 = _737._m0;
            uint _757 = _756.z;
            bool _758 = _653 < _757;
            if (!_758)
            {
                break;
            }
            uint4 _763 = _737._m0;
            uint _764 = _763.x;
            uint _766 = _764 + _653;
            uint _768 = _30.Load(_766 * 4 + 0);
            uint _769 = 3u * _768;
            float _771 = asfloat(_24.Load(_769 * 4 + 0));
            uint _772 = _769 + 1u;
            float _774 = asfloat(_24.Load(_772 * 4 + 0));
            uint _775 = _769 + 2u;
            float _777 = asfloat(_24.Load(_775 * 4 + 0));
            float4 _778 = float4(_771, _774, _777, 1.0f);
            float4 _779 = mul(_778, _732);
            float3 _780 = _779.xyz;
            float3 _782 = min(_649, _780);
            _649 = _782;
            float3 _784 = max(_651, _780);
            _651 = _784;
            uint _786 = _653 + 1u;
            _653 = _786;
            continue;
        }
        float3 _788 = abs(_649);
        float3 _790 = abs(_651);
        float3 _791 = max(_788, _790);
        float3 _792 = max(1.0f.xxx, _791);
        float3 _793 = _792 * 7.9999999798019416630268096923828e-06f;
        uint _795 = _21_m0._m1.x;
        uint _797 = _21_m0._m1.y;
        uint _798 = _795 * _797;
        uint _800 = _21_m0._m1.z;
        uint _801 = _798 * _800;
        uint _802 = _801 + _717;
        uint _803 = 6u * _802;
        for (;;)
        {
            bool2 _811 = bool2(uint2(0u, 0u).x == _808.x, uint2(0u, 0u).y == _808.y);
            bool _812 = all(_811);
            if (_812)
            {
                break;
            }
            uint _814 = _808.y;
            bool _815 = _814 == 0u;
            uint _816 = uint(_815);
            uint2 _817 = uint2(_816, 1u);
            uint2 _818 = _808 - _817;
            _808 = _818;
            bool _820 = _654 < 3u;
            if (!_820)
            {
                break;
            }
            uint _826 = _803 + _654;
            float _829 = _649[_654];
            float _831 = _793[_654];
            float _832 = _829 - _831;
            uint _833 = asuint(_832);
            _42.Store(_826 * 4 + 0, _833);
            uint _835 = _803 + 3u;
            uint _837 = _835 + _654;
            float _840 = _651[_654];
            float _842 = _793[_654];
            float _843 = _840 + _842;
            uint _844 = asuint(_843);
            _42.Store(_837 * 4 + 0, _844);
            uint _847 = _654 + 1u;
            _654 = _847;
            continue;
        }
        return;
    }
    uint _849 = _21_m0._m2.y;
    bool _850 = _849 != 0u;
    if (_850)
    {
        uint _854 = _21_m0._m2.y;
        uint _855 = gl_GlobalInvocationID.x;
        uint _856 = _195(_855, 4u);
        uint _857 = _854 + _856;
        uint _859 = _39.Load(_857 * 4 + 0);
        uint _860 = gl_GlobalInvocationID.y;
        uint _861 = _195(_860, 4u);
        uint3 _862 = _593(gl_GlobalInvocationID, uint3(4u, 4u, 4u));
        uint _863 = _205(_861, 4u);
        uint _864 = _195(_861, 4u);
        uint _865 = _205(_864, 4u);
        uint _866 = _195(_861, 16u);
        uint3 _867 = uint3(_863, _865, _866);
        bool3 _869 = _642.xxx;
        uint3 _868 = uint3(_869.x ? _867.x : _862.x, _869.y ? _867.y : _862.y, _869.z ? _867.z : _862.z);
        uint _870 = _205(_859, _698);
        uint _871 = _195(_859, _698);
        uint _872 = _205(_871, _698);
        uint _873 = _698 * _698;
        uint _874 = _195(_859, _873);
        uint3 _875 = uint3(_870, _872, _874);
        uint3 _877 = uint3(4u, 4u, 4u);
        uint3 _876 = _875 * _877;
        uint3 _878 = _876 + _868;
        _644 = _878;
    }
    uint4 _880 = _21_m0._m1;
    uint3 _881 = _880.xyz;
    bool3 _883 = bool3(_644.x < _881.x, _644.y < _881.y, _644.z < _881.z);
    bool _884 = all(_883);
    float4 _887 = _21_m0._m0;
    float3 _888 = _887.xyz;
    float _891 = _21_m0._m0.w;
    uint _893 = _21_m0._m1.w;
    float3 _895 = float3(_644);
    float3 _896 = _895 + 0.5f.xxx;
    float3 _897 = _896 * _891;
    float3 _898 = _888 + _897;
    bool _899 = _698 == 0u;
    if (_899)
    {
        bool _903 = !_884;
        if (_903)
        {
            return;
        }
        for (;;)
        {
            bool2 _913 = bool2(uint2(0u, 0u).x == _910.x, uint2(0u, 0u).y == _910.y);
            bool _914 = all(_913);
            if (_914)
            {
                break;
            }
            uint _916 = _910.y;
            bool _917 = _916 == 0u;
            uint _918 = uint(_917);
            uint2 _919 = uint2(_918, 1u);
            uint2 _920 = _910 - _919;
            _910 = _920;
            bool _922 = _656 < _893;
            if (!_922)
            {
                break;
            }
            bool _928 = _655 <= 0.0f;
            if (_928)
            {
                break;
            }
            float _933 = _401(_656, _898, _891, _655, false, 0u, 0u, 0u, 1u);
            _655 = _933;
            uint _935 = _656 + 1u;
            _656 = _935;
            continue;
        }
    }
    else
    {
        uint3 _937 = _604(_644, uint3(4u, 4u, 4u));
        uint _938 = _937.x;
        uint _939 = _937.y;
        uint _940 = _937.z;
        uint _941 = _698 * _940;
        uint _942 = _939 + _941;
        uint _943 = _698 * _942;
        uint _944 = _938 + _943;
        uint _946 = _39.Load(_944 * 4 + 0);
        _657 = _946;
        uint _947 = _944 + 1u;
        uint _949 = _39.Load(_947 * 4 + 0);
        _659 = _949;
        uint _951 = _644.x;
        uint _952 = _881.x;
        uint _954 = _644.y;
        uint _955 = _881.y;
        uint _957 = _644.z;
        uint _958 = _955 * _957;
        uint _959 = _954 + _958;
        uint _960 = _952 * _959;
        uint _961 = _951 + _960;
        uint _962 = 6u * _961;
        uint _964 = _21_m0._m2.z;
        bool _965 = _964 == 1u;
        _661 = _965;
        bool _966 = !_884;
        if (_966)
        {
            _659 = _657;
        }
        else
        {
            uint _972 = _21_m0._m2.z;
            bool _973 = _972 == 2u;
            if (_973)
            {
                uint _977 = _962 + 3u;
                uint _979 = _42.Load(_977 * 4 + 0);
                uint _981 = _21_m0._m2.w;
                bool _982 = _979 == _981;
                uint _983 = uint(_982);
                uint _984 = _962 + _983;
                uint _986 = _42.Load(_984 * 4 + 0);
                float _987 = asfloat(_986);
                _655 = _987;
            }
            else
            {
                uint _989 = _21_m0._m2.z;
                bool _990 = _989 == 3u;
                if (_990)
                {
                    uint _995 = _39.Load(_657 * 4 + 0);
                    _663 = _995;
                    uint _997 = _657 + 1u;
                    _657 = _997;
                    for (;;)
                    {
                        bool2 _1005 = bool2(uint2(0u, 0u).x == _1002.x, uint2(0u, 0u).y == _1002.y);
                        bool _1006 = all(_1005);
                        if (_1006)
                        {
                            break;
                        }
                        uint _1008 = _1002.y;
                        bool _1009 = _1008 == 0u;
                        uint _1010 = uint(_1009);
                        uint2 _1011 = uint2(_1010, 1u);
                        uint2 _1012 = _1002 - _1011;
                        _1002 = _1012;
                        bool _1014 = _670 < 3u;
                        if (!_1014)
                        {
                            break;
                        }
                        uint _1019 = _962 + 3u;
                        uint _1021 = _1019 + _670;
                        uint _1023 = _42.Load(_1021 * 4 + 0);
                        bool _1024 = _1023 < _893;
                        if (_1024)
                        {
                            uint _1029 = _21_m0._m2.w;
                            uint _1030 = _195(_1023, 32u);
                            uint _1031 = _1029 + _1030;
                            uint _1033 = _39.Load(_1031 * 4 + 0);
                            uint _1034 = _205(_1023, 32u);
                            uint _1035 = 1u << _1034;
                            uint _1036 = _1033 & _1035;
                            bool _1037 = _1036 != 0u;
                            _671 = _1037;
                        }
                        else
                        {
                            _671 = false;
                        }
                        if (_671)
                        {
                            uint _1047 = _670 + 1u;
                            _670 = _1047;
                            continue;
                        }
                        uint _1042 = _962 + _670;
                        uint _1044 = _42.Load(_1042 * 4 + 0);
                        float _1045 = asfloat(_1044);
                        _655 = _1045;
                        _659 = _995;
                        break;
                    }
                }
            }
        }
        for (;;)
        {
            bool2 _1055 = bool2(uint2(0u, 0u).x == _1052.x, uint2(0u, 0u).y == _1052.y);
            bool _1056 = all(_1055);
            if (_1056)
            {
                break;
            }
            uint _1058 = _1052.y;
            bool _1059 = _1058 == 0u;
            uint _1060 = uint(_1059);
            uint2 _1061 = uint2(_1060, 1u);
            uint2 _1062 = _1052 - _1061;
            _1052 = _1062;
            bool _1065 = _657 < _659;
            if (!_1065)
            {
                break;
            }
            bool _1072 = _657 == _663;
            if (_1072)
            {
                if (_642)
                {
                    bool _1078 = gl_LocalInvocationIndex != 0u;
                    _673 = _1078;
                }
                else
                {
                    _673 = false;
                }
                if (_673)
                {
                    break;
                }
                _664 = _655;
                _655 = 1000000.0f;
                _661 = true;
            }
            float _1086 = _661 ? _666 : _655;
            bool _1087 = _1086 <= 0.0f;
            if (_1087)
            {
                break;
            }
            uint _1092 = _39.Load(_657 * 4 + 0);
            uint _1094 = _657 + 1u;
            uint _1096 = _39.Load(_1094 * 4 + 0);
            float _1099 = _661 ? 1000000.0f : _655;
            if (_642)
            {
                bool _1104 = !_661;
                _675 = _1104;
            }
            else
            {
                _675 = false;
            }
            uint _1107 = _657 + 2u;
            uint _1108 = _675 ? gl_LocalInvocationIndex : 0u;
            uint _1109 = _675 ? 64u : 1u;
            float _1110 = _401(_1092, _898, _891, _1099, true, _1107, _1096, _1108, _1109);
            if (_661)
            {
                bool _1116 = _1110 < _666;
                _677 = _1116;
            }
            else
            {
                _677 = false;
            }
            if (_677)
            {
                float _1121 = max(_665, _1110);
                _666 = _1121;
                bool _1124 = _1110 < _665;
                uint _1125 = _1124 ? _668 : _1092;
                _669 = _1125;
                bool _1127 = _1110 < _665;
                if (_1127)
                {
                    bool _1131 = _1110 < _655;
                    float _1133 = _1131 ? _655 : _1110;
                    _665 = _1133;
                    uint _1135 = _1131 ? _667 : _1092;
                    _668 = _1135;
                    if (_1131)
                    {
                        _667 = _1092;
                    }
                }
            }
            float _1139 = min(_655, _1110);
            _655 = _1139;
            uint _1141 = _1096 + 2u;
            uint _1142 = _657 + _1141;
            _657 = _1142;
            continue;
        }
        if (_642)
        {
            float _1147 = min(_655, _664);
            uint _1148 = asuint(_1147);
            bool _1149 = gl_LocalInvocationIndex == 0u;
            if (_1149)
            {
                uint _1203;
                InterlockedExchange(_45, _1148, _1203);
            }
            GroupMemoryBarrierWithGroupSync();
            uint _1154;
            InterlockedMin(_45, _1148, _1154);
            GroupMemoryBarrierWithGroupSync();
            DeviceMemoryBarrierWithGroupSync();
            bool _1156 = gl_LocalInvocationIndex != 0u;
            if (_1156)
            {
                return;
            }
            uint _1159;
            InterlockedAdd(_45, 0, _1159);
            float _1160 = asfloat(_1159);
            _664 = _1160;
        }
        if (_661)
        {
            _679 = _884;
        }
        else
        {
            _679 = false;
        }
        if (_679)
        {
            uint _1169 = asuint(_655);
            _42.Store(_962 * 4 + 0, _1169);
            uint _1171 = _962 + 1u;
            uint _1173 = asuint(_665);
            _42.Store(_1171 * 4 + 0, _1173);
            uint _1175 = _962 + 2u;
            uint _1177 = asuint(_666);
            _42.Store(_1175 * 4 + 0, _1177);
            uint _1179 = _962 + 3u;
            _42.Store(_1179 * 4 + 0, _667);
            uint _1182 = _962 + 4u;
            _42.Store(_1182 * 4 + 0, _668);
            uint _1185 = _962 + 5u;
            _42.Store(_1185 * 4 + 0, _669);
        }
        float _1190 = min(_655, _664);
        _655 = _1190;
    }
    if (_884)
    {
        int3 _1196 = int3(_644);
        float4 _1198 = float4(_655, 0.0f, 0.0f, 0.0f);
        _19[_1196] = _1198.x;
        return;
    }
    else
    {
        return;
    }
}

[numthreads(4, 4, 4)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    gl_LocalInvocationIndex = stage_input.gl_LocalInvocationIndex;
    comp_main();
}

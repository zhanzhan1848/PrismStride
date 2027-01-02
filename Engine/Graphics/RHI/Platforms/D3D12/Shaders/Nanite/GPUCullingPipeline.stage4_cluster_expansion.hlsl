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

uint _471(uint _472, uint _473)
{
    bool _475 = _473 == 0u;
    uint _476 = _475 ? 1u : _473;
    uint _477 = _472 / _476;
    return _477;
}

_25 _259(uint _258)
{
    _25 _263 = _265;
    uint _267 = _258 * 4u;
    uint _268 = _267 + 0u;
    uint _270 = _42.Load(_268 * 4 + 0);
    _263._m0 = _270;
    uint _272 = _267 + 1u;
    uint _274 = _42.Load(_272 * 4 + 0);
    _263._m1 = _274;
    uint _276 = _267 + 2u;
    uint _278 = _42.Load(_276 * 4 + 0);
    _263._m2 = _278;
    uint _280 = _267 + 3u;
    uint _282 = _42.Load(_280 * 4 + 0);
    _263._m3 = _282;
    return _263;
}

uint _239(uint _238)
{
    bool _245 = _238 <= 8u;
    if (_245)
    {
        return 0u;
    }
    bool _248 = _238 <= 16u;
    if (_248)
    {
        return 1u;
    }
    bool _251 = _238 <= 32u;
    if (_251)
    {
        return 2u;
    }
    bool _254 = _238 <= 64u;
    if (_254)
    {
        return 3u;
    }
    return 4u;
}

float4 _449(float4x4 _447, float4 _448)
{
    float4 _453 = abs(_447[0]);
    float4 _455 = _453 * _448.x;
    float4 _457 = abs(_447[1]);
    float4 _459 = _457 * _448.y;
    float4 _460 = _455 + _459;
    float4 _462 = abs(_447[2]);
    float4 _464 = _462 * _448.z;
    float4 _465 = _460 + _464;
    float4 _467 = abs(_447[3]);
    float4 _469 = _467 * _448.w;
    float4 _470 = _465 + _469;
    return _470;
}

void _358(uint _350, uint _351, uint _352, uint _353, uint _354, uint _355, float3 _356, float _357)
{
    uint _364 = _350 * 12u;
    uint _365 = _364 + 0u;
    _51.Store(_365 * 4 + 0, _351);
    uint _367 = _364 + 1u;
    _51.Store(_367 * 4 + 0, _352);
    uint _369 = _364 + 2u;
    _51.Store(_369 * 4 + 0, _353);
    uint _371 = _364 + 3u;
    _51.Store(_371 * 4 + 0, _354);
    uint _373 = _364 + 4u;
    _51.Store(_373 * 4 + 0, _355);
    uint _375 = _364 + 5u;
    uint _377 = asuint(_356.x);
    _51.Store(_375 * 4 + 0, _377);
    uint _379 = _364 + 6u;
    uint _381 = asuint(_356.y);
    _51.Store(_379 * 4 + 0, _381);
    uint _383 = _364 + 7u;
    uint _385 = asuint(_356.z);
    _51.Store(_383 * 4 + 0, _385);
    uint _387 = _364 + 8u;
    _51.Store(_387 * 4 + 0, asuint(_357));
}

void _480(uint3 _479)
{
    bool _518 = false;
    uint _512 = 0u;
    uint _493 = 0u;
    bool _522 = false;
    bool _516 = false;
    float _510 = 0.0f;
    bool _502 = false;
    uint _496 = 0u;
    uint _492 = 0u;
    bool _520 = false;
    bool _514 = false;
    float3 _507 = 0.0f.xxx;
    uint _500 = 0u;
    uint _495 = 0u;
    uint2 _549 = uint2(4294967295u, 4294967295u);
    uint2 _596 = uint2(4294967295u, 4294967295u);
    uint2 _660 = uint2(4294967295u, 4294967295u);
    uint _528 = _45_m0._m23;
    bool _529 = _528 != 0u;
    uint _532 = _45_m0._m13;
    uint _533 = min(_532, 100000u);
    _493 = _533;
    if (_529)
    {
        uint _540 = _45_m0._m14;
        bool _541 = _479.x >= _540;
        if (_541)
        {
            return;
        }
        _496 = _493;
        for (;;)
        {
            bool2 _552 = bool2(uint2(0u, 0u).x == _549.x, uint2(0u, 0u).y == _549.y);
            bool _553 = all(_552);
            if (_553)
            {
                break;
            }
            uint _555 = _549.y;
            bool _556 = _555 == 0u;
            uint _557 = uint(_556);
            uint2 _558 = uint2(_557, 1u);
            uint2 _559 = _549 - _558;
            _549 = _559;
            uint _561 = _492 + 1u;
            bool _563 = _561 < _496;
            if (!_563)
            {
                break;
            }
            uint _570 = _492 + _496;
            uint _571 = _471(_570, 2u);
            uint _574 = _39.Load(_571 * 192 + 136);
            bool _576 = _574 <= _479.x;
            if (_576)
            {
                _492 = _571;
            }
            else
            {
                _496 = _571;
            }
            continue;
        }
        uint _581 = _492 + 1u;
        _493 = _581;
        _495 = _479.x;
    }
    else
    {
        bool _584 = _479.x != 0u;
        if (_584)
        {
            return;
        }
    }
    uint _589 = _45_m0._m15;
    bool _590 = _589 != 0u;
    uint _498 = _492;
    for (;;)
    {
        bool2 _599 = bool2(uint2(0u, 0u).x == _596.x, uint2(0u, 0u).y == _596.y);
        bool _600 = all(_599);
        if (_600)
        {
            break;
        }
        uint _602 = _596.y;
        bool _603 = _602 == 0u;
        uint _604 = uint(_603);
        uint2 _605 = uint2(_604, 1u);
        uint2 _606 = _596 - _605;
        _596 = _606;
        bool _609 = _498 < _493;
        if (!_609)
        {
            break;
        }
        bool _614 = !_590;
        if (_614)
        {
            _25 _618 = _259(_498);
            uint _619 = _618._m0;
            bool _620 = _619 == 0u;
            if (_620)
            {
                uint _862 = _498;
                uint _863 = _862 + 1u;
                _498 = _863;
                continue;
            }
        }
        _8 _625;
        _625._m0 = asfloat(uint4x4(_39.Load4(_498 * 192 + 0), _39.Load4(_498 * 192 + 16), _39.Load4(_498 * 192 + 32), _39.Load4(_498 * 192 + 48)));
        _625._m1 = asfloat(uint4x4(_39.Load4(_498 * 192 + 64), _39.Load4(_498 * 192 + 80), _39.Load4(_498 * 192 + 96), _39.Load4(_498 * 192 + 112)));
        _625._m2 = _39.Load4(_498 * 192 + 128);
        _625._m3 = _39.Load4(_498 * 192 + 144);
        _625._m4 = asfloat(_39.Load(_498 * 192 + 160));
        _625._m5 = asfloat(_39.Load(_498 * 192 + 164));
        _625._m6 = asfloat(_39.Load(_498 * 192 + 168));
        _625._m7 = _39.Load(_498 * 192 + 172);
        _625._m8 = asfloat(_39.Load(_498 * 192 + 176));
        _625._m9 = _39.Load(_498 * 192 + 180);
        _625._m10 = _39.Load(_498 * 192 + 184);
        _625._m11 = _39.Load(_498 * 192 + 188);
        _500 = 0u;
        bool _626 = !_590;
        if (_626)
        {
            _25 _630 = _259(_498);
            uint _631 = _630._m2;
            _500 = _631;
        }
        uint4 _632 = _625._m2;
        uint _633 = _632.w;
        uint4 _634 = _625._m3;
        uint _635 = _634.x;
        uint _637 = _45_m0._m14;
        bool _638 = _635 > _637;
        bool _639 = !_638;
        if (_639)
        {
            uint _644 = _45_m0._m14;
            uint _645 = _644 - _635;
            bool _646 = _633 > _645;
            _502 = _646;
        }
        else
        {
            _502 = true;
        }
        if (_502)
        {
            uint _862 = _498;
            uint _863 = _862 + 1u;
            _498 = _863;
            continue;
        }
        uint _651 = _529 ? _479.x : _635;
        uint _652 = _635 + _633;
        uint _654 = _479.x + 1u;
        uint _655 = _529 ? _654 : _652;
        uint _505 = _651;
        for (;;)
        {
            bool2 _663 = bool2(uint2(0u, 0u).x == _660.x, uint2(0u, 0u).y == _660.y);
            bool _664 = all(_663);
            if (_664)
            {
                break;
            }
            uint _666 = _660.y;
            bool _667 = _666 == 0u;
            uint _668 = uint(_667);
            uint2 _669 = uint2(_668, 1u);
            uint2 _670 = _660 - _669;
            _660 = _670;
            bool _672 = _505 < _655;
            if (!_672)
            {
                break;
            }
            float _677 = _625._m4;
            float _678 = _625._m5;
            float _679 = _625._m6;
            float3 _680 = float3(_677, _678, _679);
            _507 = _680;
            float _681 = _625._m8;
            _510 = _681;
            _512 = 4u;
            uint4 _682 = _625._m3;
            uint _683 = _682.y;
            uint _685 = _505 - _635;
            uint _686 = _683 + _685;
            uint _689 = _45_m0._m18;
            bool _690 = _686 < _689;
            if (_690)
            {
                _9 _695;
                _695._m0 = _68.Load4(_686 * 64 + 0);
                _695._m1 = asfloat(_68.Load4(_686 * 64 + 16));
                _695._m2 = asfloat(_68.Load4(_686 * 64 + 32));
                _695._m3 = asfloat(_68.Load4(_686 * 64 + 48));
                uint4 _696 = _695._m0;
                uint _697 = _696.w;
                uint _698 = _239(_697);
                _512 = _698;
                float4 _699 = _695._m2;
                float _700 = _699.w;
                float4 _701 = _695._m3;
                float _702 = _701.x;
                float4 _703 = _695._m3;
                float _704 = _703.y;
                float3 _705 = float3(_700, _702, _704);
                float4 _706 = _695._m3;
                float _707 = _706.z;
                float4x4 _708 = _625._m0;
                float4 _709 = float4(_705, 1.0f);
                float4 _710 = mul(_709, _708);
                float4 _711 = _695._m3;
                float _712 = _711.w;
                if (_529)
                {
                    bool _716 = !_590;
                    _514 = _716;
                }
                else
                {
                    _514 = false;
                }
                if (_514)
                {
                    float _724 = _45_m0._m24;
                    bool _725 = _724 > 0.0f;
                    _516 = _725;
                }
                else
                {
                    _516 = false;
                }
                if (_516)
                {
                    bool _730 = _712 > 0.0f;
                    _518 = _730;
                }
                else
                {
                    _518 = false;
                }
                if (_518)
                {
                    float4x4 _736 = _45_m0._m1;
                    float4x4 _738 = _45_m0._m0;
                    float4 _739 = mul(_710, _738);
                    float4 _740 = mul(_739, _736);
                    float4x4 _742 = _45_m0._m2;
                    float4x4 _743 = _625._m0;
                    float4x4 _744 = mul(_743, _742);
                    float4x4 _745 = transpose(_744);
                    float4x4 _746 = _625._m0;
                    float3 _747 = abs(_705);
                    float3 _748 = _712.xxx;
                    float3 _749 = _747 + _748;
                    float4 _750 = float4(_749, 1.0f);
                    float4 _751 = _449(_746, _750);
                    float4x4 _753 = _45_m0._m0;
                    float4 _754 = _449(_753, _751);
                    float4x4 _756 = _45_m0._m1;
                    float4 _757 = _449(_756, _754);
                    float4 _758 = _757 * 3.814697265625e-06f;
                    float4 _759 = _745[3];
                    float3 _760 = _759.xyz;
                    float _761 = length(_760);
                    float _762 = _712 * _761;
                    float _763 = _758.w;
                    float _764 = _762 + _763;
                    float4 _765 = _745[0];
                    float3 _766 = _765.xyz;
                    float _767 = length(_766);
                    float4 _768 = _745[1];
                    float3 _769 = _768.xyz;
                    float _770 = length(_769);
                    float2 _771 = float2(_767, _770);
                    float2 _772 = _771 * _712;
                    float2 _773 = _758.xy;
                    float2 _774 = _772 + _773;
                    float _776 = _45_m0._m24;
                    float _779 = _45_m0._m25;
                    float2 _780 = float2(_776, _779);
                    float _781 = _740.w;
                    bool _782 = _781 > _764;
                    if (_782)
                    {
                        float2 _786 = _740.xy;
                        float2 _787 = abs(_786);
                        float _788 = _740.w;
                        float _789 = _788 + _764;
                        float2 _790 = _780 * _789;
                        float2 _791 = _790 + _774;
                        bool2 _792 = bool2(_787.x > _791.x, _787.y > _791.y);
                        bool _793 = any(_792);
                        _520 = _793;
                    }
                    else
                    {
                        _520 = false;
                    }
                    if (_520)
                    {
                        uint _860 = _505;
                        uint _861 = _860 + 1u;
                        _505 = _861;
                        continue;
                    }
                }
                float3 _797 = _710.xyz;
                _507 = _797;
                float4x4 _798 = _625._m0;
                float4 _799 = _798[0];
                float3 _800 = _799.xyz;
                float _801 = length(_800);
                float4x4 _802 = _625._m0;
                float4 _803 = _802[1];
                float3 _804 = _803.xyz;
                float _805 = length(_804);
                float4x4 _806 = _625._m0;
                float4 _807 = _806[2];
                float3 _808 = _807.xyz;
                float _809 = length(_808);
                float _810 = max(_801, _805);
                float _811 = max(_810, _809);
                float _812 = _707 * _811;
                _510 = _812;
            }
            _522 = true;
            bool _813 = !_590;
            if (_813)
            {
                float4x4 _817 = _45_m0._m0;
                float4 _819 = float4(_507, 1.0f);
                float4 _820 = mul(_819, _817);
                float _821 = _820.z;
                float _824 = _45_m0._m19;
                float _825 = _821 * _824;
                float _827 = _45_m0._m5;
                float _829 = _827 + _510;
                bool _830 = _825 > _829;
                if (_830)
                {
                    _522 = false;
                }
            }
            if (_522)
            {
                uint _838 = _45_m0._m14;
                bool _839 = _495 >= _838;
                if (_839)
                {
                    uint _860 = _505;
                    uint _861 = _860 + 1u;
                    _505 = _861;
                    continue;
                }
                uint4 _844 = _625._m3;
                uint _845 = _844.w;
                uint _846 = _529 ? _845 : _498;
                uint _849 = _45_m0._m6;
                _358(_495, 1u, _686, _846, _500, _849, _507, _510);
                uint _854 = _495 * 12u;
                uint _855 = _854 + 10u;
                _51.Store(_855 * 4 + 0, _512);
                uint _859 = _495 + 1u;
                _495 = _859;
            }
            uint _860 = _505;
            uint _861 = _860 + 1u;
            _505 = _861;
            continue;
        }
        uint _862 = _498;
        uint _863 = _862 + 1u;
        _498 = _863;
        continue;
    }
    bool _865 = _479.x == 0u;
    if (_865)
    {
        uint _871 = _45_m0._m14;
        uint _872 = _529 ? _871 : _495;
        uint _3189;
        _65.InterlockedExchange(0, _872, _3189);
        return;
    }
    else
    {
        return;
    }
}

uint _393(uint _391, uint _392)
{
    uint _397 = 0u;
    uint _398 = 0u;
    uint2 _405 = uint2(4294967295u, 4294967295u);
    _398 = _392;
    for (;;)
    {
        bool2 _408 = bool2(uint2(0u, 0u).x == _405.x, uint2(0u, 0u).y == _405.y);
        bool _409 = all(_408);
        if (_409)
        {
            break;
        }
        uint _411 = _405.y;
        bool _412 = _411 == 0u;
        uint _413 = uint(_412);
        uint2 _414 = uint2(_413, 1u);
        uint2 _415 = _405 - _414;
        _405 = _415;
        bool _418 = _397 < _398;
        if (!_418)
        {
            break;
        }
        uint _426 = _398 - _397;
        uint _427 = _426 >> 1u;
        uint _428 = _397 + _427;
        _8 _431;
        _431._m0 = asfloat(uint4x4(_39.Load4(_428 * 192 + 0), _39.Load4(_428 * 192 + 16), _39.Load4(_428 * 192 + 32), _39.Load4(_428 * 192 + 48)));
        _431._m1 = asfloat(uint4x4(_39.Load4(_428 * 192 + 64), _39.Load4(_428 * 192 + 80), _39.Load4(_428 * 192 + 96), _39.Load4(_428 * 192 + 112)));
        _431._m2 = _39.Load4(_428 * 192 + 128);
        _431._m3 = _39.Load4(_428 * 192 + 144);
        _431._m4 = asfloat(_39.Load(_428 * 192 + 160));
        _431._m5 = asfloat(_39.Load(_428 * 192 + 164));
        _431._m6 = asfloat(_39.Load(_428 * 192 + 168));
        _431._m7 = _39.Load(_428 * 192 + 172);
        _431._m8 = asfloat(_39.Load(_428 * 192 + 176));
        _431._m9 = _39.Load(_428 * 192 + 180);
        _431._m10 = _39.Load(_428 * 192 + 184);
        _431._m11 = _39.Load(_428 * 192 + 188);
        uint4 _432 = _431._m2;
        uint _433 = _432.z;
        uint4 _434 = _431._m2;
        uint _435 = _434.w;
        bool _436 = _391 < _433;
        if (_436)
        {
            _398 = _428;
        }
        else
        {
            uint _440 = _433 + _435;
            bool _441 = _391 >= _440;
            if (_441)
            {
                uint _445 = _428 + 1u;
                _397 = _445;
            }
            else
            {
                return _428;
            }
        }
        continue;
    }
    return 4294967295u;
}

float4 _85(float4 _84)
{
    float _93 = _84.xyz.x;
    float _94 = _84.xyz.x;
    float _95 = _93 * _94;
    float _96 = _84.xyz.y;
    float _97 = _84.xyz.y;
    float _98 = _96 * _97;
    float _99 = _95 + _98;
    float _100 = _84.xyz.z;
    float _101 = _84.xyz.z;
    float _102 = _100 * _101;
    float _103 = _99 + _102;
    float _104 = sqrt(_103);
    bool _105 = _104 > 9.9999999747524270787835121154785e-07f;
    if (_105)
    {
        float3 _108 = _104.xxx;
        float3 _109 = _84.xyz / _108;
        float _111 = _84.w / _104;
        float4 _112 = float4(_109, _111);
        return _112;
    }
    return float4(0.0f, 0.0f, 0.0f, 1.0f);
}

void _115(out float4 spvReturnValue[6], float4x4 _114)
{
    float4 _117[6] = _119;
    float _122 = _114[0].x;
    float _124 = _114[1].x;
    float _126 = _114[2].x;
    float _128 = _114[3].x;
    float4 _129 = float4(_122, _124, _126, _128);
    float _131 = _114[0].y;
    float _133 = _114[1].y;
    float _135 = _114[2].y;
    float _137 = _114[3].y;
    float4 _138 = float4(_131, _133, _135, _137);
    float _140 = _114[0].z;
    float _142 = _114[1].z;
    float _144 = _114[2].z;
    float _146 = _114[3].z;
    float4 _147 = float4(_140, _142, _144, _146);
    float _149 = _114[0].w;
    float _151 = _114[1].w;
    float _153 = _114[2].w;
    float _155 = _114[3].w;
    float4 _156 = float4(_149, _151, _153, _155);
    float4 _158 = _156 + _129;
    float4 _159 = _85(_158);
    _117[0u] = _159;
    float4 _161 = _156 - _129;
    float4 _162 = _85(_161);
    _117[1u] = _162;
    float4 _164 = _156 + _138;
    float4 _165 = _85(_164);
    _117[2u] = _165;
    float4 _167 = _156 - _138;
    float4 _168 = _85(_167);
    _117[3u] = _168;
    float4 _171 = _85(_147);
    _117[4u] = _171;
    float4 _173 = _156 - _147;
    float4 _174 = _85(_173);
    _117[5u] = _174;
    spvReturnValue = _117;
}

bool _181(float3 _178, float _179, float4 _180[6])
{
    uint _186 = 0u;
    uint2 _198 = uint2(4294967295u, 4294967295u);
    for (;;)
    {
        bool2 _201 = bool2(uint2(0u, 0u).x == _198.x, uint2(0u, 0u).y == _198.y);
        bool _202 = all(_201);
        if (_202)
        {
            break;
        }
        uint _204 = _198.y;
        bool _205 = _204 == 0u;
        uint _206 = uint(_205);
        uint2 _207 = uint2(_206, 1u);
        uint2 _208 = _198 - _207;
        _198 = _208;
        bool _210 = _186 < 6u;
        if (!_210)
        {
            break;
        }
        float4 _216[6] = _180;
        float4 _218 = _216[_186];
        float3 _219 = _218.xyz;
        float3 _220 = _218.xyz;
        float _221 = dot(_219, _220);
        bool _222 = _221 > 0.25f;
        if (_222)
        {
            float3 _225 = _218.xyz;
            float _226 = dot(_225, _178);
            float _229 = _216[_186].w;
            float _230 = _226 + _229;
            bool _232 = _230 < (-_179);
            if (_232)
            {
                return false;
            }
        }
        uint _236 = _186 + 1u;
        _186 = _236;
        continue;
    }
    return true;
}

void comp_main()
{
    uint _1260 = 4u;
    uint _1257 = 0u;
    bool _1253 = false;
    bool _1249 = false;
    bool _1261 = true;
    float3 _1258 = 0.0f.xxx;
    uint _1254 = 0u;
    uint _1251 = 0u;
    float _1259 = 0.0f;
    uint _1255 = 0u;
    bool _1252 = false;
    uint _1264 = _45_m0._m23;
    bool _1265 = _1264 != 0u;
    bool _1266 = !_1265;
    if (_1266)
    {
        uint _1271 = _45_m0._m20;
        uint _1272 = _1271 & 1u;
        bool _1273 = _1272 == 0u;
        _1249 = _1273;
    }
    else
    {
        _1249 = true;
    }
    if (_1249)
    {
        _480(gl_GlobalInvocationID);
        return;
    }
    uint _1279 = _45_m0._m15;
    bool _1280 = _1279 != 0u;
    uint _1282 = _45_m0._m20;
    uint _1283 = _1282 & 1u;
    bool _1284 = _1283 != 0u;
    if (_1284)
    {
        uint _1287 = gl_GlobalInvocationID.x;
        bool _1288 = _1287 == 0u;
        if (_1288)
        {
            uint _1292 = _45_m0._m14;
            _1251 = _1292;
            _1252 = true;
        }
        uint _1294 = _45_m0._m14;
        bool _1295 = _1287 < _1294;
        if (_1295)
        {
            uint _1298 = _1287 * 12u;
            _1255 = _1287;
            uint _1300 = _45_m0._m18;
            bool _1301 = _1300 != 0u;
            if (_1301)
            {
                uint _1305 = _45_m0._m13;
                uint _1306 = min(_1305, 100000u);
                uint _1307 = _393(_1287, _1306);
                _1254 = _1307;
                bool _1309 = _1254 < _1306;
                if (_1309)
                {
                    _8 _1314;
                    _1314._m0 = asfloat(uint4x4(_39.Load4(_1254 * 192 + 0), _39.Load4(_1254 * 192 + 16), _39.Load4(_1254 * 192 + 32), _39.Load4(_1254 * 192 + 48)));
                    _1314._m1 = asfloat(uint4x4(_39.Load4(_1254 * 192 + 64), _39.Load4(_1254 * 192 + 80), _39.Load4(_1254 * 192 + 96), _39.Load4(_1254 * 192 + 112)));
                    _1314._m2 = _39.Load4(_1254 * 192 + 128);
                    _1314._m3 = _39.Load4(_1254 * 192 + 144);
                    _1314._m4 = asfloat(_39.Load(_1254 * 192 + 160));
                    _1314._m5 = asfloat(_39.Load(_1254 * 192 + 164));
                    _1314._m6 = asfloat(_39.Load(_1254 * 192 + 168));
                    _1314._m7 = _39.Load(_1254 * 192 + 172);
                    _1314._m8 = asfloat(_39.Load(_1254 * 192 + 176));
                    _1314._m9 = _39.Load(_1254 * 192 + 180);
                    _1314._m10 = _39.Load(_1254 * 192 + 184);
                    _1314._m11 = _39.Load(_1254 * 192 + 188);
                    uint4 _1315 = _1314._m3;
                    uint _1316 = _1315.y;
                    uint4 _1317 = _1314._m2;
                    uint _1318 = _1317.z;
                    uint _1319 = _1287 - _1318;
                    uint _1320 = _1316 + _1319;
                    _1255 = _1320;
                    uint _1323 = _45_m0._m18;
                    bool _1324 = _1255 < _1323;
                    if (_1324)
                    {
                        bool _1327 = !_1280;
                        if (_1327)
                        {
                            _25 _1331 = _259(_1254);
                            uint _1332 = _1331._m0;
                            bool _1333 = _1332 != 0u;
                            _1261 = _1333;
                            uint _1334 = _1331._m2;
                            _1257 = _1334;
                        }
                        if (_1261)
                        {
                            _9 _1340;
                            _1340._m0 = _68.Load4(_1255 * 64 + 0);
                            _1340._m1 = asfloat(_68.Load4(_1255 * 64 + 16));
                            _1340._m2 = asfloat(_68.Load4(_1255 * 64 + 32));
                            _1340._m3 = asfloat(_68.Load4(_1255 * 64 + 48));
                            float4 _1341 = _1340._m2;
                            float _1342 = _1341.w;
                            float4 _1343 = _1340._m3;
                            float _1344 = _1343.x;
                            float4 _1345 = _1340._m3;
                            float _1346 = _1345.y;
                            float3 _1347 = float3(_1342, _1344, _1346);
                            float4 _1348 = _1340._m3;
                            float _1349 = _1348.z;
                            float4x4 _1350 = _1314._m0;
                            float4 _1351 = float4(_1347, 1.0f);
                            float4 _1352 = mul(_1351, _1350);
                            float3 _1353 = _1352.xyz;
                            _1258 = _1353;
                            float4x4 _1354 = _1314._m0;
                            float4 _1355 = _1354[0];
                            float3 _1356 = _1355.xyz;
                            float _1357 = length(_1356);
                            float4x4 _1358 = _1314._m0;
                            float4 _1359 = _1358[1];
                            float3 _1360 = _1359.xyz;
                            float _1361 = length(_1360);
                            float4x4 _1362 = _1314._m0;
                            float4 _1363 = _1362[2];
                            float3 _1364 = _1363.xyz;
                            float _1365 = length(_1364);
                            float _1366 = max(_1357, _1361);
                            float _1367 = max(_1366, _1365);
                            float _1368 = _1349 * _1367;
                            _1259 = _1368;
                            uint4 _1369 = _1340._m0;
                            uint _1370 = _1369.w;
                            uint _1371 = _239(_1370);
                            _1260 = _1371;
                            _1253 = true;
                            bool _1372 = !_1280;
                            if (_1372)
                            {
                                float4x4 _1376 = _45_m0._m0;
                                float4 _1378 = float4(_1258, 1.0f);
                                float4 _1379 = mul(_1378, _1376);
                                float _1380 = _1379.z;
                                float _1382 = _45_m0._m19;
                                float _1383 = _1380 * _1382;
                                float _1385 = _45_m0._m5;
                                float _1387 = _1385 + _1259;
                                bool _1388 = _1383 > _1387;
                                if (_1388)
                                {
                                    _1253 = false;
                                }
                                else
                                {
                                    float4x4 _1393 = _45_m0._m2;
                                    float4 _1394[6];
                                    _115(_1394, _1393);
                                    bool _1397 = _181(_1258, _1259, _1394);
                                    bool _1398 = !_1397;
                                    if (_1398)
                                    {
                                        _1253 = false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (_1253)
            {
                uint _1409 = _45_m0._m6;
                _358(_1287, 1u, _1255, _1254, _1257, _1409, _1258, _1259);
                uint _1413 = _1298 + 10u;
                _51.Store(_1413 * 4 + 0, _1260);
            }
            else
            {
                uint _1416 = _1298 + 0u;
                _51.Store(_1416 * 4 + 0, 0u);
            }
        }
    }
    if (_1252)
    {
        uint _3190;
        _65.InterlockedExchange(0, _1251, _3190);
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

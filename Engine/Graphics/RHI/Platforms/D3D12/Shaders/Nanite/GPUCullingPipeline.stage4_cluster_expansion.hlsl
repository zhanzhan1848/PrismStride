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

uint _632(uint _634, uint _635)
{
    bool _637 = _635 == 0u;
    uint _638 = _637 ? 1u : _635;
    uint _639 = _634 / _638;
    return _639;
}

_21 _128(uint _127)
{
    _21 _132 = _134;
    uint _136 = _127 * 4u;
    uint _138 = _136 + 0u;
    uint _141 = _33.Load(_138 * 4 + 0);
    _132._m0 = _141;
    uint _143 = _136 + 1u;
    uint _145 = _33.Load(_143 * 4 + 0);
    _132._m1 = _145;
    uint _147 = _136 + 2u;
    uint _149 = _33.Load(_147 * 4 + 0);
    _132._m2 = _149;
    uint _151 = _136 + 3u;
    uint _153 = _33.Load(_151 * 4 + 0);
    _132._m3 = _153;
    return _132;
}

float4 _230(float4x4 _228, float4 _229)
{
    float4 _234 = abs(_228[0]);
    float4 _236 = _234 * _229.x;
    float4 _238 = abs(_228[1]);
    float4 _240 = _238 * _229.y;
    float4 _241 = _236 + _240;
    float4 _243 = abs(_228[2]);
    float4 _245 = _243 * _229.z;
    float4 _246 = _241 + _245;
    float4 _248 = abs(_228[3]);
    float4 _250 = _248 * _229.w;
    float4 _251 = _246 + _250;
    return _251;
}

void _261(uint _253, uint _254, uint _255, uint _256, uint _257, uint _258, float3 _259, float _260)
{
    uint _268 = _253 * 12u;
    uint _269 = _268 + 0u;
    _42.Store(_269 * 4 + 0, _254);
    uint _271 = _268 + 1u;
    _42.Store(_271 * 4 + 0, _255);
    uint _273 = _268 + 2u;
    _42.Store(_273 * 4 + 0, _256);
    uint _275 = _268 + 3u;
    _42.Store(_275 * 4 + 0, _257);
    uint _277 = _268 + 4u;
    _42.Store(_277 * 4 + 0, _258);
    uint _279 = _268 + 5u;
    uint _281 = asuint(_259.x);
    _42.Store(_279 * 4 + 0, _281);
    uint _283 = _268 + 6u;
    uint _285 = asuint(_259.y);
    _42.Store(_283 * 4 + 0, _285);
    uint _287 = _268 + 7u;
    uint _289 = asuint(_259.z);
    _42.Store(_287 * 4 + 0, _289);
    uint _291 = _268 + 8u;
    _42.Store(_291 * 4 + 0, asuint(_260));
}

void comp_main()
{
    bool _684 = false;
    bool _678 = false;
    uint _672 = 0u;
    uint _654 = 0u;
    bool _682 = false;
    bool _676 = false;
    float _670 = 0.0f;
    bool _663 = false;
    uint _657 = 0u;
    uint _653 = 0u;
    bool _686 = false;
    bool _680 = false;
    bool _674 = false;
    float3 _667 = 0.0f.xxx;
    uint _661 = 0u;
    uint _656 = 0u;
    uint2 _709 = uint2(4294967295u, 4294967295u);
    uint2 _756 = uint2(4294967295u, 4294967295u);
    uint2 _820 = uint2(4294967295u, 4294967295u);
    uint _690 = _36_m0._m20;
    bool _691 = _690 != 0u;
    uint _693 = _36_m0._m13;
    uint _694 = min(_693, 100000u);
    _654 = _694;
    if (_691)
    {
        uint _698 = gl_GlobalInvocationID.x;
        uint _700 = _36_m0._m14;
        bool _701 = _698 >= _700;
        if (_701)
        {
            return;
        }
        _657 = _654;
        for (;;)
        {
            bool2 _712 = bool2(uint2(0u, 0u).x == _709.x, uint2(0u, 0u).y == _709.y);
            bool _713 = all(_712);
            if (_713)
            {
                break;
            }
            uint _715 = _709.y;
            bool _716 = _715 == 0u;
            uint _717 = uint(_716);
            uint2 _718 = uint2(_717, 1u);
            uint2 _719 = _709 - _718;
            _709 = _719;
            uint _721 = _653 + 1u;
            bool _723 = _721 < _657;
            if (!_723)
            {
                break;
            }
            uint _730 = _653 + _657;
            uint _731 = _632(_730, 2u);
            uint _734 = _30.Load(_731 * 192 + 136);
            uint _735 = gl_GlobalInvocationID.x;
            bool _736 = _734 <= _735;
            if (_736)
            {
                _653 = _731;
            }
            else
            {
                _657 = _731;
            }
            continue;
        }
        uint _741 = _653 + 1u;
        _654 = _741;
        uint _742 = gl_GlobalInvocationID.x;
        _656 = _742;
    }
    else
    {
        uint _743 = gl_GlobalInvocationID.x;
        bool _744 = _743 != 0u;
        if (_744)
        {
            return;
        }
    }
    uint _749 = _36_m0._m15;
    bool _750 = _749 != 0u;
    uint _659 = _653;
    for (;;)
    {
        bool2 _759 = bool2(uint2(0u, 0u).x == _756.x, uint2(0u, 0u).y == _756.y);
        bool _760 = all(_759);
        if (_760)
        {
            break;
        }
        uint _762 = _756.y;
        bool _763 = _762 == 0u;
        uint _764 = uint(_763);
        uint2 _765 = uint2(_764, 1u);
        uint2 _766 = _756 - _765;
        _756 = _766;
        bool _769 = _659 < _654;
        if (!_769)
        {
            break;
        }
        bool _774 = !_750;
        if (_774)
        {
            _21 _778 = _128(_659);
            uint _779 = _778._m0;
            bool _780 = _779 == 0u;
            if (_780)
            {
                uint _1045 = _659;
                uint _1046 = _1045 + 1u;
                _659 = _1046;
                continue;
            }
        }
        _8 _785;
        _785._m0 = asfloat(uint4x4(_30.Load4(_659 * 192 + 0), _30.Load4(_659 * 192 + 16), _30.Load4(_659 * 192 + 32), _30.Load4(_659 * 192 + 48)));
        _785._m1 = asfloat(uint4x4(_30.Load4(_659 * 192 + 64), _30.Load4(_659 * 192 + 80), _30.Load4(_659 * 192 + 96), _30.Load4(_659 * 192 + 112)));
        _785._m2 = _30.Load4(_659 * 192 + 128);
        _785._m3 = _30.Load4(_659 * 192 + 144);
        _785._m4 = asfloat(_30.Load(_659 * 192 + 160));
        _785._m5 = asfloat(_30.Load(_659 * 192 + 164));
        _785._m6 = asfloat(_30.Load(_659 * 192 + 168));
        _785._m7 = _30.Load(_659 * 192 + 172);
        _785._m8 = asfloat(_30.Load(_659 * 192 + 176));
        _785._m9 = _30.Load(_659 * 192 + 180);
        _785._m10 = _30.Load(_659 * 192 + 184);
        _785._m11 = _30.Load(_659 * 192 + 188);
        _661 = 0u;
        bool _786 = !_750;
        if (_786)
        {
            _21 _790 = _128(_659);
            uint _791 = _790._m2;
            _661 = _791;
        }
        uint4 _792 = _785._m2;
        uint _793 = _792.w;
        uint4 _794 = _785._m3;
        uint _795 = _794.x;
        uint _797 = _36_m0._m14;
        bool _798 = _795 > _797;
        bool _799 = !_798;
        if (_799)
        {
            uint _804 = _36_m0._m14;
            uint _805 = _804 - _795;
            bool _806 = _793 > _805;
            _663 = _806;
        }
        else
        {
            _663 = true;
        }
        if (_663)
        {
            uint _1045 = _659;
            uint _1046 = _1045 + 1u;
            _659 = _1046;
            continue;
        }
        uint _810 = gl_GlobalInvocationID.x;
        uint _811 = _691 ? _810 : _795;
        uint _812 = _795 + _793;
        uint _813 = gl_GlobalInvocationID.x;
        uint _814 = _813 + 1u;
        uint _815 = _691 ? _814 : _812;
        uint _665 = _811;
        for (;;)
        {
            bool2 _823 = bool2(uint2(0u, 0u).x == _820.x, uint2(0u, 0u).y == _820.y);
            bool _824 = all(_823);
            if (_824)
            {
                break;
            }
            uint _826 = _820.y;
            bool _827 = _826 == 0u;
            uint _828 = uint(_827);
            uint2 _829 = uint2(_828, 1u);
            uint2 _830 = _820 - _829;
            _820 = _830;
            bool _832 = _665 < _815;
            if (!_832)
            {
                break;
            }
            float _837 = _785._m4;
            float _838 = _785._m5;
            float _839 = _785._m6;
            float3 _840 = float3(_837, _838, _839);
            _667 = _840;
            float _841 = _785._m8;
            _670 = _841;
            _672 = 0u;
            uint4 _842 = _785._m3;
            uint _843 = _842.y;
            uint _845 = _665 - _795;
            uint _846 = _843 + _845;
            uint _848 = _36_m0._m17;
            bool _849 = _846 < _848;
            if (_849)
            {
                _9 _854;
                _854._m0 = _59.Load4(_846 * 64 + 0);
                _854._m1 = asfloat(_59.Load4(_846 * 64 + 16));
                _854._m2 = asfloat(_59.Load4(_846 * 64 + 32));
                _854._m3 = asfloat(_59.Load4(_846 * 64 + 48));
                uint _856 = _36_m0._m20;
                uint _857 = _856 & 3u;
                bool _858 = _857 == 2u;
                if (_858)
                {
                    uint4 _862 = _854._m0;
                    uint _863 = _862.w;
                    bool _864 = _863 > 0u;
                    _674 = _864;
                }
                else
                {
                    _674 = false;
                }
                if (_674)
                {
                    uint4 _869 = _854._m0;
                    uint _870 = _869.w;
                    bool _871 = _870 <= 128u;
                    _676 = _871;
                }
                else
                {
                    _676 = false;
                }
                if (_676)
                {
                    uint4 _875 = _854._m0;
                    uint _876 = _875.w;
                    uint _877 = _876 + 21u;
                    uint _878 = _877 - 1u;
                    uint _879 = _632(_878, 21u);
                    _672 = _879;
                }
                float4 _880 = _854._m2;
                float _881 = _880.w;
                float4 _882 = _854._m3;
                float _883 = _882.x;
                float4 _884 = _854._m3;
                float _885 = _884.y;
                float3 _886 = float3(_881, _883, _885);
                float4 _887 = _854._m3;
                float _888 = _887.z;
                float4x4 _889 = _785._m0;
                float4 _890 = float4(_886, 1.0f);
                float4 _891 = mul(_890, _889);
                float4 _892 = _854._m3;
                float _893 = _892.w;
                if (_691)
                {
                    bool _897 = !_750;
                    _678 = _897;
                }
                else
                {
                    _678 = false;
                }
                if (_678)
                {
                    float _903 = _36_m0._m21;
                    bool _904 = _903 > 0.0f;
                    _680 = _904;
                }
                else
                {
                    _680 = false;
                }
                if (_680)
                {
                    bool _909 = _893 > 0.0f;
                    _682 = _909;
                }
                else
                {
                    _682 = false;
                }
                if (_682)
                {
                    float4x4 _914 = _36_m0._m1;
                    float4x4 _916 = _36_m0._m0;
                    float4 _917 = mul(_891, _916);
                    float4 _918 = mul(_917, _914);
                    float4x4 _920 = _36_m0._m2;
                    float4x4 _921 = _785._m0;
                    float4x4 _922 = mul(_921, _920);
                    float4x4 _923 = transpose(_922);
                    float4x4 _924 = _785._m0;
                    float3 _925 = abs(_886);
                    float3 _926 = _893.xxx;
                    float3 _927 = _925 + _926;
                    float4 _928 = float4(_927, 1.0f);
                    float4 _929 = _230(_924, _928);
                    float4x4 _931 = _36_m0._m0;
                    float4 _932 = _230(_931, _929);
                    float4x4 _934 = _36_m0._m1;
                    float4 _935 = _230(_934, _932);
                    float4 _936 = _935 * 3.814697265625e-06f;
                    float4 _937 = _923[3];
                    float3 _938 = _937.xyz;
                    float _939 = length(_938);
                    float _940 = _893 * _939;
                    float _941 = _936.w;
                    float _942 = _940 + _941;
                    float4 _943 = _923[0];
                    float3 _944 = _943.xyz;
                    float _945 = length(_944);
                    float4 _946 = _923[1];
                    float3 _947 = _946.xyz;
                    float _948 = length(_947);
                    float2 _949 = float2(_945, _948);
                    float2 _950 = _949 * _893;
                    float2 _951 = _936.xy;
                    float2 _952 = _950 + _951;
                    float _954 = _36_m0._m21;
                    float _957 = _36_m0._m22;
                    float2 _958 = float2(_954, _957);
                    float _959 = _918.w;
                    bool _960 = _959 > _942;
                    if (_960)
                    {
                        float2 _964 = _918.xy;
                        float2 _965 = abs(_964);
                        float _966 = _918.w;
                        float _967 = _966 + _942;
                        float2 _968 = _958 * _967;
                        float2 _969 = _968 + _952;
                        bool2 _970 = bool2(_965.x > _969.x, _965.y > _969.y);
                        bool _971 = any(_970);
                        _684 = _971;
                    }
                    else
                    {
                        _684 = false;
                    }
                    if (_684)
                    {
                        uint _1043 = _665;
                        uint _1044 = _1043 + 1u;
                        _665 = _1044;
                        continue;
                    }
                }
                float3 _975 = _891.xyz;
                _667 = _975;
                float4x4 _976 = _785._m0;
                float4 _977 = _976[0];
                float3 _978 = _977.xyz;
                float _979 = length(_978);
                float4x4 _980 = _785._m0;
                float4 _981 = _980[1];
                float3 _982 = _981.xyz;
                float _983 = length(_982);
                float4x4 _984 = _785._m0;
                float4 _985 = _984[2];
                float3 _986 = _985.xyz;
                float _987 = length(_986);
                float _988 = max(_979, _983);
                float _989 = max(_988, _987);
                float _990 = _888 * _989;
                _670 = _990;
            }
            _686 = true;
            bool _991 = !_750;
            if (_991)
            {
                float4x4 _995 = _36_m0._m0;
                float4 _997 = float4(_667, 1.0f);
                float4 _998 = mul(_997, _995);
                float _999 = _998.z;
                float _1001 = _36_m0._m18;
                float _1002 = _999 * _1001;
                float _1004 = _36_m0._m5;
                float _1006 = _1004 + _670;
                bool _1007 = _1002 > _1006;
                if (_1007)
                {
                    _686 = false;
                }
            }
            if (_686)
            {
                uint _1015 = _36_m0._m14;
                bool _1016 = _656 >= _1015;
                if (_1016)
                {
                    uint _1043 = _665;
                    uint _1044 = _1043 + 1u;
                    _665 = _1044;
                    continue;
                }
                uint4 _1021 = _785._m3;
                uint _1022 = _1021.w;
                uint _1023 = _691 ? _1022 : _659;
                uint _1026 = _36_m0._m6;
                _261(_656, 1u, _846, _1023, _661, _1026, _667, _670);
                uint _1031 = _36_m0._m20;
                uint _1032 = _1031 & 3u;
                bool _1033 = _1032 == 2u;
                if (_1033)
                {
                    uint _1037 = _656 * 12u;
                    uint _1038 = _1037 + 11u;
                    _42.Store(_1038 * 4 + 0, _672);
                }
                uint _1042 = _656 + 1u;
                _656 = _1042;
            }
            uint _1043 = _665;
            uint _1044 = _1043 + 1u;
            _665 = _1044;
            continue;
        }
        uint _1045 = _659;
        uint _1046 = _1045 + 1u;
        _659 = _1046;
        continue;
    }
    uint _1047 = gl_GlobalInvocationID.x;
    bool _1048 = _1047 == 0u;
    if (_1048)
    {
        uint _1054 = _36_m0._m14;
        uint _1055 = _691 ? _1054 : _656;
        uint _1715;
        _56.InterlockedExchange(0, _1055, _1715);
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

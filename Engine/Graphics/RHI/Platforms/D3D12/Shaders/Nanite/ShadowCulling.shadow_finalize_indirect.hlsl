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

struct _12
{
    float4 _m0[6];
    row_major float4x4 _m1;
    uint4 _m2;
};

ByteAddressBuffer _20 : register(t0, space0);
ByteAddressBuffer _23 : register(t1, space0);
cbuffer _27_26 : register(b3, space0)
{
    _12 _26_m0 : packoffset(c0);
};

RWByteAddressBuffer _29 : register(u4, space0);
RWByteAddressBuffer _32 : register(u5, space0);
RWByteAddressBuffer _35 : register(u6, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

void comp_main()
{
    int _210 = 0;
    bool _215 = false;
    uint _209 = 1u;
    bool _212 = false;
    uint2 _227 = uint2(4294967295u, 4294967295u);
    uint2 _261 = uint2(4294967295u, 4294967295u);
    uint _218 = gl_GlobalInvocationID.x;
    bool _219 = _218 != 0u;
    if (_219)
    {
        return;
    }
    uint _222;
    _29.InterlockedAdd(0, 0, _222);
    for (;;)
    {
        bool2 _230 = bool2(uint2(0u, 0u).x == _227.x, uint2(0u, 0u).y == _227.y);
        bool _231 = all(_230);
        if (_231)
        {
            break;
        }
        uint _233 = _227.y;
        bool _234 = _233 == 0u;
        uint _235 = uint(_234);
        uint2 _236 = uint2(_235, 1u);
        uint2 _237 = _227 - _236;
        _227 = _237;
        bool _239 = _209 < _222;
        if (!_239)
        {
            break;
        }
        uint _245 = _209 * 2u;
        uint _246 = _245 + 0u;
        uint _248 = _32.Load(_246 * 4 + 0);
        uint _250 = _209 * 2u;
        uint _251 = _250 + 1u;
        uint _253 = _32.Load(_251 * 4 + 0);
        int _255 = int(_209);
        int _256 = _255 - 1;
        _210 = _256;
        for (;;)
        {
            bool2 _264 = bool2(uint2(0u, 0u).x == _261.x, uint2(0u, 0u).y == _261.y);
            bool _265 = all(_264);
            if (_265)
            {
                break;
            }
            uint _267 = _261.y;
            bool _268 = _267 == 0u;
            uint _269 = uint(_268);
            uint2 _270 = uint2(_269, 1u);
            uint2 _271 = _261 - _270;
            _261 = _271;
            bool _273 = _210 >= 0;
            if (!_273)
            {
                break;
            }
            uint _279 = uint(_210);
            uint _280 = _279 * 2u;
            uint _281 = _280 + 0u;
            uint _283 = _32.Load(_281 * 4 + 0);
            uint _285 = uint(_210);
            uint _286 = _285 * 2u;
            uint _287 = _286 + 1u;
            uint _289 = _32.Load(_287 * 4 + 0);
            bool _290 = _283 > _248;
            bool _291 = !_290;
            if (_291)
            {
                bool _295 = _283 == _248;
                if (_295)
                {
                    bool _299 = _289 > _253;
                    _215 = _299;
                }
                else
                {
                    _215 = false;
                }
                _212 = _215;
            }
            else
            {
                _212 = true;
            }
            if (_212)
            {
                uint _306 = uint(_210);
                uint _307 = _306 + 1u;
                uint _308 = _307 * 2u;
                uint _309 = _308 + 0u;
                _32.Store(_309 * 4 + 0, _283);
                uint _312 = uint(_210);
                uint _313 = _312 + 1u;
                uint _314 = _313 * 2u;
                uint _315 = _314 + 1u;
                _32.Store(_315 * 4 + 0, _289);
                int _318 = _210 - 1;
                _210 = _318;
            }
            else
            {
                break;
            }
            continue;
        }
        int _320 = _210 + 1;
        uint _321 = uint(_320);
        uint _322 = _321 * 2u;
        uint _323 = _322 + 0u;
        _32.Store(_323 * 4 + 0, _248);
        int _326 = _210 + 1;
        uint _327 = uint(_326);
        uint _328 = _327 * 2u;
        uint _329 = _328 + 1u;
        _32.Store(_329 * 4 + 0, _253);
        uint _332 = _209 + 1u;
        _209 = _332;
        continue;
    }
    _35.Store(4, _222);
    uint _334;
    _29.InterlockedExchange(0, 0u, _334);
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

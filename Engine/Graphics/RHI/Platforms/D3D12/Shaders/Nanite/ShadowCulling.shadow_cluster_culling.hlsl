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

bool _41(float3 _39, float _40)
{
    int _52 = 0;
    uint2 _66 = uint2(4294967295u, 4294967295u);
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _66.x, uint2(0u, 0u).y == _66.y)))
        {
            break;
        }
        _66 -= uint2(uint(_66.y == 0u), 1u);
        if (!(_52 < 6))
        {
            break;
        }
        if (dot(float4(_39, 1.0f), _26_m0._m0[_52]) < (-_40))
        {
            return false;
        }
        _52++;
        continue;
    }
    return true;
}

void comp_main()
{
    uint _114 = 0u;
    uint2 _145 = uint2(4294967295u, 4294967295u);
    if (gl_GlobalInvocationID.x >= _26_m0._m2.x)
    {
        return;
    }
    _8 _127;
    _127._m0 = asfloat(uint4x4(_20.Load4(gl_GlobalInvocationID.x * 192 + 0), _20.Load4(gl_GlobalInvocationID.x * 192 + 16), _20.Load4(gl_GlobalInvocationID.x * 192 + 32), _20.Load4(gl_GlobalInvocationID.x * 192 + 48)));
    _127._m1 = asfloat(uint4x4(_20.Load4(gl_GlobalInvocationID.x * 192 + 64), _20.Load4(gl_GlobalInvocationID.x * 192 + 80), _20.Load4(gl_GlobalInvocationID.x * 192 + 96), _20.Load4(gl_GlobalInvocationID.x * 192 + 112)));
    _127._m2 = _20.Load4(gl_GlobalInvocationID.x * 192 + 128);
    _127._m3 = _20.Load4(gl_GlobalInvocationID.x * 192 + 144);
    _127._m4 = asfloat(_20.Load(gl_GlobalInvocationID.x * 192 + 160));
    _127._m5 = asfloat(_20.Load(gl_GlobalInvocationID.x * 192 + 164));
    _127._m6 = asfloat(_20.Load(gl_GlobalInvocationID.x * 192 + 168));
    _127._m7 = _20.Load(gl_GlobalInvocationID.x * 192 + 172);
    _127._m8 = asfloat(_20.Load(gl_GlobalInvocationID.x * 192 + 176));
    _127._m9 = _20.Load(gl_GlobalInvocationID.x * 192 + 180);
    _127._m10 = _20.Load(gl_GlobalInvocationID.x * 192 + 184);
    _127._m11 = _20.Load(gl_GlobalInvocationID.x * 192 + 188);
    if (!_41(float3(_127._m4, _127._m5, _127._m6), _127._m8))
    {
        return;
    }
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _145.x, uint2(0u, 0u).y == _145.y)))
        {
            break;
        }
        _145 -= uint2(uint(_145.y == 0u), 1u);
        if (!(_114 < _127._m2.w))
        {
            break;
        }
        uint _162 = _114;
        uint _163 = _127._m3.y + _162;
        _9 _166;
        _166._m0 = _23.Load4(_163 * 64 + 0);
        _166._m1 = asfloat(_23.Load4(_163 * 64 + 16));
        _166._m2 = asfloat(_23.Load4(_163 * 64 + 32));
        _166._m3 = asfloat(_23.Load4(_163 * 64 + 48));
        if (!_41(mul(float4(float3(_166._m2.w, _166._m3.x, _166._m3.y), 1.0f), _127._m0).xyz, _166._m3.z))
        {
            uint _191 = _114;
            _114 = _191 + 1u;
            continue;
        }
        uint _184;
        _29.InterlockedAdd(0, 1u, _184);
        _32.Store(((_184 * 2u) + 0u) * 4 + 0, gl_GlobalInvocationID.x);
        _32.Store(((_184 * 2u) + 1u) * 4 + 0, _163);
        uint _191 = _114;
        _114 = _191 + 1u;
        continue;
    }
    if (gl_GlobalInvocationID.x == 0u)
    {
        _35.Store(0, 384u);
        _35.Store(4, 0u);
        _35.Store(8, 0u);
        _35.Store(12, 0u);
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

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

void comp_main()
{
    bool _1128 = false;
    uint _1132 = 0u;
    bool _1126 = false;
    bool _1130 = false;
    uint2 _1245 = uint2(4294967295u, 4294967295u);
    if (gl_GlobalInvocationID.x >= _39_m0._m8)
    {
        return;
    }
    bool _1142 = _39_m0._m13 != 0u;
    if ((_39_m0._m15 & 1u) != 0u)
    {
        if ((_39_m0._m15 & 64u) != 0u)
        {
            if (_36.Load((gl_GlobalInvocationID.x * 4u) * 4 + 0) == 0u)
            {
                return;
            }
        }
        if (!_1142)
        {
            _1126 = _39_m0._m21 != 0u;
        }
        else
        {
            _1126 = false;
        }
        if (_1126)
        {
            _9 _1175;
            _1175._m0 = asfloat(uint4x4(_33.Load4(gl_GlobalInvocationID.x * 192 + 0), _33.Load4(gl_GlobalInvocationID.x * 192 + 16), _33.Load4(gl_GlobalInvocationID.x * 192 + 32), _33.Load4(gl_GlobalInvocationID.x * 192 + 48)));
            _1175._m1 = asfloat(uint4x4(_33.Load4(gl_GlobalInvocationID.x * 192 + 64), _33.Load4(gl_GlobalInvocationID.x * 192 + 80), _33.Load4(gl_GlobalInvocationID.x * 192 + 96), _33.Load4(gl_GlobalInvocationID.x * 192 + 112)));
            _1175._m2 = _33.Load4(gl_GlobalInvocationID.x * 192 + 128);
            _1175._m3 = _33.Load4(gl_GlobalInvocationID.x * 192 + 144);
            _1175._m4 = asfloat(_33.Load(gl_GlobalInvocationID.x * 192 + 160));
            _1175._m5 = asfloat(_33.Load(gl_GlobalInvocationID.x * 192 + 164));
            _1175._m6 = asfloat(_33.Load(gl_GlobalInvocationID.x * 192 + 168));
            _1175._m7 = asfloat(_33.Load(gl_GlobalInvocationID.x * 192 + 172));
            _1175._m8 = asfloat(_33.Load(gl_GlobalInvocationID.x * 192 + 176));
            _1175._m9 = _33.Load(gl_GlobalInvocationID.x * 192 + 180);
            _1175._m10 = _33.Load(gl_GlobalInvocationID.x * 192 + 184);
            _1175._m11 = _33.Load(gl_GlobalInvocationID.x * 192 + 188);
            float4 _1182[6];
            _126(_1182, _39_m0._m2);
            if (!_193(float3(_1175._m4, _1175._m5, _1175._m6), _1175._m8, _1182))
            {
                return;
            }
        }
    }
    else
    {
        if (!_1142)
        {
            _1128 = _36.Load(((gl_GlobalInvocationID.x * 4u) + 0u) * 4 + 0) == 0u;
        }
        else
        {
            _1128 = false;
        }
        if (_1128)
        {
            return;
        }
    }
    uint _1200 = gl_GlobalInvocationID.x * 8u;
    uint _1201 = _1200 + 0u;
    uint _1203 = _42.Load(_1201 * 4 + 0);
    uint _1204 = _1200 + 3u;
    uint _1206 = _42.Load(_1204 * 4 + 0);
    uint _1207 = _1200 + 4u;
    uint _1209 = _42.Load(_1207 * 4 + 0);
    if ((_42.Load((_1200 + 7u) * 4 + 0) & 1u) != 0u)
    {
        _1130 = _1203 != 4294967295u;
    }
    else
    {
        _1130 = false;
    }
    if (_1130)
    {
        uint _1223;
        _48.InterlockedAdd(0, 1u, _1223);
        if (_1223 < _39_m0._m10)
        {
            _51.Store(((_1223 * 2u) + 0u) * 4 + 0, gl_GlobalInvocationID.x);
            _51.Store(((_1223 * 2u) + 1u) * 4 + 0, _1203);
            return;
        }
        else
        {
            return;
        }
    }
    else
    {
        if (_1209 > 0u)
        {
            for (;;)
            {
                if (all(bool2(uint2(0u, 0u).x == _1245.x, uint2(0u, 0u).y == _1245.y)))
                {
                    break;
                }
                _1245 -= uint2(uint(_1245.y == 0u), 1u);
                if (!(_1132 < _1209))
                {
                    break;
                }
                uint _1264 = min(64u, (_1209 - _1132));
                uint _1265;
                _48.InterlockedAdd(8, 1u, _1265);
                if (_1265 < _39_m0._m11)
                {
                    uint _1277 = _39_m0._m20 + (_1265 * 4u);
                    _51.Store((_1277 + 0u) * 4 + 0, gl_GlobalInvocationID.x);
                    _51.Store((_1277 + 1u) * 4 + 0, _1206 + _1132);
                    _51.Store((_1277 + 2u) * 4 + 0, _1264);
                    _51.Store((_1277 + 3u) * 4 + 0, 0u);
                }
                _1132 += _1264;
                continue;
            }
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

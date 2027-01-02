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

bool _192(float3 _189, float _190, float4 _191[6])
{
    uint _196 = 0u;
    uint2 _207 = uint2(4294967295u, 4294967295u);
    for (;;)
    {
        if (all(bool2(uint2(0u, 0u).x == _207.x, uint2(0u, 0u).y == _207.y)))
        {
            break;
        }
        _207 -= uint2(uint(_207.y == 0u), 1u);
        if (!(_196 < 6u))
        {
            break;
        }
        float4 _225[6] = _191;
        if (dot(_225[_196].xyz, _225[_196].xyz) > 0.25f)
        {
            if ((dot(_225[_196].xyz, _189) + _225[_196].w) < (-_190))
            {
                return false;
            }
        }
        _196++;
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
    uint2 _1233 = uint2(4294967295u, 4294967295u);
    if (gl_GlobalInvocationID.x >= _38_m0._m8)
    {
        return;
    }
    bool _1142 = _38_m0._m13 != 0u;
    if ((_38_m0._m15 & 1u) != 0u)
    {
        if (!_1142)
        {
            _1126 = _38_m0._m21 != 0u;
        }
        else
        {
            _1126 = false;
        }
        if (_1126)
        {
            _9 _1163;
            _1163._m0 = asfloat(uint4x4(_32.Load4(gl_GlobalInvocationID.x * 192 + 0), _32.Load4(gl_GlobalInvocationID.x * 192 + 16), _32.Load4(gl_GlobalInvocationID.x * 192 + 32), _32.Load4(gl_GlobalInvocationID.x * 192 + 48)));
            _1163._m1 = asfloat(uint4x4(_32.Load4(gl_GlobalInvocationID.x * 192 + 64), _32.Load4(gl_GlobalInvocationID.x * 192 + 80), _32.Load4(gl_GlobalInvocationID.x * 192 + 96), _32.Load4(gl_GlobalInvocationID.x * 192 + 112)));
            _1163._m2 = _32.Load4(gl_GlobalInvocationID.x * 192 + 128);
            _1163._m3 = _32.Load4(gl_GlobalInvocationID.x * 192 + 144);
            _1163._m4 = asfloat(_32.Load(gl_GlobalInvocationID.x * 192 + 160));
            _1163._m5 = asfloat(_32.Load(gl_GlobalInvocationID.x * 192 + 164));
            _1163._m6 = asfloat(_32.Load(gl_GlobalInvocationID.x * 192 + 168));
            _1163._m7 = asfloat(_32.Load(gl_GlobalInvocationID.x * 192 + 172));
            _1163._m8 = asfloat(_32.Load(gl_GlobalInvocationID.x * 192 + 176));
            _1163._m9 = _32.Load(gl_GlobalInvocationID.x * 192 + 180);
            _1163._m10 = _32.Load(gl_GlobalInvocationID.x * 192 + 184);
            _1163._m11 = _32.Load(gl_GlobalInvocationID.x * 192 + 188);
            float4 _1170[6];
            _125(_1170, _38_m0._m2);
            if (!_192(float3(_1163._m4, _1163._m5, _1163._m6), _1163._m8, _1170))
            {
                return;
            }
        }
    }
    else
    {
        if (!_1142)
        {
            _1128 = _35.Load(((gl_GlobalInvocationID.x * 4u) + 0u) * 4 + 0) == 0u;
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
    uint _1188 = gl_GlobalInvocationID.x * 8u;
    uint _1189 = _1188 + 0u;
    uint _1191 = _41.Load(_1189 * 4 + 0);
    uint _1192 = _1188 + 3u;
    uint _1194 = _41.Load(_1192 * 4 + 0);
    uint _1195 = _1188 + 4u;
    uint _1197 = _41.Load(_1195 * 4 + 0);
    if ((_41.Load((_1188 + 7u) * 4 + 0) & 1u) != 0u)
    {
        _1130 = _1191 != 4294967295u;
    }
    else
    {
        _1130 = false;
    }
    if (_1130)
    {
        uint _1211;
        _47.InterlockedAdd(0, 1u, _1211);
        if (_1211 < _38_m0._m10)
        {
            _50.Store(((_1211 * 2u) + 0u) * 4 + 0, gl_GlobalInvocationID.x);
            _50.Store(((_1211 * 2u) + 1u) * 4 + 0, _1191);
            return;
        }
        else
        {
            return;
        }
    }
    else
    {
        if (_1197 > 0u)
        {
            for (;;)
            {
                if (all(bool2(uint2(0u, 0u).x == _1233.x, uint2(0u, 0u).y == _1233.y)))
                {
                    break;
                }
                _1233 -= uint2(uint(_1233.y == 0u), 1u);
                if (!(_1132 < _1197))
                {
                    break;
                }
                uint _1252 = min(64u, (_1197 - _1132));
                uint _1253;
                _47.InterlockedAdd(8, 1u, _1253);
                if (_1253 < _38_m0._m11)
                {
                    uint _1265 = _38_m0._m20 + (_1253 * 4u);
                    _50.Store((_1265 + 0u) * 4 + 0, gl_GlobalInvocationID.x);
                    _50.Store((_1265 + 1u) * 4 + 0, _1194 + _1132);
                    _50.Store((_1265 + 2u) * 4 + 0, _1252);
                    _50.Store((_1265 + 3u) * 4 + 0, 0u);
                }
                _1132 += _1252;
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

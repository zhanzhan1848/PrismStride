struct Receiver
{
    float3 p;
    float3 ng;
    float3 ns;
    float3 v;
    float roughness;
};

struct GeometryNode
{
    float4 lo;
    float4 hi;
    uint4 links;
};

struct GeometryTriangle
{
    float4 a;
    float4 e1;
    float4 e2;
};

struct GeometryInstance
{
    float4 inverse0;
    float4 inverse1;
    float4 inverse2;
    uint4 identity;
};

static const uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);

cbuffer VisibilityCB : register(b4, space0)
{
    row_major float4x4 cb_inverseViewProjection : packoffset(c0);
    float4 cb_camera : packoffset(c4);
    uint4 cb_dimensions : packoffset(c5);
    uint4 cb_policy : packoffset(c6);
    float4 cb_parameters : packoffset(c7);
    uint4 cb_target : packoffset(c8);
    row_major float4x4 cb_prevViewProjection : packoffset(c9);
};

ByteAddressBuffer geometryTop : register(t13, space0);
ByteAddressBuffer geometryBottom : register(t14, space0);
ByteAddressBuffer geometryTriangles : register(t15, space0);
ByteAddressBuffer geometryInstances : register(t16, space0);
Texture2D<float4> depthTexture : register(t0, space0);
Texture2D<float4> normalTexture : register(t1, space0);
Texture2D<float4> ormTexture : register(t2, space0);
RWTexture2D<float4> outputVisibility : register(u3, space0);
Texture2D<float4> halfVisibility : register(t5, space0);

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

int2 traceToSource(int2 tracePixel)
{
    int2 sourceSize = int2(cb_dimensions.xy);
    int2 traceSize = int2(cb_dimensions.zw);
    int2 ratio = max(int2(1, 1), (((sourceSize + traceSize) - int2(1, 1)) / traceSize));
    return min(((tracePixel * ratio) + (ratio / int2(2, 2))), (sourceSize - int2(1, 1)));
}

bool finite1(float v)
{
    bool _241 = !isnan(v);
    bool _247;
    if (_241)
    {
        _247 = !isinf(v);
    }
    else
    {
        _247 = _241;
    }
    return _247;
}

bool finite3(float3 v)
{
    bool _229 = !any(isnan(v));
    bool _236;
    if (_229)
    {
        _236 = !any(isinf(v));
    }
    else
    {
        _236 = _229;
    }
    return _236;
}

bool pointAt(int2 pixel, inout float3 p)
{
    int2 size = int2(cb_dimensions.xy);
    bool _306 = any(bool2(pixel.x < int2(0, 0).x, pixel.y < int2(0, 0).y));
    bool _314;
    if (!_306)
    {
        _314 = any(bool2(pixel.x >= size.x, pixel.y >= size.y));
    }
    else
    {
        _314 = _306;
    }
    if (_314)
    {
        return false;
    }
    float z = depthTexture.Load(int3(pixel, 0)).x;
    float param = z;
    if (((!finite1(param)) || (z < 0.0f)) || (z >= 0.999998986721038818359375f))
    {
        return false;
    }
    float2 uv = (float2(pixel) + 0.5f.xx) / float2(size);
    float2 ndc = float2((uv.x * 2.0f) - 1.0f, 1.0f - (uv.y * 2.0f)) - float2(cb_camera.w, asfloat(cb_policy.z));
    bool _375 = any(isnan(ndc));
    bool _382;
    if (!_375)
    {
        _382 = any(isinf(ndc));
    }
    else
    {
        _382 = _375;
    }
    if (_382)
    {
        return false;
    }
    float4 h = mul(float4(ndc, z, 1.0f), cb_inverseViewProjection);
    float param_1 = h.w;
    bool _401 = !finite1(param_1);
    bool _410;
    if (!_401)
    {
        _410 = abs(h.w) < 9.9999999392252902907785028219223e-09f;
    }
    else
    {
        _410 = _401;
    }
    if (_410)
    {
        return false;
    }
    p = h.xyz / h.w.xxx;
    float3 param_2 = p;
    return finite3(param_2);
}

bool receiver(int2 pixel, inout Receiver r)
{
    if ((cb_policy.y & 2147483648u) != 0u)
    {
        return false;
    }
    uint _434_dummy_parameter;
    int2 _434 = int2(spvTextureSize(depthTexture, uint(0), _434_dummy_parameter));
    int2 _438 = int2(cb_dimensions.xy);
    bool _440 = any(bool2(_434.x != _438.x, _434.y != _438.y));
    bool _453;
    if (!_440)
    {
        uint _446_dummy_parameter;
        int2 _446 = int2(spvTextureSize(normalTexture, uint(0), _446_dummy_parameter));
        int2 _450 = int2(cb_dimensions.xy);
        _453 = any(bool2(_446.x != _450.x, _446.y != _450.y));
    }
    else
    {
        _453 = _440;
    }
    bool _466;
    if (!_453)
    {
        uint _459_dummy_parameter;
        int2 _459 = int2(spvTextureSize(ormTexture, uint(0), _459_dummy_parameter));
        int2 _463 = int2(cb_dimensions.xy);
        _466 = any(bool2(_459.x != _463.x, _459.y != _463.y));
    }
    else
    {
        _466 = _453;
    }
    if (_466)
    {
        return false;
    }
    int2 param = pixel;
    float3 param_1;
    bool _473 = pointAt(param, param_1);
    r.p = param_1;
    if (!_473)
    {
        return false;
    }
    float3 view = cb_camera.xyz - r.p;
    float3 param_2 = view;
    bool _491 = !finite3(param_2);
    bool _500;
    if (!_491)
    {
        _500 = dot(view, view) < 1.0000000133514319600180897396058e-10f;
    }
    else
    {
        _500 = _491;
    }
    if (_500)
    {
        return false;
    }
    r.v = normalize(view);
    int2 param_3 = pixel - int2(1, 0);
    float3 param_4;
    bool _514 = pointAt(param_3, param_4);
    float3 px0 = param_4;
    bool x0 = _514;
    int2 param_5 = pixel + int2(1, 0);
    float3 param_6;
    bool _522 = pointAt(param_5, param_6);
    float3 px1 = param_6;
    bool x1 = _522;
    int2 param_7 = pixel - int2(0, 1);
    float3 param_8;
    bool _531 = pointAt(param_7, param_8);
    float3 py0 = param_8;
    bool y0 = _531;
    int2 param_9 = pixel + int2(0, 1);
    float3 param_10;
    bool _539 = pointAt(param_9, param_10);
    float3 py1 = param_10;
    bool y1 = _539;
    bool _545 = (!x0) && (!x1);
    bool _554;
    if (!_545)
    {
        _554 = (!y0) && (!y1);
    }
    else
    {
        _554 = _545;
    }
    if (_554)
    {
        return false;
    }
    bool _577;
    if (x0)
    {
        bool _563 = !x1;
        bool _576;
        if (!_563)
        {
            _576 = distance(px0, r.p) < distance(px1, r.p);
        }
        else
        {
            _576 = _563;
        }
        _577 = _576;
    }
    else
    {
        _577 = x0;
    }
    float3 _578;
    if (_577)
    {
        _578 = r.p - px0;
    }
    else
    {
        _578 = px1 - r.p;
    }
    float3 dx = _578;
    bool _610;
    if (y0)
    {
        bool _596 = !y1;
        bool _609;
        if (!_596)
        {
            _609 = distance(py0, r.p) < distance(py1, r.p);
        }
        else
        {
            _609 = _596;
        }
        _610 = _609;
    }
    else
    {
        _610 = y0;
    }
    float3 _611;
    if (_610)
    {
        _611 = r.p - py0;
    }
    else
    {
        _611 = py1 - r.p;
    }
    float3 dy = _611;
    float limit = max(0.0199999995529651641845703125f, length(view) * 0.0199999995529651641845703125f);
    bool _633 = length(dx) > limit;
    bool _641;
    if (!_633)
    {
        _641 = length(dy) > limit;
    }
    else
    {
        _641 = _633;
    }
    if (_641)
    {
        return false;
    }
    float3 n = cross(dx, dy);
    float s = max(abs(n.x), max(abs(n.y), abs(n.z)));
    float3 param_11 = n;
    if ((!finite3(param_11)) || (s < 1.000000016862383526387164645044e-16f))
    {
        return false;
    }
    r.ng = normalize(n / s.xxx);
    if (dot(r.ng, r.v) < 0.0f)
    {
        r.ng = -r.ng;
    }
    float3 ns = (normalTexture.Load(int3(pixel, 0)).xyz * 2.0f) - 1.0f.xxx;
    float3 param_12 = ns;
    bool _701 = !finite3(param_12);
    bool _710;
    if (!_701)
    {
        _710 = dot(ns, ns) < 0.25f;
    }
    else
    {
        _710 = _701;
    }
    if (_710)
    {
        return false;
    }
    r.ns = normalize(ns);
    bool _723 = dot(r.ns, r.v) <= 9.9999997473787516355514526367188e-06f;
    bool _733;
    if (!_723)
    {
        _733 = dot(r.ns, r.ng) <= 0.0f;
    }
    else
    {
        _733 = _723;
    }
    if (_733)
    {
        return false;
    }
    float rough = ormTexture.Load(int3(pixel, 0)).y;
    float param_13 = rough;
    if (((!finite1(param_13)) || (rough < 0.0f)) || (rough > 1.0f))
    {
        return false;
    }
    r.roughness = max(rough, 0.039999999105930328369140625f);
    return true;
}

uint hash32(inout uint x)
{
    x ^= (x >> 16u);
    x *= 2146121005u;
    x ^= (x >> 15u);
    x *= 2221713035u;
    return x ^ (x >> 16u);
}

float2 random2(uint seed)
{
    uint param = seed ^ 1757159915u;
    uint _276 = hash32(param);
    uint param_1 = seed ^ 48610963u;
    uint _284 = hash32(param_1);
    return (float2(float(_276 >> 8u), float(_284 >> 8u)) + 0.5f.xx) / 16777216.0f.xx;
}

float3 sampleVisibleGGX(float3 view, float alpha, float2 xi)
{
    float3 vh = normalize(float3(view.xy * alpha, view.z));
    float3 _2258;
    if (vh.z < 0.999989986419677734375f)
    {
        _2258 = normalize(cross(float3(0.0f, 0.0f, 1.0f), vh));
    }
    else
    {
        _2258 = float3(1.0f, 0.0f, 0.0f);
    }
    float3 t1 = _2258;
    float3 t2 = cross(vh, t1);
    float radius = sqrt(xi.x);
    float phi = 6.283185482025146484375f * xi.y;
    float a = radius * cos(phi);
    float b = radius * sin(phi);
    float s = 0.5f * (1.0f + vh.z);
    b = ((1.0f - s) * sqrt(max(0.0f, 1.0f - (a * a)))) + (s * b);
    float3 nh = ((t1 * a) + (t2 * b)) + (vh * sqrt(max(0.0f, (1.0f - (a * a)) - (b * b))));
    return normalize(float3(nh.xy * alpha, max(0.0f, nh.z)));
}

bool environmentNodeValid(GeometryNode node)
{
    float3 param = node.lo.xyz;
    bool _767 = finite3(param);
    bool _775;
    if (_767)
    {
        float3 param_1 = node.hi.xyz;
        _775 = finite3(param_1);
    }
    else
    {
        _775 = _767;
    }
    bool _786;
    if (_775)
    {
        _786 = all(bool3(node.lo.xyz.x <= node.hi.xyz.x, node.lo.xyz.y <= node.hi.xyz.y, node.lo.xyz.z <= node.hi.xyz.z));
    }
    else
    {
        _786 = _775;
    }
    return _786;
}

bool environmentBoxInv(GeometryNode n, float3 o, float3 d, float3 invD, bool nonzero, inout float nearT, inout float farT, inout float tHitNear)
{
    if (nonzero)
    {
        float3 a = (n.lo.xyz - o) * invD;
        float3 b = (n.hi.xyz - o) * invD;
        float3 t0 = min(a, b);
        float3 t1 = max(a, b);
        float tmin = max(max(nearT, t0.x), max(t0.y, t0.z));
        float tmax = min(min(farT, t1.x), min(t1.y, t1.z));
        tHitNear = tmin;
        return tmin <= tmax;
    }
    for (uint k = 0u; k < 3u; k++)
    {
        if (d[k] == 0.0f)
        {
            bool _863 = o[k] < n.lo[k];
            bool _874;
            if (!_863)
            {
                _874 = o[k] > n.hi[k];
            }
            else
            {
                _874 = _863;
            }
            if (_874)
            {
                tHitNear = 1000000015047466219876688855040.0f;
                return false;
            }
        }
        else
        {
            float a_1 = (n.lo[k] - o[k]) * invD[k];
            float b_1 = (n.hi[k] - o[k]) * invD[k];
            nearT = max(nearT, min(a_1, b_1));
            farT = min(farT, max(a_1, b_1));
            if (nearT > farT)
            {
                tHitNear = 1000000015047466219876688855040.0f;
                return false;
            }
        }
    }
    tHitNear = nearT;
    return true;
}

float geometryDifferenceOfProducts(float a, float b, float c, float d)
{
    precise float _123 = c * d;
    float cd = _123;
    float error = mad(-c, d, cd);
    float difference = mad(a, b, -cd);
    return difference + error;
}

float3 geometryTriangleNormal(float3 a, float3 b)
{
    float param = a.y;
    float param_1 = b.z;
    float param_2 = a.z;
    float param_3 = b.y;
    float param_4 = a.z;
    float param_5 = b.x;
    float param_6 = a.x;
    float param_7 = b.z;
    float param_8 = a.x;
    float param_9 = b.y;
    float param_10 = a.y;
    float param_11 = b.x;
    return float3(geometryDifferenceOfProducts(param, param_1, param_2, param_3), geometryDifferenceOfProducts(param_4, param_5, param_6, param_7), geometryDifferenceOfProducts(param_8, param_9, param_10, param_11));
}

int environmentTriangleHit(GeometryTriangle _triangle, float3 localOrigin, float3 localDirection, float nearT, float farT, inout float u, inout float v, inout float t)
{
    float3 param = _triangle.a.xyz;
    bool _930 = !finite3(param);
    bool _940;
    if (!_930)
    {
        float3 param_1 = _triangle.e1.xyz;
        _940 = !finite3(param_1);
    }
    else
    {
        _940 = _930;
    }
    bool _950;
    if (!_940)
    {
        float3 param_2 = _triangle.e2.xyz;
        _950 = !finite3(param_2);
    }
    else
    {
        _950 = _940;
    }
    if (_950)
    {
        return -1;
    }
    float3 p = cross(localDirection, _triangle.e2.xyz);
    float det = dot(_triangle.e1.xyz, p);
    float param_3 = det;
    if (!finite1(param_3))
    {
        return -1;
    }
    if (det == 0.0f)
    {
        return 0;
    }
    float invDet = 1.0f / det;
    float3 delta = localOrigin - _triangle.a.xyz;
    u = dot(delta, p) * invDet;
    float param_4 = u;
    if (!finite1(param_4))
    {
        return -1;
    }
    bool _1001 = u < 0.0f;
    bool _1007;
    if (!_1001)
    {
        _1007 = u > 1.0f;
    }
    else
    {
        _1007 = _1001;
    }
    if (_1007)
    {
        return 0;
    }
    float3 q = cross(delta, _triangle.e1.xyz);
    v = dot(localDirection, q) * invDet;
    float param_5 = v;
    if (!finite1(param_5))
    {
        return -1;
    }
    bool _1030 = v < 0.0f;
    bool _1038;
    if (!_1030)
    {
        _1038 = (u + v) > 1.0f;
    }
    else
    {
        _1038 = _1030;
    }
    if (_1038)
    {
        return 0;
    }
    float3 param_6 = _triangle.e1.xyz;
    float3 param_7 = _triangle.e2.xyz;
    float3 normal = geometryTriangleNormal(param_6, param_7);
    float planeDet = dot(localDirection, normal);
    float3 param_8 = normal;
    bool _1059 = !finite3(param_8);
    bool _1067;
    if (!_1059)
    {
        float param_9 = planeDet;
        _1067 = !finite1(param_9);
    }
    else
    {
        _1067 = _1059;
    }
    if (_1067 || (planeDet == 0.0f))
    {
        return -1;
    }
    t = dot(_triangle.a.xyz - localOrigin, normal) / planeDet;
    float param_10 = t;
    if (!finite1(param_10))
    {
        return -1;
    }
    bool _1092 = t < nearT;
    bool _1099;
    if (!_1092)
    {
        _1099 = t > farT;
    }
    else
    {
        _1099 = _1092;
    }
    if (_1099)
    {
        return 0;
    }
    return 1;
}

int environmentAnyHit(float3 origin, float3 direction, float nearT, float farT)
{
    float3 param = origin;
    bool _1108 = !finite3(param);
    bool _1116;
    if (!_1108)
    {
        float3 param_1 = direction;
        _1116 = !finite3(param_1);
    }
    else
    {
        _1116 = _1108;
    }
    bool _1124;
    if (!_1116)
    {
        float param_2 = nearT;
        _1124 = !finite1(param_2);
    }
    else
    {
        _1124 = _1116;
    }
    bool _1132;
    if (!_1124)
    {
        float param_3 = farT;
        _1132 = !finite1(param_3);
    }
    else
    {
        _1132 = _1124;
    }
    bool _1139 = (_1132 || (nearT < 0.0f)) || (farT <= nearT);
    bool _1147;
    if (!_1139)
    {
        _1147 = dot(direction, direction) <= 0.0f;
    }
    else
    {
        _1147 = _1139;
    }
    if (_1147)
    {
        return -1;
    }
    uint _1157;
    geometryTop.GetDimensions(_1157);
    _1157 = (_1157 - 0) / 48;
    uint topLen = uint(int(_1157));
    uint _1165;
    geometryBottom.GetDimensions(_1165);
    _1165 = (_1165 - 0) / 48;
    uint botLen = uint(int(_1165));
    uint _1174;
    geometryTriangles.GetDimensions(_1174);
    _1174 = (_1174 - 0) / 48;
    uint triLen = uint(int(_1174));
    uint _1183;
    geometryInstances.GetDimensions(_1183);
    _1183 = (_1183 - 0) / 64;
    uint instLen = uint(int(_1183));
    if (topLen == 0u)
    {
        return -1;
    }
    bool topNonzero = all(bool3(direction.x != 0.0f.xxx.x, direction.y != 0.0f.xxx.y, direction.z != 0.0f.xxx.z));
    float _1200;
    if (direction.x != 0.0f)
    {
        _1200 = 1.0f / direction.x;
    }
    else
    {
        _1200 = 0.0f;
    }
    float _1211;
    if (direction.y != 0.0f)
    {
        _1211 = 1.0f / direction.y;
    }
    else
    {
        _1211 = 0.0f;
    }
    float _1222;
    if (direction.z != 0.0f)
    {
        _1222 = 1.0f / direction.z;
    }
    else
    {
        _1222 = 0.0f;
    }
    float3 topInvD = float3(_1200, _1211, _1222);
    GeometryNode _1234;
    _1234.lo = asfloat(geometryTop.Load4(0));
    _1234.hi = asfloat(geometryTop.Load4(16));
    _1234.links = geometryTop.Load4(32);
    GeometryNode rootNode;
    rootNode.lo = _1234.lo;
    rootNode.hi = _1234.hi;
    rootNode.links = _1234.links;
    GeometryNode param_4 = rootNode;
    if (!environmentNodeValid(param_4))
    {
        return -1;
    }
    GeometryNode param_5 = rootNode;
    float3 param_6 = origin;
    float3 param_7 = direction;
    float3 param_8 = topInvD;
    bool param_9 = topNonzero;
    float param_10 = nearT;
    float param_11 = farT;
    float param_12;
    bool _1265 = environmentBoxInv(param_5, param_6, param_7, param_8, param_9, param_10, param_11, param_12);
    float rootNear = param_12;
    if (!_1265)
    {
        return 0;
    }
    bool endpoint = false;
    uint topSize = 1u;
    uint topVisited = 0u;
    uint topStack[64];
    topStack[0] = 0u;
    GeometryNode node;
    GeometryNode n0;
    GeometryNode n1;
    float param_22;
    float param_30;
    GeometryInstance instance;
    GeometryNode bRootNode;
    float _1677;
    float _1688;
    float _1699;
    float param_43;
    uint bottomStack[64];
    GeometryNode bottom;
    GeometryNode b0;
    GeometryNode b1;
    float param_53;
    float param_61;
    GeometryTriangle _triangle;
    float param_67;
    float param_68;
    float param_69;
    while (topSize != 0u)
    {
        uint _1286 = topVisited;
        topVisited = _1286 + uint(1);
        if (_1286 >= topLen)
        {
            return -1;
        }
        uint _1294 = topSize;
        uint _1295 = _1294 - uint(1);
        topSize = _1295;
        uint at = topStack[_1295];
        if (at >= topLen)
        {
            return -1;
        }
        GeometryNode _1307;
        _1307.lo = asfloat(geometryTop.Load4(at * 48 + 0));
        _1307.hi = asfloat(geometryTop.Load4(at * 48 + 16));
        _1307.links = geometryTop.Load4(at * 48 + 32);
        node.lo = _1307.lo;
        node.hi = _1307.hi;
        node.links = _1307.links;
        if (node.links.w == 0u)
        {
            uint c0 = node.links.x;
            uint c1 = node.links.y;
            if ((c0 >= topLen) || (c1 >= topLen))
            {
                return -1;
            }
            GeometryNode _1338;
            _1338.lo = asfloat(geometryTop.Load4(c0 * 48 + 0));
            _1338.hi = asfloat(geometryTop.Load4(c0 * 48 + 16));
            _1338.links = geometryTop.Load4(c0 * 48 + 32);
            n0.lo = _1338.lo;
            n0.hi = _1338.hi;
            n0.links = _1338.links;
            GeometryNode _1348;
            _1348.lo = asfloat(geometryTop.Load4(c1 * 48 + 0));
            _1348.hi = asfloat(geometryTop.Load4(c1 * 48 + 16));
            _1348.links = geometryTop.Load4(c1 * 48 + 32);
            n1.lo = _1348.lo;
            n1.hi = _1348.hi;
            n1.links = _1348.links;
            GeometryNode param_13 = n0;
            bool _1358 = !environmentNodeValid(param_13);
            bool _1366;
            if (!_1358)
            {
                GeometryNode param_14 = n1;
                _1366 = !environmentNodeValid(param_14);
            }
            else
            {
                _1366 = _1358;
            }
            if (_1366)
            {
                return -1;
            }
            GeometryNode param_15 = n0;
            float3 param_16 = origin;
            float3 param_17 = direction;
            float3 param_18 = topInvD;
            bool param_19 = topNonzero;
            float param_20 = nearT;
            float param_21 = farT;
            bool _1387 = environmentBoxInv(param_15, param_16, param_17, param_18, param_19, param_20, param_21, param_22);
            float t0 = param_22;
            bool h0 = _1387;
            GeometryNode param_23 = n1;
            float3 param_24 = origin;
            float3 param_25 = direction;
            float3 param_26 = topInvD;
            bool param_27 = topNonzero;
            float param_28 = nearT;
            float param_29 = farT;
            bool _1406 = environmentBoxInv(param_23, param_24, param_25, param_26, param_27, param_28, param_29, param_30);
            float t1 = param_30;
            bool h1 = _1406;
            if (h0 && h1)
            {
                if ((topSize + 2u) > 64u)
                {
                    return -1;
                }
                if (t0 <= t1)
                {
                    uint _1424 = topSize;
                    topSize = _1424 + uint(1);
                    topStack[_1424] = c1;
                    uint _1428 = topSize;
                    topSize = _1428 + uint(1);
                    topStack[_1428] = c0;
                }
                else
                {
                    uint _1433 = topSize;
                    topSize = _1433 + uint(1);
                    topStack[_1433] = c0;
                    uint _1437 = topSize;
                    topSize = _1437 + uint(1);
                    topStack[_1437] = c1;
                }
            }
            else
            {
                if (h0)
                {
                    if ((topSize + 1u) > 64u)
                    {
                        return -1;
                    }
                    uint _1451 = topSize;
                    topSize = _1451 + uint(1);
                    topStack[_1451] = c0;
                }
                else
                {
                    if (h1)
                    {
                        if ((topSize + 1u) > 64u)
                        {
                            return -1;
                        }
                        uint _1465 = topSize;
                        topSize = _1465 + uint(1);
                        topStack[_1465] = c1;
                    }
                }
            }
            continue;
        }
        bool _1472 = node.links.w != 1u;
        bool _1480;
        if (!_1472)
        {
            _1480 = node.links.z >= instLen;
        }
        else
        {
            _1480 = _1472;
        }
        if (_1480)
        {
            return -1;
        }
        GeometryInstance _1491;
        _1491.inverse0 = asfloat(geometryInstances.Load4(node.links.z * 64 + 0));
        _1491.inverse1 = asfloat(geometryInstances.Load4(node.links.z * 64 + 16));
        _1491.inverse2 = asfloat(geometryInstances.Load4(node.links.z * 64 + 32));
        _1491.identity = geometryInstances.Load4(node.links.z * 64 + 48);
        instance.inverse0 = _1491.inverse0;
        instance.inverse1 = _1491.inverse1;
        instance.inverse2 = _1491.inverse2;
        instance.identity = _1491.identity;
        bool _1504 = any(isnan(instance.inverse0));
        bool _1512;
        if (!_1504)
        {
            _1512 = any(isinf(instance.inverse0));
        }
        else
        {
            _1512 = _1504;
        }
        bool _1520;
        if (!_1512)
        {
            _1520 = any(isnan(instance.inverse1));
        }
        else
        {
            _1520 = _1512;
        }
        bool _1528;
        if (!_1520)
        {
            _1528 = any(isinf(instance.inverse1));
        }
        else
        {
            _1528 = _1520;
        }
        bool _1536;
        if (!_1528)
        {
            _1536 = any(isnan(instance.inverse2));
        }
        else
        {
            _1536 = _1528;
        }
        bool _1544;
        if (!_1536)
        {
            _1544 = any(isinf(instance.inverse2));
        }
        else
        {
            _1544 = _1536;
        }
        if (_1544)
        {
            return -1;
        }
        float inverseDet = dot(instance.inverse0.xyz, cross(instance.inverse1.xyz, instance.inverse2.xyz));
        float param_31 = inverseDet;
        if ((!finite1(param_31)) || (inverseDet == 0.0f))
        {
            return -1;
        }
        float3 localOrigin = float3(dot(instance.inverse0, float4(origin, 1.0f)), dot(instance.inverse1, float4(origin, 1.0f)), dot(instance.inverse2, float4(origin, 1.0f)));
        float3 localDirection = float3(dot(instance.inverse0.xyz, direction), dot(instance.inverse1.xyz, direction), dot(instance.inverse2.xyz, direction));
        float directionSquared = dot(localDirection, localDirection);
        float3 param_32 = localOrigin;
        bool _1620 = !finite3(param_32);
        bool _1628;
        if (!_1620)
        {
            float3 param_33 = localDirection;
            _1628 = !finite3(param_33);
        }
        else
        {
            _1628 = _1620;
        }
        bool _1636;
        if (!_1628)
        {
            float param_34 = directionSquared;
            _1636 = !finite1(param_34);
        }
        else
        {
            _1636 = _1628;
        }
        if (_1636 || (directionSquared <= 0.0f))
        {
            return -1;
        }
        uint bRoot = instance.identity.x;
        if (bRoot >= botLen)
        {
            return -1;
        }
        GeometryNode _1655;
        _1655.lo = asfloat(geometryBottom.Load4(bRoot * 48 + 0));
        _1655.hi = asfloat(geometryBottom.Load4(bRoot * 48 + 16));
        _1655.links = geometryBottom.Load4(bRoot * 48 + 32);
        bRootNode.lo = _1655.lo;
        bRootNode.hi = _1655.hi;
        bRootNode.links = _1655.links;
        GeometryNode param_35 = bRootNode;
        if (!environmentNodeValid(param_35))
        {
            return -1;
        }
        bool botNonzero = all(bool3(localDirection.x != 0.0f.xxx.x, localDirection.y != 0.0f.xxx.y, localDirection.z != 0.0f.xxx.z));
        if (localDirection.x != 0.0f)
        {
            _1677 = 1.0f / localDirection.x;
        }
        else
        {
            _1677 = 0.0f;
        }
        if (localDirection.y != 0.0f)
        {
            _1688 = 1.0f / localDirection.y;
        }
        else
        {
            _1688 = 0.0f;
        }
        if (localDirection.z != 0.0f)
        {
            _1699 = 1.0f / localDirection.z;
        }
        else
        {
            _1699 = 0.0f;
        }
        float3 botInvD = float3(_1677, _1688, _1699);
        GeometryNode param_36 = bRootNode;
        float3 param_37 = localOrigin;
        float3 param_38 = localDirection;
        float3 param_39 = botInvD;
        bool param_40 = botNonzero;
        float param_41 = nearT;
        float param_42 = farT;
        bool _1724 = environmentBoxInv(param_36, param_37, param_38, param_39, param_40, param_41, param_42, param_43);
        float bRootNear = param_43;
        if (!_1724)
        {
            continue;
        }
        uint bottomSize = 1u;
        uint bottomVisited = 0u;
        bottomStack[0] = bRoot;
        while (bottomSize != 0u)
        {
            uint _1742 = bottomVisited;
            bottomVisited = _1742 + uint(1);
            if (_1742 >= botLen)
            {
                return -1;
            }
            uint _1749 = bottomSize;
            uint _1750 = _1749 - uint(1);
            bottomSize = _1750;
            at = bottomStack[_1750];
            if (at >= botLen)
            {
                return -1;
            }
            GeometryNode _1762;
            _1762.lo = asfloat(geometryBottom.Load4(at * 48 + 0));
            _1762.hi = asfloat(geometryBottom.Load4(at * 48 + 16));
            _1762.links = geometryBottom.Load4(at * 48 + 32);
            bottom.lo = _1762.lo;
            bottom.hi = _1762.hi;
            bottom.links = _1762.links;
            if (bottom.links.w == 0u)
            {
                uint c0_1 = bottom.links.x;
                uint c1_1 = bottom.links.y;
                if ((c0_1 >= botLen) || (c1_1 >= botLen))
                {
                    return -1;
                }
                GeometryNode _1793;
                _1793.lo = asfloat(geometryBottom.Load4(c0_1 * 48 + 0));
                _1793.hi = asfloat(geometryBottom.Load4(c0_1 * 48 + 16));
                _1793.links = geometryBottom.Load4(c0_1 * 48 + 32);
                b0.lo = _1793.lo;
                b0.hi = _1793.hi;
                b0.links = _1793.links;
                GeometryNode _1803;
                _1803.lo = asfloat(geometryBottom.Load4(c1_1 * 48 + 0));
                _1803.hi = asfloat(geometryBottom.Load4(c1_1 * 48 + 16));
                _1803.links = geometryBottom.Load4(c1_1 * 48 + 32);
                b1.lo = _1803.lo;
                b1.hi = _1803.hi;
                b1.links = _1803.links;
                GeometryNode param_44 = b0;
                bool _1813 = !environmentNodeValid(param_44);
                bool _1821;
                if (!_1813)
                {
                    GeometryNode param_45 = b1;
                    _1821 = !environmentNodeValid(param_45);
                }
                else
                {
                    _1821 = _1813;
                }
                if (_1821)
                {
                    return -1;
                }
                GeometryNode param_46 = b0;
                float3 param_47 = localOrigin;
                float3 param_48 = localDirection;
                float3 param_49 = botInvD;
                bool param_50 = botNonzero;
                float param_51 = nearT;
                float param_52 = farT;
                bool _1842 = environmentBoxInv(param_46, param_47, param_48, param_49, param_50, param_51, param_52, param_53);
                float t0_1 = param_53;
                bool h0_1 = _1842;
                GeometryNode param_54 = b1;
                float3 param_55 = localOrigin;
                float3 param_56 = localDirection;
                float3 param_57 = botInvD;
                bool param_58 = botNonzero;
                float param_59 = nearT;
                float param_60 = farT;
                bool _1861 = environmentBoxInv(param_54, param_55, param_56, param_57, param_58, param_59, param_60, param_61);
                float t1_1 = param_61;
                bool h1_1 = _1861;
                if (h0_1 && h1_1)
                {
                    if ((bottomSize + 2u) > 64u)
                    {
                        return -1;
                    }
                    if (t0_1 <= t1_1)
                    {
                        uint _1879 = bottomSize;
                        bottomSize = _1879 + uint(1);
                        bottomStack[_1879] = c1_1;
                        uint _1883 = bottomSize;
                        bottomSize = _1883 + uint(1);
                        bottomStack[_1883] = c0_1;
                    }
                    else
                    {
                        uint _1888 = bottomSize;
                        bottomSize = _1888 + uint(1);
                        bottomStack[_1888] = c0_1;
                        uint _1892 = bottomSize;
                        bottomSize = _1892 + uint(1);
                        bottomStack[_1892] = c1_1;
                    }
                }
                else
                {
                    if (h0_1)
                    {
                        if ((bottomSize + 1u) > 64u)
                        {
                            return -1;
                        }
                        uint _1906 = bottomSize;
                        bottomSize = _1906 + uint(1);
                        bottomStack[_1906] = c0_1;
                    }
                    else
                    {
                        if (h1_1)
                        {
                            if ((bottomSize + 1u) > 64u)
                            {
                                return -1;
                            }
                            uint _1920 = bottomSize;
                            bottomSize = _1920 + uint(1);
                            bottomStack[_1920] = c1_1;
                        }
                    }
                }
                continue;
            }
            bool _1928 = bottom.links.z > triLen;
            bool _1939;
            if (!_1928)
            {
                _1939 = bottom.links.w > (triLen - bottom.links.z);
            }
            else
            {
                _1939 = _1928;
            }
            if (_1939)
            {
                return -1;
            }
            for (uint i = 0u; i < bottom.links.w; i++)
            {
                GeometryTriangle _1960;
                _1960.a = asfloat(geometryTriangles.Load4((bottom.links.z + i) * 48 + 0));
                _1960.e1 = asfloat(geometryTriangles.Load4((bottom.links.z + i) * 48 + 16));
                _1960.e2 = asfloat(geometryTriangles.Load4((bottom.links.z + i) * 48 + 32));
                _triangle.a = _1960.a;
                _triangle.e1 = _1960.e1;
                _triangle.e2 = _1960.e2;
                GeometryTriangle param_62 = _triangle;
                float3 param_63 = localOrigin;
                float3 param_64 = localDirection;
                float param_65 = nearT;
                float param_66 = farT;
                int _1985 = environmentTriangleHit(param_62, param_63, param_64, param_65, param_66, param_67, param_68, param_69);
                float u = param_67;
                float v = param_68;
                float t = param_69;
                int intersection = _1985;
                if (intersection < 0)
                {
                    return -1;
                }
                if (intersection == 0)
                {
                    continue;
                }
                bool _2003 = t <= (nearT + 1.9999999494757503271102905273438e-05f);
                bool _2011;
                if (!_2003)
                {
                    _2011 = t >= (farT - 1.9999999494757503271102905273438e-05f);
                }
                else
                {
                    _2011 = _2003;
                }
                if (_2011)
                {
                    endpoint = true;
                    continue;
                }
                return 1;
            }
        }
    }
    return endpoint ? (-1) : 0;
}

int environmentRay(Receiver r, float3 direction)
{
    float3 param = direction;
    if (!finite3(param))
    {
        return 0;
    }
    if (dot(direction, r.ng) <= 0.0f)
    {
        return 1;
    }
    bool _2039 = cb_policy.x != 1u;
    bool _2046;
    if (!_2039)
    {
        uint _2043;
        geometryTop.GetDimensions(_2043);
        _2043 = (_2043 - 0) / 48;
        _2046 = int(_2043) == 0;
    }
    else
    {
        _2046 = _2039;
    }
    bool _2053;
    if (!_2046)
    {
        uint _2050;
        geometryBottom.GetDimensions(_2050);
        _2050 = (_2050 - 0) / 48;
        _2053 = int(_2050) == 0;
    }
    else
    {
        _2053 = _2046;
    }
    bool _2060;
    if (!_2053)
    {
        uint _2057;
        geometryTriangles.GetDimensions(_2057);
        _2057 = (_2057 - 0) / 48;
        _2060 = int(_2057) == 0;
    }
    else
    {
        _2060 = _2053;
    }
    bool _2067;
    if (!_2060)
    {
        uint _2064;
        geometryInstances.GetDimensions(_2064);
        _2064 = (_2064 - 0) / 64;
        _2067 = int(_2064) == 0;
    }
    else
    {
        _2067 = _2060;
    }
    if (_2067)
    {
        return 0;
    }
    GeometryNode _2073;
    _2073.lo = asfloat(geometryTop.Load4(0));
    _2073.hi = asfloat(geometryTop.Load4(16));
    _2073.links = geometryTop.Load4(32);
    GeometryNode root;
    root.lo = _2073.lo;
    root.hi = _2073.hi;
    root.links = _2073.links;
    float3 param_1 = root.lo.xyz;
    bool _2085 = !finite3(param_1);
    bool _2095;
    if (!_2085)
    {
        float3 param_2 = root.hi.xyz;
        _2095 = !finite3(param_2);
    }
    else
    {
        _2095 = _2085;
    }
    bool _2107;
    if (!_2095)
    {
        _2107 = any(bool3(root.lo.xyz.x > root.hi.xyz.x, root.lo.xyz.y > root.hi.xyz.y, root.lo.xyz.z > root.hi.xyz.z));
    }
    else
    {
        _2107 = _2095;
    }
    if (_2107)
    {
        return 0;
    }
    float3 origin = r.p + (r.ng * cb_parameters.x);
    float entry = 0.0f;
    float exit = 3.4028234663852885981170418348452e+38f;
    for (uint k = 0u; k < 3u; k++)
    {
        if (direction[k] == 0.0f)
        {
            bool _2143 = origin[k] < root.lo[k];
            bool _2154;
            if (!_2143)
            {
                _2154 = origin[k] > root.hi[k];
            }
            else
            {
                _2154 = _2143;
            }
            if (_2154)
            {
                return 2;
            }
        }
        else
        {
            float a = (root.lo[k] - origin[k]) / direction[k];
            float b = (root.hi[k] - origin[k]) / direction[k];
            entry = max(entry, min(a, b));
            exit = min(exit, max(a, b));
            if (entry > exit)
            {
                return 2;
            }
        }
    }
    float param_3 = exit;
    if (!finite1(param_3))
    {
        return 0;
    }
    if (exit < 0.0f)
    {
        return 2;
    }
    float tmax = exit + max(0.001000000047497451305389404296875f, abs(exit) * 9.9999997473787516355514526367188e-06f);
    float3 param_4 = origin;
    float3 param_5 = direction;
    float param_6 = 0.0f;
    float param_7 = tmax;
    int hit = environmentAnyHit(param_4, param_5, param_6, param_7);
    int _2232;
    if (hit < 0)
    {
        _2232 = 0;
    }
    else
    {
        _2232 = (hit > 0) ? 1 : 2;
    }
    return _2232;
}

float4 traceLobe(Receiver r, int2 pixel, uint firstRay, uint rayCount)
{
    if (cb_policy.y == 1u)
    {
        return float4(1.0f, 0.0f, 1.0f, 1.0f);
    }
    if (cb_policy.x != 1u)
    {
        return float4(0.0f, 0.0f, 1.0f, 1.0f);
    }
    bool3 _2363 = (abs(r.ns.z) < 0.999000012874603271484375f).xxx;
    float3 t = normalize(cross(float3(_2363.x ? float3(0.0f, 0.0f, 1.0f).x : float3(1.0f, 0.0f, 0.0f).x, _2363.y ? float3(0.0f, 0.0f, 1.0f).y : float3(1.0f, 0.0f, 0.0f).y, _2363.z ? float3(0.0f, 0.0f, 1.0f).z : float3(1.0f, 0.0f, 0.0f).z), r.ns));
    float3 b = cross(r.ns, t);
    float3 v = float3(dot(r.v, t), dot(r.v, b), dot(r.v, r.ns));
    uint count = (r.roughness <= 0.0599999986588954925537109375f) ? 1u : 4u;
    float visible = 0.0f;
    float known = 0.0f;
    float total = 0.0f;
    bool anyUnknown = false;
    bool anyEscape = false;
    bool allEscape = true;
    float alpha = r.roughness * r.roughness;
    uint seed = (uint(pixel.x) * 2654435769u) ^ (uint(pixel.y) * 2246822507u);
    uint param = seed;
    float2 rotation = random2(param);
    float3 localL;
    uint i = firstRay;
    for (;;)
    {
        bool _2433 = i < count;
        bool _2441;
        if (_2433)
        {
            _2441 = i < (firstRay + rayCount);
        }
        else
        {
            _2441 = _2433;
        }
        if (_2441)
        {
            float weight = 1.0f;
            if (count == 1u)
            {
                localL = float3(-v.xy, v.z);
            }
            else
            {
                float2 xi = frac(float2((float(i) + 0.5f) / 4.0f, (float(((i & 1u) * 2u) + (i >> 1u)) * 0.25f) + 0.125f) + rotation);
                float3 param_1 = v;
                float param_2 = alpha;
                float2 param_3 = xi;
                float3 h = sampleVisibleGGX(param_1, param_2, param_3);
                localL = reflect(-v, h);
                if (localL.z <= 0.0f)
                {
                    uint _2568 = i;
                    i = _2568 + uint(1);
                    continue;
                }
                float c = localL.z;
                weight = (2.0f * c) / (c + sqrt((alpha * alpha) + (((1.0f - (alpha * alpha)) * c) * c)));
            }
            float3 worldL = normalize(((t * localL.x) + (b * localL.y)) + (r.ns * localL.z));
            Receiver param_4 = r;
            float3 param_5 = worldL;
            int outcome = environmentRay(param_4, param_5);
            total += weight;
            anyUnknown = anyUnknown || (outcome == 0);
            anyEscape = anyEscape || (outcome == 2);
            allEscape = allEscape && (outcome == 2);
            if (outcome != 0)
            {
                known += weight;
            }
            if (outcome == 2)
            {
                visible += weight;
            }
            uint _2568 = i;
            i = _2568 + uint(1);
            continue;
        }
        else
        {
            break;
        }
    }
    if (total <= 0.0f)
    {
        return float4(0.0f, 1.0f, 0.0f, 1.0f);
    }
    float _2578;
    if (allEscape)
    {
        _2578 = 1.0f;
    }
    else
    {
        float _2583;
        if (anyEscape)
        {
            _2583 = clamp(visible / total, 0.0f, 1.0f);
        }
        else
        {
            _2583 = 0.0f;
        }
        _2578 = _2583;
    }
    float visibility = _2578;
    float _2595;
    if (anyUnknown)
    {
        _2595 = clamp(known / total, 0.0f, 1.0f);
    }
    else
    {
        _2595 = 1.0f;
    }
    float knownFraction = _2595;
    return float4(visibility, knownFraction, float(anyUnknown), 1.0f);
}

void comp_main()
{
    int2 pixel = int2(gl_GlobalInvocationID.xy);
    int2 _2622 = int2(cb_dimensions.zw);
    if (any(bool2(pixel.x >= _2622.x, pixel.y >= _2622.y)))
    {
        return;
    }
    int2 param = pixel;
    int2 source = traceToSource(param);
    int2 param_1 = source;
    Receiver param_2;
    bool _2636 = receiver(param_1, param_2);
    Receiver r = param_2;
    if (!_2636)
    {
        outputVisibility[pixel] = float4(0.0f, 0.0f, 1.0f, 0.0f);
        return;
    }
    if ((cb_target.z & 1u) == 0u)
    {
        Receiver param_3 = r;
        int2 param_4 = source;
        uint param_5 = 0u;
        uint param_6 = 4u;
        outputVisibility[pixel] = traceLobe(param_3, param_4, param_5, param_6);
        return;
    }
    Receiver param_7 = r;
    int2 param_8 = source;
    uint param_9 = cb_policy.w & 3u;
    uint param_10 = 1u;
    float4 current = traceLobe(param_7, param_8, param_9, param_10);
    float4 result = current;
    if (cb_policy.w >= 4u)
    {
        float4 clip = mul(float4(r.p, 1.0f), cb_prevViewProjection);
        float param_11 = clip.w;
        bool _2697 = finite1(param_11);
        bool _2704;
        if (_2697)
        {
            _2704 = clip.w > 9.9999999747524270787835121154785e-07f;
        }
        else
        {
            _2704 = _2697;
        }
        if (_2704)
        {
            float2 ndc = clip.xy / clip.w.xx;
            float2 uv = float2((ndc.x * 0.5f) + 0.5f, 0.5f - (ndc.y * 0.5f));
            int2 hp = int2(uv * float2(cb_dimensions.zw));
            bool _2734 = all(bool2(hp.x >= int2(0, 0).x, hp.y >= int2(0, 0).y));
            bool _2744;
            if (_2734)
            {
                int2 _2741 = int2(cb_dimensions.zw);
                _2744 = all(bool2(hp.x < _2741.x, hp.y < _2741.y));
            }
            else
            {
                _2744 = _2734;
            }
            if (_2744)
            {
                float4 history = halfVisibility.Load(int3(hp, 0));
                bool _2755 = history.w >= 0.5f;
                bool _2762;
                if (_2755)
                {
                    float3 param_12 = history.xyz;
                    _2762 = finite3(param_12);
                }
                else
                {
                    _2762 = _2755;
                }
                bool _2769;
                if (_2762)
                {
                    float param_13 = history.x;
                    _2769 = finite1(param_13);
                }
                else
                {
                    _2769 = _2762;
                }
                Receiver hr;
                bool _2780;
                if (_2769)
                {
                    int2 param_14 = hp;
                    int2 param_15 = traceToSource(param_14);
                    Receiver param_16;
                    bool _2778 = receiver(param_15, param_16);
                    hr = param_16;
                    _2780 = _2778;
                }
                else
                {
                    _2780 = _2769;
                }
                bool _2800;
                if (_2780)
                {
                    _2800 = distance(hr.p, r.p) <= max(cb_parameters.x, length(cb_camera.xyz - r.p) * 0.0199999995529651641845703125f);
                }
                else
                {
                    _2800 = _2780;
                }
                bool compatible = _2800;
                if (compatible)
                {
                    result = lerp(history, current, 0.25f.xxxx);
                }
            }
        }
    }
    outputVisibility[pixel] = result;
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

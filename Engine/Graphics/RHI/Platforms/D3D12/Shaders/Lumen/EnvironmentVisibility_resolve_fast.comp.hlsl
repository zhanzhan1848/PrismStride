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

static uint3 gl_WorkGroupID;
static uint3 gl_LocalInvocationID;
static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

groupshared Receiver sourceReceiverCache[36];
groupshared uint sourceReceiverValid[36];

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
    bool _221 = !isnan(v);
    bool _227;
    if (_221)
    {
        _227 = !isinf(v);
    }
    else
    {
        _227 = _221;
    }
    return _227;
}

bool finite3(float3 v)
{
    bool _209 = !any(isnan(v));
    bool _216;
    if (_209)
    {
        _216 = !any(isinf(v));
    }
    else
    {
        _216 = _209;
    }
    return _216;
}

bool pointAt(int2 pixel, inout float3 p)
{
    int2 size = int2(cb_dimensions.xy);
    bool _240 = any(bool2(pixel.x < int2(0, 0).x, pixel.y < int2(0, 0).y));
    bool _248;
    if (!_240)
    {
        _248 = any(bool2(pixel.x >= size.x, pixel.y >= size.y));
    }
    else
    {
        _248 = _240;
    }
    if (_248)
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
    bool _312 = any(isnan(ndc));
    bool _319;
    if (!_312)
    {
        _319 = any(isinf(ndc));
    }
    else
    {
        _319 = _312;
    }
    if (_319)
    {
        return false;
    }
    float4 h = mul(float4(ndc, z, 1.0f), cb_inverseViewProjection);
    float param_1 = h.w;
    bool _338 = !finite1(param_1);
    bool _347;
    if (!_338)
    {
        _347 = abs(h.w) < 9.9999999392252902907785028219223e-09f;
    }
    else
    {
        _347 = _338;
    }
    if (_347)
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
    uint _371_dummy_parameter;
    int2 _371 = int2(spvTextureSize(depthTexture, uint(0), _371_dummy_parameter));
    int2 _375 = int2(cb_dimensions.xy);
    bool _377 = any(bool2(_371.x != _375.x, _371.y != _375.y));
    bool _390;
    if (!_377)
    {
        uint _383_dummy_parameter;
        int2 _383 = int2(spvTextureSize(normalTexture, uint(0), _383_dummy_parameter));
        int2 _387 = int2(cb_dimensions.xy);
        _390 = any(bool2(_383.x != _387.x, _383.y != _387.y));
    }
    else
    {
        _390 = _377;
    }
    bool _403;
    if (!_390)
    {
        uint _396_dummy_parameter;
        int2 _396 = int2(spvTextureSize(ormTexture, uint(0), _396_dummy_parameter));
        int2 _400 = int2(cb_dimensions.xy);
        _403 = any(bool2(_396.x != _400.x, _396.y != _400.y));
    }
    else
    {
        _403 = _390;
    }
    if (_403)
    {
        return false;
    }
    int2 param = pixel;
    float3 param_1;
    bool _410 = pointAt(param, param_1);
    r.p = param_1;
    if (!_410)
    {
        return false;
    }
    float3 view = cb_camera.xyz - r.p;
    float3 param_2 = view;
    bool _428 = !finite3(param_2);
    bool _437;
    if (!_428)
    {
        _437 = dot(view, view) < 1.0000000133514319600180897396058e-10f;
    }
    else
    {
        _437 = _428;
    }
    if (_437)
    {
        return false;
    }
    r.v = normalize(view);
    int2 param_3 = pixel - int2(1, 0);
    float3 param_4;
    bool _451 = pointAt(param_3, param_4);
    float3 px0 = param_4;
    bool x0 = _451;
    int2 param_5 = pixel + int2(1, 0);
    float3 param_6;
    bool _459 = pointAt(param_5, param_6);
    float3 px1 = param_6;
    bool x1 = _459;
    int2 param_7 = pixel - int2(0, 1);
    float3 param_8;
    bool _468 = pointAt(param_7, param_8);
    float3 py0 = param_8;
    bool y0 = _468;
    int2 param_9 = pixel + int2(0, 1);
    float3 param_10;
    bool _476 = pointAt(param_9, param_10);
    float3 py1 = param_10;
    bool y1 = _476;
    bool _482 = (!x0) && (!x1);
    bool _491;
    if (!_482)
    {
        _491 = (!y0) && (!y1);
    }
    else
    {
        _491 = _482;
    }
    if (_491)
    {
        return false;
    }
    bool _514;
    if (x0)
    {
        bool _500 = !x1;
        bool _513;
        if (!_500)
        {
            _513 = distance(px0, r.p) < distance(px1, r.p);
        }
        else
        {
            _513 = _500;
        }
        _514 = _513;
    }
    else
    {
        _514 = x0;
    }
    float3 _515;
    if (_514)
    {
        _515 = r.p - px0;
    }
    else
    {
        _515 = px1 - r.p;
    }
    float3 dx = _515;
    bool _547;
    if (y0)
    {
        bool _533 = !y1;
        bool _546;
        if (!_533)
        {
            _546 = distance(py0, r.p) < distance(py1, r.p);
        }
        else
        {
            _546 = _533;
        }
        _547 = _546;
    }
    else
    {
        _547 = y0;
    }
    float3 _548;
    if (_547)
    {
        _548 = r.p - py0;
    }
    else
    {
        _548 = py1 - r.p;
    }
    float3 dy = _548;
    float limit = max(0.0199999995529651641845703125f, length(view) * 0.0199999995529651641845703125f);
    bool _570 = length(dx) > limit;
    bool _578;
    if (!_570)
    {
        _578 = length(dy) > limit;
    }
    else
    {
        _578 = _570;
    }
    if (_578)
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
    bool _638 = !finite3(param_12);
    bool _647;
    if (!_638)
    {
        _647 = dot(ns, ns) < 0.25f;
    }
    else
    {
        _647 = _638;
    }
    if (_647)
    {
        return false;
    }
    r.ns = normalize(ns);
    bool _660 = dot(r.ns, r.v) <= 9.9999997473787516355514526367188e-06f;
    bool _670;
    if (!_660)
    {
        _670 = dot(r.ns, r.ng) <= 0.0f;
    }
    else
    {
        _670 = _660;
    }
    if (_670)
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

bool environmentNodeValid(GeometryNode node)
{
    float3 param = node.lo.xyz;
    bool _704 = finite3(param);
    bool _712;
    if (_704)
    {
        float3 param_1 = node.hi.xyz;
        _712 = finite3(param_1);
    }
    else
    {
        _712 = _704;
    }
    bool _723;
    if (_712)
    {
        _723 = all(bool3(node.lo.xyz.x <= node.hi.xyz.x, node.lo.xyz.y <= node.hi.xyz.y, node.lo.xyz.z <= node.hi.xyz.z));
    }
    else
    {
        _723 = _712;
    }
    return _723;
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
            bool _801 = o[k] < n.lo[k];
            bool _812;
            if (!_801)
            {
                _812 = o[k] > n.hi[k];
            }
            else
            {
                _812 = _801;
            }
            if (_812)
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
    precise float _103 = c * d;
    float cd = _103;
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
    bool _868 = !finite3(param);
    bool _878;
    if (!_868)
    {
        float3 param_1 = _triangle.e1.xyz;
        _878 = !finite3(param_1);
    }
    else
    {
        _878 = _868;
    }
    bool _888;
    if (!_878)
    {
        float3 param_2 = _triangle.e2.xyz;
        _888 = !finite3(param_2);
    }
    else
    {
        _888 = _878;
    }
    if (_888)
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
    bool _939 = u < 0.0f;
    bool _945;
    if (!_939)
    {
        _945 = u > 1.0f;
    }
    else
    {
        _945 = _939;
    }
    if (_945)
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
    bool _968 = v < 0.0f;
    bool _976;
    if (!_968)
    {
        _976 = (u + v) > 1.0f;
    }
    else
    {
        _976 = _968;
    }
    if (_976)
    {
        return 0;
    }
    float3 param_6 = _triangle.e1.xyz;
    float3 param_7 = _triangle.e2.xyz;
    float3 normal = geometryTriangleNormal(param_6, param_7);
    float planeDet = dot(localDirection, normal);
    float3 param_8 = normal;
    bool _997 = !finite3(param_8);
    bool _1005;
    if (!_997)
    {
        float param_9 = planeDet;
        _1005 = !finite1(param_9);
    }
    else
    {
        _1005 = _997;
    }
    if (_1005 || (planeDet == 0.0f))
    {
        return -1;
    }
    t = dot(_triangle.a.xyz - localOrigin, normal) / planeDet;
    float param_10 = t;
    if (!finite1(param_10))
    {
        return -1;
    }
    bool _1030 = t < nearT;
    bool _1037;
    if (!_1030)
    {
        _1037 = t > farT;
    }
    else
    {
        _1037 = _1030;
    }
    if (_1037)
    {
        return 0;
    }
    return 1;
}

int environmentAnyHit(float3 origin, float3 direction, float nearT, float farT)
{
    float3 param = origin;
    bool _1046 = !finite3(param);
    bool _1054;
    if (!_1046)
    {
        float3 param_1 = direction;
        _1054 = !finite3(param_1);
    }
    else
    {
        _1054 = _1046;
    }
    bool _1062;
    if (!_1054)
    {
        float param_2 = nearT;
        _1062 = !finite1(param_2);
    }
    else
    {
        _1062 = _1054;
    }
    bool _1070;
    if (!_1062)
    {
        float param_3 = farT;
        _1070 = !finite1(param_3);
    }
    else
    {
        _1070 = _1062;
    }
    bool _1077 = (_1070 || (nearT < 0.0f)) || (farT <= nearT);
    bool _1085;
    if (!_1077)
    {
        _1085 = dot(direction, direction) <= 0.0f;
    }
    else
    {
        _1085 = _1077;
    }
    if (_1085)
    {
        return -1;
    }
    uint _1095;
    geometryTop.GetDimensions(_1095);
    _1095 = (_1095 - 0) / 48;
    uint topLen = uint(int(_1095));
    uint _1103;
    geometryBottom.GetDimensions(_1103);
    _1103 = (_1103 - 0) / 48;
    uint botLen = uint(int(_1103));
    uint _1112;
    geometryTriangles.GetDimensions(_1112);
    _1112 = (_1112 - 0) / 48;
    uint triLen = uint(int(_1112));
    uint _1121;
    geometryInstances.GetDimensions(_1121);
    _1121 = (_1121 - 0) / 64;
    uint instLen = uint(int(_1121));
    if (topLen == 0u)
    {
        return -1;
    }
    bool topNonzero = all(bool3(direction.x != 0.0f.xxx.x, direction.y != 0.0f.xxx.y, direction.z != 0.0f.xxx.z));
    float _1138;
    if (direction.x != 0.0f)
    {
        _1138 = 1.0f / direction.x;
    }
    else
    {
        _1138 = 0.0f;
    }
    float _1149;
    if (direction.y != 0.0f)
    {
        _1149 = 1.0f / direction.y;
    }
    else
    {
        _1149 = 0.0f;
    }
    float _1160;
    if (direction.z != 0.0f)
    {
        _1160 = 1.0f / direction.z;
    }
    else
    {
        _1160 = 0.0f;
    }
    float3 topInvD = float3(_1138, _1149, _1160);
    GeometryNode _1172;
    _1172.lo = asfloat(geometryTop.Load4(0));
    _1172.hi = asfloat(geometryTop.Load4(16));
    _1172.links = geometryTop.Load4(32);
    GeometryNode rootNode;
    rootNode.lo = _1172.lo;
    rootNode.hi = _1172.hi;
    rootNode.links = _1172.links;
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
    bool _1203 = environmentBoxInv(param_5, param_6, param_7, param_8, param_9, param_10, param_11, param_12);
    float rootNear = param_12;
    if (!_1203)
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
    float _1615;
    float _1626;
    float _1637;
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
        uint _1224 = topVisited;
        topVisited = _1224 + uint(1);
        if (_1224 >= topLen)
        {
            return -1;
        }
        uint _1232 = topSize;
        uint _1233 = _1232 - uint(1);
        topSize = _1233;
        uint at = topStack[_1233];
        if (at >= topLen)
        {
            return -1;
        }
        GeometryNode _1245;
        _1245.lo = asfloat(geometryTop.Load4(at * 48 + 0));
        _1245.hi = asfloat(geometryTop.Load4(at * 48 + 16));
        _1245.links = geometryTop.Load4(at * 48 + 32);
        node.lo = _1245.lo;
        node.hi = _1245.hi;
        node.links = _1245.links;
        if (node.links.w == 0u)
        {
            uint c0 = node.links.x;
            uint c1 = node.links.y;
            if ((c0 >= topLen) || (c1 >= topLen))
            {
                return -1;
            }
            GeometryNode _1276;
            _1276.lo = asfloat(geometryTop.Load4(c0 * 48 + 0));
            _1276.hi = asfloat(geometryTop.Load4(c0 * 48 + 16));
            _1276.links = geometryTop.Load4(c0 * 48 + 32);
            n0.lo = _1276.lo;
            n0.hi = _1276.hi;
            n0.links = _1276.links;
            GeometryNode _1286;
            _1286.lo = asfloat(geometryTop.Load4(c1 * 48 + 0));
            _1286.hi = asfloat(geometryTop.Load4(c1 * 48 + 16));
            _1286.links = geometryTop.Load4(c1 * 48 + 32);
            n1.lo = _1286.lo;
            n1.hi = _1286.hi;
            n1.links = _1286.links;
            GeometryNode param_13 = n0;
            bool _1296 = !environmentNodeValid(param_13);
            bool _1304;
            if (!_1296)
            {
                GeometryNode param_14 = n1;
                _1304 = !environmentNodeValid(param_14);
            }
            else
            {
                _1304 = _1296;
            }
            if (_1304)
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
            bool _1325 = environmentBoxInv(param_15, param_16, param_17, param_18, param_19, param_20, param_21, param_22);
            float t0 = param_22;
            bool h0 = _1325;
            GeometryNode param_23 = n1;
            float3 param_24 = origin;
            float3 param_25 = direction;
            float3 param_26 = topInvD;
            bool param_27 = topNonzero;
            float param_28 = nearT;
            float param_29 = farT;
            bool _1344 = environmentBoxInv(param_23, param_24, param_25, param_26, param_27, param_28, param_29, param_30);
            float t1 = param_30;
            bool h1 = _1344;
            if (h0 && h1)
            {
                if ((topSize + 2u) > 64u)
                {
                    return -1;
                }
                if (t0 <= t1)
                {
                    uint _1362 = topSize;
                    topSize = _1362 + uint(1);
                    topStack[_1362] = c1;
                    uint _1366 = topSize;
                    topSize = _1366 + uint(1);
                    topStack[_1366] = c0;
                }
                else
                {
                    uint _1371 = topSize;
                    topSize = _1371 + uint(1);
                    topStack[_1371] = c0;
                    uint _1375 = topSize;
                    topSize = _1375 + uint(1);
                    topStack[_1375] = c1;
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
                    uint _1389 = topSize;
                    topSize = _1389 + uint(1);
                    topStack[_1389] = c0;
                }
                else
                {
                    if (h1)
                    {
                        if ((topSize + 1u) > 64u)
                        {
                            return -1;
                        }
                        uint _1403 = topSize;
                        topSize = _1403 + uint(1);
                        topStack[_1403] = c1;
                    }
                }
            }
            continue;
        }
        bool _1410 = node.links.w != 1u;
        bool _1418;
        if (!_1410)
        {
            _1418 = node.links.z >= instLen;
        }
        else
        {
            _1418 = _1410;
        }
        if (_1418)
        {
            return -1;
        }
        GeometryInstance _1429;
        _1429.inverse0 = asfloat(geometryInstances.Load4(node.links.z * 64 + 0));
        _1429.inverse1 = asfloat(geometryInstances.Load4(node.links.z * 64 + 16));
        _1429.inverse2 = asfloat(geometryInstances.Load4(node.links.z * 64 + 32));
        _1429.identity = geometryInstances.Load4(node.links.z * 64 + 48);
        instance.inverse0 = _1429.inverse0;
        instance.inverse1 = _1429.inverse1;
        instance.inverse2 = _1429.inverse2;
        instance.identity = _1429.identity;
        bool _1442 = any(isnan(instance.inverse0));
        bool _1450;
        if (!_1442)
        {
            _1450 = any(isinf(instance.inverse0));
        }
        else
        {
            _1450 = _1442;
        }
        bool _1458;
        if (!_1450)
        {
            _1458 = any(isnan(instance.inverse1));
        }
        else
        {
            _1458 = _1450;
        }
        bool _1466;
        if (!_1458)
        {
            _1466 = any(isinf(instance.inverse1));
        }
        else
        {
            _1466 = _1458;
        }
        bool _1474;
        if (!_1466)
        {
            _1474 = any(isnan(instance.inverse2));
        }
        else
        {
            _1474 = _1466;
        }
        bool _1482;
        if (!_1474)
        {
            _1482 = any(isinf(instance.inverse2));
        }
        else
        {
            _1482 = _1474;
        }
        if (_1482)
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
        bool _1558 = !finite3(param_32);
        bool _1566;
        if (!_1558)
        {
            float3 param_33 = localDirection;
            _1566 = !finite3(param_33);
        }
        else
        {
            _1566 = _1558;
        }
        bool _1574;
        if (!_1566)
        {
            float param_34 = directionSquared;
            _1574 = !finite1(param_34);
        }
        else
        {
            _1574 = _1566;
        }
        if (_1574 || (directionSquared <= 0.0f))
        {
            return -1;
        }
        uint bRoot = instance.identity.x;
        if (bRoot >= botLen)
        {
            return -1;
        }
        GeometryNode _1593;
        _1593.lo = asfloat(geometryBottom.Load4(bRoot * 48 + 0));
        _1593.hi = asfloat(geometryBottom.Load4(bRoot * 48 + 16));
        _1593.links = geometryBottom.Load4(bRoot * 48 + 32);
        bRootNode.lo = _1593.lo;
        bRootNode.hi = _1593.hi;
        bRootNode.links = _1593.links;
        GeometryNode param_35 = bRootNode;
        if (!environmentNodeValid(param_35))
        {
            return -1;
        }
        bool botNonzero = all(bool3(localDirection.x != 0.0f.xxx.x, localDirection.y != 0.0f.xxx.y, localDirection.z != 0.0f.xxx.z));
        if (localDirection.x != 0.0f)
        {
            _1615 = 1.0f / localDirection.x;
        }
        else
        {
            _1615 = 0.0f;
        }
        if (localDirection.y != 0.0f)
        {
            _1626 = 1.0f / localDirection.y;
        }
        else
        {
            _1626 = 0.0f;
        }
        if (localDirection.z != 0.0f)
        {
            _1637 = 1.0f / localDirection.z;
        }
        else
        {
            _1637 = 0.0f;
        }
        float3 botInvD = float3(_1615, _1626, _1637);
        GeometryNode param_36 = bRootNode;
        float3 param_37 = localOrigin;
        float3 param_38 = localDirection;
        float3 param_39 = botInvD;
        bool param_40 = botNonzero;
        float param_41 = nearT;
        float param_42 = farT;
        bool _1662 = environmentBoxInv(param_36, param_37, param_38, param_39, param_40, param_41, param_42, param_43);
        float bRootNear = param_43;
        if (!_1662)
        {
            continue;
        }
        uint bottomSize = 1u;
        uint bottomVisited = 0u;
        bottomStack[0] = bRoot;
        while (bottomSize != 0u)
        {
            uint _1680 = bottomVisited;
            bottomVisited = _1680 + uint(1);
            if (_1680 >= botLen)
            {
                return -1;
            }
            uint _1687 = bottomSize;
            uint _1688 = _1687 - uint(1);
            bottomSize = _1688;
            at = bottomStack[_1688];
            if (at >= botLen)
            {
                return -1;
            }
            GeometryNode _1700;
            _1700.lo = asfloat(geometryBottom.Load4(at * 48 + 0));
            _1700.hi = asfloat(geometryBottom.Load4(at * 48 + 16));
            _1700.links = geometryBottom.Load4(at * 48 + 32);
            bottom.lo = _1700.lo;
            bottom.hi = _1700.hi;
            bottom.links = _1700.links;
            if (bottom.links.w == 0u)
            {
                uint c0_1 = bottom.links.x;
                uint c1_1 = bottom.links.y;
                if ((c0_1 >= botLen) || (c1_1 >= botLen))
                {
                    return -1;
                }
                GeometryNode _1731;
                _1731.lo = asfloat(geometryBottom.Load4(c0_1 * 48 + 0));
                _1731.hi = asfloat(geometryBottom.Load4(c0_1 * 48 + 16));
                _1731.links = geometryBottom.Load4(c0_1 * 48 + 32);
                b0.lo = _1731.lo;
                b0.hi = _1731.hi;
                b0.links = _1731.links;
                GeometryNode _1741;
                _1741.lo = asfloat(geometryBottom.Load4(c1_1 * 48 + 0));
                _1741.hi = asfloat(geometryBottom.Load4(c1_1 * 48 + 16));
                _1741.links = geometryBottom.Load4(c1_1 * 48 + 32);
                b1.lo = _1741.lo;
                b1.hi = _1741.hi;
                b1.links = _1741.links;
                GeometryNode param_44 = b0;
                bool _1751 = !environmentNodeValid(param_44);
                bool _1759;
                if (!_1751)
                {
                    GeometryNode param_45 = b1;
                    _1759 = !environmentNodeValid(param_45);
                }
                else
                {
                    _1759 = _1751;
                }
                if (_1759)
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
                bool _1780 = environmentBoxInv(param_46, param_47, param_48, param_49, param_50, param_51, param_52, param_53);
                float t0_1 = param_53;
                bool h0_1 = _1780;
                GeometryNode param_54 = b1;
                float3 param_55 = localOrigin;
                float3 param_56 = localDirection;
                float3 param_57 = botInvD;
                bool param_58 = botNonzero;
                float param_59 = nearT;
                float param_60 = farT;
                bool _1799 = environmentBoxInv(param_54, param_55, param_56, param_57, param_58, param_59, param_60, param_61);
                float t1_1 = param_61;
                bool h1_1 = _1799;
                if (h0_1 && h1_1)
                {
                    if ((bottomSize + 2u) > 64u)
                    {
                        return -1;
                    }
                    if (t0_1 <= t1_1)
                    {
                        uint _1817 = bottomSize;
                        bottomSize = _1817 + uint(1);
                        bottomStack[_1817] = c1_1;
                        uint _1821 = bottomSize;
                        bottomSize = _1821 + uint(1);
                        bottomStack[_1821] = c0_1;
                    }
                    else
                    {
                        uint _1826 = bottomSize;
                        bottomSize = _1826 + uint(1);
                        bottomStack[_1826] = c0_1;
                        uint _1830 = bottomSize;
                        bottomSize = _1830 + uint(1);
                        bottomStack[_1830] = c1_1;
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
                        uint _1844 = bottomSize;
                        bottomSize = _1844 + uint(1);
                        bottomStack[_1844] = c0_1;
                    }
                    else
                    {
                        if (h1_1)
                        {
                            if ((bottomSize + 1u) > 64u)
                            {
                                return -1;
                            }
                            uint _1858 = bottomSize;
                            bottomSize = _1858 + uint(1);
                            bottomStack[_1858] = c1_1;
                        }
                    }
                }
                continue;
            }
            bool _1866 = bottom.links.z > triLen;
            bool _1877;
            if (!_1866)
            {
                _1877 = bottom.links.w > (triLen - bottom.links.z);
            }
            else
            {
                _1877 = _1866;
            }
            if (_1877)
            {
                return -1;
            }
            for (uint i = 0u; i < bottom.links.w; i++)
            {
                GeometryTriangle _1898;
                _1898.a = asfloat(geometryTriangles.Load4((bottom.links.z + i) * 48 + 0));
                _1898.e1 = asfloat(geometryTriangles.Load4((bottom.links.z + i) * 48 + 16));
                _1898.e2 = asfloat(geometryTriangles.Load4((bottom.links.z + i) * 48 + 32));
                _triangle.a = _1898.a;
                _triangle.e1 = _1898.e1;
                _triangle.e2 = _1898.e2;
                GeometryTriangle param_62 = _triangle;
                float3 param_63 = localOrigin;
                float3 param_64 = localDirection;
                float param_65 = nearT;
                float param_66 = farT;
                int _1923 = environmentTriangleHit(param_62, param_63, param_64, param_65, param_66, param_67, param_68, param_69);
                float u = param_67;
                float v = param_68;
                float t = param_69;
                int intersection = _1923;
                if (intersection < 0)
                {
                    return -1;
                }
                if (intersection == 0)
                {
                    continue;
                }
                bool _1941 = t <= (nearT + 1.9999999494757503271102905273438e-05f);
                bool _1949;
                if (!_1941)
                {
                    _1949 = t >= (farT - 1.9999999494757503271102905273438e-05f);
                }
                else
                {
                    _1949 = _1941;
                }
                if (_1949)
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
    bool _1977 = cb_policy.x != 1u;
    bool _1984;
    if (!_1977)
    {
        uint _1981;
        geometryTop.GetDimensions(_1981);
        _1981 = (_1981 - 0) / 48;
        _1984 = int(_1981) == 0;
    }
    else
    {
        _1984 = _1977;
    }
    bool _1991;
    if (!_1984)
    {
        uint _1988;
        geometryBottom.GetDimensions(_1988);
        _1988 = (_1988 - 0) / 48;
        _1991 = int(_1988) == 0;
    }
    else
    {
        _1991 = _1984;
    }
    bool _1998;
    if (!_1991)
    {
        uint _1995;
        geometryTriangles.GetDimensions(_1995);
        _1995 = (_1995 - 0) / 48;
        _1998 = int(_1995) == 0;
    }
    else
    {
        _1998 = _1991;
    }
    bool _2005;
    if (!_1998)
    {
        uint _2002;
        geometryInstances.GetDimensions(_2002);
        _2002 = (_2002 - 0) / 64;
        _2005 = int(_2002) == 0;
    }
    else
    {
        _2005 = _1998;
    }
    if (_2005)
    {
        return 0;
    }
    GeometryNode _2011;
    _2011.lo = asfloat(geometryTop.Load4(0));
    _2011.hi = asfloat(geometryTop.Load4(16));
    _2011.links = geometryTop.Load4(32);
    GeometryNode root;
    root.lo = _2011.lo;
    root.hi = _2011.hi;
    root.links = _2011.links;
    float3 param_1 = root.lo.xyz;
    bool _2023 = !finite3(param_1);
    bool _2033;
    if (!_2023)
    {
        float3 param_2 = root.hi.xyz;
        _2033 = !finite3(param_2);
    }
    else
    {
        _2033 = _2023;
    }
    bool _2045;
    if (!_2033)
    {
        _2045 = any(bool3(root.lo.xyz.x > root.hi.xyz.x, root.lo.xyz.y > root.hi.xyz.y, root.lo.xyz.z > root.hi.xyz.z));
    }
    else
    {
        _2045 = _2033;
    }
    if (_2045)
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
            bool _2081 = origin[k] < root.lo[k];
            bool _2092;
            if (!_2081)
            {
                _2092 = origin[k] > root.hi[k];
            }
            else
            {
                _2092 = _2081;
            }
            if (_2092)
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
    int _2170;
    if (hit < 0)
    {
        _2170 = 0;
    }
    else
    {
        _2170 = (hit > 0) ? 1 : 2;
    }
    return _2170;
}

float4 mirrorFallback(Receiver r)
{
    if (cb_policy.y == 1u)
    {
        return float4(1.0f, 0.0f, 2.0f, 1.0f);
    }
    if (cb_policy.x != 1u)
    {
        return float4(0.0f, 0.0f, 3.0f, 1.0f);
    }
    Receiver param = r;
    float3 param_1 = normalize(reflect(-r.v, r.ns));
    int result = environmentRay(param, param_1);
    return float4(float(result == 2), float(result != 0), (result != 0) ? 2.0f : 3.0f, 1.0f);
}

void comp_main()
{
    int2 pixel = int2(gl_GlobalInvocationID.xy);
    int2 cacheOrigin = (int2(gl_WorkGroupID.xy) * int2(4, 4)) - int2(1, 1);
    uint lane = (gl_LocalInvocationID.y * 8u) + gl_LocalInvocationID.x;
    if (lane < 36u)
    {
        int2 halfPixel = cacheOrigin + int2(int(lane % 6u), int(lane / 6u));
        bool _2263 = all(bool2(halfPixel.x >= int2(0, 0).x, halfPixel.y >= int2(0, 0).y));
        bool _2273;
        if (_2263)
        {
            int2 _2270 = int2(cb_dimensions.zw);
            _2273 = all(bool2(halfPixel.x < _2270.x, halfPixel.y < _2270.y));
        }
        else
        {
            _2273 = _2263;
        }
        bool valid = _2273;
        Receiver cached;
        if (valid)
        {
            int2 param = halfPixel;
            int2 samplePixel = traceToSource(param);
            int2 param_1 = samplePixel;
            Receiver param_2;
            bool _2285 = receiver(param_1, param_2);
            cached = param_2;
            valid = _2285;
        }
        if (valid)
        {
            sourceReceiverCache[lane] = cached;
        }
        sourceReceiverValid[lane] = uint(valid);
    }
    GroupMemoryBarrierWithGroupSync();
    int2 _2311 = int2(cb_target.xy);
    if (any(bool2(pixel.x >= _2311.x, pixel.y >= _2311.y)))
    {
        return;
    }
    int2 targetSource = clamp(int2(((float2(pixel) + 0.5f.xx) / float2(cb_target.xy)) * float2(cb_dimensions.xy)), int2(0, 0), int2(cb_dimensions.xy) - int2(1, 1));
    int2 param_3 = targetSource;
    Receiver param_4;
    bool _2343 = receiver(param_3, param_4);
    Receiver target = param_4;
    if (!_2343)
    {
        outputVisibility[pixel] = float4(0.0f, 0.0f, 1.0f, 0.0f);
        return;
    }
    float best = 3.4028234663852885981170418348452e+38f;
    float4 result = 0.0f.xxxx;
    bool found = false;
    bool blendQualified = (cb_target.w & 1u) != 0u;
    float4 accum = 0.0f.xxxx;
    float accumWeight = 0.0f;
    int2 base = max(((pixel - int2(1, 1)) / int2(2, 2)), int2(0, 0));
    for (int y = 0; y <= 1; y++)
    {
        for (int x = 0; x <= 1; x++)
        {
            int2 h = base + int2(x, y);
            bool _2396 = any(bool2(h.x < int2(0, 0).x, h.y < int2(0, 0).y));
            bool _2407;
            if (!_2396)
            {
                int2 _2404 = int2(cb_dimensions.zw);
                _2407 = any(bool2(h.x >= _2404.x, h.y >= _2404.y));
            }
            else
            {
                _2407 = _2396;
            }
            if (_2407)
            {
                continue;
            }
            int2 cachePixel = h - cacheOrigin;
            bool _2417 = any(bool2(cachePixel.x < int2(0, 0).x, cachePixel.y < int2(0, 0).y));
            bool _2426;
            if (!_2417)
            {
                _2426 = any(bool2(cachePixel.x >= int2(6, 6).x, cachePixel.y >= int2(6, 6).y));
            }
            else
            {
                _2426 = _2417;
            }
            if (_2426)
            {
                continue;
            }
            uint cacheIndex = uint((cachePixel.y * 6) + cachePixel.x);
            if (sourceReceiverValid[cacheIndex] == 0u)
            {
                continue;
            }
            Receiver source = sourceReceiverCache[cacheIndex];
            float3 delta = source.p - target.p;
            float nsGate = lerp(0.999499976634979248046875f, 0.89999997615814208984375f, target.roughness * target.roughness);
            bool _2471 = dot(source.ng, target.ng) < cb_parameters.z;
            bool _2482;
            if (!_2471)
            {
                _2482 = dot(source.ns, target.ns) < nsGate;
            }
            else
            {
                _2482 = _2471;
            }
            bool _2495;
            if (!_2482)
            {
                _2495 = abs(source.roughness - target.roughness) > cb_parameters.w;
            }
            else
            {
                _2495 = _2482;
            }
            bool _2507;
            if (!_2495)
            {
                _2507 = abs(dot(delta, target.ng)) > cb_parameters.y;
            }
            else
            {
                _2507 = _2495;
            }
            bool _2519;
            if (!_2507)
            {
                _2519 = abs(dot(delta, source.ng)) > cb_parameters.y;
            }
            else
            {
                _2519 = _2507;
            }
            if (_2519)
            {
                continue;
            }
            float key = dot(delta, delta);
            if (key > max(0.0024999999441206455230712890625f, dot(cb_camera.xyz - target.p, cb_camera.xyz - target.p) * 2.4999999368446879088878631591797e-05f))
            {
                continue;
            }
            float4 value = halfVisibility.Load(int3(h, 0));
            bool _2556 = any(isnan(value));
            bool _2563;
            if (!_2556)
            {
                _2563 = any(isinf(value));
            }
            else
            {
                _2563 = _2556;
            }
            bool _2570;
            if (!_2563)
            {
                _2570 = value.w < 0.5f;
            }
            else
            {
                _2570 = _2563;
            }
            if (_2570)
            {
                continue;
            }
            if (key < best)
            {
                best = key;
                result = value;
                found = true;
            }
            if (blendQualified)
            {
                float w = 1.0f / (0.001000000047497451305389404296875f + key);
                accum += (value * w);
                accumWeight += w;
            }
        }
    }
    if ((blendQualified && found) && (accumWeight > 0.0f))
    {
        result = accum / accumWeight.xxxx;
    }
    float4 _2615;
    if (found)
    {
        _2615 = result;
    }
    else
    {
        Receiver param_5 = target;
        _2615 = mirrorFallback(param_5);
    }
    outputVisibility[pixel] = _2615;
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

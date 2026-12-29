// Vulkan reference: Lumen/ScreenProbeSpatialFilter.comp (screen_probe_spatial_edges).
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

static const uint3 gl_WorkGroupSize = uint3(64u, 1u, 1u);

ByteAddressBuffer geometryTop : register(t5, space0);
ByteAddressBuffer geometryBottom : register(t6, space0);
ByteAddressBuffer geometryTriangles : register(t7, space0);
ByteAddressBuffer geometryInstances : register(t8, space0);
cbuffer SpatialConstantsBlock : register(b3, space0)
{
    uint params_totalProbes : packoffset(c0);
    uint params_gridW : packoffset(c0.y);
    float params_sigma : packoffset(c0.z);
    uint params_pad : packoffset(c0.w);
};

ByteAddressBuffer probeNormal : register(t4, space0);
ByteAddressBuffer probePos : register(t2, space0);
ByteAddressBuffer inputSH : register(t0, space0);
RWByteAddressBuffer edgeMask : register(u1, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

bool isProbeValidEdgePass(uint idx, inout float4 posData)
{
    posData = asfloat(probePos.Load4(idx * 16 + 0));
    bool _1254 = posData.w <= 0.0f;
    bool _1262;
    if (!_1254)
    {
        _1262 = any(isnan(posData));
    }
    else
    {
        _1262 = _1254;
    }
    bool _1269;
    if (!_1262)
    {
        _1269 = any(isinf(posData));
    }
    else
    {
        _1269 = _1262;
    }
    if (_1269)
    {
        return false;
    }
    uint b = idx * 4u;
    float4 s0 = asfloat(inputSH.Load4((b + 0u) * 16 + 0));
    bool _1288 = s0.w <= 0.0f;
    bool _1295;
    if (!_1288)
    {
        _1295 = any(isnan(s0));
    }
    else
    {
        _1295 = _1288;
    }
    bool _1302;
    if (!_1295)
    {
        _1302 = any(isinf(s0));
    }
    else
    {
        _1302 = _1295;
    }
    if (_1302)
    {
        return false;
    }
    float4 s1 = asfloat(inputSH.Load4((b + 1u) * 16 + 0));
    float4 s2 = asfloat(inputSH.Load4((b + 2u) * 16 + 0));
    float4 s3 = asfloat(inputSH.Load4((b + 3u) * 16 + 0));
    bool _1323 = any(isnan(s1));
    bool _1330;
    if (!_1323)
    {
        _1330 = any(isinf(s1));
    }
    else
    {
        _1330 = _1323;
    }
    bool _1337;
    if (!_1330)
    {
        _1337 = any(isnan(s2));
    }
    else
    {
        _1337 = _1330;
    }
    bool _1344;
    if (!_1337)
    {
        _1344 = any(isinf(s2));
    }
    else
    {
        _1344 = _1337;
    }
    bool _1351;
    if (!_1344)
    {
        _1351 = any(isnan(s3));
    }
    else
    {
        _1351 = _1344;
    }
    bool _1358;
    if (!_1351)
    {
        _1358 = any(isinf(s3));
    }
    else
    {
        _1358 = _1351;
    }
    if (_1358)
    {
        return false;
    }
    return true;
}

bool geometryBoxInv(GeometryNode n, float3 o, float3 d, float3 invD, bool nonzero, inout float nearT, inout float farT, inout float tHitNear)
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
            bool _206 = o[k] < n.lo[k];
            bool _217;
            if (!_206)
            {
                _217 = o[k] > n.hi[k];
            }
            else
            {
                _217 = _206;
            }
            if (_217)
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
    precise float _65 = c * d;
    float cd = _65;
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

int geometryAnyHitFast(float3 o, float3 d, float nearT, float farT)
{
    uint _276;
    geometryTop.GetDimensions(_276);
    _276 = (_276 - 0) / 48;
    uint topLen = uint(int(_276));
    uint _284;
    geometryBottom.GetDimensions(_284);
    _284 = (_284 - 0) / 48;
    uint botLen = uint(int(_284));
    uint _293;
    geometryTriangles.GetDimensions(_293);
    _293 = (_293 - 0) / 48;
    uint triLen = uint(int(_293));
    uint _302;
    geometryInstances.GetDimensions(_302);
    _302 = (_302 - 0) / 64;
    uint instLen = uint(int(_302));
    if (topLen == 0u)
    {
        return -1;
    }
    bool _316 = all(bool3(d.x != 0.0f.xxx.x, d.y != 0.0f.xxx.y, d.z != 0.0f.xxx.z));
    bool _323;
    if (_316)
    {
        _323 = !any(isnan(d));
    }
    else
    {
        _323 = _316;
    }
    bool _330;
    if (_323)
    {
        _330 = !any(isinf(d));
    }
    else
    {
        _330 = _323;
    }
    bool topNonzero = _330;
    float _335;
    if (d.x != 0.0f)
    {
        _335 = 1.0f / d.x;
    }
    else
    {
        _335 = 0.0f;
    }
    float _347;
    if (d.y != 0.0f)
    {
        _347 = 1.0f / d.y;
    }
    else
    {
        _347 = 0.0f;
    }
    float _358;
    if (d.z != 0.0f)
    {
        _358 = 1.0f / d.z;
    }
    else
    {
        _358 = 0.0f;
    }
    float3 topInvD = float3(_335, _347, _358);
    GeometryNode _371;
    _371.lo = asfloat(geometryTop.Load4(0));
    _371.hi = asfloat(geometryTop.Load4(16));
    _371.links = geometryTop.Load4(32);
    GeometryNode param;
    param.lo = _371.lo;
    param.hi = _371.hi;
    param.links = _371.links;
    float3 param_1 = o;
    float3 param_2 = d;
    float3 param_3 = topInvD;
    bool param_4 = topNonzero;
    float param_5 = nearT;
    float param_6 = farT;
    float param_7;
    bool _393 = geometryBoxInv(param, param_1, param_2, param_3, param_4, param_5, param_6, param_7);
    float rootNear = param_7;
    if (!_393)
    {
        return 0;
    }
    uint topVisited = 0u;
    uint tp = 1u;
    uint ts[64];
    ts[0] = 0u;
    GeometryNode n;
    GeometryNode param_8;
    float param_15;
    GeometryNode param_16;
    float param_23;
    GeometryInstance inst;
    float _689;
    float _700;
    float _711;
    GeometryNode param_24;
    float param_31;
    uint bs[64];
    GeometryNode b;
    GeometryNode param_32;
    float param_39;
    GeometryNode param_40;
    float param_47;
    GeometryTriangle tri;
    while (tp != 0u)
    {
        uint _413 = topVisited;
        topVisited = _413 + uint(1);
        if (_413 >= topLen)
        {
            return -1;
        }
        uint _421 = tp;
        uint _422 = _421 - uint(1);
        tp = _422;
        uint at = ts[_422];
        if (at >= topLen)
        {
            return -1;
        }
        GeometryNode _434;
        _434.lo = asfloat(geometryTop.Load4(at * 48 + 0));
        _434.hi = asfloat(geometryTop.Load4(at * 48 + 16));
        _434.links = geometryTop.Load4(at * 48 + 32);
        n.lo = _434.lo;
        n.hi = _434.hi;
        n.links = _434.links;
        if (n.links.w == 0u)
        {
            uint c0 = n.links.x;
            uint c1 = n.links.y;
            if ((c0 >= topLen) || (c1 >= topLen))
            {
                return -1;
            }
            GeometryNode _467;
            _467.lo = asfloat(geometryTop.Load4(c0 * 48 + 0));
            _467.hi = asfloat(geometryTop.Load4(c0 * 48 + 16));
            _467.links = geometryTop.Load4(c0 * 48 + 32);
            param_8.lo = _467.lo;
            param_8.hi = _467.hi;
            param_8.links = _467.links;
            float3 param_9 = o;
            float3 param_10 = d;
            float3 param_11 = topInvD;
            bool param_12 = topNonzero;
            float param_13 = nearT;
            float param_14 = farT;
            bool _487 = geometryBoxInv(param_8, param_9, param_10, param_11, param_12, param_13, param_14, param_15);
            float t0 = param_15;
            bool h0 = _487;
            GeometryNode _494;
            _494.lo = asfloat(geometryTop.Load4(c1 * 48 + 0));
            _494.hi = asfloat(geometryTop.Load4(c1 * 48 + 16));
            _494.links = geometryTop.Load4(c1 * 48 + 32);
            param_16.lo = _494.lo;
            param_16.hi = _494.hi;
            param_16.links = _494.links;
            float3 param_17 = o;
            float3 param_18 = d;
            float3 param_19 = topInvD;
            bool param_20 = topNonzero;
            float param_21 = nearT;
            float param_22 = farT;
            bool _514 = geometryBoxInv(param_16, param_17, param_18, param_19, param_20, param_21, param_22, param_23);
            float t1 = param_23;
            bool h1 = _514;
            if (h0 && h1)
            {
                if ((tp + 2u) > 64u)
                {
                    return -1;
                }
                if (t0 <= t1)
                {
                    uint _532 = tp;
                    tp = _532 + uint(1);
                    ts[_532] = c1;
                    uint _536 = tp;
                    tp = _536 + uint(1);
                    ts[_536] = c0;
                }
                else
                {
                    uint _541 = tp;
                    tp = _541 + uint(1);
                    ts[_541] = c0;
                    uint _545 = tp;
                    tp = _545 + uint(1);
                    ts[_545] = c1;
                }
            }
            else
            {
                if (h0)
                {
                    if ((tp + 1u) > 64u)
                    {
                        return -1;
                    }
                    uint _559 = tp;
                    tp = _559 + uint(1);
                    ts[_559] = c0;
                }
                else
                {
                    if (h1)
                    {
                        if ((tp + 1u) > 64u)
                        {
                            return -1;
                        }
                        uint _573 = tp;
                        tp = _573 + uint(1);
                        ts[_573] = c1;
                    }
                }
            }
            continue;
        }
        if (n.links.z >= instLen)
        {
            return -1;
        }
        GeometryInstance _592;
        _592.inverse0 = asfloat(geometryInstances.Load4(n.links.z * 64 + 0));
        _592.inverse1 = asfloat(geometryInstances.Load4(n.links.z * 64 + 16));
        _592.inverse2 = asfloat(geometryInstances.Load4(n.links.z * 64 + 32));
        _592.identity = geometryInstances.Load4(n.links.z * 64 + 48);
        inst.inverse0 = _592.inverse0;
        inst.inverse1 = _592.inverse1;
        inst.inverse2 = _592.inverse2;
        inst.identity = _592.identity;
        float3 lo = float3(dot(inst.inverse0, float4(o, 1.0f)), dot(inst.inverse1, float4(o, 1.0f)), dot(inst.inverse2, float4(o, 1.0f)));
        float3 ld = float3(dot(inst.inverse0.xyz, d), dot(inst.inverse1.xyz, d), dot(inst.inverse2.xyz, d));
        bool _647 = any(isnan(lo));
        bool _654;
        if (!_647)
        {
            _654 = any(isinf(lo));
        }
        else
        {
            _654 = _647;
        }
        bool _661;
        if (!_654)
        {
            _661 = any(isnan(ld));
        }
        else
        {
            _661 = _654;
        }
        bool _668;
        if (!_661)
        {
            _668 = any(isinf(ld));
        }
        else
        {
            _668 = _661;
        }
        if (_668)
        {
            return -1;
        }
        uint bRoot = inst.identity.x;
        if (bRoot >= botLen)
        {
            return -1;
        }
        bool botNonzero = all(bool3(ld.x != 0.0f.xxx.x, ld.y != 0.0f.xxx.y, ld.z != 0.0f.xxx.z));
        if (ld.x != 0.0f)
        {
            _689 = 1.0f / ld.x;
        }
        else
        {
            _689 = 0.0f;
        }
        if (ld.y != 0.0f)
        {
            _700 = 1.0f / ld.y;
        }
        else
        {
            _700 = 0.0f;
        }
        if (ld.z != 0.0f)
        {
            _711 = 1.0f / ld.z;
        }
        else
        {
            _711 = 0.0f;
        }
        float3 botInvD = float3(_689, _700, _711);
        GeometryNode _724;
        _724.lo = asfloat(geometryBottom.Load4(bRoot * 48 + 0));
        _724.hi = asfloat(geometryBottom.Load4(bRoot * 48 + 16));
        _724.links = geometryBottom.Load4(bRoot * 48 + 32);
        param_24.lo = _724.lo;
        param_24.hi = _724.hi;
        param_24.links = _724.links;
        float3 param_25 = lo;
        float3 param_26 = ld;
        float3 param_27 = botInvD;
        bool param_28 = botNonzero;
        float param_29 = nearT;
        float param_30 = farT;
        bool _744 = geometryBoxInv(param_24, param_25, param_26, param_27, param_28, param_29, param_30, param_31);
        float bRootNear = param_31;
        if (!_744)
        {
            continue;
        }
        uint bottomVisited = 0u;
        uint bp = 1u;
        bs[0] = bRoot;
        while (bp != 0u)
        {
            uint _762 = bottomVisited;
            bottomVisited = _762 + uint(1);
            if (_762 >= botLen)
            {
                return -1;
            }
            uint _769 = bp;
            uint _770 = _769 - uint(1);
            bp = _770;
            at = bs[_770];
            if (at >= botLen)
            {
                return -1;
            }
            GeometryNode _782;
            _782.lo = asfloat(geometryBottom.Load4(at * 48 + 0));
            _782.hi = asfloat(geometryBottom.Load4(at * 48 + 16));
            _782.links = geometryBottom.Load4(at * 48 + 32);
            b.lo = _782.lo;
            b.hi = _782.hi;
            b.links = _782.links;
            if (b.links.w == 0u)
            {
                uint c0_1 = b.links.x;
                uint c1_1 = b.links.y;
                if ((c0_1 >= botLen) || (c1_1 >= botLen))
                {
                    return -1;
                }
                GeometryNode _815;
                _815.lo = asfloat(geometryBottom.Load4(c0_1 * 48 + 0));
                _815.hi = asfloat(geometryBottom.Load4(c0_1 * 48 + 16));
                _815.links = geometryBottom.Load4(c0_1 * 48 + 32);
                param_32.lo = _815.lo;
                param_32.hi = _815.hi;
                param_32.links = _815.links;
                float3 param_33 = lo;
                float3 param_34 = ld;
                float3 param_35 = botInvD;
                bool param_36 = botNonzero;
                float param_37 = nearT;
                float param_38 = farT;
                bool _835 = geometryBoxInv(param_32, param_33, param_34, param_35, param_36, param_37, param_38, param_39);
                float t0_1 = param_39;
                bool h0_1 = _835;
                GeometryNode _842;
                _842.lo = asfloat(geometryBottom.Load4(c1_1 * 48 + 0));
                _842.hi = asfloat(geometryBottom.Load4(c1_1 * 48 + 16));
                _842.links = geometryBottom.Load4(c1_1 * 48 + 32);
                param_40.lo = _842.lo;
                param_40.hi = _842.hi;
                param_40.links = _842.links;
                float3 param_41 = lo;
                float3 param_42 = ld;
                float3 param_43 = botInvD;
                bool param_44 = botNonzero;
                float param_45 = nearT;
                float param_46 = farT;
                bool _862 = geometryBoxInv(param_40, param_41, param_42, param_43, param_44, param_45, param_46, param_47);
                float t1_1 = param_47;
                bool h1_1 = _862;
                if (h0_1 && h1_1)
                {
                    if ((bp + 2u) > 64u)
                    {
                        return -1;
                    }
                    if (t0_1 <= t1_1)
                    {
                        uint _880 = bp;
                        bp = _880 + uint(1);
                        bs[_880] = c1_1;
                        uint _884 = bp;
                        bp = _884 + uint(1);
                        bs[_884] = c0_1;
                    }
                    else
                    {
                        uint _889 = bp;
                        bp = _889 + uint(1);
                        bs[_889] = c0_1;
                        uint _893 = bp;
                        bp = _893 + uint(1);
                        bs[_893] = c1_1;
                    }
                }
                else
                {
                    if (h0_1)
                    {
                        if ((bp + 1u) > 64u)
                        {
                            return -1;
                        }
                        uint _907 = bp;
                        bp = _907 + uint(1);
                        bs[_907] = c0_1;
                    }
                    else
                    {
                        if (h1_1)
                        {
                            if ((bp + 1u) > 64u)
                            {
                                return -1;
                            }
                            uint _921 = bp;
                            bp = _921 + uint(1);
                            bs[_921] = c1_1;
                        }
                    }
                }
                continue;
            }
            bool _929 = b.links.z > triLen;
            bool _940;
            if (!_929)
            {
                _940 = b.links.w > (triLen - b.links.z);
            }
            else
            {
                _940 = _929;
            }
            if (_940)
            {
                return -1;
            }
            for (uint i = 0u; i < b.links.w; i++)
            {
                GeometryTriangle _963;
                _963.a = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 0));
                _963.e1 = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 16));
                _963.e2 = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 32));
                tri.a = _963.a;
                tri.e1 = _963.e1;
                tri.e2 = _963.e2;
                float3 p = cross(ld, tri.e2.xyz);
                float det = dot(tri.e1.xyz, p);
                if (det == 0.0f)
                {
                    continue;
                }
                float invDet = 1.0f / det;
                float3 v = lo - tri.a.xyz;
                float u = dot(v, p) * invDet;
                bool _1003 = isnan(u);
                bool _1009;
                if (!_1003)
                {
                    _1009 = isinf(u);
                }
                else
                {
                    _1009 = _1003;
                }
                if (_1009)
                {
                    return -1;
                }
                if ((u < 0.0f) || (u > 1.0f))
                {
                    continue;
                }
                float3 q = cross(v, tri.e1.xyz);
                float bary = dot(ld, q) * invDet;
                bool _1034 = isnan(bary);
                bool _1040;
                if (!_1034)
                {
                    _1040 = isinf(bary);
                }
                else
                {
                    _1040 = _1034;
                }
                if (_1040)
                {
                    return -1;
                }
                bool _1045 = bary < 0.0f;
                bool _1053;
                if (!_1045)
                {
                    _1053 = (u + bary) > 1.0f;
                }
                else
                {
                    _1053 = _1045;
                }
                if (_1053)
                {
                    continue;
                }
                float3 param_48 = tri.e1.xyz;
                float3 param_49 = tri.e2.xyz;
                float3 normal = geometryTriangleNormal(param_48, param_49);
                float planeDet = dot(ld, normal);
                if (planeDet == 0.0f)
                {
                    return -1;
                }
                float t = dot(tri.a.xyz - lo, normal) / planeDet;
                bool _1087 = isnan(t);
                bool _1093;
                if (!_1087)
                {
                    _1093 = isinf(t);
                }
                else
                {
                    _1093 = _1087;
                }
                if (_1093)
                {
                    return -1;
                }
                if ((t >= nearT) && (t <= farT))
                {
                    return 1;
                }
            }
        }
    }
    return 0;
}

bool measuredSpatialConnection(uint center, uint neighbor, float3 p, float3 q)
{
    if ((params_pad & 2u) == 0u)
    {
        return false;
    }
    float3 n = asfloat(probeNormal.Load4(center * 16 + 0)).xyz;
    float3 m = asfloat(probeNormal.Load4(neighbor * 16 + 0)).xyz;
    bool _1139 = any(isnan(n));
    bool _1146;
    if (!_1139)
    {
        _1146 = any(isinf(n));
    }
    else
    {
        _1146 = _1139;
    }
    bool _1153;
    if (!_1146)
    {
        _1153 = any(isnan(m));
    }
    else
    {
        _1153 = _1146;
    }
    bool _1160;
    if (!_1153)
    {
        _1160 = any(isinf(m));
    }
    else
    {
        _1160 = _1153;
    }
    bool _1169;
    if (!_1160)
    {
        _1169 = dot(n, n) < 0.25f;
    }
    else
    {
        _1169 = _1160;
    }
    bool _1177;
    if (!_1169)
    {
        _1177 = dot(m, m) < 0.25f;
    }
    else
    {
        _1177 = _1169;
    }
    if (_1177)
    {
        return false;
    }
    n = normalize(n);
    m = normalize(m);
    if (dot(n, m) < 0.5f)
    {
        return false;
    }
    float3 a = p + (n * 0.00999999977648258209228515625f);
    float3 b = q + (m * 0.00999999977648258209228515625f);
    float3 delta = b - a;
    float _distance = length(delta);
    bool _1212 = isnan(_distance);
    bool _1218;
    if (!_1212)
    {
        _1218 = isinf(_distance);
    }
    else
    {
        _1218 = _1212;
    }
    if (_1218 || (_distance <= 0.00200000009499490261077880859375f))
    {
        return false;
    }
    float3 param = a;
    float3 param_1 = delta / _distance.xxx;
    float param_2 = 0.001000000047497451305389404296875f;
    float param_3 = _distance - 0.001000000047497451305389404296875f;
    int outcome = geometryAnyHitFast(param, param_1, param_2, param_3);
    return outcome == 0;
}

void comp_main()
{
    uint global_id = gl_GlobalInvocationID.x;
    bool _1374 = global_id >= params_totalProbes;
    bool _1381;
    if (!_1374)
    {
        _1381 = params_gridW == 0u;
    }
    else
    {
        _1381 = _1374;
    }
    if (_1381)
    {
        return;
    }
    uint param = global_id;
    float4 param_1;
    bool _1389 = isProbeValidEdgePass(param, param_1);
    float4 cPos = param_1;
    if (!_1389)
    {
        edgeMask.Store(global_id * 4 + 0, 0u);
        return;
    }
    uint gridW = params_gridW;
    uint gx = global_id % gridW;
    uint mask = 4u;
    bool _1412 = (gx + 1u) < gridW;
    bool _1420;
    if (_1412)
    {
        _1420 = (global_id + 1u) < params_totalProbes;
    }
    else
    {
        _1420 = _1412;
    }
    if (_1420)
    {
        uint param_2 = global_id + 1u;
        float4 param_3;
        bool _1428 = isProbeValidEdgePass(param_2, param_3);
        float4 rPos = param_3;
        bool _1444;
        if (_1428)
        {
            uint param_4 = global_id;
            uint param_5 = global_id + 1u;
            float3 param_6 = cPos.xyz;
            float3 param_7 = rPos.xyz;
            _1444 = measuredSpatialConnection(param_4, param_5, param_6, param_7);
        }
        else
        {
            _1444 = _1428;
        }
        if (_1444)
        {
            mask |= 1u;
        }
    }
    if ((global_id + gridW) < params_totalProbes)
    {
        uint param_8 = global_id + gridW;
        float4 param_9;
        bool _1463 = isProbeValidEdgePass(param_8, param_9);
        float4 dPos = param_9;
        bool _1480;
        if (_1463)
        {
            uint param_10 = global_id;
            uint param_11 = global_id + gridW;
            float3 param_12 = cPos.xyz;
            float3 param_13 = dPos.xyz;
            _1480 = measuredSpatialConnection(param_10, param_11, param_12, param_13);
        }
        else
        {
            _1480 = _1463;
        }
        if (_1480)
        {
            mask |= 2u;
        }
    }
    edgeMask.Store(global_id * 4 + 0, mask);
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

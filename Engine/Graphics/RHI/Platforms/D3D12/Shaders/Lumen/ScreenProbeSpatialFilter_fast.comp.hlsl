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
RWByteAddressBuffer outputSH : register(u1, space0);
ByteAddressBuffer inputSH : register(t0, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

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
            bool _201 = o[k] < n.lo[k];
            bool _212;
            if (!_201)
            {
                _212 = o[k] > n.hi[k];
            }
            else
            {
                _212 = _201;
            }
            if (_212)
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
    precise float _59 = c * d;
    float cd = _59;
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
    uint _271;
    geometryTop.GetDimensions(_271);
    _271 = (_271 - 0) / 48;
    uint topLen = uint(int(_271));
    uint _279;
    geometryBottom.GetDimensions(_279);
    _279 = (_279 - 0) / 48;
    uint botLen = uint(int(_279));
    uint _288;
    geometryTriangles.GetDimensions(_288);
    _288 = (_288 - 0) / 48;
    uint triLen = uint(int(_288));
    uint _297;
    geometryInstances.GetDimensions(_297);
    _297 = (_297 - 0) / 64;
    uint instLen = uint(int(_297));
    if (topLen == 0u)
    {
        return -1;
    }
    bool _311 = all(bool3(d.x != 0.0f.xxx.x, d.y != 0.0f.xxx.y, d.z != 0.0f.xxx.z));
    bool _318;
    if (_311)
    {
        _318 = !any(isnan(d));
    }
    else
    {
        _318 = _311;
    }
    bool _325;
    if (_318)
    {
        _325 = !any(isinf(d));
    }
    else
    {
        _325 = _318;
    }
    bool topNonzero = _325;
    float _330;
    if (d.x != 0.0f)
    {
        _330 = 1.0f / d.x;
    }
    else
    {
        _330 = 0.0f;
    }
    float _342;
    if (d.y != 0.0f)
    {
        _342 = 1.0f / d.y;
    }
    else
    {
        _342 = 0.0f;
    }
    float _353;
    if (d.z != 0.0f)
    {
        _353 = 1.0f / d.z;
    }
    else
    {
        _353 = 0.0f;
    }
    float3 topInvD = float3(_330, _342, _353);
    GeometryNode _366;
    _366.lo = asfloat(geometryTop.Load4(0));
    _366.hi = asfloat(geometryTop.Load4(16));
    _366.links = geometryTop.Load4(32);
    GeometryNode param;
    param.lo = _366.lo;
    param.hi = _366.hi;
    param.links = _366.links;
    float3 param_1 = o;
    float3 param_2 = d;
    float3 param_3 = topInvD;
    bool param_4 = topNonzero;
    float param_5 = nearT;
    float param_6 = farT;
    float param_7;
    bool _388 = geometryBoxInv(param, param_1, param_2, param_3, param_4, param_5, param_6, param_7);
    float rootNear = param_7;
    if (!_388)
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
    float _684;
    float _695;
    float _706;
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
        uint _408 = topVisited;
        topVisited = _408 + uint(1);
        if (_408 >= topLen)
        {
            return -1;
        }
        uint _416 = tp;
        uint _417 = _416 - uint(1);
        tp = _417;
        uint at = ts[_417];
        if (at >= topLen)
        {
            return -1;
        }
        GeometryNode _429;
        _429.lo = asfloat(geometryTop.Load4(at * 48 + 0));
        _429.hi = asfloat(geometryTop.Load4(at * 48 + 16));
        _429.links = geometryTop.Load4(at * 48 + 32);
        n.lo = _429.lo;
        n.hi = _429.hi;
        n.links = _429.links;
        if (n.links.w == 0u)
        {
            uint c0 = n.links.x;
            uint c1 = n.links.y;
            if ((c0 >= topLen) || (c1 >= topLen))
            {
                return -1;
            }
            GeometryNode _462;
            _462.lo = asfloat(geometryTop.Load4(c0 * 48 + 0));
            _462.hi = asfloat(geometryTop.Load4(c0 * 48 + 16));
            _462.links = geometryTop.Load4(c0 * 48 + 32);
            param_8.lo = _462.lo;
            param_8.hi = _462.hi;
            param_8.links = _462.links;
            float3 param_9 = o;
            float3 param_10 = d;
            float3 param_11 = topInvD;
            bool param_12 = topNonzero;
            float param_13 = nearT;
            float param_14 = farT;
            bool _482 = geometryBoxInv(param_8, param_9, param_10, param_11, param_12, param_13, param_14, param_15);
            float t0 = param_15;
            bool h0 = _482;
            GeometryNode _489;
            _489.lo = asfloat(geometryTop.Load4(c1 * 48 + 0));
            _489.hi = asfloat(geometryTop.Load4(c1 * 48 + 16));
            _489.links = geometryTop.Load4(c1 * 48 + 32);
            param_16.lo = _489.lo;
            param_16.hi = _489.hi;
            param_16.links = _489.links;
            float3 param_17 = o;
            float3 param_18 = d;
            float3 param_19 = topInvD;
            bool param_20 = topNonzero;
            float param_21 = nearT;
            float param_22 = farT;
            bool _509 = geometryBoxInv(param_16, param_17, param_18, param_19, param_20, param_21, param_22, param_23);
            float t1 = param_23;
            bool h1 = _509;
            if (h0 && h1)
            {
                if ((tp + 2u) > 64u)
                {
                    return -1;
                }
                if (t0 <= t1)
                {
                    uint _527 = tp;
                    tp = _527 + uint(1);
                    ts[_527] = c1;
                    uint _531 = tp;
                    tp = _531 + uint(1);
                    ts[_531] = c0;
                }
                else
                {
                    uint _536 = tp;
                    tp = _536 + uint(1);
                    ts[_536] = c0;
                    uint _540 = tp;
                    tp = _540 + uint(1);
                    ts[_540] = c1;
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
                    uint _554 = tp;
                    tp = _554 + uint(1);
                    ts[_554] = c0;
                }
                else
                {
                    if (h1)
                    {
                        if ((tp + 1u) > 64u)
                        {
                            return -1;
                        }
                        uint _568 = tp;
                        tp = _568 + uint(1);
                        ts[_568] = c1;
                    }
                }
            }
            continue;
        }
        if (n.links.z >= instLen)
        {
            return -1;
        }
        GeometryInstance _587;
        _587.inverse0 = asfloat(geometryInstances.Load4(n.links.z * 64 + 0));
        _587.inverse1 = asfloat(geometryInstances.Load4(n.links.z * 64 + 16));
        _587.inverse2 = asfloat(geometryInstances.Load4(n.links.z * 64 + 32));
        _587.identity = geometryInstances.Load4(n.links.z * 64 + 48);
        inst.inverse0 = _587.inverse0;
        inst.inverse1 = _587.inverse1;
        inst.inverse2 = _587.inverse2;
        inst.identity = _587.identity;
        float3 lo = float3(dot(inst.inverse0, float4(o, 1.0f)), dot(inst.inverse1, float4(o, 1.0f)), dot(inst.inverse2, float4(o, 1.0f)));
        float3 ld = float3(dot(inst.inverse0.xyz, d), dot(inst.inverse1.xyz, d), dot(inst.inverse2.xyz, d));
        bool _642 = any(isnan(lo));
        bool _649;
        if (!_642)
        {
            _649 = any(isinf(lo));
        }
        else
        {
            _649 = _642;
        }
        bool _656;
        if (!_649)
        {
            _656 = any(isnan(ld));
        }
        else
        {
            _656 = _649;
        }
        bool _663;
        if (!_656)
        {
            _663 = any(isinf(ld));
        }
        else
        {
            _663 = _656;
        }
        if (_663)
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
            _684 = 1.0f / ld.x;
        }
        else
        {
            _684 = 0.0f;
        }
        if (ld.y != 0.0f)
        {
            _695 = 1.0f / ld.y;
        }
        else
        {
            _695 = 0.0f;
        }
        if (ld.z != 0.0f)
        {
            _706 = 1.0f / ld.z;
        }
        else
        {
            _706 = 0.0f;
        }
        float3 botInvD = float3(_684, _695, _706);
        GeometryNode _719;
        _719.lo = asfloat(geometryBottom.Load4(bRoot * 48 + 0));
        _719.hi = asfloat(geometryBottom.Load4(bRoot * 48 + 16));
        _719.links = geometryBottom.Load4(bRoot * 48 + 32);
        param_24.lo = _719.lo;
        param_24.hi = _719.hi;
        param_24.links = _719.links;
        float3 param_25 = lo;
        float3 param_26 = ld;
        float3 param_27 = botInvD;
        bool param_28 = botNonzero;
        float param_29 = nearT;
        float param_30 = farT;
        bool _739 = geometryBoxInv(param_24, param_25, param_26, param_27, param_28, param_29, param_30, param_31);
        float bRootNear = param_31;
        if (!_739)
        {
            continue;
        }
        uint bottomVisited = 0u;
        uint bp = 1u;
        bs[0] = bRoot;
        while (bp != 0u)
        {
            uint _757 = bottomVisited;
            bottomVisited = _757 + uint(1);
            if (_757 >= botLen)
            {
                return -1;
            }
            uint _764 = bp;
            uint _765 = _764 - uint(1);
            bp = _765;
            at = bs[_765];
            if (at >= botLen)
            {
                return -1;
            }
            GeometryNode _777;
            _777.lo = asfloat(geometryBottom.Load4(at * 48 + 0));
            _777.hi = asfloat(geometryBottom.Load4(at * 48 + 16));
            _777.links = geometryBottom.Load4(at * 48 + 32);
            b.lo = _777.lo;
            b.hi = _777.hi;
            b.links = _777.links;
            if (b.links.w == 0u)
            {
                uint c0_1 = b.links.x;
                uint c1_1 = b.links.y;
                if ((c0_1 >= botLen) || (c1_1 >= botLen))
                {
                    return -1;
                }
                GeometryNode _810;
                _810.lo = asfloat(geometryBottom.Load4(c0_1 * 48 + 0));
                _810.hi = asfloat(geometryBottom.Load4(c0_1 * 48 + 16));
                _810.links = geometryBottom.Load4(c0_1 * 48 + 32);
                param_32.lo = _810.lo;
                param_32.hi = _810.hi;
                param_32.links = _810.links;
                float3 param_33 = lo;
                float3 param_34 = ld;
                float3 param_35 = botInvD;
                bool param_36 = botNonzero;
                float param_37 = nearT;
                float param_38 = farT;
                bool _830 = geometryBoxInv(param_32, param_33, param_34, param_35, param_36, param_37, param_38, param_39);
                float t0_1 = param_39;
                bool h0_1 = _830;
                GeometryNode _837;
                _837.lo = asfloat(geometryBottom.Load4(c1_1 * 48 + 0));
                _837.hi = asfloat(geometryBottom.Load4(c1_1 * 48 + 16));
                _837.links = geometryBottom.Load4(c1_1 * 48 + 32);
                param_40.lo = _837.lo;
                param_40.hi = _837.hi;
                param_40.links = _837.links;
                float3 param_41 = lo;
                float3 param_42 = ld;
                float3 param_43 = botInvD;
                bool param_44 = botNonzero;
                float param_45 = nearT;
                float param_46 = farT;
                bool _857 = geometryBoxInv(param_40, param_41, param_42, param_43, param_44, param_45, param_46, param_47);
                float t1_1 = param_47;
                bool h1_1 = _857;
                if (h0_1 && h1_1)
                {
                    if ((bp + 2u) > 64u)
                    {
                        return -1;
                    }
                    if (t0_1 <= t1_1)
                    {
                        uint _875 = bp;
                        bp = _875 + uint(1);
                        bs[_875] = c1_1;
                        uint _879 = bp;
                        bp = _879 + uint(1);
                        bs[_879] = c0_1;
                    }
                    else
                    {
                        uint _884 = bp;
                        bp = _884 + uint(1);
                        bs[_884] = c0_1;
                        uint _888 = bp;
                        bp = _888 + uint(1);
                        bs[_888] = c1_1;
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
                        uint _902 = bp;
                        bp = _902 + uint(1);
                        bs[_902] = c0_1;
                    }
                    else
                    {
                        if (h1_1)
                        {
                            if ((bp + 1u) > 64u)
                            {
                                return -1;
                            }
                            uint _916 = bp;
                            bp = _916 + uint(1);
                            bs[_916] = c1_1;
                        }
                    }
                }
                continue;
            }
            bool _924 = b.links.z > triLen;
            bool _935;
            if (!_924)
            {
                _935 = b.links.w > (triLen - b.links.z);
            }
            else
            {
                _935 = _924;
            }
            if (_935)
            {
                return -1;
            }
            for (uint i = 0u; i < b.links.w; i++)
            {
                GeometryTriangle _958;
                _958.a = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 0));
                _958.e1 = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 16));
                _958.e2 = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 32));
                tri.a = _958.a;
                tri.e1 = _958.e1;
                tri.e2 = _958.e2;
                float3 p = cross(ld, tri.e2.xyz);
                float det = dot(tri.e1.xyz, p);
                if (det == 0.0f)
                {
                    continue;
                }
                float invDet = 1.0f / det;
                float3 v = lo - tri.a.xyz;
                float u = dot(v, p) * invDet;
                bool _998 = isnan(u);
                bool _1004;
                if (!_998)
                {
                    _1004 = isinf(u);
                }
                else
                {
                    _1004 = _998;
                }
                if (_1004)
                {
                    return -1;
                }
                if ((u < 0.0f) || (u > 1.0f))
                {
                    continue;
                }
                float3 q = cross(v, tri.e1.xyz);
                float bary = dot(ld, q) * invDet;
                bool _1029 = isnan(bary);
                bool _1035;
                if (!_1029)
                {
                    _1035 = isinf(bary);
                }
                else
                {
                    _1035 = _1029;
                }
                if (_1035)
                {
                    return -1;
                }
                bool _1040 = bary < 0.0f;
                bool _1048;
                if (!_1040)
                {
                    _1048 = (u + bary) > 1.0f;
                }
                else
                {
                    _1048 = _1040;
                }
                if (_1048)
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
                bool _1082 = isnan(t);
                bool _1088;
                if (!_1082)
                {
                    _1088 = isinf(t);
                }
                else
                {
                    _1088 = _1082;
                }
                if (_1088)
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
    bool _1134 = any(isnan(n));
    bool _1141;
    if (!_1134)
    {
        _1141 = any(isinf(n));
    }
    else
    {
        _1141 = _1134;
    }
    bool _1148;
    if (!_1141)
    {
        _1148 = any(isnan(m));
    }
    else
    {
        _1148 = _1141;
    }
    bool _1155;
    if (!_1148)
    {
        _1155 = any(isinf(m));
    }
    else
    {
        _1155 = _1148;
    }
    bool _1164;
    if (!_1155)
    {
        _1164 = dot(n, n) < 0.25f;
    }
    else
    {
        _1164 = _1155;
    }
    bool _1172;
    if (!_1164)
    {
        _1172 = dot(m, m) < 0.25f;
    }
    else
    {
        _1172 = _1164;
    }
    if (_1172)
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
    bool _1207 = isnan(_distance);
    bool _1213;
    if (!_1207)
    {
        _1213 = isinf(_distance);
    }
    else
    {
        _1213 = _1207;
    }
    if (_1213 || (_distance <= 0.00200000009499490261077880859375f))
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
    if (global_id >= params_totalProbes)
    {
        return;
    }
    uint gx = global_id % params_gridW;
    uint gy = global_id / params_gridW;
    float4 centerPosData = asfloat(probePos.Load4(global_id * 16 + 0));
    bool _1274 = centerPosData.w <= 0.0f;
    bool _1296;
    if (!_1274)
    {
        bool _1281 = (params_pad & 1u) != 0u;
        bool _1295;
        if (_1281)
        {
            bool _1287 = any(isnan(centerPosData));
            bool _1294;
            if (!_1287)
            {
                _1294 = any(isinf(centerPosData));
            }
            else
            {
                _1294 = _1287;
            }
            _1295 = _1294;
        }
        else
        {
            _1295 = _1281;
        }
        _1296 = _1295;
    }
    else
    {
        _1296 = _1274;
    }
    if (_1296)
    {
        uint base = global_id * 4u;
        outputSH.Store4((base + 0u) * 16 + 0, asuint(0.0f.xxxx));
        outputSH.Store4((base + 1u) * 16 + 0, asuint(0.0f.xxxx));
        outputSH.Store4((base + 2u) * 16 + 0, asuint(0.0f.xxxx));
        outputSH.Store4((base + 3u) * 16 + 0, asuint(0.0f.xxxx));
        return;
    }
    uint centerBase = global_id * 4u;
    float3 centerSH[4];
    for (int b = 0; b < 4; b++)
    {
        centerSH[b] = asfloat(inputSH.Load4((centerBase + uint(b)) * 16 + 0)).xyz;
    }
    bool finiteCenter = true;
    if ((params_pad & 1u) != 0u)
    {
        for (int b_1 = 0; b_1 < 4; b_1++)
        {
            bool _1378;
            if (finiteCenter)
            {
                _1378 = !any(isnan(asfloat(inputSH.Load4((centerBase + uint(b_1)) * 16 + 0))));
            }
            else
            {
                _1378 = finiteCenter;
            }
            bool _1390;
            if (_1378)
            {
                _1390 = !any(isinf(asfloat(inputSH.Load4((centerBase + uint(b_1)) * 16 + 0))));
            }
            else
            {
                _1390 = _1378;
            }
            finiteCenter = _1390;
        }
    }
    if ((asfloat(inputSH.Load((centerBase + 0u) * 16 + 12)) <= 0.0f) || (!finiteCenter))
    {
        outputSH.Store4((centerBase + 0u) * 16 + 0, asuint(0.0f.xxxx));
        outputSH.Store4((centerBase + 1u) * 16 + 0, asuint(0.0f.xxxx));
        outputSH.Store4((centerBase + 2u) * 16 + 0, asuint(0.0f.xxxx));
        outputSH.Store4((centerBase + 3u) * 16 + 0, asuint(0.0f.xxxx));
        return;
    }
    float3 centerPos = centerPosData.xyz;
    float invTwoSigmaSq = 1.0f / ((2.0f * params_sigma) * params_sigma);
    int2 offsets[4];
    offsets[0] = int2(-1, 0);
    offsets[1] = int2(1, 0);
    offsets[2] = int2(0, -1);
    offsets[3] = int2(0, 1);
    float3 _1455[4] = { centerSH[0] * 2.0f, centerSH[1] * 2.0f, centerSH[2] * 2.0f, centerSH[3] * 2.0f };
    float3 filteredSH[4] = _1455;
    float totalWeight = 2.0f;
    float centerConf = asfloat(inputSH.Load((centerBase + 0u) * 16 + 12));
    float filteredConf = centerConf * 2.0f;
    for (int n = 0; n < 4; n++)
    {
        int nx = int(gx) + offsets[n].x;
        int ny = int(gy) + offsets[n].y;
        bool _1488 = nx < 0;
        bool _1497;
        if (!_1488)
        {
            _1497 = nx >= int(params_gridW);
        }
        else
        {
            _1497 = _1488;
        }
        if (_1497 || (ny < 0))
        {
            continue;
        }
        if (((uint(ny) * params_gridW) + uint(nx)) >= params_totalProbes)
        {
            continue;
        }
        uint nidx = (uint(ny) * params_gridW) + uint(nx);
        float4 neighborPosData = asfloat(probePos.Load4(nidx * 16 + 0));
        if (neighborPosData.w <= 0.0f)
        {
            continue;
        }
        uint neighborBase = nidx * 4u;
        if (asfloat(inputSH.Load((neighborBase + 0u) * 16 + 12)) <= 0.0f)
        {
            continue;
        }
        if ((params_pad & 1u) != 0u)
        {
            bool _1558 = !any(isnan(neighborPosData));
            bool _1565;
            if (_1558)
            {
                _1565 = !any(isinf(neighborPosData));
            }
            else
            {
                _1565 = _1558;
            }
            bool finiteNeighbor = _1565;
            for (int b_2 = 0; b_2 < 4; b_2++)
            {
                bool _1586;
                if (finiteNeighbor)
                {
                    _1586 = !any(isnan(asfloat(inputSH.Load4((neighborBase + uint(b_2)) * 16 + 0))));
                }
                else
                {
                    _1586 = finiteNeighbor;
                }
                bool _1598;
                if (_1586)
                {
                    _1598 = !any(isinf(asfloat(inputSH.Load4((neighborBase + uint(b_2)) * 16 + 0))));
                }
                else
                {
                    _1598 = _1586;
                }
                finiteNeighbor = _1598;
            }
            if (!finiteNeighbor)
            {
                continue;
            }
        }
        bool _1609 = (params_pad & 1u) != 0u;
        bool _1623;
        if (_1609)
        {
            uint param = global_id;
            uint param_1 = nidx;
            float3 param_2 = centerPos;
            float3 param_3 = neighborPosData.xyz;
            _1623 = !measuredSpatialConnection(param, param_1, param_2, param_3);
        }
        else
        {
            _1623 = _1609;
        }
        if (_1623)
        {
            continue;
        }
        float3 delta = centerPos - neighborPosData.xyz;
        float dist2 = dot(delta, delta);
        float w = exp((-dist2) * invTwoSigmaSq);
        for (int b_3 = 0; b_3 < 4; b_3++)
        {
            filteredSH[b_3] += (asfloat(inputSH.Load4((neighborBase + uint(b_3)) * 16 + 0)).xyz * w);
        }
        filteredConf += (asfloat(inputSH.Load((neighborBase + 0u) * 16 + 12)) * w);
        totalWeight += w;
    }
    float invWeight = 1.0f / totalWeight;
    uint outBase = global_id * 4u;
    outputSH.Store4((outBase + 0u) * 16 + 0, asuint(float4(filteredSH[0] * invWeight, filteredConf * invWeight)));
    outputSH.Store4((outBase + 1u) * 16 + 0, asuint(float4(filteredSH[1] * invWeight, 1.0f)));
    outputSH.Store4((outBase + 2u) * 16 + 0, asuint(float4(filteredSH[2] * invWeight, 1.0f)));
    outputSH.Store4((outBase + 3u) * 16 + 0, asuint(float4(filteredSH[3] * invWeight, 1.0f)));
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

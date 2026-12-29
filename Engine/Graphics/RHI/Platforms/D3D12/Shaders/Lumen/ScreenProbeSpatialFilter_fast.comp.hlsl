// Vulkan reference: Lumen/ScreenProbeSpatialFilter.comp (screen_probe_spatial_filter).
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

static const int2 _2271[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };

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
RWByteAddressBuffer outputSH : register(u1, space0);

static uint3 gl_LocalInvocationID;
static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

groupshared uint s_valid[8][8];
groupshared float4 s_pos[8][8];
groupshared uint s_rightConn[8][8];
groupshared uint s_downConn[8][8];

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
            bool _207 = o[k] < n.lo[k];
            bool _218;
            if (!_207)
            {
                _218 = o[k] > n.hi[k];
            }
            else
            {
                _218 = _207;
            }
            if (_218)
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
    precise float _66 = c * d;
    float cd = _66;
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
    uint _277;
    geometryTop.GetDimensions(_277);
    _277 = (_277 - 0) / 48;
    uint topLen = uint(int(_277));
    uint _285;
    geometryBottom.GetDimensions(_285);
    _285 = (_285 - 0) / 48;
    uint botLen = uint(int(_285));
    uint _294;
    geometryTriangles.GetDimensions(_294);
    _294 = (_294 - 0) / 48;
    uint triLen = uint(int(_294));
    uint _303;
    geometryInstances.GetDimensions(_303);
    _303 = (_303 - 0) / 64;
    uint instLen = uint(int(_303));
    if (topLen == 0u)
    {
        return -1;
    }
    bool _317 = all(bool3(d.x != 0.0f.xxx.x, d.y != 0.0f.xxx.y, d.z != 0.0f.xxx.z));
    bool _324;
    if (_317)
    {
        _324 = !any(isnan(d));
    }
    else
    {
        _324 = _317;
    }
    bool _331;
    if (_324)
    {
        _331 = !any(isinf(d));
    }
    else
    {
        _331 = _324;
    }
    bool topNonzero = _331;
    float _336;
    if (d.x != 0.0f)
    {
        _336 = 1.0f / d.x;
    }
    else
    {
        _336 = 0.0f;
    }
    float _348;
    if (d.y != 0.0f)
    {
        _348 = 1.0f / d.y;
    }
    else
    {
        _348 = 0.0f;
    }
    float _359;
    if (d.z != 0.0f)
    {
        _359 = 1.0f / d.z;
    }
    else
    {
        _359 = 0.0f;
    }
    float3 topInvD = float3(_336, _348, _359);
    GeometryNode _372;
    _372.lo = asfloat(geometryTop.Load4(0));
    _372.hi = asfloat(geometryTop.Load4(16));
    _372.links = geometryTop.Load4(32);
    GeometryNode param;
    param.lo = _372.lo;
    param.hi = _372.hi;
    param.links = _372.links;
    float3 param_1 = o;
    float3 param_2 = d;
    float3 param_3 = topInvD;
    bool param_4 = topNonzero;
    float param_5 = nearT;
    float param_6 = farT;
    float param_7;
    bool _394 = geometryBoxInv(param, param_1, param_2, param_3, param_4, param_5, param_6, param_7);
    float rootNear = param_7;
    if (!_394)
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
    float _690;
    float _701;
    float _712;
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
        uint _414 = topVisited;
        topVisited = _414 + uint(1);
        if (_414 >= topLen)
        {
            return -1;
        }
        uint _422 = tp;
        uint _423 = _422 - uint(1);
        tp = _423;
        uint at = ts[_423];
        if (at >= topLen)
        {
            return -1;
        }
        GeometryNode _435;
        _435.lo = asfloat(geometryTop.Load4(at * 48 + 0));
        _435.hi = asfloat(geometryTop.Load4(at * 48 + 16));
        _435.links = geometryTop.Load4(at * 48 + 32);
        n.lo = _435.lo;
        n.hi = _435.hi;
        n.links = _435.links;
        if (n.links.w == 0u)
        {
            uint c0 = n.links.x;
            uint c1 = n.links.y;
            if ((c0 >= topLen) || (c1 >= topLen))
            {
                return -1;
            }
            GeometryNode _468;
            _468.lo = asfloat(geometryTop.Load4(c0 * 48 + 0));
            _468.hi = asfloat(geometryTop.Load4(c0 * 48 + 16));
            _468.links = geometryTop.Load4(c0 * 48 + 32);
            param_8.lo = _468.lo;
            param_8.hi = _468.hi;
            param_8.links = _468.links;
            float3 param_9 = o;
            float3 param_10 = d;
            float3 param_11 = topInvD;
            bool param_12 = topNonzero;
            float param_13 = nearT;
            float param_14 = farT;
            bool _488 = geometryBoxInv(param_8, param_9, param_10, param_11, param_12, param_13, param_14, param_15);
            float t0 = param_15;
            bool h0 = _488;
            GeometryNode _495;
            _495.lo = asfloat(geometryTop.Load4(c1 * 48 + 0));
            _495.hi = asfloat(geometryTop.Load4(c1 * 48 + 16));
            _495.links = geometryTop.Load4(c1 * 48 + 32);
            param_16.lo = _495.lo;
            param_16.hi = _495.hi;
            param_16.links = _495.links;
            float3 param_17 = o;
            float3 param_18 = d;
            float3 param_19 = topInvD;
            bool param_20 = topNonzero;
            float param_21 = nearT;
            float param_22 = farT;
            bool _515 = geometryBoxInv(param_16, param_17, param_18, param_19, param_20, param_21, param_22, param_23);
            float t1 = param_23;
            bool h1 = _515;
            if (h0 && h1)
            {
                if ((tp + 2u) > 64u)
                {
                    return -1;
                }
                if (t0 <= t1)
                {
                    uint _533 = tp;
                    tp = _533 + uint(1);
                    ts[_533] = c1;
                    uint _537 = tp;
                    tp = _537 + uint(1);
                    ts[_537] = c0;
                }
                else
                {
                    uint _542 = tp;
                    tp = _542 + uint(1);
                    ts[_542] = c0;
                    uint _546 = tp;
                    tp = _546 + uint(1);
                    ts[_546] = c1;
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
                    uint _560 = tp;
                    tp = _560 + uint(1);
                    ts[_560] = c0;
                }
                else
                {
                    if (h1)
                    {
                        if ((tp + 1u) > 64u)
                        {
                            return -1;
                        }
                        uint _574 = tp;
                        tp = _574 + uint(1);
                        ts[_574] = c1;
                    }
                }
            }
            continue;
        }
        if (n.links.z >= instLen)
        {
            return -1;
        }
        GeometryInstance _593;
        _593.inverse0 = asfloat(geometryInstances.Load4(n.links.z * 64 + 0));
        _593.inverse1 = asfloat(geometryInstances.Load4(n.links.z * 64 + 16));
        _593.inverse2 = asfloat(geometryInstances.Load4(n.links.z * 64 + 32));
        _593.identity = geometryInstances.Load4(n.links.z * 64 + 48);
        inst.inverse0 = _593.inverse0;
        inst.inverse1 = _593.inverse1;
        inst.inverse2 = _593.inverse2;
        inst.identity = _593.identity;
        float3 lo = float3(dot(inst.inverse0, float4(o, 1.0f)), dot(inst.inverse1, float4(o, 1.0f)), dot(inst.inverse2, float4(o, 1.0f)));
        float3 ld = float3(dot(inst.inverse0.xyz, d), dot(inst.inverse1.xyz, d), dot(inst.inverse2.xyz, d));
        bool _648 = any(isnan(lo));
        bool _655;
        if (!_648)
        {
            _655 = any(isinf(lo));
        }
        else
        {
            _655 = _648;
        }
        bool _662;
        if (!_655)
        {
            _662 = any(isnan(ld));
        }
        else
        {
            _662 = _655;
        }
        bool _669;
        if (!_662)
        {
            _669 = any(isinf(ld));
        }
        else
        {
            _669 = _662;
        }
        if (_669)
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
            _690 = 1.0f / ld.x;
        }
        else
        {
            _690 = 0.0f;
        }
        if (ld.y != 0.0f)
        {
            _701 = 1.0f / ld.y;
        }
        else
        {
            _701 = 0.0f;
        }
        if (ld.z != 0.0f)
        {
            _712 = 1.0f / ld.z;
        }
        else
        {
            _712 = 0.0f;
        }
        float3 botInvD = float3(_690, _701, _712);
        GeometryNode _725;
        _725.lo = asfloat(geometryBottom.Load4(bRoot * 48 + 0));
        _725.hi = asfloat(geometryBottom.Load4(bRoot * 48 + 16));
        _725.links = geometryBottom.Load4(bRoot * 48 + 32);
        param_24.lo = _725.lo;
        param_24.hi = _725.hi;
        param_24.links = _725.links;
        float3 param_25 = lo;
        float3 param_26 = ld;
        float3 param_27 = botInvD;
        bool param_28 = botNonzero;
        float param_29 = nearT;
        float param_30 = farT;
        bool _745 = geometryBoxInv(param_24, param_25, param_26, param_27, param_28, param_29, param_30, param_31);
        float bRootNear = param_31;
        if (!_745)
        {
            continue;
        }
        uint bottomVisited = 0u;
        uint bp = 1u;
        bs[0] = bRoot;
        while (bp != 0u)
        {
            uint _763 = bottomVisited;
            bottomVisited = _763 + uint(1);
            if (_763 >= botLen)
            {
                return -1;
            }
            uint _770 = bp;
            uint _771 = _770 - uint(1);
            bp = _771;
            at = bs[_771];
            if (at >= botLen)
            {
                return -1;
            }
            GeometryNode _783;
            _783.lo = asfloat(geometryBottom.Load4(at * 48 + 0));
            _783.hi = asfloat(geometryBottom.Load4(at * 48 + 16));
            _783.links = geometryBottom.Load4(at * 48 + 32);
            b.lo = _783.lo;
            b.hi = _783.hi;
            b.links = _783.links;
            if (b.links.w == 0u)
            {
                uint c0_1 = b.links.x;
                uint c1_1 = b.links.y;
                if ((c0_1 >= botLen) || (c1_1 >= botLen))
                {
                    return -1;
                }
                GeometryNode _816;
                _816.lo = asfloat(geometryBottom.Load4(c0_1 * 48 + 0));
                _816.hi = asfloat(geometryBottom.Load4(c0_1 * 48 + 16));
                _816.links = geometryBottom.Load4(c0_1 * 48 + 32);
                param_32.lo = _816.lo;
                param_32.hi = _816.hi;
                param_32.links = _816.links;
                float3 param_33 = lo;
                float3 param_34 = ld;
                float3 param_35 = botInvD;
                bool param_36 = botNonzero;
                float param_37 = nearT;
                float param_38 = farT;
                bool _836 = geometryBoxInv(param_32, param_33, param_34, param_35, param_36, param_37, param_38, param_39);
                float t0_1 = param_39;
                bool h0_1 = _836;
                GeometryNode _843;
                _843.lo = asfloat(geometryBottom.Load4(c1_1 * 48 + 0));
                _843.hi = asfloat(geometryBottom.Load4(c1_1 * 48 + 16));
                _843.links = geometryBottom.Load4(c1_1 * 48 + 32);
                param_40.lo = _843.lo;
                param_40.hi = _843.hi;
                param_40.links = _843.links;
                float3 param_41 = lo;
                float3 param_42 = ld;
                float3 param_43 = botInvD;
                bool param_44 = botNonzero;
                float param_45 = nearT;
                float param_46 = farT;
                bool _863 = geometryBoxInv(param_40, param_41, param_42, param_43, param_44, param_45, param_46, param_47);
                float t1_1 = param_47;
                bool h1_1 = _863;
                if (h0_1 && h1_1)
                {
                    if ((bp + 2u) > 64u)
                    {
                        return -1;
                    }
                    if (t0_1 <= t1_1)
                    {
                        uint _881 = bp;
                        bp = _881 + uint(1);
                        bs[_881] = c1_1;
                        uint _885 = bp;
                        bp = _885 + uint(1);
                        bs[_885] = c0_1;
                    }
                    else
                    {
                        uint _890 = bp;
                        bp = _890 + uint(1);
                        bs[_890] = c0_1;
                        uint _894 = bp;
                        bp = _894 + uint(1);
                        bs[_894] = c1_1;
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
                        uint _908 = bp;
                        bp = _908 + uint(1);
                        bs[_908] = c0_1;
                    }
                    else
                    {
                        if (h1_1)
                        {
                            if ((bp + 1u) > 64u)
                            {
                                return -1;
                            }
                            uint _922 = bp;
                            bp = _922 + uint(1);
                            bs[_922] = c1_1;
                        }
                    }
                }
                continue;
            }
            bool _930 = b.links.z > triLen;
            bool _941;
            if (!_930)
            {
                _941 = b.links.w > (triLen - b.links.z);
            }
            else
            {
                _941 = _930;
            }
            if (_941)
            {
                return -1;
            }
            for (uint i = 0u; i < b.links.w; i++)
            {
                GeometryTriangle _964;
                _964.a = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 0));
                _964.e1 = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 16));
                _964.e2 = asfloat(geometryTriangles.Load4((b.links.z + i) * 48 + 32));
                tri.a = _964.a;
                tri.e1 = _964.e1;
                tri.e2 = _964.e2;
                float3 p = cross(ld, tri.e2.xyz);
                float det = dot(tri.e1.xyz, p);
                if (det == 0.0f)
                {
                    continue;
                }
                float invDet = 1.0f / det;
                float3 v = lo - tri.a.xyz;
                float u = dot(v, p) * invDet;
                bool _1004 = isnan(u);
                bool _1010;
                if (!_1004)
                {
                    _1010 = isinf(u);
                }
                else
                {
                    _1010 = _1004;
                }
                if (_1010)
                {
                    return -1;
                }
                if ((u < 0.0f) || (u > 1.0f))
                {
                    continue;
                }
                float3 q = cross(v, tri.e1.xyz);
                float bary = dot(ld, q) * invDet;
                bool _1035 = isnan(bary);
                bool _1041;
                if (!_1035)
                {
                    _1041 = isinf(bary);
                }
                else
                {
                    _1041 = _1035;
                }
                if (_1041)
                {
                    return -1;
                }
                bool _1046 = bary < 0.0f;
                bool _1054;
                if (!_1046)
                {
                    _1054 = (u + bary) > 1.0f;
                }
                else
                {
                    _1054 = _1046;
                }
                if (_1054)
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
                bool _1088 = isnan(t);
                bool _1094;
                if (!_1088)
                {
                    _1094 = isinf(t);
                }
                else
                {
                    _1094 = _1088;
                }
                if (_1094)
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
    bool _1140 = any(isnan(n));
    bool _1147;
    if (!_1140)
    {
        _1147 = any(isinf(n));
    }
    else
    {
        _1147 = _1140;
    }
    bool _1154;
    if (!_1147)
    {
        _1154 = any(isnan(m));
    }
    else
    {
        _1154 = _1147;
    }
    bool _1161;
    if (!_1154)
    {
        _1161 = any(isinf(m));
    }
    else
    {
        _1161 = _1154;
    }
    bool _1170;
    if (!_1161)
    {
        _1170 = dot(n, n) < 0.25f;
    }
    else
    {
        _1170 = _1161;
    }
    bool _1178;
    if (!_1170)
    {
        _1178 = dot(m, m) < 0.25f;
    }
    else
    {
        _1178 = _1170;
    }
    if (_1178)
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
    bool _1213 = isnan(_distance);
    bool _1219;
    if (!_1213)
    {
        _1219 = isinf(_distance);
    }
    else
    {
        _1219 = _1213;
    }
    if (_1219 || (_distance <= 0.00200000009499490261077880859375f))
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

bool isNeighborValidFast(uint nidx, bool checkFinite, inout float4 nPos)
{
    nPos = asfloat(probePos.Load4(nidx * 16 + 0));
    if (nPos.w <= 0.0f)
    {
        return false;
    }
    uint nb = nidx * 4u;
    float4 sh0 = asfloat(inputSH.Load4((nb + 0u) * 16 + 0));
    if (sh0.w <= 0.0f)
    {
        return false;
    }
    if (checkFinite)
    {
        bool _1284 = any(isnan(nPos));
        bool _1291;
        if (!_1284)
        {
            _1291 = any(isinf(nPos));
        }
        else
        {
            _1291 = _1284;
        }
        if (_1291)
        {
            return false;
        }
        bool _1297 = any(isnan(sh0));
        bool _1304;
        if (!_1297)
        {
            _1304 = any(isinf(sh0));
        }
        else
        {
            _1304 = _1297;
        }
        if (_1304)
        {
            return false;
        }
        for (int b = 1; b < 4; b++)
        {
            float4 shb = asfloat(inputSH.Load4((nb + uint(b)) * 16 + 0));
            bool _1326 = any(isnan(shb));
            bool _1333;
            if (!_1326)
            {
                _1333 = any(isinf(shb));
            }
            else
            {
                _1333 = _1326;
            }
            if (_1333)
            {
                return false;
            }
        }
    }
    return true;
}

void comp_main()
{
    uint gx = gl_GlobalInvocationID.x;
    uint gy = gl_GlobalInvocationID.y;
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint gridW = params_gridW;
    bool measuredMode = (params_pad & 1u) != 0u;
    bool _1372 = (gridW > 0u) && (gx < gridW);
    bool _1383;
    if (_1372)
    {
        _1383 = ((gy * gridW) + gx) < params_totalProbes;
    }
    else
    {
        _1383 = _1372;
    }
    bool inBounds = _1383;
    uint _1386;
    if (inBounds)
    {
        _1386 = (gy * gridW) + gx;
    }
    else
    {
        _1386 = 0u;
    }
    uint global_id = _1386;
    float4 centerPosData = 0.0f.xxxx;
    float centerConf = 0.0f;
    bool centerValid = false;
    float3 centerSH[4];
    if (inBounds)
    {
        centerPosData = asfloat(probePos.Load4(global_id * 16 + 0));
        bool _1409 = centerPosData.w > 0.0f;
        bool _1429;
        if (_1409)
        {
            bool _1413 = !measuredMode;
            bool _1428;
            if (!_1413)
            {
                bool _1420 = !any(isnan(centerPosData));
                bool _1427;
                if (_1420)
                {
                    _1427 = !any(isinf(centerPosData));
                }
                else
                {
                    _1427 = _1420;
                }
                _1428 = _1427;
            }
            else
            {
                _1428 = _1413;
            }
            _1429 = _1428;
        }
        else
        {
            _1429 = _1409;
        }
        bool posOk = _1429;
        uint centerBase = global_id * 4u;
        if (posOk)
        {
            float4 sh0 = asfloat(inputSH.Load4((centerBase + 0u) * 16 + 0));
            float4 sh1 = asfloat(inputSH.Load4((centerBase + 1u) * 16 + 0));
            float4 sh2 = asfloat(inputSH.Load4((centerBase + 2u) * 16 + 0));
            float4 sh3 = asfloat(inputSH.Load4((centerBase + 3u) * 16 + 0));
            centerSH[0] = sh0.xyz;
            centerSH[1] = sh1.xyz;
            centerSH[2] = sh2.xyz;
            centerSH[3] = sh3.xyz;
            centerConf = sh0.w;
            bool finiteCenter = true;
            if (measuredMode)
            {
                bool _1480 = !any(isnan(sh0));
                bool _1487;
                if (_1480)
                {
                    _1487 = !any(isinf(sh0));
                }
                else
                {
                    _1487 = _1480;
                }
                bool _1494;
                if (_1487)
                {
                    _1494 = !any(isnan(sh1));
                }
                else
                {
                    _1494 = _1487;
                }
                bool _1501;
                if (_1494)
                {
                    _1501 = !any(isinf(sh1));
                }
                else
                {
                    _1501 = _1494;
                }
                bool _1508;
                if (_1501)
                {
                    _1508 = !any(isnan(sh2));
                }
                else
                {
                    _1508 = _1501;
                }
                bool _1515;
                if (_1508)
                {
                    _1515 = !any(isinf(sh2));
                }
                else
                {
                    _1515 = _1508;
                }
                bool _1522;
                if (_1515)
                {
                    _1522 = !any(isnan(sh3));
                }
                else
                {
                    _1522 = _1515;
                }
                bool _1529;
                if (_1522)
                {
                    _1529 = !any(isinf(sh3));
                }
                else
                {
                    _1529 = _1522;
                }
                finiteCenter = _1529;
            }
            centerValid = (centerConf > 0.0f) && finiteCenter;
        }
        if (!centerValid)
        {
            outputSH.Store4((centerBase + 0u) * 16 + 0, asuint(0.0f.xxxx));
            outputSH.Store4((centerBase + 1u) * 16 + 0, asuint(0.0f.xxxx));
            outputSH.Store4((centerBase + 2u) * 16 + 0, asuint(0.0f.xxxx));
            outputSH.Store4((centerBase + 3u) * 16 + 0, asuint(0.0f.xxxx));
        }
    }
    s_valid[ly][lx] = uint(centerValid);
    s_pos[ly][lx] = centerPosData;
    s_rightConn[ly][lx] = 0u;
    s_downConn[ly][lx] = 0u;
    GroupMemoryBarrierWithGroupSync();
    bool borderLeftConn = false;
    bool borderUpConn = false;
    float3 borderLeftPos = 0.0f.xxx;
    float3 borderUpPos = 0.0f.xxx;
    float3 borderRightPos = 0.0f.xxx;
    float3 borderDownPos = 0.0f.xxx;
    if (measuredMode)
    {
        if (centerValid)
        {
            bool _1598 = (gx + 1u) < gridW;
            bool _1606;
            if (_1598)
            {
                _1606 = (global_id + 1u) < params_totalProbes;
            }
            else
            {
                _1606 = _1598;
            }
            if (_1606)
            {
                uint ridx = global_id + 1u;
                if (lx < 7u)
                {
                    bool _1622 = s_valid[ly][lx + 1u] != 0u;
                    bool _1640;
                    if (_1622)
                    {
                        uint param = global_id;
                        uint param_1 = ridx;
                        float3 param_2 = centerPosData.xyz;
                        float3 param_3 = s_pos[ly][lx + 1u].xyz;
                        _1640 = measuredSpatialConnection(param, param_1, param_2, param_3);
                    }
                    else
                    {
                        _1640 = _1622;
                    }
                    if (_1640)
                    {
                        s_rightConn[ly][lx] = 1u;
                    }
                }
                else
                {
                    uint param_4 = ridx;
                    bool param_5 = true;
                    float4 param_6;
                    bool _1652 = isNeighborValidFast(param_4, param_5, param_6);
                    float4 rPos = param_6;
                    bool _1667;
                    if (_1652)
                    {
                        uint param_7 = global_id;
                        uint param_8 = ridx;
                        float3 param_9 = centerPosData.xyz;
                        float3 param_10 = rPos.xyz;
                        _1667 = measuredSpatialConnection(param_7, param_8, param_9, param_10);
                    }
                    else
                    {
                        _1667 = _1652;
                    }
                    if (_1667)
                    {
                        s_rightConn[ly][lx] = 1u;
                        borderRightPos = rPos.xyz;
                    }
                }
            }
            if ((((gy + 1u) * gridW) + gx) < params_totalProbes)
            {
                uint didx = global_id + gridW;
                if (ly < 7u)
                {
                    bool _1699 = s_valid[ly + 1u][lx] != 0u;
                    bool _1717;
                    if (_1699)
                    {
                        uint param_11 = global_id;
                        uint param_12 = didx;
                        float3 param_13 = centerPosData.xyz;
                        float3 param_14 = s_pos[ly + 1u][lx].xyz;
                        _1717 = measuredSpatialConnection(param_11, param_12, param_13, param_14);
                    }
                    else
                    {
                        _1717 = _1699;
                    }
                    if (_1717)
                    {
                        s_downConn[ly][lx] = 1u;
                    }
                }
                else
                {
                    uint param_15 = didx;
                    bool param_16 = true;
                    float4 param_17;
                    bool _1729 = isNeighborValidFast(param_15, param_16, param_17);
                    float4 dPos = param_17;
                    bool _1744;
                    if (_1729)
                    {
                        uint param_18 = global_id;
                        uint param_19 = didx;
                        float3 param_20 = centerPosData.xyz;
                        float3 param_21 = dPos.xyz;
                        _1744 = measuredSpatialConnection(param_18, param_19, param_20, param_21);
                    }
                    else
                    {
                        _1744 = _1729;
                    }
                    if (_1744)
                    {
                        s_downConn[ly][lx] = 1u;
                        borderDownPos = dPos.xyz;
                    }
                }
            }
            if ((lx == 0u) && (gx > 0u))
            {
                uint lidx = global_id - 1u;
                uint param_22 = lidx;
                bool param_23 = true;
                float4 param_24;
                bool _1767 = isNeighborValidFast(param_22, param_23, param_24);
                float4 lPos = param_24;
                bool _1782;
                if (_1767)
                {
                    uint param_25 = global_id;
                    uint param_26 = lidx;
                    float3 param_27 = centerPosData.xyz;
                    float3 param_28 = lPos.xyz;
                    _1782 = measuredSpatialConnection(param_25, param_26, param_27, param_28);
                }
                else
                {
                    _1782 = _1767;
                }
                if (_1782)
                {
                    borderLeftConn = true;
                    borderLeftPos = lPos.xyz;
                }
            }
            if ((ly == 0u) && (gy > 0u))
            {
                uint uidx = global_id - gridW;
                uint param_29 = uidx;
                bool param_30 = true;
                float4 param_31;
                bool _1803 = isNeighborValidFast(param_29, param_30, param_31);
                float4 uPos = param_31;
                bool _1818;
                if (_1803)
                {
                    uint param_32 = global_id;
                    uint param_33 = uidx;
                    float3 param_34 = centerPosData.xyz;
                    float3 param_35 = uPos.xyz;
                    _1818 = measuredSpatialConnection(param_32, param_33, param_34, param_35);
                }
                else
                {
                    _1818 = _1803;
                }
                if (_1818)
                {
                    borderUpConn = true;
                    borderUpPos = uPos.xyz;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (!centerValid)
    {
        return;
    }
    float3 centerPos = centerPosData.xyz;
    float invTwoSigmaSq = 1.0f / ((2.0f * params_sigma) * params_sigma);
    float3 _1854[4] = { centerSH[0] * 2.0f, centerSH[1] * 2.0f, centerSH[2] * 2.0f, centerSH[3] * 2.0f };
    float3 filteredSH[4] = _1854;
    float totalWeight = 2.0f;
    float filteredConf = centerConf * 2.0f;
    if (measuredMode)
    {
        bool _1864;
        if (lx > 0u)
        {
            _1864 = s_rightConn[ly][lx - 1u] != 0u;
        }
        else
        {
            _1864 = borderLeftConn;
        }
        if (_1864)
        {
            uint nidx = global_id - 1u;
            float3 _1884;
            if (lx > 0u)
            {
                _1884 = s_pos[ly][lx - 1u].xyz;
            }
            else
            {
                _1884 = borderLeftPos;
            }
            float3 nPos = _1884;
            float3 delta = centerPos - nPos;
            float w = exp((-dot(delta, delta)) * invTwoSigmaSq);
            uint nb = nidx * 4u;
            float4 s0 = asfloat(inputSH.Load4((nb + 0u) * 16 + 0));
            filteredSH[0] += (s0.xyz * w);
            filteredSH[1] += (asfloat(inputSH.Load4((nb + 1u) * 16 + 0)).xyz * w);
            filteredSH[2] += (asfloat(inputSH.Load4((nb + 2u) * 16 + 0)).xyz * w);
            filteredSH[3] += (asfloat(inputSH.Load4((nb + 3u) * 16 + 0)).xyz * w);
            filteredConf += (s0.w * w);
            totalWeight += w;
        }
        if (s_rightConn[ly][lx] != 0u)
        {
            uint nidx_1 = global_id + 1u;
            float3 _1979;
            if (lx < 7u)
            {
                _1979 = s_pos[ly][lx + 1u].xyz;
            }
            else
            {
                _1979 = borderRightPos;
            }
            float3 nPos_1 = _1979;
            float3 delta_1 = centerPos - nPos_1;
            float w_1 = exp((-dot(delta_1, delta_1)) * invTwoSigmaSq);
            uint nb_1 = nidx_1 * 4u;
            float4 s0_1 = asfloat(inputSH.Load4((nb_1 + 0u) * 16 + 0));
            filteredSH[0] += (s0_1.xyz * w_1);
            filteredSH[1] += (asfloat(inputSH.Load4((nb_1 + 1u) * 16 + 0)).xyz * w_1);
            filteredSH[2] += (asfloat(inputSH.Load4((nb_1 + 2u) * 16 + 0)).xyz * w_1);
            filteredSH[3] += (asfloat(inputSH.Load4((nb_1 + 3u) * 16 + 0)).xyz * w_1);
            filteredConf += (s0_1.w * w_1);
            totalWeight += w_1;
        }
        bool _2063;
        if (ly > 0u)
        {
            _2063 = s_downConn[ly - 1u][lx] != 0u;
        }
        else
        {
            _2063 = borderUpConn;
        }
        if (_2063)
        {
            uint nidx_2 = global_id - gridW;
            float3 _2084;
            if (ly > 0u)
            {
                _2084 = s_pos[ly - 1u][lx].xyz;
            }
            else
            {
                _2084 = borderUpPos;
            }
            float3 nPos_2 = _2084;
            float3 delta_2 = centerPos - nPos_2;
            float w_2 = exp((-dot(delta_2, delta_2)) * invTwoSigmaSq);
            uint nb_2 = nidx_2 * 4u;
            float4 s0_2 = asfloat(inputSH.Load4((nb_2 + 0u) * 16 + 0));
            filteredSH[0] += (s0_2.xyz * w_2);
            filteredSH[1] += (asfloat(inputSH.Load4((nb_2 + 1u) * 16 + 0)).xyz * w_2);
            filteredSH[2] += (asfloat(inputSH.Load4((nb_2 + 2u) * 16 + 0)).xyz * w_2);
            filteredSH[3] += (asfloat(inputSH.Load4((nb_2 + 3u) * 16 + 0)).xyz * w_2);
            filteredConf += (s0_2.w * w_2);
            totalWeight += w_2;
        }
        if (s_downConn[ly][lx] != 0u)
        {
            uint nidx_3 = global_id + gridW;
            float3 _2180;
            if (ly < 7u)
            {
                _2180 = s_pos[ly + 1u][lx].xyz;
            }
            else
            {
                _2180 = borderDownPos;
            }
            float3 nPos_3 = _2180;
            float3 delta_3 = centerPos - nPos_3;
            float w_3 = exp((-dot(delta_3, delta_3)) * invTwoSigmaSq);
            uint nb_3 = nidx_3 * 4u;
            float4 s0_3 = asfloat(inputSH.Load4((nb_3 + 0u) * 16 + 0));
            filteredSH[0] += (s0_3.xyz * w_3);
            filteredSH[1] += (asfloat(inputSH.Load4((nb_3 + 1u) * 16 + 0)).xyz * w_3);
            filteredSH[2] += (asfloat(inputSH.Load4((nb_3 + 2u) * 16 + 0)).xyz * w_3);
            filteredSH[3] += (asfloat(inputSH.Load4((nb_3 + 3u) * 16 + 0)).xyz * w_3);
            filteredConf += (s0_3.w * w_3);
            totalWeight += w_3;
        }
    }
    else
    {
        float3 nPos_4;
        for (int n = 0; n < 4; n++)
        {
            int nx = int(gx) + _2271[n].x;
            int ny = int(gy) + _2271[n].y;
            bool _2295 = nx < 0;
            bool _2303;
            if (!_2295)
            {
                _2303 = nx >= int(gridW);
            }
            else
            {
                _2303 = _2295;
            }
            if (_2303 || (ny < 0))
            {
                continue;
            }
            uint nidx_4 = (uint(ny) * gridW) + uint(nx);
            if (nidx_4 >= params_totalProbes)
            {
                continue;
            }
            int nlx = int(lx) + _2271[n].x;
            int nly = int(ly) + _2271[n].y;
            if ((((nlx >= 0) && (nlx < 8)) && (nly >= 0)) && (nly < 8))
            {
                if (s_valid[nly][nlx] == 0u)
                {
                    continue;
                }
                nPos_4 = s_pos[nly][nlx].xyz;
            }
            else
            {
                float4 pData = asfloat(probePos.Load4(nidx_4 * 16 + 0));
                bool _2374 = pData.w <= 0.0f;
                bool _2384;
                if (!_2374)
                {
                    _2384 = asfloat(inputSH.Load(((nidx_4 * 4u) + 0u) * 16 + 12)) <= 0.0f;
                }
                else
                {
                    _2384 = _2374;
                }
                if (_2384)
                {
                    continue;
                }
                nPos_4 = pData.xyz;
            }
            float3 delta_4 = centerPos - nPos_4;
            float w_4 = exp((-dot(delta_4, delta_4)) * invTwoSigmaSq);
            uint nb_4 = nidx_4 * 4u;
            float4 s0_4 = asfloat(inputSH.Load4((nb_4 + 0u) * 16 + 0));
            filteredSH[0] += (s0_4.xyz * w_4);
            filteredSH[1] += (asfloat(inputSH.Load4((nb_4 + 1u) * 16 + 0)).xyz * w_4);
            filteredSH[2] += (asfloat(inputSH.Load4((nb_4 + 2u) * 16 + 0)).xyz * w_4);
            filteredSH[3] += (asfloat(inputSH.Load4((nb_4 + 3u) * 16 + 0)).xyz * w_4);
            filteredConf += (s0_4.w * w_4);
            totalWeight += w_4;
        }
    }
    float invWeight = 1.0f / totalWeight;
    uint outBase = global_id * 4u;
    outputSH.Store4((outBase + 0u) * 16 + 0, asuint(float4(filteredSH[0] * invWeight, filteredConf * invWeight)));
    outputSH.Store4((outBase + 1u) * 16 + 0, asuint(float4(filteredSH[1] * invWeight, 1.0f)));
    outputSH.Store4((outBase + 2u) * 16 + 0, asuint(float4(filteredSH[2] * invWeight, 1.0f)));
    outputSH.Store4((outBase + 3u) * 16 + 0, asuint(float4(filteredSH[3] * invWeight, 1.0f)));
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}

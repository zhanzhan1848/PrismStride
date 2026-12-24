// Frozen V5 multi-light Dynamic GI shared HLSL 2021 module for D3D12.
// Mirrors Engine/Graphics/Vulkan/shaders/Lumen/{WorldLights,AnalyticLightVisibility,
// WorldShadowAtlas,WorldSunBounds,WorldLightGrid,WorldSurfaceHit,WorldSky,
// GeometryFirstHit,OpaqueSegment}.glsl and Metal WorldLightsCommon.metal.
#ifndef PRIMAL_D3D12_WORLD_LIGHTS_COMMON_HLSLI
#define PRIMAL_D3D12_WORLD_LIGHTS_COMMON_HLSLI

#include "RawBufferDimensions.hlsli"

// --- Structs matching Engine/Graphics/Scene/WorldLightRecord.h & GeometryFirstHit.h ---
struct WLNode {
    float4 lo;
    float4 hi;
    uint4  links;
}; // 48 B

struct WLTriangle {
    float4 a;
    float4 e1;
    float4 e2;
}; // 48 B

struct WLInstance {
    float4 inverse0;
    float4 inverse1;
    float4 inverse2;
    uint4  identity; // x=bottomRoot, y=owner, z=flags, w=reserved
}; // 64 B

struct WorldLightRecord {
    float4 positionRange;  // xyz=pos (m), w=range (0=unbounded)
    float4 colorIntensity; // rgb=linear color, w=intensity (lux/lumen/nit)
    float4 directionOuter; // xyz=dir (from light), w=cos(outer)
    float4 coneBias;       // x=cos(inner), y=receiverBias, z=ownerEntityId(bits), w=reserved
    uint4  identity;       // x=entityId, y=type(0 dir,1 pt,2 spot,3 rect), z=castShadow, w=photometric
    float4 halfRightArea;  // xyz=halfRight, w=area(m^2)
    float4 halfUpSides;    // xyz=halfUp, w=twoSided(0/1)
}; // 112 B

struct WorldShadowPage {
    row_major float4x4 vp;
    uint4              owner; // x=snapshotIdx, y=entityId, z=face, w=type
}; // 80 B

struct WLHit {
    bool   hit;
    bool   front;
    float  t;
    uint   owner;
    uint   primitive;
    float2 bary;
    float3 normal;
};

struct WorldLightCandidates {
    uint first;
    uint analytic;
    uint count;
    uint localEnd, globalFirst, globalEnd;
    uint reason, level;
};

// --- Resource Bindings (consumer defines register macros before including) ---
ByteAddressBuffer wlTableBuf      : register(WORLD_TABLE_REG, space0);
ByteAddressBuffer wlGeomTopBuf    : register(WORLD_GEOM_TOP_REG, space0);
ByteAddressBuffer wlGeomBottomBuf : register(WORLD_GEOM_BOTTOM_REG, space0);
ByteAddressBuffer wlGeomTriBuf    : register(WORLD_GEOM_TRIS_REG, space0);
ByteAddressBuffer wlGeomInstBuf   : register(WORLD_GEOM_INST_REG, space0);

#ifdef WORLD_ATLAS_VIEWS_REG
ByteAddressBuffer wlShadowViewsBuf : register(WORLD_ATLAS_VIEWS_REG, space0);
Texture2D<float4> wlShadowDepthTex : register(WORLD_ATLAS_DEPTH_REG, space0);
#endif

#ifdef WORLD_CSM_REG
ByteAddressBuffer wlSunBuf : register(WORLD_CSM_REG, space0);
#ifdef WORLD_SUN_DEPTH0_REG
Texture2D<float4> wlSunDepth0 : register(WORLD_SUN_DEPTH0_REG, space0);
Texture2D<float4> wlSunDepth1 : register(WORLD_SUN_DEPTH1_REG, space0);
Texture2D<float4> wlSunDepth2 : register(WORLD_SUN_DEPTH2_REG, space0);
Texture2D<float4> wlSunDepth3 : register(WORLD_SUN_DEPTH3_REG, space0);
#endif
#endif

#ifdef WORLD_SURFACE_TABLE_REG
ByteAddressBuffer wlHitSurfacesBuf : register(WORLD_SURFACE_TABLE_REG, space0);
ByteAddressBuffer wlHitGeometryBuf : register(WORLD_SURFACE_GEOM_REG, space0);
#endif

#ifdef WORLD_GRID_REG
ByteAddressBuffer wlGridBuf : register(WORLD_GRID_REG, space0);
#endif

// --- ByteAddressBuffer Load Helpers ---
uint4 wlTableHeader() {
    return byteSize(wlTableBuf) >= 16u ? wlTableBuf.Load4(0u) : uint4(0u, 0u, 0u, 0u);
}

uint wlAnalyticCount() {
    uint4 h = wlTableHeader();
    if ((h.x & 0xffffu) != 2u) return 0u;
    uint cap = byteSize(wlTableBuf) >= 16u ? (byteSize(wlTableBuf) - 16u) / 112u : 0u;
    return min(h.y, cap);
}

WorldLightRecord wlLoadLight(uint index) {
    uint off = 16u + index * 112u;
    WorldLightRecord r;
    r.positionRange  = asfloat(wlTableBuf.Load4(off + 0u));
    r.colorIntensity = asfloat(wlTableBuf.Load4(off + 16u));
    r.directionOuter = asfloat(wlTableBuf.Load4(off + 32u));
    r.coneBias       = asfloat(wlTableBuf.Load4(off + 48u));
    r.identity       = wlTableBuf.Load4(off + 64u);
    r.halfRightArea  = asfloat(wlTableBuf.Load4(off + 80u));
    r.halfUpSides    = asfloat(wlTableBuf.Load4(off + 96u));
    return r;
}

WLNode wlLoadTopNode(uint index) {
    uint off = index * 48u;
    WLNode n;
    n.lo    = asfloat(wlGeomTopBuf.Load4(off + 0u));
    n.hi    = asfloat(wlGeomTopBuf.Load4(off + 16u));
    n.links = wlGeomTopBuf.Load4(off + 32u);
    return n;
}

WLNode wlLoadBottomNode(uint index) {
    uint off = index * 48u;
    WLNode n;
    n.lo    = asfloat(wlGeomBottomBuf.Load4(off + 0u));
    n.hi    = asfloat(wlGeomBottomBuf.Load4(off + 16u));
    n.links = wlGeomBottomBuf.Load4(off + 32u);
    return n;
}

WLTriangle wlLoadTriangle(uint index) {
    uint off = index * 48u;
    WLTriangle t;
    t.a  = asfloat(wlGeomTriBuf.Load4(off + 0u));
    t.e1 = asfloat(wlGeomTriBuf.Load4(off + 16u));
    t.e2 = asfloat(wlGeomTriBuf.Load4(off + 32u));
    return t;
}

WLInstance wlLoadInstance(uint index) {
    uint off = index * 64u;
    WLInstance inst;
    inst.inverse0 = asfloat(wlGeomInstBuf.Load4(off + 0u));
    inst.inverse1 = asfloat(wlGeomInstBuf.Load4(off + 16u));
    inst.inverse2 = asfloat(wlGeomInstBuf.Load4(off + 32u));
    inst.identity = wlGeomInstBuf.Load4(off + 48u);
    return inst;
}

row_major float4x4 wlLoadMat4(ByteAddressBuffer buf, uint byteOffset) {
    return asfloat(uint4x4(
        buf.Load4(byteOffset + 0u),
        buf.Load4(byteOffset + 16u),
        buf.Load4(byteOffset + 32u),
        buf.Load4(byteOffset + 48u)));
}

// --- Math & Predicates ---
static const float WL_PI = 3.14159265359f;
static const uint  WL_GEOMETRY_INVALID = 0xffffffffu;
static const uint  WL_GEOMETRY_NODE_STACK_MAX = 64u;
static const uint  WL_GEOMETRY_MAX_STEPS = 4096u;
static const uint  WL_SURFACE_MAGIC = 0x54414d53u; // "SMAT"
static const uint  WL_SURFACE_STRIDE = 16u;
static const uint  WL_SURFACE_EMISSIVE = 4u;
static const uint  WL_SURFACE_DOUBLE_SIDED = 16u;
static const uint  WL_MESH_SAMPLE_SIDE = 4u;
static const uint  WL_RECT_SAMPLE_SIDE = 8u;
static const uint  WL_RECT_SAMPLE_COUNT = WL_RECT_SAMPLE_SIDE * WL_RECT_SAMPLE_SIDE;

static uint2 g_wlEmitterEndpoint = uint2(0xffffffffu, 0xffffffffu);

bool wlFinite1(float v)  { return !isnan(v) && !isinf(v); }
bool wlFinite3(float3 v) { return !any(isnan(v)) && !any(isinf(v)); }

float wlDifferenceOfProducts(float a, float b, float c, float d) {
    precise float cd = c * d;
    precise float err = mad(-c, d, cd);
    precise float diff = mad(a, b, -cd);
    return diff + err;
}

float3 wlTriangleNormal(float3 a, float3 b) {
    return float3(
        wlDifferenceOfProducts(a.y, b.z, a.z, b.y),
        wlDifferenceOfProducts(a.z, b.x, a.x, b.z),
        wlDifferenceOfProducts(a.x, b.y, a.y, b.x));
}

bool wlBox(WLNode n, float3 o, float3 d, float nearT, float farT) {
    [unroll]
    for (uint k = 0u; k < 3u; ++k) {
        if (d[k] == 0.0f) {
            if (o[k] < n.lo[k] || o[k] > n.hi[k]) return false;
        } else {
            float a = (n.lo[k] - o[k]) / d[k];
            float b = (n.hi[k] - o[k]) / d[k];
            nearT = max(nearT, min(a, b));
            farT  = min(farT,  max(a, b));
            if (nearT > farT) return false;
        }
    }
    return true;
}

bool wlNodeValid(WLNode n) {
    return wlFinite3(n.lo.xyz) && wlFinite3(n.hi.xyz) && all(n.lo.xyz <= n.hi.xyz);
}

bool wlInstanceValid(WLInstance inst) {
    return wlFinite3(inst.inverse0.xyz) && wlFinite1(inst.inverse0.w) &&
           wlFinite3(inst.inverse1.xyz) && wlFinite1(inst.inverse1.w) &&
           wlFinite3(inst.inverse2.xyz) && wlFinite1(inst.inverse2.w);
}

int wlTriangleHit(WLTriangle tri, float3 o, float3 d, float nearT, float farT,
                  out float u, out float v, out float t) {
    u = 0.0f; v = 0.0f; t = 0.0f;
    if (!wlFinite3(tri.a.xyz) || !wlFinite3(tri.e1.xyz) || !wlFinite3(tri.e2.xyz)) return -1;
    float3 p = cross(d, tri.e2.xyz);
    float det = dot(tri.e1.xyz, p);
    float3 s = o - tri.a.xyz;
    float3 q = cross(s, tri.e1.xyz);
    float scale = (length(tri.e1.xyz) * length(tri.e2.xyz)) * length(d);
    if (!wlFinite1(det) || !wlFinite1(scale)) return -1;
    if (abs(det) <= 1e-12f * max(scale, 1.0f)) return 0;
    float inv = 1.0f / det;
    u = dot(s, p) * inv;
    v = dot(d, q) * inv;
    t = dot(tri.e2.xyz, q) * inv;
    if (!wlFinite1(u) || !wlFinite1(v) || !wlFinite1(t)) return -1;
    if (u < -1e-6f || v < -1e-6f || u + v > 1.0f + 1e-6f || t < nearT || t > farT) return 0;
    return 1;
}

// --- SMAT v1 Surface Evaluation (mirrors WorldSurfaceHit.glsl) ---
#ifdef WORLD_SURFACE_TABLE_REG
#include "../Nanite/WorldSurfaceMaterial.hlsli"

uint wlSurfaceGeomWordCount() { return byteSize(wlHitGeometryBuf) / 4u; }

bool wlSurfaceSnapshot() {
    return wlSurfaceGeomWordCount() >= 4u && wlHitGeometryBuf.Load(0u) == 0x53555631u;
}

bool wlEmitterExplicit(uint owner) {
    return wlSurfaceSnapshot() && owner < wlHitGeometryBuf.Load(4u) &&
           (wlHitGeometryBuf.Load((4u + 4u * owner + 3u) * 4u) & 1u) != 0u;
}

uint wlDisplayMeshOwner(uint owner) {
    if (!wlSurfaceSnapshot() || owner >= wlHitGeometryBuf.Load(4u)) return owner;
    uint parent = wlHitGeometryBuf.Load((4u + 4u * owner + 3u) * 4u) >> 1u;
    return parent != 0u ? parent - 1u : owner;
}

bool wlSurfaceUV(uint owner, uint primitive, float2 bary, out uint record, out float2 texcoord) {
    record = 0u;
    texcoord = float2(0.0f, 0.0f);
    if (!wlSurfaceSnapshot()) return true;
    uint gwords = wlSurfaceGeomWordCount();
    if (owner >= wlHitGeometryBuf.Load(4u)) return false;
    uint i = 4u + 4u * owner;
    if (i + 3u >= gwords) return false;
    uint id = wlHitGeometryBuf.Load(i * 4u);
    record = smatRecord(wlHitSurfacesBuf, id);
    if (record == 0u) return true;
    uint base = wlHitGeometryBuf.Load((i + 1u) * 4u);
    if (primitive >= wlHitGeometryBuf.Load((i + 2u) * 4u) || base == 0u) return false;
    uint uv = base + 6u * primitive;
    if (uv + 5u >= gwords) return false;
    float2 a = float2(asfloat(wlHitGeometryBuf.Load(uv * 4u)), asfloat(wlHitGeometryBuf.Load((uv + 1u) * 4u)));
    float2 b = float2(asfloat(wlHitGeometryBuf.Load((uv + 2u) * 4u)), asfloat(wlHitGeometryBuf.Load((uv + 3u) * 4u)));
    float2 c = float2(asfloat(wlHitGeometryBuf.Load((uv + 4u) * 4u)), asfloat(wlHitGeometryBuf.Load((uv + 5u) * 4u)));
    float2 scale = float2(asfloat(wlHitSurfacesBuf.Load((id * 12u + 9u) * 4u)),
                          asfloat(wlHitSurfacesBuf.Load((id * 12u + 10u) * 4u)));
    texcoord = (a * (1.0f - bary.x - bary.y) + b * bary.x + c * bary.y) * scale;
    return true;
}

bool wlSurfaceCovered(uint record, float2 uv) {
    return smatCovered(wlHitSurfacesBuf, record, uv);
}

float3 wlSurfaceEmission(uint record, float2 uv, bool frontFacing) {
    return smatEmission(wlHitSurfacesBuf, record, uv, frontFacing);
}

bool wlSurfaceHitOpaque(uint owner, uint primitive, float2 bary) {
    if (g_wlEmitterEndpoint.x != WL_GEOMETRY_INVALID) {
        if (g_wlEmitterEndpoint.y == WL_GEOMETRY_INVALID) {
            if (wlDisplayMeshOwner(owner) == g_wlEmitterEndpoint.x) return false;
        } else if (owner == g_wlEmitterEndpoint.x && primitive == g_wlEmitterEndpoint.y) {
            return false;
        }
    }
    if (!wlSurfaceSnapshot()) return true;
    uint record;
    float2 uv;
    if (!wlSurfaceUV(owner, primitive, bary, record, uv)) return true;
    return smatCovered(wlHitSurfacesBuf, record, uv);
}

uint wlMeshLightCount() {
    if (!wlSurfaceSnapshot()) return 0u;
    uint count = wlHitGeometryBuf.Load(8u);
    uint start = wlHitGeometryBuf.Load(12u);
    uint gwords = wlSurfaceGeomWordCount();
    if (start >= gwords) return 0u;
    return min(count, (gwords - start) / 16u);
}

bool wlLightOwnsEmitter(uint owner) {
    owner = wlDisplayMeshOwner(owner);
    uint n = wlAnalyticCount();
    for (uint i = 0u; i < n; ++i) {
        WorldLightRecord l = wlLoadLight(i);
        if (l.identity.y == 3u && l.coneBias.z != 0.0f && l.coneBias.w == float(owner + 1u)) return true;
    }
    return false;
}
#else
bool wlSurfaceHitOpaque(uint owner, uint primitive, float2 bary) {
    return !(owner == g_wlEmitterEndpoint.x && primitive == g_wlEmitterEndpoint.y);
}
uint wlMeshLightCount() { return 0u; }
bool wlEmitterExplicit(uint owner) { return false; }
bool wlLightOwnsEmitter(uint owner) { return false; }
#endif

int wlHitCoverage(uint owner, uint primitive, float2 bary) {
#ifdef WORLD_SURFACE_TABLE_REG
    if (!wlSurfaceSnapshot()) return 1;
    uint record;
    float2 uv;
    if (!wlSurfaceUV(owner, primitive, bary, record, uv)) return -1;
    return smatCovered(wlHitSurfacesBuf, record, uv) ? 1 : 0;
#else
    return 1;
#endif
}

// --- BVH Any-Hit & Closest-Hit Traversal (exact mirror of OpaqueSegment.glsl & GeometryFirstHit.glsl) ---
int wlEnvironmentAnyHit(float3 origin, float3 direction, float nearT, float farT) {
    uint topN  = byteSize(wlGeomTopBuf) / 48u;
    uint botN  = byteSize(wlGeomBottomBuf) / 48u;
    uint triN  = byteSize(wlGeomTriBuf) / 48u;
    uint instN = byteSize(wlGeomInstBuf) / 64u;
    if (!wlFinite3(origin) || !wlFinite3(direction) || !wlFinite1(nearT) || !wlFinite1(farT) ||
        nearT < 0.0f || farT <= nearT || dot(direction, direction) <= 0.0f ||
        topN == 0u || botN == 0u || triN == 0u || instN == 0u)
        return -1;
    bool endpoint = false;
    uint topStack[64];
    uint bottomStack[64];
    uint topSize = 1u, topVisited = 0u;
    topStack[0] = 0u;
    while (topSize != 0u) {
        if (topVisited++ >= topN) return -1;
        uint at = topStack[--topSize];
        if (at >= topN) return -1;
        WLNode node = wlLoadTopNode(at);
        if (!wlNodeValid(node)) return -1;
        if (!wlBox(node, origin, direction, nearT, farT)) continue;
        if (node.links.w == 0u) {
            if (topSize + 2u > 64u || node.links.x >= topN || node.links.y >= topN) return -1;
            topStack[topSize++] = node.links.x;
            topStack[topSize++] = node.links.y;
            continue;
        }
        if (node.links.w != 1u || node.links.z >= instN) return -1;
        WLInstance inst = wlLoadInstance(node.links.z);
        if (!wlInstanceValid(inst)) return -1;
        float inverseDet = dot(inst.inverse0.xyz, cross(inst.inverse1.xyz, inst.inverse2.xyz));
        if (!wlFinite1(inverseDet) || inverseDet == 0.0f) return -1;
        float3 localOrigin = float3(dot(inst.inverse0, float4(origin, 1.0f)),
                                    dot(inst.inverse1, float4(origin, 1.0f)),
                                    dot(inst.inverse2, float4(origin, 1.0f)));
        float3 localDirection = float3(dot(inst.inverse0.xyz, direction),
                                       dot(inst.inverse1.xyz, direction),
                                       dot(inst.inverse2.xyz, direction));
        float dirSq = dot(localDirection, localDirection);
        if (!wlFinite3(localOrigin) || !wlFinite3(localDirection) || !wlFinite1(dirSq) || dirSq <= 0.0f)
            return -1;
        uint bottomSize = 1u, bottomVisited = 0u;
        bottomStack[0] = inst.identity.x;
        while (bottomSize != 0u) {
            if (bottomVisited++ >= botN) return -1;
            uint bat = bottomStack[--bottomSize];
            if (bat >= botN) return -1;
            WLNode bottom = wlLoadBottomNode(bat);
            if (!wlNodeValid(bottom)) return -1;
            if (!wlBox(bottom, localOrigin, localDirection, nearT, farT)) continue;
            if (bottom.links.w == 0u) {
                if (bottomSize + 2u > 64u || bottom.links.x >= botN || bottom.links.y >= botN) return -1;
                bottomStack[bottomSize++] = bottom.links.x;
                bottomStack[bottomSize++] = bottom.links.y;
                continue;
            }
            if (bottom.links.z > triN || bottom.links.w > triN - bottom.links.z) return -1;
            for (uint i = 0u; i < bottom.links.w; ++i) {
                WLTriangle tri = wlLoadTriangle(bottom.links.z + i);
                float u, v, t;
                int inter = wlTriangleHit(tri, localOrigin, localDirection, nearT, farT, u, v, t);
                if (inter < 0) return -1;
                if (inter == 0) continue;
                uint prim = asuint(tri.a.w);
                int cov = wlHitCoverage(inst.identity.y, prim, float2(u, v));
                if (cov < 0) return -1;
                if (cov == 0) continue;
                if (t >= farT - 2e-5f && t > nearT + 2e-5f && g_wlEmitterEndpoint.x != WL_GEOMETRY_INVALID) {
                    if (g_wlEmitterEndpoint.y == WL_GEOMETRY_INVALID) {
#ifdef WORLD_SURFACE_TABLE_REG
                        if (wlDisplayMeshOwner(inst.identity.y) == g_wlEmitterEndpoint.x) continue;
#else
                        if (inst.identity.y == g_wlEmitterEndpoint.x) continue;
#endif
                    } else if (g_wlEmitterEndpoint.x == inst.identity.y && g_wlEmitterEndpoint.y == prim) {
                        continue;
                    }
                }
                if (t <= nearT + 2e-5f || t >= farT - 2e-5f) { endpoint = true; continue; }
                return 1;
            }
        }
    }
    return endpoint ? -1 : 0;
}

#ifndef PRIMAL_GI_COHERENT_BVH
#define PRIMAL_GI_COHERENT_BVH 1
#endif

bool wlClosestBox(WLNode n, float3 o, float3 d, float nearT, float farT) {
#if PRIMAL_GI_COHERENT_BVH
    // Both world and instance rays have already passed the finite check.
    if (all(d != 0.0f)) {
        float3 a = (n.lo.xyz - o) / d;
        float3 b = (n.hi.xyz - o) / d;
        float3 t0 = min(a, b), t1 = max(a, b);
        return max(max(max(nearT, t0.x), t0.y), t0.z) <= min(min(min(farT, t1.x), t1.y), t1.z);
    }
#endif
    return wlBox(n, o, d, nearT, farT);
}

int wlGeometryFirstHit(float3 origin, float3 direction, float nearT, float farT, out WLHit outHit) {
    outHit.hit = false;
    outHit.front = true;
    outHit.t = farT;
    outHit.owner = WL_GEOMETRY_INVALID;
    outHit.primitive = WL_GEOMETRY_INVALID;
    outHit.bary = float2(0.0f, 0.0f);
    outHit.normal = float3(0.0f, 0.0f, 0.0f);
    uint topN  = byteSize(wlGeomTopBuf) / 48u;
    uint botN  = byteSize(wlGeomBottomBuf) / 48u;
    uint triN  = byteSize(wlGeomTriBuf) / 48u;
    uint instN = byteSize(wlGeomInstBuf) / 64u;
    if (topN == 0u || botN == 0u || triN == 0u || instN == 0u ||
        !wlFinite3(origin) || !wlFinite3(direction) || !wlFinite1(nearT) || !wlFinite1(farT) ||
        nearT < 0.0f || farT < nearT || dot(direction, direction) == 0.0f)
        return -1;
    float bestT = farT;
    bool found = false;
    uint ts[64], bs[64];
    uint tp = 1u, topVisited = 0u;
    uint bp = 0u, bottomVisited = 0u;
    ts[0] = 0u;
    WLInstance inst = (WLInstance)0;
    float3 localO = float3(0.0f, 0.0f, 0.0f), localD = localO;
    float instDet = 0.0f;
    // Leave the pending TLAS stack intact while advancing a BLAS. With
    // stepping disabled, the inner loop drains each instance as before.
    while (tp != 0u || bp != 0u) {
        if (bp == 0u) {
            if (topVisited++ >= topN) return -1;
            uint at = ts[--tp];
            if (at >= topN) return -1;
            WLNode n = wlLoadTopNode(at);
            if (!wlNodeValid(n)) return -1;
            if (!wlClosestBox(n, origin, direction, nearT, bestT)) continue;
            if (n.links.w == 0u) {
                if (tp + 2u > 64u || n.links.x >= topN || n.links.y >= topN) return -1;
                ts[tp++] = n.links.x;
                ts[tp++] = n.links.y;
                continue;
            }
            if (n.links.z >= instN) return -1;
            inst = wlLoadInstance(n.links.z);
            if (!wlInstanceValid(inst)) return -1;
            localO = float3(dot(inst.inverse0, float4(origin, 1.0f)),
                            dot(inst.inverse1, float4(origin, 1.0f)),
                            dot(inst.inverse2, float4(origin, 1.0f)));
            localD = float3(dot(inst.inverse0.xyz, direction),
                            dot(inst.inverse1.xyz, direction),
                            dot(inst.inverse2.xyz, direction));
            if (!wlFinite3(localO) || !wlFinite3(localD)) return -1;
            instDet = dot(inst.inverse0.xyz, cross(inst.inverse1.xyz, inst.inverse2.xyz));
            bottomVisited = 0u;
            bs[bp++] = inst.identity.x;
            if (PRIMAL_GI_COHERENT_BVH != 0) continue;
        }
        do {
            if (bottomVisited++ >= botN) return -1;
            uint bat = bs[--bp];
            if (bat >= botN) return -1;
            WLNode b = wlLoadBottomNode(bat);
            if (!wlNodeValid(b)) return -1;
            if (!wlClosestBox(b, localO, localD, nearT, bestT)) continue;
            if (b.links.w == 0u) {
                if (bp + 2u > 64u || b.links.x >= botN || b.links.y >= botN) return -1;
                bs[bp++] = b.links.x;
                bs[bp++] = b.links.y;
                continue;
            }
            if (b.links.z > triN || b.links.w > triN - b.links.z) return -1;
            for (uint i = 0u; i < b.links.w; ++i) {
                WLTriangle tri = wlLoadTriangle(b.links.z + i);
                float3 p = cross(localD, tri.e2.xyz);
                float det = dot(tri.e1.xyz, p);
                if (det == 0.0f) continue;
                float3 v = localO - tri.a.xyz;
                float u = dot(v, p) / det;
                if (u < 0.0f || u > 1.0f) continue;
                float3 q = cross(v, tri.e1.xyz);
                float bary = dot(localD, q) / det;
                if (bary < 0.0f || u + bary > 1.0f) continue;
                float3 normal = wlTriangleNormal(tri.e1.xyz, tri.e2.xyz);
                float planeDet = dot(localD, normal);
                if (planeDet == 0.0f) return -1;
                float t = dot(tri.a.xyz - localO, normal) / planeDet;
                if (!wlFinite1(t) || !wlFinite1(u) || !wlFinite1(bary)) return -1;
                if (t < nearT || t > bestT) continue;
                uint prim = asuint(tri.a.w);
                int cov = wlHitCoverage(inst.identity.y, prim, float2(u, bary));
                if (cov < 0) return -1;
                if (cov == 0) continue;
                float3 worldN = float3(
                    dot(float3(inst.inverse0.x, inst.inverse1.x, inst.inverse2.x), normal),
                    dot(float3(inst.inverse0.y, inst.inverse1.y, inst.inverse2.y), normal),
                    dot(float3(inst.inverse0.z, inst.inverse1.z, inst.inverse2.z), normal));
                if (instDet < 0.0f) worldN = -worldN;
                float nLen = length(worldN);
                if (nLen > 1e-12f && wlFinite1(nLen)) worldN /= nLen;
                else worldN = float3(0.0f, 1.0f, 0.0f);
                bestT = t;
                found = true;
                outHit.hit = true;
                outHit.front = (instDet < 0.0f) ? (planeDet > 0.0f) : (planeDet < 0.0f);
                outHit.t = t;
                outHit.owner = inst.identity.y;
                outHit.primitive = prim;
                outHit.bary = float2(u, bary);
                outHit.normal = worldN;
            }
        } while (PRIMAL_GI_COHERENT_BVH == 0 && bp != 0u);
    }
    return found ? 1 : 0;
}

// --- Analytic Light Visibility (mirrors AnalyticLightVisibility.glsl) ---
bool wlSceneAvailable(bool geometryReady) {
    return geometryReady && byteSize(wlGeomTopBuf) >= 48u && byteSize(wlGeomBottomBuf) >= 48u &&
           byteSize(wlGeomTriBuf) >= 48u && byteSize(wlGeomInstBuf) >= 64u;
}

bool wlRayOrigin(float3 position, float3 geometricNormal, float receiverBias,
                 out float3 unitNormal, out float3 origin) {
    unitNormal = float3(0.0f, 0.0f, 0.0f);
    origin = float3(0.0f, 0.0f, 0.0f);
    float nLen = length(geometricNormal);
    if (!wlFinite3(position) || !wlFinite1(nLen) || nLen <= 0.0f ||
        !wlFinite1(receiverBias) || receiverBias < 0.0f) return false;
    unitNormal = geometricNormal / nLen;
    origin = position + unitNormal * receiverBias;
    return wlFinite3(origin);
}

int wlSegmentVisibility(float3 origin, float3 direction, float farT) {
    if (!wlFinite1(farT) || farT <= 0.0f) return -1;
    float metresPerT = max(farT * (1.0f / 2048.0f), 1.0f);
    int hit = wlEnvironmentAnyHit(origin, direction * metresPerT, 0.0f, farT / metresPerT + 1e-5f);
    return hit < 0 ? -1 : 1 - hit;
}

int wlAnalyticLocalVisibility(float3 position, float3 geometricNormal, float3 lightPosition,
                              float receiverBias, bool geometryReady) {
    float3 normal, origin;
    if (!wlSceneAvailable(geometryReady) || !wlFinite3(lightPosition) ||
        !wlRayOrigin(position, geometricNormal, receiverBias, normal, origin)) return -1;
    if (all(lightPosition == position)) return -1;
    if (dot(normal, lightPosition - position) <= 0.0f) return 0;
    float3 segment = lightPosition - origin;
    float distanceToLight = length(segment);
    if (!wlFinite1(distanceToLight) || distanceToLight <= 0.0f || dot(segment, normal) <= 0.0f) return -1;
    return wlSegmentVisibility(origin, segment / distanceToLight, distanceToLight);
}

int wlAnalyticDirectionalVisibility(float3 position, float3 geometricNormal, float3 towardLight,
                                    float receiverBias, bool geometryReady) {
    float3 normal, origin;
    float dirLen = length(towardLight);
    if (!wlSceneAvailable(geometryReady) || !wlFinite1(dirLen) || dirLen <= 0.0f ||
        !wlRayOrigin(position, geometricNormal, receiverBias, normal, origin)) return -1;
    float3 direction = towardLight / dirLen;
    if (dot(normal, direction) <= 0.0f) return 0;
    WLNode root = wlLoadTopNode(0u);
    if (!wlNodeValid(root)) return -1;
    float radius = length(max(abs(root.lo.xyz - origin), abs(root.hi.xyz - origin)));
    float farT = radius + max(0.001f, radius * 1e-5f);
    if (!wlFinite1(farT)) return -1;
    return wlSegmentVisibility(origin, direction, farT);
}

// --- WorldSunBounds & WorldShadowAtlas (mirrors WorldSunBounds.glsl & WorldShadowAtlas.glsl) ---
#ifdef WORLD_CSM_REG
uint wlSunBoundsVec4s() {
    uint sz = byteSize(wlSunBuf);
    return sz > 272u ? (sz - 272u) / 16u : 0u;
}

float4 wlLoadSunBound(uint idx) {
    return asfloat(wlSunBuf.Load4(272u + idx * 16u));
}

bool wlSunOwner(uint index, WorldLightRecord light) {
    if (byteSize(wlSunBuf) < 272u) return false;
    uint4 owner = wlSunBuf.Load4(0u);
    return owner.w == 0x43534d31u && owner.x == index && owner.y == light.identity.x;
}

int wlSunOriginalTriangle(float3 origin, float3 scaled, float farT, uint id) {
    uint vec4s = wlSunBoundsVec4s();
    uint ids = asuint(wlLoadSunBound(2u).w);
    if (ids == 0u || ids >= vec4s || id / 2u >= vec4s - ids) return -1;
    uint4 pair = asuint(wlLoadSunBound(ids + id / 2u));
    uint2 entry = (id & 1u) == 0u ? pair.xy : pair.zw;
    if (entry.x >= byteSize(wlGeomInstBuf) / 64u || entry.y >= byteSize(wlGeomTriBuf) / 48u) return -1;
    WLInstance inst = wlLoadInstance(entry.x);
    if (!wlInstanceValid(inst)) return -1;
    WLTriangle tri = wlLoadTriangle(entry.y);
    float3 o = float3(dot(inst.inverse0, float4(origin, 1.0f)),
                      dot(inst.inverse1, float4(origin, 1.0f)),
                      dot(inst.inverse2, float4(origin, 1.0f)));
    float3 d = float3(dot(inst.inverse0.xyz, scaled),
                      dot(inst.inverse1.xyz, scaled),
                      dot(inst.inverse2.xyz, scaled));
    float u, v, t;
    int inter = wlTriangleHit(tri, o, d, 0.0f, farT, u, v, t);
    if (inter < 0) return -1;
    if (inter == 0) return 1;
    return t <= 2e-5f || t >= farT - 2e-5f ? -1 : 0;
}

int wlSunBoundVisibility(float3 receiver, float3 towardLight) {
    uint vec4s = wlSunBoundsVec4s();
    if (vec4s < 5u) return -1;
    float4 b0 = wlLoadSunBound(0u), b1 = wlLoadSunBound(1u), b2 = wlLoadSunBound(2u),
           grid = wlLoadSunBound(3u), b4 = wlLoadSunBound(4u);
    // BuildWorldSunBounds and WorldSunBounds.glsl share five header records,
    // two corner-depth vectors per cell, then an optional candidate table.
    // Validate before float-to-uint conversion or any variable-length load.
    if (!all(grid.xy > 0.0f) || !wlFinite3(grid.xyz) || !wlFinite1(grid.w) ||
        grid.w <= 0.0f || grid.z < 1.0f || grid.z > 256.0f || grid.z != floor(grid.z))
        return -1;
    uint side = uint(grid.z);
    uint cells = side * side;
    uint rangeStart = 5u + 2u * cells;
    if (vec4s < rangeStart) return -1;

    float3 p = receiver - b4.xyz;
    float2 q = (float2(dot(p, b0.xyz), dot(p, b1.xyz)) - float2(b0.w, b1.w)) / grid.xy;
    float z = dot(p, b2.xyz);
    if (!wlFinite1(z) || any(isnan(q)) || any(isinf(q)) || any(q < 0.0f) || any(q >= grid.z))
        return -1;
    uint cell = uint(floor(q.x)) + side * uint(floor(q.y));
    uint first = 5u + 2u * cell;
    float2 f = frac(q);
    float4 weights = float4((1.0f-f.x)*(1.0f-f.y), f.x*(1.0f-f.y), (1.0f-f.x)*f.y, f.x*f.y);
    if (z > dot(wlLoadSunBound(first), weights) + grid.w) return 1;
    if (z < dot(wlLoadSunBound(first + 1u), weights) - grid.w) return 0;

    // A grid-only build is valid. Inconclusive receivers use the full scene
    // traversal. Never truncate a dense cell or use a depth as a loop count.
    uint triStart = rangeStart + cells;
    uint indexStart = asuint(b4.w);
    uint ids = asuint(b2.w);
    if (indexStart < triStart || indexStart > ids || ids > vec4s ||
        (indexStart - triStart) % 3u != 0u) return -1;
    uint triangleCount = (indexStart - triStart) / 3u;
    if ((triangleCount + 1u) / 2u > vec4s - ids) return -1;
    float4 range = wlLoadSunBound(rangeStart + cell);
    uint firstIndex = asuint(range.x);
    // Offsets are packed as raw bits; the count is an ordinary float.
    if (range.x < 0.0f || !wlFinite1(range.y) || range.y < 0.0f ||
        range.y > 128.0f || range.y != floor(range.y)) return -1;
    uint count = uint(range.y);
    uint indexCapacity = (ids - indexStart) * 4u;
    if (firstIndex > indexCapacity || count > indexCapacity - firstIndex) return -1;

    if (byteSize(wlGeomTopBuf) < 48u) return -1;
    WLNode root = wlLoadTopNode(0u);
    if (!wlNodeValid(root)) return -1;
    float radius = length(max(abs(root.lo.xyz - receiver), abs(root.hi.xyz - receiver)));
    float farT = radius + max(0.001f, radius * 1e-5f);
    float dirLen = length(towardLight);
    if (!wlFinite1(farT) || !wlFinite1(dirLen) || dirLen <= 0.0f) return -1;
    float metresPerT = max(1.0f, farT / 32.0f);
    float3 scaled = (towardLight / dirLen) * metresPerT;
    float segmentEnd = farT / metresPerT + 1e-5f;
    float uvError = grid.w / min(grid.x, grid.y);
    bool uncertain = false;
    [loop]
    for (uint i = 0u; i < count; ++i) {
        uint offset = firstIndex + i;
        uint4 idxVec = asuint(wlLoadSunBound(indexStart + offset / 4u));
        uint id = idxVec[offset % 4u];
        if (id >= triangleCount) return -1;
        uint t = triStart + 3u * id;
        float4 a = wlLoadSunBound(t);
        if (a.w + grid.w < z) break;
        float4 e1 = wlLoadSunBound(t + 1u), e2 = wlLoadSunBound(t + 2u);
        float2 d = q - a.xy, bc = e2.xy - e1.xy;
        float edge2 = max(dot(e1.xy, e1.xy), max(dot(e2.xy, e2.xy), dot(bc, bc)));
        if (e2.w <= max(1e-12f, edge2 * 0.001f)) {
            int actual = wlSunOriginalTriangle(receiver, scaled, segmentEnd, id);
            if (actual == 0) return 0;
            uncertain = uncertain || actual < 0;
            continue;
        }
        float zHit = a.z + dot(d, float2(e1.z, e2.z));
        float slack = e1.w + grid.w;
        if (e2.w > 1e-12f && zHit + slack < z) continue;
        float2 fromB = d - e1.xy;
        float3 sides = float3(e1.x * d.y - e1.y * d.x, d.x * e2.y - d.y * e2.x,
                              bc.x * fromB.y - bc.y * fromB.x);
        float3 l1 = float3(abs(e1.x) + abs(e1.y), abs(e2.x) + abs(e2.y), abs(bc.x) + abs(bc.y));
        float rounding = 16.0f * 1.1920929e-7f * (max(length(d), length(fromB)) + sqrt(edge2) + 1.0f);
        float3 errors = (uvError + rounding) * l1;
        if (any(sides < -errors)) continue;
        if (e2.w > 1e-12f && all(sides > errors) && zHit - slack > z) return 0;
        int actual = wlSunOriginalTriangle(receiver, scaled, segmentEnd, id);
        if (actual == 0) return 0;
        uncertain = uncertain || actual < 0;
    }
    return uncertain ? -1 : 1;
}

#ifdef WORLD_SUN_DEPTH0_REG
int wlSunBlocker(Texture2D<float4> depthMap, float3 ndc) {
    uint w, h;
    depthMap.GetDimensions(w, h);
    int2 size = int2(int(w), int(h));
    float2 uv = ndc.xy * float2(0.5f, -0.5f) + 0.5f;
    int2 pixel = int2(floor(uv * float2(size)));
    if (ndc.z <= 0.0f || ndc.z >= 1.0f || any(pixel < int2(2, 2)) || any(pixel >= size - int2(2, 2)))
        return -1;
    float furthest = 0.0f;
    [unroll]
    for (int y = -1; y <= 1; ++y) {
        [unroll]
        for (int x = -1; x <= 1; ++x) {
            furthest = max(furthest, depthMap.Load(int3(pixel + int2(x, y), 0)).r);
        }
    }
    return ndc.z > furthest + 1e-5f ? 0 : -1;
}

int wlSunVisibility(uint index, WorldLightRecord light, float3 world, float3 normal) {
    if (!wlSunOwner(index, light)) return -1;
    float3 receiver = world + normalize(normal) * light.coneBias.y;
    int bound = wlSunBoundVisibility(receiver, -normalize(light.directionOuter.xyz));
    if (bound >= 0) return bound;
    if (wlSunBoundsVec4s() >= 5u) return -1;
    for (uint c = 0u; c < 4u; ++c) {
        row_major float4x4 vp = wlLoadMat4(wlSunBuf, 16u + c * 64u);
        float4 clip = mul(float4(receiver, 1.0f), vp);
        if (!(clip.w > 0.0f)) continue;
        float3 ndc = clip.xyz / clip.w;
        int v = -1;
        if (c == 0u)      v = wlSunBlocker(wlSunDepth0, ndc);
        else if (c == 1u) v = wlSunBlocker(wlSunDepth1, ndc);
        else if (c == 2u) v = wlSunBlocker(wlSunDepth2, ndc);
        else              v = wlSunBlocker(wlSunDepth3, ndc);
        if (v == 0) return 0;
    }
    return -1;
}
#endif
#endif

#ifdef WORLD_ATLAS_VIEWS_REG
int wlAtlasVisibility(uint index, WorldLightRecord light, float3 world, float3 normal) {
    float3 receiver = world + normalize(normal) * light.coneBias.y;
    uint count = min(wlTableHeader().w, byteSize(wlShadowViewsBuf) / 80u);
    for (uint i = 0u; i < count; ++i) {
        uint off = i * 80u;
        uint4 owner = wlShadowViewsBuf.Load4(off + 64u);
        if (owner.x != index || owner.y != light.identity.x || owner.w != light.identity.y) continue;
        row_major float4x4 vp = wlLoadMat4(wlShadowViewsBuf, off);
        float4 clip = mul(float4(receiver, 1.0f), vp);
        if (!(clip.w > 0.0f)) continue;
        float3 ndc = clip.xyz / clip.w;
        float2 uv = ndc.xy * float2(0.5f, -0.5f) + 0.5f;
        const int side = 256;
        if (ndc.z <= 0.0f || ndc.z >= 1.0f || any(uv < float2(2.0f / float(side), 2.0f / float(side))) ||
            any(uv >= float2(1.0f - 2.0f / float(side), 1.0f - 2.0f / float(side)))) continue;
        int2 texel = int2(int(i % 4u), int(i / 4u)) * side + int2(uv * float(side));
        float hi = 0.0f;
        [unroll]
        for (int y = -1; y <= 1; ++y) {
            [unroll]
            for (int x = -1; x <= 1; ++x) {
                hi = max(hi, wlShadowDepthTex.Load(int3(texel + int2(x, y), 0)).r);
            }
        }
        if (ndc.z > hi + 1e-6f) return 0;
        return -1;
    }
    return -1;
}
#endif

// --- Candidate Grid (mirrors WorldLightGrid.glsl) ---
// Consume increasing ordinals. WLG2 merges the global and local lists in
// snapshot order, then appends mesh emitters just like the full traversal.
uint wlCandidateIndex(inout WorldLightCandidates list, uint ordinal) {
#ifdef WORLD_GRID_REG
    if (list.first == 0u) return ordinal;
    if (ordinal >= list.analytic) return wlAnalyticCount() + ordinal - list.analytic;
    if (list.globalEnd == 0u) return wlGridBuf.Load((list.first + ordinal) * 4u);
    if (list.globalFirst < list.globalEnd &&
        (list.first == list.localEnd || wlGridBuf.Load(list.globalFirst * 4u) < wlGridBuf.Load(list.first * 4u)))
        return wlGridBuf.Load((list.globalFirst++) * 4u);
    return wlGridBuf.Load((list.first++) * 4u);
#else
    return ordinal;
#endif
}

#ifdef WORLD_GRID_REG
// WLA2 rejection mask shared with the Vulkan and Metal probes.
static const uint wlGridHeader = 1u, wlGridLength = 2u, wlGridGeneration = 4u, wlGridLayout = 8u;
static const uint wlGridSlot = 16u, wlGridIndex = 32u, wlGridPrecision = 64u;
static const uint wlGridOverflow = 128u, wlGridOutside = 256u;

WorldLightCandidates wlGridFallback(WorldLightCandidates allLights, uint reason) {
    allLights.reason = reason;
    return allLights;
}

WorldLightCandidates wlGrid2Candidates(float3 p, WorldLightCandidates allLights, uint words) {
    const uint levels = 4u, cells = 4096u, header = 52u;
    uint analytic = allLights.analytic;
    // The main SRV includes WLM2 beyond the authored records. Read generations
    // as raw integers so every bit survives shader float optimizations.
    uint meta = 16u + analytic * 112u;
    if (byteSize(wlTableBuf) != meta + 112u || wlTableHeader().y != analytic)
        return wlGridFallback(allLights, wlGridHeader);
    uint4 identity = wlTableBuf.Load4(meta + 64u);
    if (words < header || words != identity.z || wlGridBuf.Load(8u) != words)
        return wlGridFallback(allLights, wlGridLength);
    if (identity.x != 0x574c4d32u || identity.y != 1u || identity.w != analytic ||
        wlGridBuf.Load(0u) != 0x574c4732u || wlGridBuf.Load(4u) != identity.y ||
        wlGridBuf.Load(12u) != analytic || wlGridBuf.Load(16u) != levels || wlGridBuf.Load(20u) != 16u)
        return wlGridFallback(allLights, wlGridHeader);
    if (any(wlGridBuf.Load4(40u) != wlTableBuf.Load4(meta)) ||
        any(wlGridBuf.Load2(56u) != wlTableBuf.Load2(meta + 16u)))
        return wlGridFallback(allLights, wlGridGeneration);

    uint cap = wlGridBuf.Load(24u), globals = wlGridBuf.Load(28u), globalCount = wlGridBuf.Load(32u);
    if (cap == 0u || cap > 256u) return wlGridFallback(allLights, wlGridLayout);
    uint layerWords = cells * (2u + cap);
    float width = asfloat(wlGridBuf.Load(36u));
    if (globals != header + levels * layerWords || globals > words || globalCount != words - globals ||
        globalCount > analytic || !(width > 0.0f) || !isfinite(width))
        return wlGridFallback(allLights, wlGridLayout);

    for (uint level = 0u; level < levels; ++level, width *= 2.0f) {
        uint d = (16u + 9u * level) * 4u;
        int3 origin = asint(wlGridBuf.Load3(d));
        float3 metres = asfloat(wlGridBuf.Load3(d + 12u));
        float inv = asfloat(wlGridBuf.Load(d + 24u));
        uint dir = wlGridBuf.Load(d + 28u), slots = wlGridBuf.Load(d + 32u);
        if (dir != header + level * layerWords || slots != dir + 2u * cells ||
            any(origin > 2147483631) || any(metres != float3(origin) * width) ||
            !(inv > 0.0f) || inv != 1.0f / width)
            return wlGridFallback(allLights, wlGridLayout);
        float3 q = p * inv;
        if (!all(isfinite(q)) || any(abs(q) >= 8388608.0f))
            return wlGridFallback(allLights, wlGridPrecision);
        int3 c = int3(floor(q));
        if (any(c < origin) || any(c >= origin + 16)) continue;

        allLights.level = level + 1u;
        uint3 ring = uint3(c) & 15u;
        uint slot = ring.x | (ring.y << 4u) | (ring.z << 8u);
        uint tag = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u;
        uint2 cell = wlGridBuf.Load2((dir + 2u * slot) * 4u);
        if (cell.y != tag) return wlGridFallback(allLights, wlGridSlot);
        if (cell.x == 0xffffffffu) return wlGridFallback(allLights, wlGridOverflow);
        if (cell.x > cap || cell.x > analytic - globalCount) return wlGridFallback(allLights, wlGridSlot);

        uint first = slots + slot * cap;
        uint n = cell.x + globalCount;
        WorldLightCandidates list = {first, n, n + (allLights.count - analytic),
                                     first + cell.x, globals, globalCount ? words : 0u, 0u, level + 1u};
        // Validate the complete merge before any consumer accumulates light.
        WorldLightCandidates check = list;
        uint previous = 0u;
        for (uint i = 0u; i < n; ++i) {
            uint index = wlCandidateIndex(check, i);
            if (index >= analytic || (i != 0u && index <= previous))
                return wlGridFallback(allLights, wlGridIndex);
            previous = index;
        }
        return list;
    }
    return wlGridFallback(allLights, wlGridOutside);
}
#endif

WorldLightCandidates wlLightCandidates(float3 p) {
    uint analytic = wlAnalyticCount();
    uint total = analytic + wlMeshLightCount();
    WorldLightCandidates allLights = { 0u, analytic, total, 0u, 0u, 0u, 0u, 0u };
#ifdef WORLD_GRID_REG
    uint words = byteSize(wlGridBuf) / 4u;
    if (byteSize(wlTableBuf) == 16u + (analytic + 1u) * 112u ||
        (words > 0u && wlGridBuf.Load(0u) == 0x574c4732u))
        return wlGrid2Candidates(p, allLights, words);
    if (words < 20u || wlGridBuf.Load(0u) != 0x574c4731u || wlGridBuf.Load(12u) != analytic)
        return allLights;
    uint side = wlGridBuf.Load(4u);
    if (side == 0u || 20u + 2u * side * side * side > words) return allLights;
    float3 origin = asfloat(wlGridBuf.Load3(16u));
    float3 inv = asfloat(wlGridBuf.Load3(32u));
    float3 q = floor((p - origin) * inv);
    if (!all(isfinite(q)) || any(q < 0.0f) || any(q >= float(side)))
        return wlGridFallback(allLights, wlGridOutside);
    uint3 cell = uint3(q);
    uint at = 20u + 2u * (cell.x + side * (cell.y + side * cell.z));
    if (at + 1u >= words) return wlGridFallback(allLights, wlGridLength);
    uint first = wlGridBuf.Load(at * 4u);
    uint count = wlGridBuf.Load((at + 1u) * 4u);
    if (count == 0xffffffffu) return wlGridFallback(allLights, wlGridOverflow);
    if (first > words || count > words - first) return wlGridFallback(allLights, wlGridLength);
    WorldLightCandidates res = { first, count, count + total - analytic, 0u, 0u, 0u, 0u, 0u };
    return res;
#else
    return allLights;
#endif
}

// --- Mesh & Analytic Light Evaluation ---
#ifdef WORLD_SURFACE_TABLE_REG
float3 wlEmitterVec(uint baseWord) {
    return float3(
        asfloat(wlHitGeometryBuf.Load(baseWord * 4u)),
        asfloat(wlHitGeometryBuf.Load((baseWord + 1u) * 4u)),
        asfloat(wlHitGeometryBuf.Load((baseWord + 2u) * 4u)));
}

bool wlMeshLightSample(uint idx, uint sampleIndex, float3 world, float3 normal,
                       out float3 L, out float3 incoming) {
    L = float3(0.0f, 0.0f, 0.0f);
    incoming = float3(0.0f, 0.0f, 0.0f);
    uint start = wlHitGeometryBuf.Load(12u) + idx * 16u;
    if (start + 15u >= wlSurfaceGeomWordCount()) return false;
    uint owner = wlHitGeometryBuf.Load(start * 4u);
    uint primitive = wlHitGeometryBuf.Load((start + 1u) * 4u);
    if (wlLightOwnsEmitter(owner)) return false;
    float area = asfloat(wlHitGeometryBuf.Load((start + 3u) * 4u));
    float2 xi = (float2(float(sampleIndex % WL_MESH_SAMPLE_SIDE), float(sampleIndex / WL_MESH_SAMPLE_SIDE)) + 0.5f) /
                float(WL_MESH_SAMPLE_SIDE);
    float root = sqrt(xi.x);
    float2 bary = float2(1.0f - root, root * xi.y);
    float3 a  = wlEmitterVec(start + 4u);
    float3 e1 = wlEmitterVec(start + 8u);
    float3 e2 = wlEmitterVec(start + 12u);
    float3 target = a + e1 * bary.x + e2 * bary.y;
    float3 delta = target - world;
    float d2 = dot(delta, delta);
    if (!(d2 > 1e-8f) || area <= 0.0f) return false;
    L = delta * rsqrt(d2);
    if (dot(normal, L) <= 0.0f) return false;
    float emitCos = dot(cross(e1, e2), -L) / (2.0f * area);
    uint record;
    float2 uv;
    if (!wlSurfaceUV(owner, primitive, bary, record, uv) || record == 0u ||
        !wlSurfaceCovered(record, uv)) return false;
    incoming = wlSurfaceEmission(record, uv, emitCos > 0.0f) *
               (abs(emitCos) * area / (d2 * float(WL_MESH_SAMPLE_SIDE * WL_MESH_SAMPLE_SIDE)));
    if (!any(incoming > float3(0.0f, 0.0f, 0.0f))) return false;
    g_wlEmitterEndpoint = uint2(owner, primitive);
    int visible = wlAnalyticLocalVisibility(world, normal, target, 0.0002f, wlTableHeader().z == 1u);
    g_wlEmitterEndpoint = uint2(0xffffffffu, 0xffffffffu);
    return visible == 1;
}
#endif

uint wlLightSampleCount(uint index) {
    if (index >= wlAnalyticCount()) return WL_MESH_SAMPLE_SIDE * WL_MESH_SAMPLE_SIDE;
    return wlLoadLight(index).identity.y == 3u ? WL_RECT_SAMPLE_COUNT : 1u;
}

bool wlSampleLight(uint index, uint sampleIndex, float3 world, float3 normal,
                   out float3 L, out float3 incoming) {
    L = float3(0.0f, 0.0f, 0.0f);
    incoming = float3(0.0f, 0.0f, 0.0f);
    if (index >= wlAnalyticCount()) {
#ifdef WORLD_SURFACE_TABLE_REG
        return wlMeshLightSample(index - wlAnalyticCount(), sampleIndex, world, normal, L, incoming);
#else
        return false;
#endif
    }
    WorldLightRecord light = wlLoadLight(index);
    uint type = light.identity.y;
    float attenuation = 1.0f;
    float3 source = light.positionRange.xyz;
    if (type == 3u) {
        float2 cell = float2(float(sampleIndex % WL_RECT_SAMPLE_SIDE), float(sampleIndex / WL_RECT_SAMPLE_SIDE));
        float2 uv = (cell + 0.5f) * (2.0f / float(WL_RECT_SAMPLE_SIDE)) - 1.0f;
        source += uv.x * light.halfRightArea.xyz + uv.y * light.halfUpSides.xyz;
    }
    if (type == 0u) {
        if (dot(light.directionOuter.xyz, light.directionOuter.xyz) < 1e-12f) return false;
        L = -normalize(light.directionOuter.xyz);
    } else {
        float3 delta = source - world;
        float d2 = dot(delta, delta);
        float radius = light.positionRange.w;
        if (d2 <= 1e-12f || (radius > 0.0f && d2 >= radius * radius)) return false;
        L = delta * rsqrt(d2);
        if (light.identity.w != 0u) {
            attenuation = 1.0f / max(d2, 1e-4f);
            if (radius > 0.0f) attenuation *= 1.0f - smoothstep(0.8f, 1.0f, sqrt(d2) / radius);
        } else {
            if (radius <= 0.0f) return false;
            attenuation = 1.0f - d2 / (radius * radius);
        }
        if (type == 3u) {
            float emitCos = dot(normalize(light.directionOuter.xyz), -L);
            emitCos = light.halfUpSides.w > 0.5f ? abs(emitCos) : max(emitCos, 0.0f);
            attenuation *= emitCos * light.halfRightArea.w / float(WL_RECT_SAMPLE_COUNT);
        }
        if (type == 2u) {
            if (dot(light.directionOuter.xyz, light.directionOuter.xyz) < 1e-12f) return false;
            float cosine = dot(normalize(light.directionOuter.xyz), -L);
            float inner = light.coneBias.x;
            float outer = light.directionOuter.w;
            attenuation *= (inner == outer) ? step(outer, cosine) : smoothstep(outer, inner, cosine);
        }
    }
    if (attenuation <= 0.0f || dot(normal, L) <= 0.0f || light.colorIntensity.w <= 0.0f) return false;
    if (light.identity.z != 0u) {
        bool ready = wlTableHeader().z == 1u;
        int visible = -1;
#ifdef WORLD_ATLAS_VIEWS_REG
        if (type != 0u && type != 3u) visible = wlAtlasVisibility(index, light, world, normal);
#endif
#if defined(WORLD_CSM_REG) && defined(WORLD_SUN_DEPTH0_REG)
        if (type == 0u && visible < 0) visible = wlSunVisibility(index, light, world, normal);
#elif defined(WORLD_CSM_REG)
        if (type == 0u && visible < 0 && wlSunOwner(index, light)) {
            visible = wlSunBoundVisibility(world + normalize(normal) * light.coneBias.y, L);
        }
#endif
        if (visible < 0) {
            if (type == 3u && light.coneBias.w > 0.0f) {
                g_wlEmitterEndpoint = uint2(uint(light.coneBias.w) - 1u, WL_GEOMETRY_INVALID);
            }
            visible = (type == 0u)
                ? wlAnalyticDirectionalVisibility(world, normal, L, light.coneBias.y, ready)
                : wlAnalyticLocalVisibility(world, normal, source, light.coneBias.y, ready);
            g_wlEmitterEndpoint = uint2(0xffffffffu, 0xffffffffu);
        }
        if (visible != 1) return false;
    }
    incoming = light.colorIntensity.rgb * (light.colorIntensity.w * attenuation);
    return true;
}

// --- Authored Diffuse Sky Visibility (mirrors WorldSky.glsl) ---
float3 wlSkyIrradiance(TextureCube<float4> skyCube, SamplerState skySamp, float3 world, float3 normal) {
    uint samples = wlTableHeader().x >> 16u;
    if (samples == 0u || wlTableHeader().z != 1u) return float3(0.0f, 0.0f, 0.0f);
    float3 N, origin;
    if (!wlRayOrigin(world, normal, 0.0005f, N, origin)) return float3(0.0f, 0.0f, 0.0f);
    float3 up = abs(N.y) < 0.999f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 T = normalize(cross(up, N));
    float3 B = cross(N, T);
    float3 total = float3(0.0f, 0.0f, 0.0f);
    for (uint i = 0u; i < samples; ++i) {
        float u = (float(i) + 0.5f) / float(samples);
        float phi = float(i) * 2.39996322973f;
        float r = sqrt(u);
        float z = sqrt(max(1.0f - u, 0.0f));
        float3 dir = normalize(T * (r * cos(phi)) + B * (r * sin(phi)) + N * z);
        if (wlAnalyticDirectionalVisibility(world, N, dir, 0.0005f, true) == 1) {
            total += max(skyCube.SampleLevel(skySamp, dir, 0.0f).rgb, float3(0.0f, 0.0f, 0.0f));
        }
    }
    return total * (WL_PI / float(samples));
}

float3 wlSkyIncident(TextureCube<float4> skyCube, SamplerState skySamp, float3 world, float3 normal, float2 xi) {
    if ((wlTableHeader().x >> 16u) == 0u || wlTableHeader().z != 1u) return float3(0.0f, 0.0f, 0.0f);
    float3 N, origin;
    if (!wlRayOrigin(world, normal, 0.0005f, N, origin)) return float3(0.0f, 0.0f, 0.0f);
    float3 up = abs(N.y) < 0.999f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 T = normalize(cross(up, N));
    float3 B = cross(N, T);
    float r = sqrt(clamp(xi.x, 0.0f, 1.0f));
    float phi = xi.y * (2.0f * WL_PI);
    float z = sqrt(max(1.0f - clamp(xi.x, 0.0f, 1.0f), 0.0f));
    float3 dir = normalize(T * (r * cos(phi)) + B * (r * sin(phi)) + N * z);
    if (wlAnalyticDirectionalVisibility(world, N, dir, 0.0005f, true) != 1) return float3(0.0f, 0.0f, 0.0f);
    return max(skyCube.SampleLevel(skySamp, dir, 0.0f).rgb, float3(0.0f, 0.0f, 0.0f));
}

#endif // PRIMAL_D3D12_WORLD_LIGHTS_COMMON_HLSLI

// WorldLightsCommon.metal — Native Metal port of the frozen Vulkan V5
// WorldLights / AnalyticLightVisibility / OpaqueSegment / WorldShadowAtlas /
// WorldSunBounds / WorldLightGrid / WorldSurfaceHit / WorldSky equations.
// Compile with fastMathEnabled = false (matches Vulkan IEEE-754 precision).
#ifndef PRIMAL_METAL_WORLD_LIGHTS_COMMON
#define PRIMAL_METAL_WORLD_LIGHTS_COMMON

#include <metal_stdlib>
using namespace metal;

#ifndef PRIMAL_METAL_GEOMETRY_FIRST_HIT_TYPES
#define PRIMAL_METAL_GEOMETRY_FIRST_HIT_TYPES
struct GeometryNode { float4 lo, hi; uint4 links; };
struct GeometryTriangle { float4 a, e1, e2; };
struct GeometryInstance { float4 inverse0, inverse1, inverse2; uint4 identity; };
static_assert(sizeof(GeometryNode) == 48 && sizeof(GeometryTriangle) == 48, "geometry node/triangle ABI");
static_assert(sizeof(GeometryInstance) == 64, "geometry instance ABI");
#endif

struct WorldLightRecord {
    float4 positionRange;
    float4 colorIntensity;
    float4 directionOuter;
    float4 coneBias;
    uint4  identity;
    float4 halfRightArea;
    float4 halfUpSides;
};
static_assert(sizeof(WorldLightRecord) == 112, "WorldLightRecord ABI");

struct WorldLightsBuffer {
    uint4 header; // x: version | (skySamples << 16), y: count, z: geometryReady, w: shadowPages
    WorldLightRecord records[1];
};

struct WorldShadowPage {
    float4x4 vp;
    uint4 owner; // snapshot index, full entity ID, cube face, type
};
static_assert(sizeof(WorldShadowPage) == 80, "WorldShadowPage ABI");

struct WorldSunShadowBuffer {
    uint4 owner; // snapshot index, full entity ID, cascade count | (generation<<8), signature
    float4x4 vp[4];
    float4 bounds[1];
};

struct WorldLightMetalMeta {
    uint4 geomCounts;        // top, bottom, triangles, instances
    uint  surfaceWords;      // hitSurfaces uint count
    uint  surfaceGeomWords;  // hitGeometry uint count
    uint  gridWords;         // worldGrid uint count
    uint  sunBoundsVec4s;    // worldSun.bounds float4 count
    uint  shadowPages;       // worldShadowViews page count
    uint  analyticRecords;   // bound records, including WLM2 when present
    uint  auditBlockWords;
    uint  _pad1;
};
static_assert(sizeof(WorldLightMetalMeta) == 48, "WorldLightMetalMeta ABI");

#ifdef PRIMAL_P4_LIGHT_AUDIT
using WLGridWord = uint;
#else
using WLGridWord = const uint;
#endif

struct WorldLightContext {
    device const WorldLightsBuffer* worldLights;
    device const GeometryNode* geometryTop;
    device const GeometryNode* geometryBottom;
    device const GeometryTriangle* geometryTriangles;
    device const GeometryInstance* geometryInstances;
    device const uint* hitSurfaces;
    device const uint* hitGeometry;
    device WLGridWord* worldGrid;
    device const WorldShadowPage* worldShadowViews;
    device const WorldSunShadowBuffer* worldSun;
    WorldLightMetalMeta meta;
    bool hasShadowAtlas;
    bool hasSunBounds;
    uint2 emitterEndpoint;
    float2 closestBary;
    bool closestFront;
#ifdef PRIMAL_P4_LIGHT_AUDIT
    uint2 auditTile;
    bool auditCentre;
#endif
};

static inline bool wlFinite1(float v) { return isfinite(v); }
static inline bool wlFinite3(float3 v) { return all(isfinite(v)); }

static inline float wlDiffOfProducts(float a, float b, float c, float d) {
    const float cd = c * d;
    return fma(a, b, -cd) + fma(-c, d, cd);
}

static inline float3 wlTriangleNormal(float3 a, float3 b) {
    return float3(wlDiffOfProducts(a.y, b.z, a.z, b.y),
                  wlDiffOfProducts(a.z, b.x, a.x, b.z),
                  wlDiffOfProducts(a.x, b.y, a.y, b.x));
}

static inline bool wlGeometryBox(GeometryNode node, float3 o, float3 d, float nearT, float farT) {
    for (uint k = 0u; k < 3u; ++k) {
        if (d[k] == 0.0f) {
            if (o[k] < node.lo[k] || o[k] > node.hi[k]) return false;
        } else {
            float a = (node.lo[k] - o[k]) / d[k];
            float b = (node.hi[k] - o[k]) / d[k];
            nearT = max(nearT, min(a, b));
            farT = min(farT, max(a, b));
            if (nearT > farT) return false;
        }
    }
    return true;
}

static inline bool wlNodeValid(GeometryNode node) {
    return wlFinite3(node.lo.xyz) && wlFinite3(node.hi.xyz) && all(node.lo.xyz <= node.hi.xyz);
}

// --- SMAT v1 Surface Materials (mirrors WorldSurfaceMaterial.glsl) ---
static inline uint wlSurfaceRecord(device const uint* words, uint n, uint id) {
    if (n < 4u || words[n - 4u] != 0x534d4154u || words[n - 3u] != 1u || id >= words[n - 2u]) return 0u;
    uint index = words[n - 1u] + 12u * id;
    return index + 12u <= n - 4u && (words[index] & 1u) != 0u ? index : 0u;
}

static inline float4 wlSurfaceTexel(device const uint* words, uint offset, int2 pixel, int2 size) {
    int2 p = ((pixel % size) + size) % size;
    float4 color = unpack_unorm4x8_to_float(words[offset + uint(p.y * size.x + p.x)]);
    float3 linLow = color.rgb / 12.92f;
    float3 linHigh = pow((color.rgb + 0.055f) / 1.055f, float3(2.4f));
    color.rgb = select(linLow, linHigh, color.rgb > float3(0.04045f));
    return color;
}

static inline float4 wlSurfaceTexture(device const uint* words, uint field, float2 uv) {
    uint offset = words[field];
    int2 size = int2(int(words[field + 1u]), int(words[field + 2u]));
    if (size.x == 0 || size.y == 0) return float4(1.0f);
    float2 pixel = fract(uv) * float2(size) - 0.5f;
    int2 p = int2(floor(pixel));
    float2 w = fract(pixel);
    return mix(mix(wlSurfaceTexel(words, offset, p, size),
                   wlSurfaceTexel(words, offset, p + int2(1, 0), size), w.x),
               mix(wlSurfaceTexel(words, offset, p + int2(0, 1), size),
                   wlSurfaceTexel(words, offset, p + int2(1, 1), size), w.x), w.y);
}

static inline bool wlSurfaceCovered(device const uint* words, uint record, float2 uv) {
    return record == 0u || (words[record] & 2u) == 0u ||
        as_type<float>(words[record + 4u]) * wlSurfaceTexture(words, record + 9u, uv).a >=
        as_type<float>(words[record + 5u]);
}

static inline float3 wlSurfaceEmission(device const uint* words, uint record, float2 uv, bool front) {
    if (record == 0u || (!front && (words[record] & 4u) == 0u)) return float3(0.0f);
    float3 factor = float3(as_type<float>(words[record + 1u]),
                           as_type<float>(words[record + 2u]),
                           as_type<float>(words[record + 3u]));
    return factor * wlSurfaceTexture(words, record + 6u, uv).rgb;
}

// --- WorldSurfaceHit (mirrors WorldSurfaceHit.glsl) ---
static inline bool wlSurfaceSnapshot(thread const WorldLightContext& ctx) {
    return ctx.hitGeometry != nullptr && ctx.meta.surfaceGeomWords >= 4u && ctx.hitGeometry[0] == 0x53555631u;
}

static inline bool wlEmitterExplicit(thread const WorldLightContext& ctx, uint owner) {
    return wlSurfaceSnapshot(ctx) && owner < ctx.hitGeometry[1] &&
        (ctx.hitGeometry[4u + 4u * owner + 3u] & 1u) != 0u;
}

static inline uint wlDisplayMeshOwner(thread const WorldLightContext& ctx, uint owner) {
    if (!wlSurfaceSnapshot(ctx) || owner >= ctx.hitGeometry[1]) return owner;
    uint parent = ctx.hitGeometry[4u + 4u * owner + 3u] >> 1u;
    return parent != 0u ? parent - 1u : owner;
}

static inline bool wlSurfaceUV(thread const WorldLightContext& ctx, uint owner, uint primitive, float2 bary,
                               thread uint& record, thread float2& texcoord) {
    record = 0u;
    texcoord = float2(0.0f);
    if (!wlSurfaceSnapshot(ctx)) return true;
    if (owner >= ctx.hitGeometry[1]) return false;
    uint i = 4u + 4u * owner;
    if (i + 3u >= ctx.meta.surfaceGeomWords) return false;
    uint id = ctx.hitGeometry[i];
    record = wlSurfaceRecord(ctx.hitSurfaces, ctx.meta.surfaceWords, id);
    if (record == 0u) return true;
    uint base = ctx.hitGeometry[i + 1u];
    if (primitive >= ctx.hitGeometry[i + 2u] || base == 0u) return false;
    uint uv = base + 6u * primitive;
    if (uv + 5u >= ctx.meta.surfaceGeomWords) return false;
    float2 a = float2(as_type<float>(ctx.hitGeometry[uv]),      as_type<float>(ctx.hitGeometry[uv + 1u]));
    float2 b = float2(as_type<float>(ctx.hitGeometry[uv + 2u]), as_type<float>(ctx.hitGeometry[uv + 3u]));
    float2 c = float2(as_type<float>(ctx.hitGeometry[uv + 4u]), as_type<float>(ctx.hitGeometry[uv + 5u]));
    float2 scale = float2(as_type<float>(ctx.hitSurfaces[id * 12u + 9u]),
                          as_type<float>(ctx.hitSurfaces[id * 12u + 10u]));
    texcoord = (a * (1.0f - bary.x - bary.y) + b * bary.x + c * bary.y) * scale;
    return true;
}

static inline int wlHitCoverage(thread const WorldLightContext& ctx, uint owner, uint primitive, float2 bary) {
    if (!wlSurfaceSnapshot(ctx)) return 1;
    uint record;
    float2 uv;
    if (!wlSurfaceUV(ctx, owner, primitive, bary, record, uv)) return -1;
    return wlSurfaceCovered(ctx.hitSurfaces, record, uv) ? 1 : 0;
}

// --- OpaqueSegment (mirrors OpaqueSegment.glsl) ---
static inline int wlTriangleHit(GeometryTriangle triangle, float3 localOrigin, float3 localDirection,
                                float nearT, float farT, thread float& u, thread float& v, thread float& t) {
    if (!wlFinite3(triangle.a.xyz) || !wlFinite3(triangle.e1.xyz) || !wlFinite3(triangle.e2.xyz)) return -1;
    float3 p = cross(localDirection, triangle.e2.xyz);
    float det = dot(triangle.e1.xyz, p);
    if (!wlFinite1(det)) return -1;
    if (det == 0.0f) return 0;
    float3 delta = localOrigin - triangle.a.xyz;
    u = dot(delta, p) / det;
    if (!wlFinite1(u)) return -1;
    if (u < 0.0f || u > 1.0f) return 0;
    float3 q = cross(delta, triangle.e1.xyz);
    v = dot(localDirection, q) / det;
    if (!wlFinite1(v)) return -1;
    if (v < 0.0f || u + v > 1.0f) return 0;
    float3 normal = wlTriangleNormal(triangle.e1.xyz, triangle.e2.xyz);
    float planeDet = dot(localDirection, normal);
    if (!wlFinite3(normal) || !wlFinite1(planeDet) || planeDet == 0.0f) return -1;
    t = dot(triangle.a.xyz - localOrigin, normal) / planeDet;
    if (!wlFinite1(t)) return -1;
    if (t < nearT || t > farT) return 0;
    return 1;
}

static inline int wlEnvironmentAnyHit(thread const WorldLightContext& ctx,
                                      float3 origin, float3 direction, float nearT, float farT) {
    if (!wlFinite3(origin) || !wlFinite3(direction) || !wlFinite1(nearT) || !wlFinite1(farT) ||
        nearT < 0.0f || farT <= nearT || dot(direction, direction) <= 0.0f) return -1;
    const uint topN = ctx.meta.geomCounts.x;
    const uint botN = ctx.meta.geomCounts.y;
    const uint triN = ctx.meta.geomCounts.z;
    const uint instN = ctx.meta.geomCounts.w;
    bool endpoint = false;
    uint topStack[64];
    uint topSize = 1u, topVisited = 0u;
    topStack[0] = 0u;
    while (topSize != 0u) {
        if (topVisited++ >= topN) return -1;
        uint at = topStack[--topSize];
        if (at >= topN) return -1;
        GeometryNode node = ctx.geometryTop[at];
        if (!wlNodeValid(node)) return -1;
        if (!wlGeometryBox(node, origin, direction, nearT, farT)) continue;
        if (node.links.w == 0u) {
            if (topSize + 2u > 64u || node.links.x >= topN || node.links.y >= topN) return -1;
            topStack[topSize++] = node.links.x;
            topStack[topSize++] = node.links.y;
            continue;
        }
        if (node.links.w != 1u || node.links.z >= instN) return -1;
        GeometryInstance instance = ctx.geometryInstances[node.links.z];
        if (!all(isfinite(instance.inverse0)) || !all(isfinite(instance.inverse1)) || !all(isfinite(instance.inverse2)))
            return -1;
        float inverseDet = dot(instance.inverse0.xyz, cross(instance.inverse1.xyz, instance.inverse2.xyz));
        if (!wlFinite1(inverseDet) || inverseDet == 0.0f) return -1;
        float3 localOrigin = float3(dot(instance.inverse0, float4(origin, 1.0f)),
                                    dot(instance.inverse1, float4(origin, 1.0f)),
                                    dot(instance.inverse2, float4(origin, 1.0f)));
        float3 localDirection = float3(dot(instance.inverse0.xyz, direction),
                                       dot(instance.inverse1.xyz, direction),
                                       dot(instance.inverse2.xyz, direction));
        float directionSquared = dot(localDirection, localDirection);
        if (!wlFinite3(localOrigin) || !wlFinite3(localDirection) || !wlFinite1(directionSquared) || directionSquared <= 0.0f)
            return -1;
        uint bottomStack[64];
        uint bottomSize = 1u, bottomVisited = 0u;
        bottomStack[0] = instance.identity.x;
        while (bottomSize != 0u) {
            if (bottomVisited++ >= botN) return -1;
            at = bottomStack[--bottomSize];
            if (at >= botN) return -1;
            GeometryNode bottom = ctx.geometryBottom[at];
            if (!wlNodeValid(bottom)) return -1;
            if (!wlGeometryBox(bottom, localOrigin, localDirection, nearT, farT)) continue;
            if (bottom.links.w == 0u) {
                if (bottomSize + 2u > 64u || bottom.links.x >= botN || bottom.links.y >= botN) return -1;
                bottomStack[bottomSize++] = bottom.links.x;
                bottomStack[bottomSize++] = bottom.links.y;
                continue;
            }
            if (bottom.links.z > triN || bottom.links.w > triN - bottom.links.z) return -1;
            for (uint i = 0u; i < bottom.links.w; ++i) {
                GeometryTriangle triangle = ctx.geometryTriangles[bottom.links.z + i];
                float u, v, t;
                int intersection = wlTriangleHit(triangle, localOrigin, localDirection, nearT, farT, u, v, t);
                if (intersection < 0) return -1;
                if (intersection == 0) continue;
                int coverage = wlHitCoverage(ctx, instance.identity.y, as_type<uint>(triangle.a.w), float2(u, v));
                if (coverage < 0) return -1;
                if (coverage == 0) continue;
                if (t >= farT - 2e-5f && t > nearT + 2e-5f && ctx.emitterEndpoint.x != 0xffffffffu) {
                    if (ctx.emitterEndpoint.y == 0xffffffffu) {
                        if (wlDisplayMeshOwner(ctx, instance.identity.y) == ctx.emitterEndpoint.x) continue;
                    } else if (ctx.emitterEndpoint.x == instance.identity.y &&
                               ctx.emitterEndpoint.y == as_type<uint>(triangle.a.w)) {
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

static inline bool wlClosestBox(GeometryNode n, float3 o, float3 d, float nearT, float farT) {
#if PRIMAL_GI_COHERENT_BVH
    // Both world and instance rays have already passed the finite check.
    if (all(d != 0.0f)) {
        float3 a = (n.lo.xyz - o) / d;
        float3 b = (n.hi.xyz - o) / d;
        float3 t0 = min(a, b), t1 = max(a, b);
        return max(max(max(nearT, t0.x), t0.y), t0.z) <= min(min(min(farT, t1.x), t1.y), t1.z);
    }
#endif
    return wlGeometryBox(n, o, d, nearT, farT);
}

// Closest-hit traversal with alpha-mask coverage (mirrors GeometryFirstHit.glsl for bounce)
static inline int wlGeometryFirstHit(thread WorldLightContext& ctx,
                                     float3 origin, float3 direction, float nearT, float farT,
                                     thread float& outT, thread uint& outOwner, thread uint& outPrimitive) {
    outT = farT;
    outOwner = 0u;
    outPrimitive = 0xffffffffu;
    ctx.closestBary = float2(0.0f);
    ctx.closestFront = true;
    const uint topN = ctx.meta.geomCounts.x;
    const uint botN = ctx.meta.geomCounts.y;
    const uint triN = ctx.meta.geomCounts.z;
    const uint instN = ctx.meta.geomCounts.w;
    if (topN == 0u || botN == 0u || triN == 0u || instN == 0u ||
        !wlFinite3(origin) || !wlFinite3(direction) || !wlFinite1(nearT) || !wlFinite1(farT) ||
        nearT < 0.0f || farT < nearT || dot(direction, direction) == 0.0f) return -1;
    float bestT = farT;
    bool found = false;
    uint ts[64], bs[64];
    uint tp = 1u, topVisited = 0u;
    uint bp = 0u, bottomVisited = 0u;
    ts[0] = 0u;
    GeometryInstance inst = {};
    float3 localO = float3(0.0f, 0.0f, 0.0f), localD = localO;
    float instDet = 0.0f;
    // Leave the pending TLAS stack intact while advancing a BLAS. With
    // stepping disabled, the inner loop drains each instance as before.
    while (tp != 0u || bp != 0u) {
        if (bp == 0u) {
            if (topVisited++ >= topN) return -1;
            uint at = ts[--tp];
            if (at >= topN) return -1;
            GeometryNode n = ctx.geometryTop[at];
            if (!wlNodeValid(n)) return -1;
            if (!wlClosestBox(n, origin, direction, nearT, bestT)) continue;
            if (n.links.w == 0u) {
                if (tp + 2u > 64u || n.links.x >= topN || n.links.y >= topN) return -1;
                ts[tp++] = n.links.x;
                ts[tp++] = n.links.y;
                continue;
            }
            if (n.links.z >= instN) return -1;
            inst = ctx.geometryInstances[n.links.z];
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
            uint at = bs[--bp];
            if (at >= botN) return -1;
            GeometryNode b = ctx.geometryBottom[at];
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
                GeometryTriangle tri = ctx.geometryTriangles[b.links.z + i];
                float3 p = cross(localD, tri.e2.xyz);
                float det = dot(tri.e1.xyz, p);
                if (det == 0.0f) continue;
                float3 v = localO - tri.a.xyz;
                float u = dot(v, p) / det;
                if (u < 0.0f || u > 1.0f) continue;
                float3 q = cross(v, tri.e1.xyz);
                float bary = dot(localD, q) / det;
                float3 normal = wlTriangleNormal(tri.e1.xyz, tri.e2.xyz);
                float planeDet = dot(localD, normal);
                if (planeDet == 0.0f) return -1;
                float t = dot(tri.a.xyz - localO, normal) / planeDet;
                if (!wlFinite1(t) || !wlFinite1(u) || !wlFinite1(bary)) return -1;
                if (bary < 0.0f || u + bary > 1.0f || t < nearT || t > bestT) continue;
                uint primitive = as_type<uint>(tri.a.w);
                if (found && t == bestT && (inst.identity.y > outOwner ||
                    (inst.identity.y == outOwner && primitive >= outPrimitive))) continue;
                int coverage = wlHitCoverage(ctx, inst.identity.y, primitive, float2(u, bary));
                if (coverage < 0) return -1;
                if (coverage == 0) continue;
                bestT = t;
                found = true;
                outT = t;
                outOwner = inst.identity.y;
                outPrimitive = primitive;
                ctx.closestBary = float2(u, bary);
                ctx.closestFront = (planeDet * instDet < 0.0f);
            }
        } while (PRIMAL_GI_COHERENT_BVH == 0 && bp != 0u);
    }
    return found ? 1 : 0;
}

// --- AnalyticLightVisibility (mirrors AnalyticLightVisibility.glsl) ---
static inline bool wlSceneAvailable(thread const WorldLightContext& ctx, bool geometryReady) {
    return geometryReady && ctx.meta.geomCounts.x > 0u && ctx.meta.geomCounts.y > 0u &&
           ctx.meta.geomCounts.z > 0u && ctx.meta.geomCounts.w > 0u;
}

static inline bool wlRayOrigin(float3 p, float3 n, float bias,
                               thread float3& unitNormal, thread float3& origin) {
    float nLength = length(n);
    if (!wlFinite3(p) || !wlFinite1(nLength) || nLength <= 0.0f || !wlFinite1(bias) || bias < 0.0f)
        return false;
    unitNormal = n / nLength;
    origin = p + unitNormal * bias;
    return wlFinite3(origin);
}

static inline int wlSegmentVisibility(thread const WorldLightContext& ctx,
                                      float3 origin, float3 direction, float farT) {
    float metresPerT = max(1.0f, farT / 32.0f);
    int hit = wlEnvironmentAnyHit(ctx, origin, direction * metresPerT, 0.0f, farT / metresPerT + 1e-5f);
    return hit < 0 ? -1 : 1 - hit;
}

static inline int wlAnalyticLocalVisibility(thread const WorldLightContext& ctx,
                                            float3 position, float3 geometricNormal, float3 lightPosition,
                                            float receiverBias, bool geometryReady) {
    float3 normal, origin;
    if (!wlSceneAvailable(ctx, geometryReady) || !wlFinite3(lightPosition) ||
        !wlRayOrigin(position, geometricNormal, receiverBias, normal, origin)) return -1;
    if (all(lightPosition == position)) return -1;
    if (dot(normal, lightPosition - position) <= 0.0f) return 0;
    float3 segment = lightPosition - origin;
    float distanceToLight = length(segment);
    if (!wlFinite1(distanceToLight) || distanceToLight <= 0.0f || dot(segment, normal) <= 0.0f) return -1;
    return wlSegmentVisibility(ctx, origin, segment / distanceToLight, distanceToLight);
}

static inline int wlAnalyticDirectionalVisibility(thread const WorldLightContext& ctx,
                                                  float3 position, float3 geometricNormal, float3 towardLight,
                                                  float receiverBias, bool geometryReady) {
    float3 normal, origin;
    float directionLength = length(towardLight);
    if (!wlSceneAvailable(ctx, geometryReady) || !wlFinite1(directionLength) || directionLength <= 0.0f ||
        !wlRayOrigin(position, geometricNormal, receiverBias, normal, origin)) return -1;
    float3 direction = towardLight / directionLength;
    if (dot(normal, direction) <= 0.0f) return 0;
    GeometryNode root = ctx.geometryTop[0];
    if (!wlNodeValid(root)) return -1;
    float radius = length(max(abs(root.lo.xyz - origin), abs(root.hi.xyz - origin)));
    float farT = radius + max(0.001f, radius * 1e-5f);
    if (!wlFinite1(farT)) return -1;
    return wlSegmentVisibility(ctx, origin, direction, farT);
}

// --- WorldSunBounds (mirrors WorldSunBounds.glsl) ---
static inline bool wlSunOwner(thread const WorldLightContext& ctx, uint index, WorldLightRecord light) {
    return ctx.hasSunBounds && ctx.worldSun != nullptr &&
           ctx.worldSun->owner.w == 0x43534d31u &&
           ctx.worldSun->owner.x == index && ctx.worldSun->owner.y == light.identity.x;
}

static inline int wlSunOriginalTriangle(thread const WorldLightContext& ctx,
                                        float3 origin, float3 scaled, float farT, uint id) {
    uint ids = as_type<uint>(ctx.worldSun->bounds[2].w);
    if (ids == 0u || ids + id / 2u >= ctx.meta.sunBoundsVec4s) return -1;
    uint4 pair = as_type<uint4>(ctx.worldSun->bounds[ids + id / 2u]);
    uint2 entry = (id & 1u) == 0u ? pair.xy : pair.zw;
    if (entry.x >= ctx.meta.geomCounts.w || entry.y >= ctx.meta.geomCounts.z) return -1;
    GeometryInstance inst = ctx.geometryInstances[entry.x];
    GeometryTriangle tri = ctx.geometryTriangles[entry.y];
    float3 o = float3(dot(inst.inverse0, float4(origin, 1.0f)),
                      dot(inst.inverse1, float4(origin, 1.0f)),
                      dot(inst.inverse2, float4(origin, 1.0f)));
    float3 d = float3(dot(inst.inverse0.xyz, scaled),
                      dot(inst.inverse1.xyz, scaled),
                      dot(inst.inverse2.xyz, scaled));
    float u, v, t;
    int intersection = wlTriangleHit(tri, o, d, 0.0f, farT, u, v, t);
    if (intersection < 0) return -1;
    if (intersection == 0) return 1;
    return t <= 2e-5f || t >= farT - 2e-5f ? -1 : 0;
}

static inline int wlSunBoundVisibility(thread const WorldLightContext& ctx, float3 receiver, float3 towardLight) {
    if (!ctx.hasSunBounds || ctx.worldSun == nullptr || ctx.meta.sunBoundsVec4s < 5u) return -1;
    device const float4* bounds = ctx.worldSun->bounds;
    float3 p = receiver - bounds[4].xyz;
    float4 grid = bounds[3];
    float2 q = (float2(dot(p, bounds[0].xyz), dot(p, bounds[1].xyz)) - float2(bounds[0].w, bounds[1].w)) / grid.xy;
    if (any(isnan(q)) || any(isinf(q)) || any(q < float2(0.0f)) || any(q >= float2(grid.z))) return -1;
    int2 cell = int2(floor(q));
    int first = 5 + 2 * (int(grid.z) * cell.y + cell.x);
    if (uint(first + 1) >= ctx.meta.sunBoundsVec4s) return -1;
    float2 f = fract(q);
    float4 weights = float4((1.0f - f.x) * (1.0f - f.y), f.x * (1.0f - f.y),
                            (1.0f - f.x) * f.y, f.x * f.y);
    float z = dot(p, bounds[2].xyz);
    if (z > dot(bounds[first], weights) + grid.w) return 1;
    if (z < dot(bounds[first + 1], weights) - grid.w) return 0;
    int cells = int(grid.z) * int(grid.z);
    int triangleStart = 5 + 3 * cells;
    uint indexStart = as_type<uint>(bounds[4].w);
    if (indexStart == 0u || uint(triangleStart) >= ctx.meta.sunBoundsVec4s) return -1;
    float4 range = bounds[5 + 2 * cells + cell.y * int(grid.z) + cell.x];
    if (range.x < 0.0f) return -1;
    uint firstIndex = as_type<uint>(range.x);
    bool uncertain = false;
    GeometryNode root = ctx.geometryTop[0];
    float radius = length(max(abs(root.lo.xyz - receiver), abs(root.hi.xyz - receiver)));
    float farT = radius + max(0.001f, radius * 1e-5f);
    float metresPerT = max(1.0f, farT / 32.0f);
    float3 scaled = (towardLight / length(towardLight)) * metresPerT;
    float segmentEnd = farT / metresPerT + 1e-5f;
    float uvError = grid.w / min(grid.x, grid.y);
    for (uint i = 0u; i < uint(range.y); ++i) {
        uint offset = firstIndex + i;
        uint id = as_type<uint>(bounds[indexStart + offset / 4u][offset % 4u]);
        int t = triangleStart + 3 * int(id);
        float4 a = bounds[t];
        if (a.w + grid.w < z) break;
        float4 e1 = bounds[t + 1], e2 = bounds[t + 2];
        float2 d = q - a.xy, bc = e2.xy - e1.xy;
        float edge2 = max(dot(e1.xy, e1.xy), max(dot(e2.xy, e2.xy), dot(bc, bc)));
        if (e2.w <= max(1e-12f, edge2 * 0.001f)) {
            int actual = wlSunOriginalTriangle(ctx, receiver, scaled, segmentEnd, id);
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
        int actual = wlSunOriginalTriangle(ctx, receiver, scaled, segmentEnd, id);
        if (actual == 0) return 0;
        uncertain = uncertain || actual < 0;
    }
    return uncertain ? -1 : 1;
}

// --- WorldShadowAtlas (mirrors WorldShadowAtlas.glsl) ---
static inline int wlAtlasVisibility(thread const WorldLightContext& ctx,
                                    depth2d<float> worldShadowDepth,
                                    uint index, WorldLightRecord light, float3 world, float3 normal) {
    if (!ctx.hasShadowAtlas || ctx.worldShadowViews == nullptr) return -1;
    float3 receiver = world + normalize(normal) * light.coneBias.y;
    uint count = min(ctx.worldLights->header.w, ctx.meta.shadowPages);
    for (uint i = 0u; i < count; ++i) {
        WorldShadowPage page = ctx.worldShadowViews[i];
        if (page.owner.x != index || page.owner.y != light.identity.x || page.owner.w != light.identity.y)
            continue;
        float4 clip = page.vp * float4(receiver, 1.0f);
        if (!(clip.w > 0.0f)) continue;
        float3 ndc = clip.xyz / clip.w;
        float2 uv = ndc.xy * float2(0.5f, -0.5f) + float2(0.5f);
        const int side = 256;
        if (ndc.z <= 0.0f || ndc.z >= 1.0f || any(uv < float2(2.0f / float(side))) ||
            any(uv >= float2(1.0f - 2.0f / float(side)))) continue;
        int2 texel = int2(int(i % 4u), int(i / 4u)) * side + int2(uv * float(side));
        float hi = 0.0f;
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                float d = worldShadowDepth.read(uint2(texel + int2(x, y)), 0);
                hi = max(hi, d);
            }
        }
        if (ndc.z > hi + 1e-6f) return 0;
        return -1;
    }
    return -1;
}

static inline int wlSunBlocker(texture2d<float> depthMap, float3 ndc) {
    int2 size = int2(int(depthMap.get_width()), int(depthMap.get_height()));
    float2 uv = ndc.xy * float2(0.5f, -0.5f) + 0.5f;
    int2 pixel = int2(floor(uv * float2(size)));
    if (ndc.z <= 0.0f || ndc.z >= 1.0f || any(pixel < int2(2)) || any(pixel >= size - int2(2))) return -1;
    float furthest = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            furthest = max(furthest, depthMap.read(uint2(pixel + int2(x, y)), 0).r);
        }
    }
    return ndc.z > furthest + 1e-5f ? 0 : -1;
}

static inline int wlSunVisibility(thread const WorldLightContext& ctx,
                                  texture2d<float> sunDepth0, texture2d<float> sunDepth1,
                                  texture2d<float> sunDepth2, texture2d<float> sunDepth3,
                                  uint index, WorldLightRecord light, float3 world, float3 normal) {
    if (!wlSunOwner(ctx, index, light)) return -1;
    float3 receiver = world + normalize(normal) * light.coneBias.y;
    int bound = wlSunBoundVisibility(ctx, receiver, -normalize(light.directionOuter.xyz));
    if (bound >= 0) return bound;
    if (ctx.meta.sunBoundsVec4s >= 5u) return -1;
    for (uint c = 0u; c < 4u; ++c) {
        float4 clip = ctx.worldSun->vp[c] * float4(receiver, 1.0f);
        if (!(clip.w > 0.0f)) continue;
        float3 ndc = clip.xyz / clip.w;
        int v;
        if (c == 0u) v = wlSunBlocker(sunDepth0, ndc);
        else if (c == 1u) v = wlSunBlocker(sunDepth1, ndc);
        else if (c == 2u) v = wlSunBlocker(sunDepth2, ndc);
        else v = wlSunBlocker(sunDepth3, ndc);
        if (v == 0) return 0;
    }
    return -1;
}

// --- WorldLights + WorldLightGrid + WorldSky ---
static inline uint wlAnalyticCount(thread const WorldLightContext& ctx) {
    return (ctx.worldLights->header.x & 0xffffu) == 2u
        ? min(ctx.worldLights->header.y, ctx.meta.analyticRecords) : 0u;
}

static inline bool wlLightOwnsEmitter(thread const WorldLightContext& ctx, uint owner) {
    owner = wlDisplayMeshOwner(ctx, owner);
    uint n = wlAnalyticCount(ctx);
    for (uint i = 0u; i < n; ++i) {
        WorldLightRecord light = ctx.worldLights->records[i];
        if (light.identity.y == 3u && light.coneBias.z != 0.0f && light.coneBias.w == float(owner + 1u))
            return true;
    }
    return false;
}

static inline uint wlLightCount(thread const WorldLightContext& ctx) {
    uint count = wlAnalyticCount(ctx);
    if (wlSurfaceSnapshot(ctx)) count += ctx.hitGeometry[2];
    return count;
}

struct WorldLightCandidates {
    uint first, analytic, count;
    uint localEnd, globalFirst, globalEnd;
    uint reason, level; // WLA2 reason bit and selected WLG2 level (1..4)
};

enum : uint {
    wlGridHeader = 1u, wlGridLength = 2u, wlGridGeneration = 4u, wlGridLayout = 8u,
    wlGridSlot = 16u, wlGridIndex = 32u, wlGridPrecision = 64u,
    wlGridOverflow = 128u, wlGridOutside = 256u
};

static inline WorldLightCandidates wlGridFallback(WorldLightCandidates allLights, uint reason) {
    allLights.reason = reason;
    return allLights;
}

// Ordinals are consumed in order. Merge local and global analytic indices
// in snapshot order, then append the original unfiltered mesh emitters.
static inline uint wlCandidateIndex(thread const WorldLightContext& ctx,
                                    thread WorldLightCandidates& list, uint ordinal) {
    if (list.first == 0u) return ordinal;
    if (ordinal >= list.analytic) return wlAnalyticCount(ctx) + ordinal - list.analytic;
    device const uint* g = ctx.worldGrid;
    if (list.globalEnd == 0u) return g[list.first + ordinal];
    if (list.globalFirst < list.globalEnd &&
        (list.first == list.localEnd || g[list.globalFirst] < g[list.first]))
        return g[list.globalFirst++];
    return g[list.first++];
}

static inline WorldLightCandidates wlGrid2Candidates(thread const WorldLightContext& ctx, float3 p,
                                                    WorldLightCandidates allLights) {
    const uint levels = 4u, cells = 4096u, header = 52u;
    uint analytic = allLights.analytic;
    if (ctx.meta.analyticRecords != analytic + 1u || ctx.worldLights->header.y != analytic)
        return wlGridFallback(allLights, wlGridHeader);

    // Metal device pointers carry no length. The current slot's usable words
    // exclude spare capacity and audit data. WLM2 is bound with the main lights.
    device const uint* g = ctx.worldGrid;
    uint size = ctx.meta.gridWords;
    device const WorldLightRecord& meta = ctx.worldLights->records[analytic];
    if (size < header || size != meta.identity.z || g[2] != size)
        return wlGridFallback(allLights, wlGridLength);
    if (meta.identity.x != 0x574c4d32u || meta.identity.y != 1u || meta.identity.w != analytic ||
        g[0] != 0x574c4732u || g[1] != meta.identity.y || g[3] != analytic || g[4] != levels || g[5] != 16u)
        return wlGridFallback(allLights, wlGridHeader);
    if (any(uint4(g[10], g[11], g[12], g[13]) != as_type<uint4>(meta.positionRange)) ||
        any(uint2(g[14], g[15]) != as_type<uint2>(meta.colorIntensity.xy)))
        return wlGridFallback(allLights, wlGridGeneration);

    uint cap = g[6], globals = g[7], globalCount = g[8];
    if (cap == 0u || cap > 256u) return wlGridFallback(allLights, wlGridLayout);
    uint layerWords = cells * (2u + cap);
    float width = as_type<float>(g[9]);
    if (globals != header + levels * layerWords || globals > size || globalCount != size - globals ||
        globalCount > analytic || !(width > 0.0f) || !isfinite(width))
        return wlGridFallback(allLights, wlGridLayout);

    for (uint level = 0u; level < levels; ++level, width *= 2.0f) {
        device const uint* d = g + 16u + 9u * level;
        int3 origin = as_type<int3>(uint3(d[0], d[1], d[2]));
        float3 metres = as_type<float3>(uint3(d[3], d[4], d[5]));
        float inv = as_type<float>(d[6]);
        uint dir = d[7], slots = d[8];
        if (dir != header + level * layerWords || slots != dir + 2u * cells ||
            any(origin > int3(2147483631)) || any(metres != float3(origin) * width) ||
            !(inv > 0.0f) || inv != 1.0f / width)
            return wlGridFallback(allLights, wlGridLayout);
        float3 q = p * inv;
        if (!wlFinite3(q) || any(abs(q) >= 8388608.0f))
            return wlGridFallback(allLights, wlGridPrecision);
        int3 c = int3(floor(q));
        if (any(c < origin) || any(c >= origin + 16)) continue;

        allLights.level = level + 1u;
        uint3 ring = uint3(c) & 15u;
        uint slot = ring.x | (ring.y << 4u) | (ring.z << 8u);
        uint tag = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u;
        uint count = g[dir + 2u * slot];
        if (g[dir + 2u * slot + 1u] != tag) return wlGridFallback(allLights, wlGridSlot);
        if (count == 0xffffffffu) return wlGridFallback(allLights, wlGridOverflow);
        if (count > cap || count > analytic - globalCount) return wlGridFallback(allLights, wlGridSlot);

        uint first = slots + slot * cap;
        uint n = count + globalCount;
        WorldLightCandidates list = {first, n, n + (allLights.count - analytic),
                                     first + count, globals, globalCount ? size : 0u, 0u, level + 1u};
        // Reject the whole chain before shading. A late invalid index or
        // duplicate must never cause a second accumulation of the valid prefix.
        WorldLightCandidates check = list;
        uint previous = 0u;
        for (uint i = 0u; i < n; ++i) {
            uint index = wlCandidateIndex(ctx, check, i);
            if (index >= analytic || (i != 0u && index <= previous))
                return wlGridFallback(allLights, wlGridIndex);
            previous = index;
        }
        return list;
    }
    return wlGridFallback(allLights, wlGridOutside);
}

static inline WorldLightCandidates wlLightCandidates(thread const WorldLightContext& ctx, float3 p) {
    uint analytic = wlAnalyticCount(ctx);
    uint total = wlLightCount(ctx);
    WorldLightCandidates allLights = {0u, analytic, total, 0u, 0u, 0u, 0u, 0u};
    if (ctx.worldGrid == nullptr) return allLights;
    if (ctx.meta.analyticRecords == analytic + 1u ||
        (ctx.meta.gridWords > 0u && ctx.worldGrid[0] == 0x574c4732u))
        return wlGrid2Candidates(ctx, p, allLights);
    if (ctx.meta.gridWords < 20u || ctx.worldGrid[0] != 0x574c4731u ||
        ctx.worldGrid[3] != analytic) return allLights;
    uint side = ctx.worldGrid[1];
    float3 origin = float3(as_type<float>(ctx.worldGrid[4]),
                           as_type<float>(ctx.worldGrid[5]),
                           as_type<float>(ctx.worldGrid[6]));
    float3 inv = float3(as_type<float>(ctx.worldGrid[8]),
                        as_type<float>(ctx.worldGrid[9]),
                        as_type<float>(ctx.worldGrid[10]));
    float3 q = floor((p - origin) * inv);
    if (any(isnan(q)) || any(isinf(q)) || any(q < float3(0.0f)) || any(q >= float3(float(side))))
        return wlGridFallback(allLights, wlGridOutside);
    uint3 cell = uint3(q);
    uint at = 20u + 2u * (cell.x + side * (cell.y + side * cell.z));
    if (at + 1u >= ctx.meta.gridWords) return wlGridFallback(allLights, wlGridLength);
    uint first = ctx.worldGrid[at];
    uint count = ctx.worldGrid[at + 1u];
    if (count == 0xffffffffu) return wlGridFallback(allLights, wlGridOverflow);
    if (first > ctx.meta.gridWords || count > ctx.meta.gridWords - first)
        return wlGridFallback(allLights, wlGridLength);
    return {first, count, count + total - analytic, 0u, 0u, 0u, 0u, 0u};
}

constant uint WL_MESH_SAMPLE_SIDE = 4u;
constant uint WL_RECT_SAMPLE_SIDE = 8u;
constant uint WL_RECT_SAMPLE_COUNT = WL_RECT_SAMPLE_SIDE * WL_RECT_SAMPLE_SIDE;

static inline float3 wlEmitterVector(device const uint* g, uint base) {
    return float3(as_type<float>(g[base]), as_type<float>(g[base + 1u]), as_type<float>(g[base + 2u]));
}

static inline bool wlMeshLightSample(thread WorldLightContext& ctx, uint idx, uint sampleIndex,
                                     float3 world, float3 normal, thread float3& L, thread float3& incoming) {
    uint start = ctx.hitGeometry[3] + idx * 16u;
    if (start + 15u >= ctx.meta.surfaceGeomWords) return false;
    uint owner = ctx.hitGeometry[start];
    uint primitive = ctx.hitGeometry[start + 1u];
    if (wlLightOwnsEmitter(ctx, owner)) return false;
    float area = as_type<float>(ctx.hitGeometry[start + 3u]);
    float2 xi = (float2(float(sampleIndex % WL_MESH_SAMPLE_SIDE), float(sampleIndex / WL_MESH_SAMPLE_SIDE)) + 0.5f) /
                float(WL_MESH_SAMPLE_SIDE);
    float root = sqrt(xi.x);
    float2 bary = float2(1.0f - root, root * xi.y);
    float3 a = wlEmitterVector(ctx.hitGeometry, start + 4u);
    float3 e1 = wlEmitterVector(ctx.hitGeometry, start + 8u);
    float3 e2 = wlEmitterVector(ctx.hitGeometry, start + 12u);
    float3 target = a + e1 * bary.x + e2 * bary.y;
    float3 delta = target - world;
    float d2 = dot(delta, delta);
    if (!(d2 > 1e-8f) || area <= 0.0f) return false;
    L = delta * rsqrt(d2);
    if (dot(normal, L) <= 0.0f) return false;
    float emitCos = dot(cross(e1, e2), -L) / (2.0f * area);
    uint record;
    float2 uv;
    if (!wlSurfaceUV(ctx, owner, primitive, bary, record, uv) || record == 0u ||
        !wlSurfaceCovered(ctx.hitSurfaces, record, uv)) return false;
    incoming = wlSurfaceEmission(ctx.hitSurfaces, record, uv, emitCos > 0.0f) *
               (abs(emitCos) * area / (d2 * float(WL_MESH_SAMPLE_SIDE * WL_MESH_SAMPLE_SIDE)));
    if (!any(incoming > float3(0.0f))) return false;
    ctx.emitterEndpoint = uint2(owner, primitive);
    int visible = wlAnalyticLocalVisibility(ctx, world, normal, target, 0.0002f, ctx.worldLights->header.z == 1u);
    ctx.emitterEndpoint = uint2(0xffffffffu);
    return visible == 1;
}

static inline uint wlLightSampleCount(thread const WorldLightContext& ctx, uint index) {
    if (index >= wlAnalyticCount(ctx)) return WL_MESH_SAMPLE_SIDE * WL_MESH_SAMPLE_SIDE;
    return ctx.worldLights->records[index].identity.y == 3u ? WL_RECT_SAMPLE_COUNT : 1u;
}

// Core analytic + mesh light evaluation (without shadow atlas; used by BVH-only consumers & bounce)
static inline bool wlSampleCore(thread WorldLightContext& ctx,
                                uint index, uint sampleIndex, float3 world, float3 normal,
                                bool useAtlas, depth2d<float> shadowAtlas,
                                texture2d<float> sun0, texture2d<float> sun1,
                                texture2d<float> sun2, texture2d<float> sun3,
                                thread float3& L, thread float3& incoming) {
    if (index >= wlAnalyticCount(ctx)) {
        return wlMeshLightSample(ctx, index - wlAnalyticCount(ctx), sampleIndex, world, normal, L, incoming);
    }
    WorldLightRecord light = ctx.worldLights->records[index];
    uint type = light.identity.y;
    float attenuation = 1.0f;
    float3 source = light.positionRange.xyz;
    if (type == 3u) {
        float2 cell = float2(float(sampleIndex % WL_RECT_SAMPLE_SIDE), float(sampleIndex / WL_RECT_SAMPLE_SIDE));
        float2 uv = (cell + float2(0.5f)) * (2.0f / float(WL_RECT_SAMPLE_SIDE)) - 1.0f;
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
            float emissionCosine = dot(normalize(light.directionOuter.xyz), -L);
            emissionCosine = light.halfUpSides.w > 0.5f ? abs(emissionCosine) : max(emissionCosine, 0.0f);
            attenuation *= emissionCosine * light.halfRightArea.w / float(WL_RECT_SAMPLE_COUNT);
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
        bool ready = ctx.worldLights->header.z == 1u;
        int visibility = -1;
        if (useAtlas) {
            if (type == 0u && ready)
                visibility = wlSunVisibility(ctx, sun0, sun1, sun2, sun3, index, light, world, normal);
            if ((type == 1u || type == 2u) && ready && ctx.worldLights->header.w > 0u)
                visibility = wlAtlasVisibility(ctx, shadowAtlas, index, light, world, normal);
        } else if (type == 0u && ready && wlSunOwner(ctx, index, light)) {
            visibility = wlSunBoundVisibility(ctx, world + normalize(normal) * light.coneBias.y, L);
        }
        if (visibility < 0) {
            if (type == 3u && light.coneBias.w > 0.0f)
                ctx.emitterEndpoint = uint2(uint(light.coneBias.w) - 1u, 0xffffffffu);
            visibility = (type == 0u)
                ? wlAnalyticDirectionalVisibility(ctx, world, normal, L, light.coneBias.y, ready)
                : wlAnalyticLocalVisibility(ctx, world, normal, source, light.coneBias.y, ready);
            ctx.emitterEndpoint = uint2(0xffffffffu);
        }
        if (visibility != 1) return false;
    }
    incoming = light.colorIntensity.rgb * (light.colorIntensity.w * attenuation);
    return true;
}

// --- WorldSky (mirrors WorldSky.glsl) ---
constant float WL_SKY_PI = 3.14159265359f;

static inline uint wlSkySamples(thread const WorldLightContext& ctx) {
    return ctx.worldLights->header.x >> 16u;
}

static inline float3 wlSkyRay(float3 normal, float2 xi) {
    float3 n = normalize(normal);
    float3 tangent = normalize(cross(abs(n.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f), n));
    float phi = 2.0f * WL_SKY_PI * xi.y;
    return n * sqrt(1.0f - xi.x) +
           (tangent * cos(phi) + cross(n, tangent) * sin(phi)) * sqrt(xi.x);
}

static inline float3 wlSkyIncident(thread const WorldLightContext& ctx,
                                   texturecube<float> environment, sampler filtering,
                                   float3 p, float3 n, float2 xi) {
    float3 direction = wlSkyRay(n, xi);
    if (wlAnalyticDirectionalVisibility(ctx, p, n, direction, 0.0002f, ctx.worldLights->header.z == 1u) != 1)
        return float3(0.0f);
    return environment.sample(filtering, direction, level(0.0f)).rgb;
}

static inline float3 wlSkyIrradiance(thread const WorldLightContext& ctx,
                                     texturecube<float> environment, sampler filtering,
                                     float3 p, float3 n) {
    uint count = wlSkySamples(ctx);
    if (count == 0u) return float3(0.0f);
    float3 sum = float3(0.0f);
    for (uint i = 0u; i < count; ++i) {
        float2 xi = float2((float(i) + 0.5f) / float(count),
                           fract(float(reverse_bits(i)) * 2.3283064365386963e-10f + 0.137f));
        sum += wlSkyIncident(ctx, environment, filtering, p, n, xi);
    }
    return sum * (WL_SKY_PI / float(count));
}

#endif // PRIMAL_METAL_WORLD_LIGHTS_COMMON

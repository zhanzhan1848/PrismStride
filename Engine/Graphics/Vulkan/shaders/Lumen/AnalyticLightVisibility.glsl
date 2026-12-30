// Software visibility for an opaque, current, complete scene BVH. The four
// storage bindings are selected by GI_LIGHT_{TLAS,BLAS,TRIANGLE,INSTANCE}_BINDING.
// Consume 1 as visible, 0 as blocked and -1 as unknown (conservative retry).
#ifndef PRIMAL_ANALYTIC_LIGHT_VISIBILITY
#define PRIMAL_ANALYTIC_LIGHT_VISIBILITY
#ifdef GI_SURFACE_TABLE_BINDING
#include "../Lumen/WorldSurfaceHit.glsl"
#endif
#include "../Lumen/GeometryFirstHit.glsl"

bool lightFinite3(vec3 v) { return !any(isnan(v)) && !any(isinf(v)); }
bool lightFinite1(float v) { return !isnan(v) && !isinf(v); }
// Share the checked two-sided traversal used for environment escape. Its
// internal return value is an intersection, in contrast to this visibility API.
#define finite1 lightFinite1
#define finite3 lightFinite3
#include "../Lumen/OpaqueSegment.glsl"
#undef finite3
#undef finite1

bool lightSceneAvailable(bool geometryReady) {
    return geometryReady && geometryTop.data.length() > 0 &&
           geometryBottom.data.length() > 0 && geometryTriangles.data.length() > 0 &&
           geometryInstances.data.length() > 0;
}

bool lightRayOrigin(vec3 p, vec3 n, float bias, out vec3 unitNormal, out vec3 origin) {
    float nLength = length(n);
    if (!lightFinite3(p) || !lightFinite1(nLength) || nLength <= 0.0 ||
        !lightFinite1(bias) || bias < 0.0) return false;
    unitNormal = n / nLength;
    origin = p + unitNormal * bias;
    return lightFinite3(origin);
}

int lightSegmentVisibility(vec3 origin, vec3 direction, float farT) {
    // Keep the source in the middle of the traversal's 2e-5 endpoint
    // uncertainty band. An oblique slab test can round either side of the
    // exact emitter plane. Bound the parameter range so the band remains
    // representable for large scenes as well.
    float metresPerT = max(1.0, farT / 32.0);
    int hit = environmentAnyHit(origin, direction * metresPerT, 0.0, farT / metresPerT + 1e-5);
    return hit < 0 ? -1 : 1 - hit;
}

int analyticLocalVisibility(vec3 position, vec3 geometricNormal, vec3 lightPosition,
                            float receiverBias, bool geometryReady) {
    vec3 normal, origin;
    if (!lightSceneAvailable(geometryReady) || !lightFinite3(lightPosition) ||
        !lightRayOrigin(position, geometricNormal, receiverBias, normal, origin)) return -1;
    if (all(equal(lightPosition, position))) return -1;
    if (dot(normal, lightPosition - position) <= 0.0) return 0;
    // Recompute both direction and length after moving the receiver. A thin
    // blocker just beyond the source must never enter the finite query.
    vec3 segment = lightPosition - origin;
    float distanceToLight = length(segment);
    if (!lightFinite1(distanceToLight) || distanceToLight <= 0.0 ||
        dot(segment, normal) <= 0.0) return -1;
    return lightSegmentVisibility(origin, segment / distanceToLight, distanceToLight);
}

#if defined(SC_RETAINED_SUN) && defined(WORLD_STATIC_LIGHT_CELLS)
bool worldSunMissesMovers(vec3 origin, vec3 scaled, float limit);
int worldSunCellVisibility(WorldLightRecord light,vec3 world,vec3 normal,vec3 towardLight);
#endif

#ifdef SC_RETAINED_SUN
int analyticDirectionalVisibility(vec3 position, vec3 geometricNormal, vec3 towardLight,
                                  float receiverBias, bool geometryReady, bool sunCells) {
#else
int analyticDirectionalVisibility(vec3 position, vec3 geometricNormal, vec3 towardLight,
                                  float receiverBias, bool geometryReady) {
#endif
    vec3 normal, origin;
    float directionLength = length(towardLight);
    if (!lightSceneAvailable(geometryReady) || !lightFinite1(directionLength) ||
        directionLength <= 0.0 ||
        !lightRayOrigin(position, geometricNormal, receiverBias, normal, origin)) return -1;
    vec3 direction = towardLight / directionLength;
    if (dot(normal, direction) <= 0.0) return 0;
    GeometryNode root = geometryTop.data[0];
    if (!environmentNodeValid(root)) return -1;
    // The complete scene lies inside the sphere centred on the biased origin
    // through the farthest corner of the root. Extend beyond its surface so
    // a hit on a root boundary remains a definite blocker.
    float radius = length(max(abs(root.lo.xyz - origin), abs(root.hi.xyz - origin)));
    float farT = radius + max(0.001, radius * 1e-5);
    if (!lightFinite1(farT)) return -1;
#ifdef SC_RETAINED_SUN
    // A retained texel can only read or seed history if its ray misses
    // the current moving leaf. Cold rays still use the static scene table.
    bool canStore = false;
    if (scSunLeaf != 0u) {
        uint leaf = (scSunLeaf & 0x7fffffffu) - 1u;
        float scale = max(1.0, farT / 32.0);
#ifdef WORLD_STATIC_LIGHT_CELLS
        if (leaf == 0x7ffffffeu)
            canStore = sunCells && worldSunMissesMovers(origin, direction * scale, farT / scale + 1e-5);
        else
#endif
            canStore = leaf < uint(geometryTop.data.length()) && !geometryBox(geometryTop.data[leaf], origin,
                direction * scale, 0.0, farT / scale + 1e-5);
        if (canStore && (scSunLeaf >> 31u) != 0u) {
            uint saved = scSunRays.entries[scSunTexel];
            if ((saved & ~1u) == scSunStamp - 2u) {
                scSunRays.entries[scSunTexel] = scSunStamp | (saved & 1u);
                return int(saved & 1u);
            }
        }
    }
    int value = -1;
#ifdef WORLD_STATIC_LIGHT_CELLS
    if (sunCells)
        value = worldSunCellVisibility(worldLights.records[0],position,geometricNormal,towardLight);
#endif
    if (value < 0) value = lightSegmentVisibility(origin, direction, farT);
    if (canStore && value >= 0) scSunRays.entries[scSunTexel] = scSunStamp | uint(value);
    return value;
#else
    return lightSegmentVisibility(origin, direction, farT);
#endif
}

#ifdef SC_RETAINED_SUN
// Environment rays have their own direction and bias, even in a scene with a sun.
int analyticDirectionalVisibility(vec3 position, vec3 normal, vec3 towardLight,
                                  float receiverBias, bool geometryReady) {
    return analyticDirectionalVisibility(position, normal, towardLight, receiverBias, geometryReady, false);
}
#endif
#endif

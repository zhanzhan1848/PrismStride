// Metal native port of Engine/Graphics/Vulkan/Shaders/Lumen/WorldBounceReference.comp
// Frozen V5 one-bounce dynamic GI receiver integration (cosine + spotlight guided MIS,
// 8px fine-field phase splitting, 16-phase spacetimeRank64, exact depth/normal reuse).
// Optionally isolate or add the explicit second-order diffuse contribution.

#include <metal_stdlib>
using namespace metal;

#include "Lumen/SurfaceCacheData.metal"
#include "Lumen/WorldLightsCommon.metal"
#include "Lumen/WorldLightAudit.metal"

struct BounceView {
    float4x4 inverseViewProjection;
    float4   jitter;
    uint4    counts;      // x: cards, y: owners, z: sample count, w: phase flags
    float4x4 forward[16];
    float4   poses[16];
    float4   pointLow, pointHigh;
    uint4    rc, revision;
};
static_assert(sizeof(BounceView) == 1440, "BounceView ABI");

struct ReceiverHistory {
    uint4 key;
    uint4 irradiance;
};

constant float kBouncePi = 3.141592653589793f;

static inline uint packHalf2(float2 v) {
    return as_type<uint>(half2(v));
}

static inline float2 unpackHalf2(uint u) {
    return float2(as_type<half2>(u));
}

static inline float4 spotHitSphere(thread WorldLightContext& ctx, float3 receiver, GeometryNode root) {
    uint selected = 0u;
    float maxWeight = 0.0f;
    uint count = wlAnalyticCount(ctx);
    for (uint i = 0u; i < count; ++i) {
        WorldLightRecord light = ctx.worldLights->records[i];
        if (light.identity.y != 2u || light.directionOuter.w <= 0.01f || light.directionOuter.w >= 1.0f) continue;
        float3 d = light.positionRange.xyz - receiver;
        float weight = max(max(light.colorIntensity.r, light.colorIntensity.g), light.colorIntensity.b) *
                       light.colorIntensity.a / max(dot(d, d), 0.0001f);
        if (weight > maxWeight) {
            selected = i;
            maxWeight = weight;
        }
    }
    if (maxWeight <= 0.0f) return float4(0.0f);
    WorldLightRecord light = ctx.worldLights->records[selected];
    float3 origin = light.positionRange.xyz;
    float3 direction = normalize(light.directionOuter.xyz);
    float extent = length(max(abs(root.hi.xyz - origin), abs(root.lo.xyz - origin))) + 0.01f;
    if (light.positionRange.w > 0.0f) extent = min(extent, light.positionRange.w);
    float t = 0.0f;
    uint owner = 0u, primitive = 0u;
    if (wlGeometryFirstHit(ctx, origin, direction, 0.0002f, extent, t, owner, primitive) != 1) return float4(0.0f);
    float cosOuter = light.directionOuter.w;
    float radius2 = t * t * (1.0f - cosOuter * cosOuter) / (cosOuter * cosOuter);
    if (radius2 <= 1e-8f) return float4(0.0f);
    return float4(origin + t * direction, radius2);
}

static inline float4 spotFootprint(float3 receiver, float4 hit) {
    if (hit.w <= 1e-8f) return float4(0.0f);
    float3 delta = hit.xyz - receiver;
    float dist2 = dot(delta, delta);
    if (dist2 <= hit.w) return float4(0.0f);
    return float4(delta * rsqrt(dist2), sqrt(max(0.0f, 1.0f - hit.w / dist2)));
}

static inline float3 orientedDirection(float3 axis, float cosine, float angle) {
    float3 tangent = normalize(cross(abs(axis.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f), axis));
    return axis * cosine + sqrt(max(0.0f, 1.0f - cosine * cosine)) * (tangent * cos(angle) + cross(axis, tangent) * sin(angle));
}

// Return emission and coverage separately from the diffuse scattering data.
// Misses, missing cards and black surfaces cannot extend a diffuse path.
static inline float4 traceSurface(
    thread WorldLightContext& ctx,
    constant BounceView& frame,
    device const SurfaceCacheCard* cards,
    device const SurfaceCacheCardLookup* owners,
    texture2d<float> cardDepth,
    texture2d<float> cardAlbedo,
    texture2d<float> cardNormal,
    float3 origin, float3 ray, float farT,
    thread float3& p, thread float3& n, thread float3& reflectance, thread uint3& identity)
{
    identity = uint3(0u);
    p = n = reflectance = float3(0.0f);
    float t = 0.0f;
    uint owner = 0u, primitive = 0u;
    int hit = wlGeometryFirstHit(ctx, origin, ray, 0.00001f, farT, t, owner, primitive);
    if (hit == 0) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    if (hit < 0 || owner >= frame.counts.y) return float4(0.0f);

    uint materialRecord = 0u;
    float2 materialUV = float2(0.0f);
    if (!wlSurfaceUV(ctx, owner, primitive, ctx.closestBary, materialRecord, materialUV)) return float4(0.0f);
    identity = uint3(owner, materialRecord, ctx.closestFront ? 4u : 0u);
    float3 emitted = (wlEmitterExplicit(ctx, owner) || wlLightOwnsEmitter(ctx, owner))
        ? float3(0.0f)
        : wlSurfaceEmission(ctx.hitSurfaces, materialRecord, materialUV, ctx.closestFront);

    p = origin + t * ray;
    SurfaceCacheCardLookup lookup = owners[owner];
    uint limit = frame.counts.x;
    uint first = lookup._pad[0], end = lookup._pad[1];
    if (end <= first || end > limit) {
        first = 0u;
        end = limit;
    }

    float best = 1e30f;
    for (uint i = first; i < end; ++i) {
        SurfaceCacheCard c = cards[i];
        if (c.mesh_instance_id != owner) continue;
        float3 rho;
        float key;
        if (!scQueryCardCandidate(c, p, -ray, 0.0001f, cardDepth, cardAlbedo, float3(0.0f), rho, key) || key >= best)
            continue;
        float2 uv;
        if (!worldToCardUVMarginPad(p, c, uv, 1.0f / float(max(c.resolution, 1u)), 0.0f)) continue;
        uint2 xy = uint2(clamp(uv,
                               float2(float(c.atlas_offset_x), float(c.atlas_offset_y)),
                               float2(float(c.atlas_offset_x + c.resolution - 1u), float(c.atlas_offset_y + c.resolution - 1u))));
        if (cardAlbedo.read(xy, 0).a < 0.5f) continue;
        float3 materialNormal = octDecode(cardNormal.read(xy, 0).rg);
        if (dot(materialNormal, -ray) <= 0.0f) continue;
        reflectance = rho;
        n = materialNormal;
        best = key;
    }
    if (best == 1e30f) return float4(emitted, any(emitted > float3(0.0f)) ? 1.0f : 0.0f);

    return float4(emitted, 1.0f);
}

#ifdef PRIMAL_WORLD_RADIANCE_CACHE
// The request and propagation paths share world coordinates and full key packing.
static inline uint4 cellAddress(float3 p, uint side, thread float3& delta) {
    float radius = max(abs(p.x), max(abs(p.y), abs(p.z)));
    uint level = radius < 16.0f ? 0u : radius < 64.0f ? 1u : 2u;
    float3 scaled = p * (8.0f / float(1u << level));
    float3 rounded = floor(scaled + 0.5f);
    delta = scaled - rounded;
    return uint4(uint3(int3(rounded)), level | side);
}

static inline uint keyHash(uint4 coord, uint4 surface) {
    uint h = 2166136261u;
    for (uint i = 0u; i < 4u; ++i) h = (h ^ coord[i]) * 16777619u;
    for (uint i = 0u; i < 4u; ++i) h = (h ^ surface[i]) * 16777619u;
    return h ^ (h >> 16u);
}

static inline uint4 loadKey(device const uint* words) {
    return uint4(words[0], words[1], words[2], words[3]);
}

static inline float3 previousIrradiance(constant BounceView& frame, device const uint* previous,
                                        float3 p, float3 n, uint3 identity) {
    float3 delta;
    uint4 coord = cellAddress(p, identity.z, delta);
    // Match the receiving GBuffer's UNORM8 normal before comparing a card hit.
    uint normal = pack_float_to_unorm4x8(float4(n * 0.5f + 0.5f, 1.0f));
    uint4 surface = uint4(identity.x, normal, identity.y, frame.revision.x);
    uint bucket = keyHash(coord, surface);
    for (uint j = 0u; j < min(frame.rc.y, 8u); ++j) {
        device const uint* slot = previous + ((bucket + j) & (frame.rc.y - 1u)) * 16u;
        if (slot[12] == 0xffffffffu && frame.rc.z - slot[14] <= 96u && slot[11] >= 8192u &&
            all(loadKey(slot) == coord) && all(loadKey(slot + 4) == surface))
            return as_type<float3>(loadKey(slot + 8).xyz);
    }
    return float3(0.0f);
}
#endif

static inline float4 incidentRadiance(
    thread WorldLightContext& ctx,
    constant BounceView& frame,
    device const SurfaceCacheCard* cards,
    device const SurfaceCacheCardLookup* owners,
    texture2d<float> cardDepth,
    texture2d<float> cardAlbedo,
    texture2d<float> cardNormal,
    texturecube<float> diffuseSky,
    sampler skySampler,
    float3 origin,
    float3 ray,
    float farT,
    uint pathIndex,
    thread uint& rays,
    device const uint* previous = nullptr)
{
    ++rays;
    float3 p, n, reflectance;
    uint3 identity;
    float4 surface = traceSurface(ctx, frame, cards, owners, cardDepth, cardAlbedo, cardNormal,
                                  origin, ray, farT, p, n, reflectance, identity);
#ifdef PRIMAL_WORLD_RADIANCE_CACHE
    // The solve stage always evaluates explicit E2. Only the diagnostic consumer
    // converts a previous E2 publication into third-order incident radiance.
    if ((frame.counts.w & 0x2000u) != 0u && frame.rc.x == 0u) {
        float3 e = previous && any(reflectance > float3(0.0f))
            ? previousIrradiance(frame, previous, p, n, identity) : float3(0.0f);
        return float4(reflectance * e / kBouncePi, surface.a);
    }
#endif
    if (!any(reflectance > float3(0.0f))) return surface;
    float3 light = float3(0.0f);
    {
        depth2d<float> dummyDepth;
        texture2d<float> dummyTex;
        WorldLightCandidates candidates = wlLightCandidates(ctx, p);
#ifdef PRIMAL_P4_LIGHT_AUDIT
        uint stride = frame.counts.z / 16u;
        uint probe = ctx.auditCentre && pathIndex % stride == 0u ? (pathIndex % frame.counts.z) / stride : 16u;
        device uint* audit = wlAuditQuery(ctx, candidates, 2u, p, ctx.auditTile, pathIndex, probe);
#endif
        for (uint ordinal = 0u; ordinal < candidates.count; ++ordinal) {
            uint i = wlCandidateIndex(ctx, candidates, ordinal);
#ifdef PRIMAL_P4_LIGHT_AUDIT
            bool shaded = false;
#endif
            float3 L, incoming;
            uint sCount = wlLightSampleCount(ctx, i);
            for (uint sampleIndex = 0u; sampleIndex < sCount; ++sampleIndex) {
                if (wlSampleCore(ctx, i, sampleIndex, p, n, false,
                                 dummyDepth, dummyTex, dummyTex, dummyTex, dummyTex, L, incoming)) {
#ifdef PRIMAL_P4_LIGHT_AUDIT
                    shaded = true;
#endif
                    light += incoming * max(dot(n, L), 0.0f);
                }
            }
#ifdef PRIMAL_P4_LIGHT_AUDIT
            wlAuditCandidate(audit, ctx, ordinal, i, shaded);
#endif
        }
#ifdef PRIMAL_P4_LIGHT_AUDIT
        wlAuditLinear(audit, light);
#endif
    }
    if (wlSkySamples(ctx) > 0u) {
        float2 xi = fract((float(pathIndex) + 0.5f) * float2(0.754877666f, 0.569840291f));
        light += kBouncePi * wlSkyIncident(ctx, diffuseSky, skySampler, p, n, xi);
    }
    return float4(surface.rgb + reflectance * light / kBouncePi, 1.0f);
}

// Integrate the first leg independently of the order-one spotlight guide.
// At the relay, balanced cosine and cone pairs estimate E/pi. Only the
// reflectance remains before the receiver converts the mean back to E.
static inline float3 secondOrder(
    thread WorldLightContext& ctx,
    constant BounceView& frame,
    device const SurfaceCacheCard* cards,
    device const SurfaceCacheCardLookup* owners,
    texture2d<float> cardDepth,
    texture2d<float> cardAlbedo,
    texture2d<float> cardNormal,
    texturecube<float> diffuseSky,
    sampler skySampler,
    float3 origin, float3 normal, float farT, GeometryNode root, float4 sphere,
    uint index, uint count, thread uint& primaryRays, thread uint& secondaryRays)
{
    const uint strata = 32u;
    const uint pairs = 4u;
    float3 total = float3(0.0f);
    for (uint j = 0u; j < strata; ++j) {
        uint k = index + j * count;
        float u = (float(k) + 0.5f) / float(count * strata);
        float phi = fract(float(k) * 0.61803398875f + 0.137f);
        float3 ray = orientedDirection(normal, sqrt(1.0f - u), 2.0f * kBouncePi * phi);
        float3 p, n, rho;
        ++primaryRays;
        uint3 identity;
        traceSurface(ctx, frame, cards, owners, cardDepth, cardAlbedo, cardNormal, origin, ray, farT, p, n, rho, identity);
        if (!any(rho > float3(0.0f))) continue;
        float3 start = p + n * 0.0002f;
        float extent = length(max(abs(root.hi.xyz - start), abs(root.lo.xyz - start))) + 0.01f;
        float4 cone = spotFootprint(p, sphere);
        bool guided = cone.w > 0.0f && cone.w < 0.999999f;
        float3 incoming = float3(0.0f);
        for (uint t = 0u; t < (guided ? 2u * pairs : pairs); ++t) {
            uint sampleId = k * 2u * pairs + t;
            float v = (float(t % pairs) + fract(float(k) * 0.754877666f + 0.5f)) / float(pairs);
            float angle = fract(float(sampleId) * 0.569840291f + 0.25f) * 2.0f * kBouncePi;
            float3 wi = t < pairs ? orientedDirection(n, sqrt(1.0f - v), angle)
                                  : orientedDirection(cone.xyz, mix(1.0f, cone.w, v), angle);
            float pdf = max(dot(n, wi), 0.0f) / kBouncePi;
            if (pdf <= 0.0f) continue;
            float guidePdf = guided && dot(cone.xyz, wi) >= cone.w
                ? 1.0f / (2.0f * kBouncePi * (1.0f - cone.w)) : 0.0f;
            incoming += incidentRadiance(ctx, frame, cards, owners, cardDepth, cardAlbedo, cardNormal,
                                         diffuseSky, skySampler, start, wi, extent, sampleId, secondaryRays).rgb *
                        (pdf / (pdf + guidePdf));
        }
        total += rho * incoming;
    }
    return total / float(strata * pairs);
}

static inline float unitPhase(uint i) {
    return float(reverse_bits(i)) * 2.3283064365386963e-10f;
}

static inline uint bayer2x2(uint2 p) {
    uint x = p.x & 1u, y = p.y & 1u;
    return ((x ^ y) << 1u) | y;
}

static inline uint bayer4x4(uint2 p) {
    return (bayer2x2(p) << 2u) | bayer2x2(p >> 1u);
}

static inline uint spacetimeRank64(uint2 fxy, uint age) {
    return bayer2x2(fxy) + 4u * ((bayer4x4(fxy >> 1u) + age) & 15u);
}

static inline float3 worldAt(constant BounceView& frame, float2 pixel, float depth, float2 dimensions) {
    float2 ndc = (pixel + 0.5f) / dimensions * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f) - frame.jitter.xy;
    float4 h = frame.inverseViewProjection * float4(ndc, depth, 1.0f);
    return h.xyz / h.w;
}

static inline bool receiverPlane(
    constant BounceView& frame,
    depth2d<float> receiverDepth,
    int2 p, float z, int2 full, float3 world,
    thread float3& plane)
{
    float3 axis[2];
    for (int i = 0; i < 2; ++i) {
        int2 d = (i == 0) ? int2(1, 0) : int2(0, 1);
        int2 lo = p - 2 * d, hi = p + 2 * d;
        bool left = (lo.x >= 0 && lo.y >= 0);
        bool right = (hi.x < full.x && hi.y < full.y);
        if (!left && !right) return false;
        float zl1 = receiverDepth.read(uint2(clamp(p - d, int2(0), full - 1)), 0);
        float zl2 = receiverDepth.read(uint2(clamp(lo, int2(0), full - 1)), 0);
        float zr1 = receiverDepth.read(uint2(clamp(p + d, int2(0), full - 1)), 0);
        float zr2 = receiverDepth.read(uint2(clamp(hi, int2(0), full - 1)), 0);
        left = left && zl1 < 1.0f && zl2 < 1.0f;
        right = right && zr1 < 1.0f && zr2 < 1.0f;
        if (!left && !right) return false;
        float el = abs((z - zl1) - (zl1 - zl2));
        float er = abs((z - zr1) - (zr1 - zr2));
        bool useLeft = left && (!right || el < er);
        axis[i] = worldAt(frame, float2(useLeft ? lo : hi), useLeft ? zl2 : zr2, float2(full)) - world;
    }
    plane = cross(axis[0], axis[1]);
    float len2 = dot(plane, plane);
    if (!(len2 > 1e-20f)) return false;
    plane *= rsqrt(len2);
    return true;
}

kernel void worldBounceReference(
    uint3 groupId                  [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_threadgroup]],
    depth2d<float>                 receiverDepth     [[texture(0)]],
    texture2d<float>               receiverNormal    [[texture(1)]],
    texture2d<float>               cardDepth         [[texture(2)]],
    texture2d<float>               cardAlbedo        [[texture(3)]],
    texture2d<float>               cardNormal        [[texture(4)]],
    texture2d<float, access::write> outputIrradiance [[texture(5)]],
    texturecube<float>             diffuseSky        [[texture(6)]],
    sampler                        skySampler        [[sampler(0)]],

    constant BounceView&                  frame             [[buffer(0)]],
    device const SurfaceCacheCard*        cards             [[buffer(1)]],
    device const SurfaceCacheCardLookup*  owners            [[buffer(2)]],
    device const WorldLightsBuffer*       worldLights       [[buffer(3)]],
    device const GeometryNode*            geometryTop       [[buffer(4)]],
    device const GeometryNode*            geometryBottom    [[buffer(5)]],
    device const GeometryTriangle*        geometryTriangles [[buffer(6)]],
    device const GeometryInstance*        geometryInstances [[buffer(7)]],
    device const uint*                    hitSurfaces       [[buffer(8)]],
    device const uint*                    hitGeometry       [[buffer(9)]],
    device ReceiverHistory*               history           [[buffer(10)]],
    device uint*                          work              [[buffer(11)]],
    device WLGridWord*                    worldGrid         [[buffer(12)]],
    device const WorldSunShadowBuffer*    worldSun          [[buffer(13)]],
    constant WorldLightMetalMeta&         metalMeta         [[buffer(14)]])
{
    threadgroup float4 sums[64];
    threadgroup uint sharedCounts[64];
    threadgroup atomic_uint sharedSpotLane;
    threadgroup atomic_uint sharedStateFlags;
    threadgroup float4 guideCone;
    threadgroup float4 spotSphere;

    WorldLightContext ctx{};
    ctx.worldLights = worldLights;
    ctx.geometryTop = geometryTop;
    ctx.geometryBottom = geometryBottom;
    ctx.geometryTriangles = geometryTriangles;
    ctx.geometryInstances = geometryInstances;
    ctx.hitSurfaces = hitSurfaces;
    ctx.hitGeometry = hitGeometry;
    ctx.worldGrid = worldGrid;
    ctx.worldSun = worldSun;
    ctx.meta = metalMeta;
    ctx.hasShadowAtlas = false;
    ctx.hasSunBounds = true;
    ctx.emitterEndpoint = uint2(0xffffffffu);

    int2 tile = int2(groupId.xy);
    int2 full = int2(receiverDepth.get_width(), receiverDepth.get_height());
    uint2 grid = uint2(outputIrradiance.get_width(), outputIrradiance.get_height());
#ifdef PRIMAL_P4_LIGHT_AUDIT
    ctx.auditTile = groupId.xy;
    ctx.auditCentre = all(groupId.xy == grid / 2u);
#endif
    uint tileIndex = uint(tile.y) * grid.x + uint(tile.x);
    uint phase = frame.counts.w & 0xffu;
    uint tileWorkState = 0u;
    uint primaryRays = 0u, secondaryRays = 0u;
    device const uint* previous = nullptr;
    bool cacheHit = false;
    float3 cachedE = float3(0.0f);
#if defined(PRIMAL_WORLD_ONE_ONLY) || defined(PRIMAL_WORLD_RADIANCE_CACHE)
    constexpr bool extend = false;
#else
    bool extend = (frame.counts.w & 0x800u) != 0u;
#endif
#ifdef PRIMAL_WORLD_RADIANCE_CACHE
    bool useCache = frame.rc.y != 0u;
    bool onlyThird = useCache && (frame.counts.w & 0x2000u) != 0u;
    bool cacheFull = false;
    if (useCache) {
#include "Lumen/WorldRadianceCache.metal"
    }
#else
    constexpr bool useCache = false;
    constexpr bool onlyThird = false;
#endif
    bool onlySecond = (frame.counts.w & 0x1000u) != 0u;

    if ((frame.counts.w & 0x200u) != 0u && phase > 0u) {
        // Even then odd rows group the azimuth halves. All indices, seeds and
        // reductions use the logical lane. Cache jobs keep physical ownership.
#if !defined(PRIMAL_GI_GROUP_AZIMUTH) || PRIMAL_GI_GROUP_AZIMUTH
        if (!extend && !useCache && !onlySecond && !onlyThird)
            lane = (lane & 7u) | ((lane & 24u) << 1u) | ((lane & 32u) >> 2u);
#endif
        uint age = phase - 1u;
        int2 fine = int2(grid) * 8;
        int2 fxy = tile * 8 + int2(int(lane & 7u), int(lane >> 3u));
        uint at = uint(fine.x * fine.y) * age + uint(fxy.y * fine.x + fxy.x);
#ifdef PRIMAL_WORLD_RADIANCE_CACHE
        // This lane owns the same fine receiver in every phase. On overload,
        // drop old E2 contributions before reconstruction and keep marked E1.
        if (cacheFull) {
            for (uint h = 0u; h < 16u; ++h) {
                if (h == age || frame.poses[h].z < 0.5f) continue;
                uint old = uint(fine.x * fine.y) * h + uint(fxy.y * fine.x + fxy.x);
                if ((history[old].irradiance.w & 0x80000000u) == 0u) history[old].key.w = 0u;
            }
        }
#endif
        float2 off = float2((float(age) + 0.5f) / 16.0f, fract(unitPhase(age) + 1.0f / 32.0f));
        int2 fpixel = clamp(int2((float2(fxy) + off) / float2(fine) * float2(full)), int2(0), full - 1);
        float fdepth = receiverDepth.read(uint2(fpixel), 0);
        bool sceneValid = frame.counts.z > 0u && wlSceneAvailable(ctx, worldLights->header.z == 1u);
        bool laneValid = sceneValid && fdepth < 1.0f;

        float3 fp = float3(0.0f);
        float3 fn = float3(0.0f, 1.0f, 0.0f);
        uint packedRawN = 0u;
        uint depthBits = 0u;
        bool reused = false;
        float4 laneValue = float4(0.0f);

        if (lane == 0u) {
            atomic_store_explicit(&sharedSpotLane, 64u, memory_order_relaxed);
            atomic_store_explicit(&sharedStateFlags, 0u, memory_order_relaxed);
        }
        sums[lane] = float4(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (laneValid) {
            fp = worldAt(frame, float2(fpixel), fdepth, float2(full));
            float3 frawNormal = receiverNormal.read(uint2(fpixel), 0).xyz;
            fn = normalize(frawNormal * 2.0f - 1.0f);
            packedRawN = pack_float_to_unorm4x8(float4(frawNormal, 1.0f));
            depthBits = as_type<uint>(fdepth);
            atomic_fetch_or_explicit(&sharedStateFlags, 1u, memory_order_relaxed);
            if (!onlyThird && (!useCache || cacheHit) && (frame.counts.w & 0x100u) != 0u &&
                history[at].key.w == packedRawN &&
                history[at].irradiance.w == depthBits) {
                reused = true;
                uint2 stored = history[at].irradiance.xy;
                laneValue = float4(unpackHalf2(stored.x), unpackHalf2(stored.y));
            } else {
                atomic_fetch_or_explicit(&sharedStateFlags, 2u, memory_order_relaxed);
                atomic_fetch_min_explicit(&sharedSpotLane, lane, memory_order_relaxed);
                sums[lane] = float4(fp, 1.0f);
            }
        } else {
            history[at].key = uint4(0u);
            history[at].irradiance = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane == 0u) {
            uint spotLane = atomic_load_explicit(&sharedSpotLane, memory_order_relaxed);
            guideCone = (spotLane < 64u && frame.counts.z < 2048u)
                ? spotHitSphere(ctx, sums[spotLane].xyz, geometryTop[0])
                : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (laneValid && !reused) {
            float3 geom;
            if (!receiverPlane(frame, receiverDepth, fpixel, fdepth, full, fp, geom)) geom = fn;
            if (dot(geom, fn) < 0.0f) geom = -geom;
            float3 origin = fp + 0.0002f * fn;
            GeometryNode root = geometryTop[0];
            float farT = length(max(abs(root.hi.xyz - origin), abs(root.lo.xyz - origin))) + 0.01f;
            float3 tangent = normalize(cross(abs(fn.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f), fn));
            float3 bitangent = cross(fn, tangent);

            float4 localCone = float4(0.0f);
            if (guideCone.w > 1e-8f) {
                float3 delta = guideCone.xyz - fp;
                float dist2 = dot(delta, delta);
                if (dist2 > guideCone.w) {
                    localCone = float4(delta * rsqrt(dist2), sqrt(max(0.0f, 1.0f - guideCone.w / dist2)));
                }
            }
            bool guided = localCone.w > 0.0f && localCone.w < 0.999999f;

            uint count = frame.counts.z;
            uint nRays = max(count >> 6u, 1u);
            uint b = spacetimeRank64(uint2(fxy), age);
            float4 accum = float4(0.0f);
            float3 tail = float3(0.0f);
            for (uint k = 0u; k < nRays; ++k) {
                uint i = min(k * 64u + b, count - 1u);
                uint skyPath = age * count + i;
                if (extend)
                    tail += secondOrder(ctx, frame, cards, owners, cardDepth, cardAlbedo, cardNormal,
                                        diffuseSky, skySampler, origin, fn, farT, root, guideCone,
                                        i, count, primaryRays, secondaryRays);
                if (guided) {
                    uint halfCount = max(count >> 1u, 1u);
                    uint index = i % halfCount;
                    float r = (float(index) + 0.5f) / float(halfCount);
                    float azimuth = (fract(float(index) * 0.61803398875f) +
                                     (i < halfCount ? 0.137f : 0.618033989f)) * 2.0f * kBouncePi;
                    float3 ray = (i < halfCount)
                        ? orientedDirection(fn, sqrt(1.0f - r), azimuth)
                        : orientedDirection(localCone.xyz, mix(1.0f, localCone.w, r), azimuth);
                    float cosPDF = max(0.0f, dot(fn, ray)) / kBouncePi;
                    float conePDF = (dot(localCone.xyz, ray) >= localCone.w)
                        ? 1.0f / (2.0f * kBouncePi * (1.0f - localCone.w))
                        : 0.0f;
                    if (cosPDF > 0.0f) {
                        accum += incidentRadiance(ctx, frame, cards, owners, cardDepth, cardAlbedo, cardNormal,
                                                  diffuseSky, skySampler, origin, ray, farT, skyPath, primaryRays, previous) *
                                 (2.0f * cosPDF / (cosPDF + conePDF));
                    }
                } else {
                    float r2 = (float(i) + 0.5f) / float(count);
                    float angle = (unitPhase(i) + 0.137f) * 2.0f * kBouncePi;
                    float3 ray = fn * sqrt(1.0f - r2) + sqrt(r2) * (tangent * cos(angle) + bitangent * sin(angle));
                    accum += incidentRadiance(ctx, frame, cards, owners, cardDepth, cardAlbedo, cardNormal,
                                              diffuseSky, skySampler, origin, ray, farT, skyPath, primaryRays, previous);
                }
            }
            if (extend) accum.rgb = onlySecond ? tail : accum.rgb + tail;
            laneValue = accum * float4(float3(kBouncePi), 1.0f) / float(nRays);
            if (onlyThird && !cacheHit) laneValue.rgb = float3(0.0f);
            if (useCache && !onlyThird) laneValue.rgb = onlySecond ? cachedE : laneValue.rgb + cachedE;
            history[at].key = uint4(as_type<uint>(fp.x), as_type<uint>(fp.y), as_type<uint>(fp.z), packedRawN);
            history[at].irradiance = uint4(
                packHalf2(laneValue.xy),
                packHalf2(laneValue.zw),
                pack_float_to_unorm2x16(octEncode(geom)),
                useCache && !cacheHit ? (depthBits ^ 0x80000000u) : depthBits);
        }

        sums[lane] = laneValid ? laneValue : float4(0.0f);
        sharedCounts[lane] = laneValid ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (lane < stride) {
                sums[lane] += sums[lane + stride];
                sharedCounts[lane] += sharedCounts[lane + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            uint cnt = sharedCounts[0];
            outputIrradiance.write(cnt > 0u ? sums[0] / float(cnt) : float4(0.0f), uint2(tile));
            uint flags = atomic_load_explicit(&sharedStateFlags, memory_order_relaxed);
            tileWorkState = ((flags & 1u) == 0u) ? 0u : (((flags & 2u) != 0u) ? 1u : 2u);
        }
    } else {
        float2 uv = (float2(tile) + 0.5f) / float2(grid);
        int2 pixel = min(int2(uv * float2(full)), full - 1);
        uv = (float2(pixel) + 0.5f) / float2(full);
        float depth = receiverDepth.read(uint2(pixel), 0);
        uint address = (phase > 0u) ? (phase - 1u) * grid.x * grid.y + tileIndex : 0u;
        if (frame.counts.z == 0u || depth >= 1.0f || !wlSceneAvailable(ctx, worldLights->header.z == 1u)) {
            if (lane == 0u) {
                outputIrradiance.write(float4(0.0f), uint2(tile));
                if (phase > 0u) history[address].key.x = 0x7fc00000u;
                tileWorkState = 0u;
            }
        } else {
            float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f) - frame.jitter.xy;
            float4 homogeneous = frame.inverseViewProjection * float4(ndc, depth, 1.0f);
            float3 p = homogeneous.xyz / homogeneous.w;
            float3 rawNormal = receiverNormal.read(uint2(pixel), 0).xyz;
            float3 n = normalize(rawNormal * 2.0f - 1.0f);
            uint4 receiverKey = uint4(as_type<uint>(depth), as_type<uint>(rawNormal.x),
                                      as_type<uint>(rawNormal.y), as_type<uint>(rawNormal.z));
            bool legacyReused = phase > 0u && (frame.counts.w & 0x100u) != 0u &&
                                all(history[address].key == receiverKey);
            if (legacyReused) {
                if (lane == 0u) {
                    uint2 stored = history[address].irradiance.xy;
                    outputIrradiance.write(float4(unpackHalf2(stored.x), unpackHalf2(stored.y)), uint2(tile));
                    tileWorkState = 2u;
                }
            } else {
                float3 origin = p + n * 0.0002f;
                float3 tangent = normalize(cross(abs(n.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f), n));
                float3 bitangent = cross(n, tangent);
                GeometryNode root = geometryTop[0];
                float farT = length(max(abs(root.hi.xyz - origin), abs(root.lo.xyz - origin))) + 0.01f;
                float4 sum = float4(0.0f);
                float3 tail = float3(0.0f);
                uint count = frame.counts.z;
                if (lane == 0u) {
                    spotSphere = (count < 2048u) ? spotHitSphere(ctx, p, root) : float4(0.0f);
                    guideCone = spotFootprint(p, spotSphere);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                bool guided = guideCone.w > 0.0f && guideCone.w < 0.999999f;
                for (uint i = lane; i < count; i += 64u) {
                    if (extend)
                        tail += secondOrder(ctx, frame, cards, owners, cardDepth, cardAlbedo, cardNormal,
                                            diffuseSky, skySampler, origin, n, farT, root, spotSphere,
                                            i, count, primaryRays, secondaryRays);
                    if (guided) {
                        uint halfCount = count / 2u;
                        uint index = i % halfCount;
                        float r = (float(index) + 0.5f) / float(halfCount);
                        float azimuth = (fract(float(index) * 0.61803398875f) +
                                         (i < halfCount ? 0.137f : 0.618033989f)) * 2.0f * kBouncePi;
                        float3 ray = (i < halfCount)
                            ? orientedDirection(n, sqrt(1.0f - r), azimuth)
                            : orientedDirection(guideCone.xyz, mix(1.0f, guideCone.w, r), azimuth);
                        float cosPDF = max(0.0f, dot(n, ray)) / kBouncePi;
                        float conePDF = (dot(guideCone.xyz, ray) >= guideCone.w)
                            ? 1.0f / (2.0f * kBouncePi * (1.0f - guideCone.w))
                            : 0.0f;
                        if (cosPDF > 0.0f) {
                            sum += incidentRadiance(ctx, frame, cards, owners, cardDepth, cardAlbedo, cardNormal,
                                                    diffuseSky, skySampler, origin, ray, farT, i, primaryRays) *
                                   (2.0f * cosPDF / (cosPDF + conePDF));
                        }
                        continue;
                    }
                    float r2 = (float(i) + 0.5f) / float(count);
                    float angle = (unitPhase(i) + 0.137f) * 2.0f * kBouncePi;
                    float3 ray = n * sqrt(1.0f - r2) + sqrt(r2) * (tangent * cos(angle) + bitangent * sin(angle));
                    sum += incidentRadiance(ctx, frame, cards, owners, cardDepth, cardAlbedo, cardNormal,
                                            diffuseSky, skySampler, origin, ray, farT, i, primaryRays);
                }
                if (extend) sum.rgb = onlySecond ? tail : sum.rgb + tail;
                sums[lane] = sum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint stride = 32u; stride > 0u; stride /= 2u) {
                    if (lane < stride) sums[lane] += sums[lane + stride];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (lane == 0u) {
                    float4 value = sums[0] * float4(float3(kBouncePi), 1.0f) / float(count);
                    outputIrradiance.write(value, uint2(tile));
                    if (phase > 0u) {
                        history[address].key = receiverKey;
                        history[address].irradiance = uint4(packHalf2(value.xy), packHalf2(value.zw), 0u, 0u);
                    }
                    tileWorkState = 1u;
                }
            }
        }
    }

    if (lane == 0u) {
        work[tileIndex] = tileWorkState;
    }

    // Count only traced path segments. History hits, rejected directions,
    // guide construction and shadow tests do not contribute.
    if ((frame.counts.w & 0x400u) != 0u) {
        sharedCounts[lane] = primaryRays;
        sums[lane].x = float(secondaryRays);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (lane < stride) {
                sharedCounts[lane] += sharedCounts[lane + stride];
                sums[lane].x += sums[lane + stride].x;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            uint at = grid.x * grid.y + 2u * tileIndex;
            work[at] = sharedCounts[0];
            work[at + 1u] = uint(sums[0].x);
        }
    }
}

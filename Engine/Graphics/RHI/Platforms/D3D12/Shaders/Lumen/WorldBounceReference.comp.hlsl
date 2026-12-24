// Fixed-depth diffuse reference for D3D12 (HLSL 2021).
// Keep the sample sequence and depth flags in sync with WorldBounceReference.comp.

#define WORLD_TABLE_REG         t9
#define WORLD_GEOM_TOP_REG      t10
#define WORLD_GEOM_BOTTOM_REG   t11
#define WORLD_GEOM_TRIS_REG     t12
#define WORLD_GEOM_INST_REG     t13
#define WORLD_SURFACE_TABLE_REG t16
#define WORLD_SURFACE_GEOM_REG  t17
#define WORLD_GRID_REG          t20
#define WORLD_CSM_REG           t21

#include "WorldLightsCommon.hlsli"
#include "WorldLightAudit.hlsli"

Texture2D<float4>   receiverDepth    : register(t0, space0);
Texture2D<float4>   receiverNormal   : register(t1, space0);
Texture2D<float4>   cardDepth        : register(t2, space0);
Texture2D<float4>   cardAlbedo       : register(t3, space0);
Texture2D<float4>   cardNormal       : register(t4, space0);
RWTexture2D<float4> outputIrradiance : register(u5, space0);

// One compute-visible CBV (View) puts the D3D12 root constant at b1.
cbuffer TileDispatch : register(b1, space0) { uint firstRow; };

cbuffer View : register(b6, space0) {
    row_major float4x4 inverseViewProjection : packoffset(c0);
    float4             jitter                : packoffset(c4);
    uint4              counts                : packoffset(c5); // cards, owners, sample count, phase flags
    row_major float4x4 forward[16]           : packoffset(c6);
    float4             poses[16]             : packoffset(c70);
    // c86..87 are the shared point-light bounds.
    uint4              rc                    : packoffset(c88);
    uint4              revision              : packoffset(c89);
};

ByteAddressBuffer   cardsBuf   : register(t7, space0);
ByteAddressBuffer   ownersBuf  : register(t8, space0);
TextureCube<float4> diffuseSky : register(t14, space0);
SamplerState        skySampler : register(s15, space0);
RWByteAddressBuffer historyBuf : register(u18, space0);
RWByteAddressBuffer workBuf    : register(u19, space0);

groupshared float4 g_sums[64];
groupshared uint   g_sharedCounts[64];
groupshared uint   g_sharedSpotLane;
groupshared uint   g_sharedStateFlags;
groupshared float4 g_guideCone;
groupshared float4 g_spotSphere;

static const float BOUNCE_PI = 3.141592653589793f;

struct SCCard {
    float4 center;
    float4 extent;
    uint   axis_direction;
    uint   resolution;
    uint   atlas_offset_x;
    uint   atlas_offset_y;
    uint   mesh_instance_id;
    uint   static_mesh_slot;
    uint   flags;
    uint   page_card;
};

// Matches C++ SurfaceCacheCardLookup (48 bytes).
struct SCLookup {
    float4 aabb_min;
    float4 aabb_max;
    uint   card_start;
    uint   card_count;
    uint   _pad0;
    uint   _pad1;
};

SCCard wbLoadCard(uint idx) {
    uint off = idx * 64u;
    SCCard c;
    c.center = asfloat(cardsBuf.Load4(off + 0u));
    c.extent = asfloat(cardsBuf.Load4(off + 16u));
    uint4 m0 = cardsBuf.Load4(off + 32u);
    uint4 m1 = cardsBuf.Load4(off + 48u);
    c.axis_direction   = m0.x;
    c.resolution       = m0.y;
    c.atlas_offset_x   = m0.z;
    c.atlas_offset_y   = m0.w;
    c.mesh_instance_id = m1.x;
    c.static_mesh_slot = m1.y;
    c.flags            = m1.z;
    c.page_card        = m1.w;
    return c;
}

SCLookup wbLoadLookup(uint owner) {
    uint off = owner * 48u;
    SCLookup l;
    l.aabb_min = asfloat(ownersBuf.Load4(off + 0u));
    l.aabb_max = asfloat(ownersBuf.Load4(off + 16u));
    uint4 meta = ownersBuf.Load4(off + 32u);
    l.card_start = meta.x;
    l.card_count = meta.y;
    l._pad0 = meta.z;
    l._pad1 = meta.w;
    return l;
}

uint wbPackHalf2x16(float2 v) {
    return (f32tof16(v.x) & 0xffffu) | ((f32tof16(v.y) & 0xffffu) << 16u);
}

float2 wbUnpackHalf2x16(uint p) {
    return float2(f16tof32(p & 0xffffu), f16tof32((p >> 16u) & 0xffffu));
}

uint wbPackUnorm4x8(float4 v) {
    uint4 q = uint4(round(clamp(v, 0.0f, 1.0f) * 255.0f));
    return q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
}

uint wbPackUnorm2x16(float2 v) {
    uint2 q = uint2(round(clamp(v, 0.0f, 1.0f) * 65535.0f));
    return q.x | (q.y << 16u);
}

float2 wbOctEncode(float3 n) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    float2 r = n.xy / max(l1, 1e-12f);
    if (n.z < 0.0f) {
        r = (1.0f - abs(r.yx)) * float2(r.x >= 0.0f ? 1.0f : -1.0f, r.y >= 0.0f ? 1.0f : -1.0f);
    }
    return r * 0.5f + 0.5f;
}

float3 wbOctDecode(float2 f) {
    f = f * 2.0f - 1.0f;
    float3 n = float3(f.x, f.y, 1.0f - abs(f.x) - abs(f.y));
    float t = clamp(-n.z, 0.0f, 1.0f);
    n.xy += lerp(float2(t, t), float2(-t, -t), step(float2(0.0f, 0.0f), n.xy));
    return normalize(n);
}

float3 wbCardNormalDir(SCCard c) {
    uint axis = c.axis_direction & 0xffu;
    uint dir  = (c.axis_direction >> 8u) & 0xffu;
    float s = (dir > 0u) ? 1.0f : -1.0f;
    if (axis == 0u) return float3(s, 0.0f, 0.0f);
    if (axis == 1u) return float3(0.0f, s, 0.0f);
    return float3(0.0f, 0.0f, s);
}

float3 wbCardTexelToWorld(uint2 atlasUV, float depth, SCCard card) {
    float u = (float(atlasUV.x - card.atlas_offset_x) + 0.5f) / float(card.resolution);
    float v = (float(atlasUV.y - card.atlas_offset_y) + 0.5f) / float(card.resolution);
    uint axis = card.axis_direction & 0xffu;
    uint dir  = (card.axis_direction >> 8u) & 0xffu;
    float s = (dir > 0u) ? 1.0f : -1.0f;
    float3 localPos;
    if (axis == 0u) {
        localPos = float3(s * depth, (u - 0.5f) * card.extent.y * 2.0f, (v - 0.5f) * card.extent.z * 2.0f);
    } else if (axis == 1u) {
        localPos = float3((u - 0.5f) * card.extent.x * 2.0f, s * depth, (v - 0.5f) * card.extent.z * 2.0f);
    } else {
        localPos = float3((u - 0.5f) * card.extent.x * 2.0f, (v - 0.5f) * card.extent.y * 2.0f, s * depth);
    }
    return localPos + card.center.xyz;
}

bool wbWorldToCardUVMarginPad(float3 worldPos, SCCard card, out float2 atlasUV, float marginUV, float padM) {
    atlasUV = float2(0.0f, 0.0f);
    if (card.resolution == 0u) return false;
    float3 local = worldPos - card.center.xyz;
    uint axis = card.axis_direction & 0xffu;
    uint dir  = (card.axis_direction >> 8u) & 0xffu;
    float s = (dir > 0u) ? 1.0f : -1.0f;
    float u = 0.0f, v = 0.0f, depth = 0.0f;
    if (axis == 0u) {
        if (card.extent.y <= 0.0f || card.extent.z <= 0.0f) return false;
        depth = local.x * s;
        u = local.y / (2.0f * card.extent.y) + 0.5f;
        v = local.z / (2.0f * card.extent.z) + 0.5f;
    } else if (axis == 1u) {
        if (card.extent.x <= 0.0f || card.extent.z <= 0.0f) return false;
        depth = local.y * s;
        u = local.x / (2.0f * card.extent.x) + 0.5f;
        v = local.z / (2.0f * card.extent.z) + 0.5f;
    } else {
        if (card.extent.x <= 0.0f || card.extent.y <= 0.0f) return false;
        depth = local.z * s;
        u = local.x / (2.0f * card.extent.x) + 0.5f;
        v = local.y / (2.0f * card.extent.y) + 0.5f;
    }
    if (depth < 0.0f) return false;
    float padU = 0.0f, padV = 0.0f;
    if (padM > 0.0f) {
        float eu = (axis == 0u) ? card.extent.y : card.extent.x;
        float ev = (axis == 2u) ? card.extent.y : card.extent.z;
        padU = (eu > 1e-4f) ? padM / (eu * 2.0f) : 0.0f;
        padV = (ev > 1e-4f) ? padM / (ev * 2.0f) : 0.0f;
    }
    if (u < -marginUV - padU || u >= 1.0f + marginUV + padU ||
        v < -marginUV - padV || v >= 1.0f + marginUV + padV) return false;
    float uc = clamp(u, 0.0f, 0.999999f);
    float vc = clamp(v, 0.0f, 0.999999f);
    atlasUV = float2(float(card.atlas_offset_x) + uc * float(card.resolution),
                     float(card.atlas_offset_y) + vc * float(card.resolution));
    return true;
}

bool wbQueryCardCandidate(SCCard c, float3 hitPos, float3 surfaceFacing, float tolFloor,
                          out float3 outAlbedo, out float outKey) {
    outAlbedo = float3(0.0f, 0.0f, 0.0f);
    outKey = 1e30f;
    float2 atlasUV;
    if (!wbWorldToCardUVMarginPad(hitPos, c, atlasUV, 1.0f / float(max(c.resolution, 1u)), 0.0f))
        return false;
    float3 n = wbCardNormalDir(c);
    if (dot(n, surfaceFacing) >= 0.0f) return false;
    uint2 texel = uint2(clamp(atlasUV, float2(0.0f, 0.0f),
                              float2(float(c.atlas_offset_x + c.resolution - 1u),
                                     float(c.atlas_offset_y + c.resolution - 1u))));
    float depth = cardDepth.Load(int3(int2(texel), 0)).r;
    if (isnan(depth) || isinf(depth) || depth < 0.0f) return false;
    float3 captured = wbCardTexelToWorld(texel, depth, c);
    float3 delta = captured - hitPos;
    float along = dot(delta, n);
    float perp = length(delta - n * along);
    float footprint = length(c.extent.xyz) / float(max(c.resolution, 1u));
    float tolAlong = tolFloor + footprint;
    float tolPerp = max(footprint * 1.5f, tolFloor);
    if (abs(along) > tolAlong || perp > tolPerp) return false;
    float3 col = cardAlbedo.Load(int3(int2(texel), 0)).rgb;
    if (any(isnan(col)) || any(isinf(col))) return false;
    outAlbedo = col;
    outKey = perp + 0.5f * abs(along);
    return true;
}

float4 wbSpotHitSphere(float3 receiver, WLNode root) {
    uint selected = 0u;
    float maxWeight = 0.0f;
    uint analytic = wlAnalyticCount();
    for (uint i = 0u; i < analytic; ++i) {
        WorldLightRecord light = wlLoadLight(i);
        if (light.identity.y != 2u || light.directionOuter.w <= 0.01f || light.directionOuter.w >= 1.0f) continue;
        float3 d = light.positionRange.xyz - receiver;
        float weight = max(max(light.colorIntensity.r, light.colorIntensity.g), light.colorIntensity.b) *
                       light.colorIntensity.w / max(dot(d, d), 0.0001f);
        if (weight > maxWeight) { selected = i; maxWeight = weight; }
    }
    if (maxWeight <= 0.0f) return float4(0.0f, 0.0f, 0.0f, 0.0f);
    WorldLightRecord light = wlLoadLight(selected);
    float3 origin = light.positionRange.xyz;
    float3 direction = normalize(light.directionOuter.xyz);
    float extent = length(max(abs(root.hi.xyz - origin), abs(root.lo.xyz - origin))) + 0.01f;
    if (light.positionRange.w > 0.0f) extent = min(extent, light.positionRange.w);
    WLHit h;
    if (wlGeometryFirstHit(origin, direction, 0.0002f, extent, h) != 1) return float4(0.0f, 0.0f, 0.0f, 0.0f);
    float cosOuter = light.directionOuter.w;
    float radius2 = h.t * h.t * (1.0f - cosOuter * cosOuter) / (cosOuter * cosOuter);
    if (radius2 <= 1e-8f) return float4(0.0f, 0.0f, 0.0f, 0.0f);
    return float4(origin + h.t * direction, radius2);
}

float4 wbSpotFootprint(float3 receiver, float4 hit) {
    if (hit.w <= 1e-8f) return float4(0.0f, 0.0f, 0.0f, 0.0f);
    float3 delta = hit.xyz - receiver;
    float dist2 = dot(delta, delta);
    if (dist2 <= hit.w) return float4(0.0f, 0.0f, 0.0f, 0.0f);
    return float4(delta * rsqrt(dist2), sqrt(max(0.0f, 1.0f - hit.w / dist2)));
}

float3 wbOrientedDirection(float3 axis, float cosine, float angle) {
    float3 tangent = normalize(cross(abs(axis.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f), axis));
    return axis * cosine + sqrt(max(0.0f, 1.0f - cosine * cosine)) * (tangent * cos(angle) + cross(axis, tangent) * sin(angle));
}

#ifdef PRIMAL_P4_LIGHT_AUDIT
static uint2 g_wlAuditTile;
static bool g_wlAuditCentre;
#endif

// Emission and coverage are distinct from the material used to extend a path.
float4 wbTraceSurface(float3 origin, float3 ray, float farT, out float3 p, out float3 n,
                      out float3 reflectance, out uint3 identity) {
    identity = uint3(0u, 0u, 0u);
    p = n = reflectance = 0.0f;
    WLHit h;
    int hit = wlGeometryFirstHit(origin, ray, 0.00001f, farT, h);
    if (hit == 0) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    uint ownerCap = min(counts.y, byteSize(ownersBuf) / 48u);
    if (hit < 0 || h.owner >= ownerCap) return float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint matRec;
    float2 matUV;
    if (!wlSurfaceUV(h.owner, h.primitive, h.bary, matRec, matUV)) return float4(0.0f, 0.0f, 0.0f, 0.0f);
    identity = uint3(h.owner, matRec, h.front ? 4u : 0u);
    float3 emitted = (wlEmitterExplicit(h.owner) || wlLightOwnsEmitter(h.owner))
        ? float3(0.0f, 0.0f, 0.0f)
        : wlSurfaceEmission(matRec, matUV, h.front);
    p = origin + h.t * ray;
    SCLookup lookup = wbLoadLookup(h.owner);
    uint limit = min(counts.x, byteSize(cardsBuf) / 64u);
    uint first = lookup._pad0, end = lookup._pad1;
    if (end <= first || end > limit) { first = 0u; end = limit; }
    float best = 1e30f;
    for (uint i = first; i < end; ++i) {
        SCCard c = wbLoadCard(i);
        if (c.mesh_instance_id != h.owner) continue;
        float3 rho;
        float key;
        if (!wbQueryCardCandidate(c, p, -ray, 0.0001f, rho, key) || key >= best) continue;
        float2 uv;
        if (!wbWorldToCardUVMarginPad(p, c, uv, 1.0f / float(max(c.resolution, 1u)), 0.0f)) continue;
        int2 xy = int2(clamp(uv, float2(float(c.atlas_offset_x), float(c.atlas_offset_y)),
                             float2(float(c.atlas_offset_x + c.resolution - 1u),
                                    float(c.atlas_offset_y + c.resolution - 1u))));
        if (cardAlbedo.Load(int3(xy, 0)).a < 0.5f) continue;
        float3 matN = wbOctDecode(cardNormal.Load(int3(xy, 0)).rg);
        if (dot(matN, -ray) <= 0.0f) continue;
        reflectance = rho; n = matN; best = key;
    }
    if (best == 1e30f) return float4(emitted, any(emitted > float3(0.0f, 0.0f, 0.0f)) ? 1.0f : 0.0f);
    return float4(emitted, 1.0f);
}

uint4 wbCacheCell(float3 p, uint side) {
    float radius = max(abs(p.x), max(abs(p.y), abs(p.z)));
    uint level = radius < 16.0f ? 0u : radius < 64.0f ? 1u : 2u;
    float3 rounded = floor(p * (8.0f / float(1u << level)) + 0.5f);
    return uint4(int3(rounded), level | side);
}

uint wbCacheHash(uint4 coord, uint4 surface) {
    uint h = 2166136261u;
    [unroll] for (uint i = 0u; i < 4u; ++i) h = (h ^ coord[i]) * 16777619u;
    [unroll] for (uint i = 0u; i < 4u; ++i) h = (h ^ surface[i]) * 16777619u;
    return h ^ (h >> 16u);
}

float3 wbPreviousIrradiance(float3 p, float3 n, uint3 identity) {
    if (revision.y == 0u) return 0.0f;
    uint4 coord = wbCacheCell(p, identity.z);
    uint normal = wbPackUnorm4x8(float4(n * 0.5f + 0.5f, 1.0f));
    uint4 surface = uint4(identity.x, normal, identity.y, revision.x);
    uint bucket = wbCacheHash(coord, surface);
    uint width, height;
    outputIrradiance.GetDimensions(width, height);
    uint base = (3u + 16u * 64u) * width * height + 16u + 16u * rc.y * (1u - (rc.z & 1u));
    for (uint j = 0u; j < min(rc.y, 8u); ++j) {
        uint slot = base + ((bucket + j) & (rc.y - 1u)) * 16u;
        if (workBuf.Load(4u * (slot + 12u)) == 0xffffffffu &&
            rc.z - workBuf.Load(4u * (slot + 14u)) <= 96u &&
            workBuf.Load(4u * (slot + 11u)) >= 8192u &&
            all(workBuf.Load4(4u * slot) == coord) &&
            all(workBuf.Load4(4u * (slot + 4u)) == surface))
            return asfloat(workBuf.Load3(4u * (slot + 8u)));
    }
    return 0.0f;
}

float4 wbIncidentRadiance(float3 origin, float3 ray, float farT, uint pathIndex, inout uint rays) {
    ++rays;
    float3 p, n, reflectance;
    uint3 identity;
    float4 surface = wbTraceSurface(origin, ray, farT, p, n, reflectance, identity);
    if ((counts.w & 0x2000u) != 0u && rc.x == 0u) {
        float3 e = any(reflectance > 0.0f) ? wbPreviousIrradiance(p, n, identity) : 0.0f;
        return float4(reflectance * e / BOUNCE_PI, surface.a);
    }
    float3 light = float3(0.0f, 0.0f, 0.0f);
    if (any(reflectance > float3(0.0f, 0.0f, 0.0f))) {
        WorldLightCandidates cands = wlLightCandidates(p);
#ifdef PRIMAL_P4_LIGHT_AUDIT
        uint stride = counts.z / 16u;
        uint probe = g_wlAuditCentre && pathIndex % stride == 0u ? (pathIndex % counts.z) / stride : 16u;
        uint audit = wlAuditQuery(cands, p, g_wlAuditTile, pathIndex, probe);
#endif
        for (uint ord = 0u; ord < cands.count; ++ord) {
            uint li = wlCandidateIndex(cands, ord);
#ifdef PRIMAL_P4_LIGHT_AUDIT
            bool shaded = false;
#endif
            uint sc = wlLightSampleCount(li);
            for (uint si = 0u; si < sc; ++si) {
                float3 L, inc;
                if (!wlSampleLight(li, si, p, n, L, inc)) continue;
#ifdef PRIMAL_P4_LIGHT_AUDIT
                shaded = true;
#endif
                light += inc * max(dot(n, L), 0.0f);
            }
#ifdef PRIMAL_P4_LIGHT_AUDIT
            wlAuditCandidate(audit, ord, li, shaded);
#endif
        }
#ifdef PRIMAL_P4_LIGHT_AUDIT
        wlAuditLinear(audit, light);
#endif
    }
    if ((wlTableHeader().x >> 16u) > 0u && any(reflectance > float3(0.0f, 0.0f, 0.0f))) {
        float2 xi = frac((float(pathIndex) + 0.5f) * float2(0.754877666f, 0.569840291f));
        light += BOUNCE_PI * wlSkyIncident(diffuseSky, skySampler, p, n, xi);
    }
    return float4(surface.rgb + reflectance * light / BOUNCE_PI, surface.a);
}

// Trace an independent cosine first leg. Balanced cosine/spot pairs at the
// relay estimate E/pi, leaving just the relay's reflectance to apply.
float3 wbSecondOrder(float3 origin, float3 normal, float farT, WLNode root, float4 sphere,
                     uint index, uint count, inout uint primaryRays, inout uint secondaryRays) {
    const uint strata = 32u;
    const uint pairs = 4u;
    float3 total = 0.0f;
    [loop]
    for (uint j = 0u; j < strata; ++j) {
        uint k = index + j * count;
        float u = (float(k) + 0.5f) / float(count * strata);
        float phi = frac(float(k) * 0.61803398875f + 0.137f);
        float3 ray = wbOrientedDirection(normal, sqrt(1.0f - u), 2.0f * BOUNCE_PI * phi);
        float3 p, n, rho;
        uint3 identity;
        ++primaryRays;
        wbTraceSurface(origin, ray, farT, p, n, rho, identity);
        if (!any(rho > 0.0f)) continue;
        float3 start = p + n * 0.0002f;
        float extent = length(max(abs(root.hi.xyz - start), abs(root.lo.xyz - start))) + 0.01f;
        float4 cone = wbSpotFootprint(p, sphere);
        bool guided = cone.w > 0.0f && cone.w < 0.999999f;
        float3 incoming = 0.0f;
        [loop]
        for (uint t = 0u; t < (guided ? 2u * pairs : pairs); ++t) {
            uint sampleId = k * 2u * pairs + t;
            float v = (float(t % pairs) + frac(float(k) * 0.754877666f + 0.5f)) / float(pairs);
            float angle = frac(float(sampleId) * 0.569840291f + 0.25f) * 2.0f * BOUNCE_PI;
            float3 wi = t < pairs ? wbOrientedDirection(n, sqrt(1.0f - v), angle)
                                  : wbOrientedDirection(cone.xyz, lerp(1.0f, cone.w, v), angle);
            float pdf = max(dot(n, wi), 0.0f) / BOUNCE_PI;
            if (pdf <= 0.0f) continue;
            float guidePdf = guided && dot(cone.xyz, wi) >= cone.w
                ? 1.0f / (2.0f * BOUNCE_PI * (1.0f - cone.w)) : 0.0f;
            incoming += wbIncidentRadiance(start, wi, extent, sampleId, secondaryRays).rgb * (pdf / (pdf + guidePdf));
        }
        total += rho * incoming;
    }
    return total / float(strata * pairs);
}

float wbUnitPhase(uint i) { return float(reversebits(i)) * 2.3283064365386963e-10f; }
uint wbBayer2x2(uint2 p) { uint x = p.x & 1u, y = p.y & 1u; return ((x ^ y) << 1u) | y; }
uint wbBayer4x4(uint2 p) { return (wbBayer2x2(p) << 2u) | wbBayer2x2(p >> 1u); }
uint wbSpacetimeRank64(uint2 fxy, uint age) { return wbBayer2x2(fxy) + 4u * ((wbBayer4x4(fxy >> 1u) + age) & 15u); }

float3 wbWorldAt(float2 pixel, float depth, float2 dimensions) {
    float2 ndc = (pixel + 0.5f) / dimensions * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f) - jitter.xy;
    float4 h = mul(float4(ndc, depth, 1.0f), inverseViewProjection);
    return h.xyz / h.w;
}

bool wbReceiverPlane(int2 p, float z, int2 full, float3 world, out float3 plane) {
    plane = float3(0.0f, 1.0f, 0.0f);
    float3 axis[2];
    [unroll]
    for (int i = 0; i < 2; ++i) {
        int2 d = (i == 0) ? int2(1, 0) : int2(0, 1);
        int2 lo = p - 2 * d, hi = p + 2 * d;
        bool left  = all(lo >= int2(0, 0));
        bool right = all(hi < full);
        if (!left && !right) return false;
        float zl1 = receiverDepth.Load(int3(clamp(p - d, int2(0, 0), full - 1), 0)).r;
        float zl2 = receiverDepth.Load(int3(clamp(lo,    int2(0, 0), full - 1), 0)).r;
        float zr1 = receiverDepth.Load(int3(clamp(p + d, int2(0, 0), full - 1), 0)).r;
        float zr2 = receiverDepth.Load(int3(clamp(hi,    int2(0, 0), full - 1), 0)).r;
        left  = left  && zl1 < 1.0f && zl2 < 1.0f;
        right = right && zr1 < 1.0f && zr2 < 1.0f;
        if (!left && !right) return false;
        float el = abs((z - zl1) - (zl1 - zl2));
        float er = abs((z - zr1) - (zr1 - zr2));
        bool useLeft = left && (!right || el < er);
        axis[i] = wbWorldAt(float2(useLeft ? lo : hi), useLeft ? zl2 : zr2, float2(full)) - world;
    }
    plane = cross(axis[0], axis[1]);
    float len2 = dot(plane, plane);
    if (!(len2 > 1e-20f)) return false;
    plane *= rsqrt(len2);
    return true;
}

[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex) {
    groupID.y += firstRow;
    int2 tile = int2(groupID.xy);
    uint fullW, fullH, gridW, gridH;
    receiverDepth.GetDimensions(fullW, fullH);
    outputIrradiance.GetDimensions(gridW, gridH);
    int2 full = int2(int(fullW), int(fullH));
    uint2 grid = uint2(gridW, gridH);
#ifdef PRIMAL_P4_LIGHT_AUDIT
    g_wlAuditTile = groupID.xy;
    g_wlAuditCentre = all(groupID.xy == grid / 2u);
#endif
    uint tileIndex = uint(tile.y) * grid.x + uint(tile.x);
    uint phase = counts.w & 0xffu;
    uint tileWorkState = 0u;
    uint primaryRays = 0u, secondaryRays = 0u;
    bool extend = rc.y == 0u && (counts.w & 0x800u) != 0u;
    bool onlyThird = (counts.w & 0x2000u) != 0u;
    bool onlySecond = (counts.w & 0x1000u) != 0u;

    // tileIndex includes firstRow for every stage, including cache update jobs.
#include "WorldRadianceCache.hlsli"

    if ((counts.w & 0x200u) != 0u && phase > 0u) {
        // Even then odd rows group the azimuth halves. All indices, seeds and
        // reductions use the logical lane. Cache jobs keep physical ownership.
#if !defined(PRIMAL_GI_GROUP_AZIMUTH) || PRIMAL_GI_GROUP_AZIMUTH
        if (!extend && rc.y == 0u && !onlySecond && !onlyThird)
            lane = (lane & 7u) | ((lane & 24u) << 1u) | ((lane & 32u) >> 2u);
#endif
        uint age = phase - 1u;
        int2 fine = int2(grid) * 8;
        int2 fxy = tile * 8 + int2(int(lane & 7u), int(lane >> 3u));
        uint phaseSize = uint(fine.x * fine.y);
        uint sampleIndex = uint(fxy.y * fine.x + fxy.x);
        uint at = phaseSize * age + sampleIndex;
        if (cacheFull) {
            // Each lane owns this fine sample across phases. Keep E1-only records
            // (depth sign bit set) and drop old E2 before reconstruction.
            for (uint h = 0u; h < 16u; ++h) {
                if (h == age || poses[h].z <= 0.5f) continue;
                uint prior = (phaseSize * h + sampleIndex) * 32u;
                if ((historyBuf.Load(prior + 28u) & 0x80000000u) == 0u)
                    historyBuf.Store(prior + 12u, 0u);
            }
        }
        float2 off = float2((float(age) + 0.5f) / 16.0f, frac(wbUnitPhase(age) + 1.0f / 32.0f));
        int2 fpixel = clamp(int2((float2(fxy) + off) / float2(fine) * float2(full)), int2(0, 0), full - 1);
        float fdepth = receiverDepth.Load(int3(fpixel, 0)).r;
        bool sceneValid = counts.z > 0u && wlSceneAvailable(wlTableHeader().z == 1u);
        bool laneValid = sceneValid && fdepth < 1.0f;

        float3 fp = float3(0.0f, 0.0f, 0.0f);
        float3 fn = float3(0.0f, 1.0f, 0.0f);
        uint packedRawN = 0u, depthBits = 0u;
        bool reused = false;
        float4 laneValue = float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (lane == 0u) {
            g_sharedSpotLane = 64u;
            g_sharedStateFlags = 0u;
        }
        g_sums[lane] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        GroupMemoryBarrierWithGroupSync();

        if (laneValid) {
            fp = wbWorldAt(float2(fpixel), fdepth, float2(full));
            float3 frawNormal = receiverNormal.Load(int3(fpixel, 0)).xyz;
            fn = normalize(frawNormal * 2.0f - 1.0f);
            packedRawN = wbPackUnorm4x8(float4(frawNormal, 1.0f));
            depthBits = asuint(fdepth);
            InterlockedOr(g_sharedStateFlags, 1u);
            uint4 histKey = historyBuf.Load4(at * 32u);
            uint4 histIrr = historyBuf.Load4(at * 32u + 16u);
            if (!onlyThird && (rc.y == 0u || cacheHit) && (counts.w & 0x100u) != 0u &&
                histKey.w == packedRawN && histIrr.w == depthBits) {
                reused = true;
                laneValue = float4(wbUnpackHalf2x16(histIrr.x), wbUnpackHalf2x16(histIrr.y));
            } else {
                InterlockedOr(g_sharedStateFlags, 2u);
                InterlockedMin(g_sharedSpotLane, lane);
                g_sums[lane] = float4(fp, 1.0f);
            }
        } else {
            historyBuf.Store4(at * 32u, uint4(0u, 0u, 0u, 0u));
            historyBuf.Store4(at * 32u + 16u, uint4(0u, 0u, 0u, 0u));
        }
        GroupMemoryBarrierWithGroupSync();

        if (lane == 0u) {
            g_guideCone = (g_sharedSpotLane < 64u && counts.z < 2048u)
                ? wbSpotHitSphere(g_sums[g_sharedSpotLane].xyz, wlLoadTopNode(0u))
                : float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        GroupMemoryBarrierWithGroupSync();

        if (laneValid && !reused) {
            float3 geom;
            if (!wbReceiverPlane(fpixel, fdepth, full, fp, geom)) geom = fn;
            if (dot(geom, fn) < 0.0f) geom = -geom;
            float3 origin = fp + 0.0002f * fn;
            WLNode root = wlLoadTopNode(0u);
            float farT = length(max(abs(root.hi.xyz - origin), abs(root.lo.xyz - origin))) + 0.01f;
            float3 tangent = normalize(cross(abs(fn.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f), fn));
            float3 bitangent = cross(fn, tangent);

            float4 localCone = float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (g_guideCone.w > 1e-8f) {
                float3 delta = g_guideCone.xyz - fp;
                float dist2 = dot(delta, delta);
                if (dist2 > g_guideCone.w) {
                    localCone = float4(delta * rsqrt(dist2), sqrt(max(0.0f, 1.0f - g_guideCone.w / dist2)));
                }
            }
            bool guided = localCone.w > 0.0f && localCone.w < 0.999999f;

            uint count = counts.z;
            uint nRays = max(count >> 6u, 1u);
            uint b = wbSpacetimeRank64(uint2(fxy), age);
            float4 accum = float4(0.0f, 0.0f, 0.0f, 0.0f);
            float3 tail = 0.0f;
            for (uint k = 0u; k < nRays; ++k) {
                uint i = min(k * 64u + b, count - 1u);
                uint skyPath = age * count + i;
                if (extend)
                    tail += wbSecondOrder(origin, fn, farT, root, g_guideCone, i, count, primaryRays, secondaryRays);
                if (guided) {
                    uint halfCount = max(count >> 1u, 1u);
                    uint idx = i % halfCount;
                    float r = (float(idx) + 0.5f) / float(halfCount);
                    float azimuth = (frac(float(idx) * 0.61803398875f) +
                                     (i < halfCount ? 0.137f : 0.618033989f)) * 2.0f * BOUNCE_PI;
                    float3 ray = (i < halfCount)
                        ? wbOrientedDirection(fn, sqrt(1.0f - r), azimuth)
                        : wbOrientedDirection(localCone.xyz, lerp(1.0f, localCone.w, r), azimuth);
                    float cosPDF = max(0.0f, dot(fn, ray)) / BOUNCE_PI;
                    float conePDF = dot(localCone.xyz, ray) >= localCone.w
                        ? 1.0f / (2.0f * BOUNCE_PI * (1.0f - localCone.w)) : 0.0f;
                    if (cosPDF > 0.0f) {
                        accum += wbIncidentRadiance(origin, ray, farT, skyPath, primaryRays) * (2.0f * cosPDF / (cosPDF + conePDF));
                    }
                } else {
                    float r2 = (float(i) + 0.5f) / float(count);
                    float angle = (wbUnitPhase(i) + 0.137f) * 2.0f * BOUNCE_PI;
                    float3 ray = fn * sqrt(1.0f - r2) + sqrt(r2) * (tangent * cos(angle) + bitangent * sin(angle));
                    accum += wbIncidentRadiance(origin, ray, farT, skyPath, primaryRays);
                }
            }
            if (extend) accum.rgb = onlySecond ? tail : accum.rgb + tail;
            laneValue = accum * float4(BOUNCE_PI, BOUNCE_PI, BOUNCE_PI, 1.0f) / float(nRays);
            if (onlyThird && !cacheHit) laneValue.rgb = float3(0.0f, 0.0f, 0.0f);
            if (rc.y != 0u && !onlyThird) laneValue.rgb = onlySecond ? cachedE : laneValue.rgb + cachedE;
            historyBuf.Store4(at * 32u, uint4(asuint(fp.x), asuint(fp.y), asuint(fp.z), packedRawN));
            historyBuf.Store4(at * 32u + 16u, uint4(
                wbPackHalf2x16(laneValue.xy),
                wbPackHalf2x16(laneValue.zw),
                wbPackUnorm2x16(wbOctEncode(geom)),
                rc.y != 0u && !cacheHit ? (depthBits ^ 0x80000000u) : depthBits));
        }

        g_sums[lane] = laneValid ? laneValue : float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_sharedCounts[lane] = laneValid ? 1u : 0u;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (lane < stride) {
                g_sums[lane] += g_sums[lane + stride];
                g_sharedCounts[lane] += g_sharedCounts[lane + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u) {
            uint cnt = g_sharedCounts[0];
            outputIrradiance[uint2(tile)] = cnt > 0u ? (g_sums[0] / float(cnt)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
            tileWorkState = (g_sharedStateFlags & 1u) == 0u ? 0u : ((g_sharedStateFlags & 2u) != 0u ? 1u : 2u);
        }
    } else {
        float2 uv = (float2(tile) + 0.5f) / float2(grid);
        int2 pixel = min(int2(uv * float2(full)), full - 1);
        uv = (float2(pixel) + 0.5f) / float2(full);
        float depth = receiverDepth.Load(int3(pixel, 0)).r;
        uint address = phase > 0u ? (phase - 1u) * grid.x * grid.y + tileIndex : 0u;
        if (counts.z == 0u || depth >= 1.0f || !wlSceneAvailable(wlTableHeader().z == 1u)) {
            if (lane == 0u) {
                outputIrradiance[uint2(tile)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (phase > 0u) historyBuf.Store(address * 32u, 0x7fc00000u);
                tileWorkState = 0u;
            }
        } else {
            float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f) - jitter.xy;
            float4 h = mul(float4(ndc, depth, 1.0f), inverseViewProjection);
            float3 p = h.xyz / h.w;
            float3 rawNormal = receiverNormal.Load(int3(pixel, 0)).xyz;
            float3 n = normalize(rawNormal * 2.0f - 1.0f);
            uint4 receiverKey = asuint(float4(depth, rawNormal));
            uint4 storedKey = historyBuf.Load4(address * 32u);
            bool legacyReused = phase > 0u && (counts.w & 0x100u) != 0u && all(storedKey == receiverKey);
            if (legacyReused) {
                if (lane == 0u) {
                    uint4 storedIrr = historyBuf.Load4(address * 32u + 16u);
                    outputIrradiance[uint2(tile)] = float4(wbUnpackHalf2x16(storedIrr.x), wbUnpackHalf2x16(storedIrr.y));
                    tileWorkState = 2u;
                }
            } else {
                float3 origin = p + n * 0.0002f;
                float3 tangent = normalize(cross(abs(n.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f), n));
                float3 bitangent = cross(n, tangent);
                WLNode root = wlLoadTopNode(0u);
                float farT = length(max(abs(root.hi.xyz - origin), abs(root.lo.xyz - origin))) + 0.01f;
                float4 sum = float4(0.0f, 0.0f, 0.0f, 0.0f);
                uint count = counts.z;
                float3 tail = 0.0f;
                if (lane == 0u) {
                    g_spotSphere = count < 2048u ? wbSpotHitSphere(p, root) : float4(0.0f, 0.0f, 0.0f, 0.0f);
                    g_guideCone = wbSpotFootprint(p, g_spotSphere);
                }
                GroupMemoryBarrierWithGroupSync();
                bool guided = g_guideCone.w > 0.0f && g_guideCone.w < 0.999999f;
                for (uint i = lane; i < count; i += 64u) {
                    if (extend)
                        tail += wbSecondOrder(origin, n, farT, root, g_spotSphere, i, count, primaryRays, secondaryRays);
                    if (guided) {
                        uint halfCount = count / 2u, idx = i % halfCount;
                        float r = (float(idx) + 0.5f) / float(halfCount);
                        float azimuth = (frac(float(idx) * 0.61803398875f) +
                                         (i < halfCount ? 0.137f : 0.618033989f)) * 2.0f * BOUNCE_PI;
                        float3 ray = (i < halfCount)
                            ? wbOrientedDirection(n, sqrt(1.0f - r), azimuth)
                            : wbOrientedDirection(g_guideCone.xyz, lerp(1.0f, g_guideCone.w, r), azimuth);
                        float cosPDF = max(0.0f, dot(n, ray)) / BOUNCE_PI;
                        float conePDF = dot(g_guideCone.xyz, ray) >= g_guideCone.w
                            ? 1.0f / (2.0f * BOUNCE_PI * (1.0f - g_guideCone.w)) : 0.0f;
                        if (cosPDF > 0.0f) {
                            sum += wbIncidentRadiance(origin, ray, farT, i, primaryRays) * (2.0f * cosPDF / (cosPDF + conePDF));
                        }
                        continue;
                    }
                    float r2 = (float(i) + 0.5f) / float(count);
                    float angle = (wbUnitPhase(i) + 0.137f) * 2.0f * BOUNCE_PI;
                    float3 ray = n * sqrt(1.0f - r2) + sqrt(r2) * (tangent * cos(angle) + bitangent * sin(angle));
                    sum += wbIncidentRadiance(origin, ray, farT, i, primaryRays);
                }
                if (extend) sum.rgb = onlySecond ? tail : sum.rgb + tail;
                if (onlyThird) sum.rgb = float3(0.0f, 0.0f, 0.0f);
                g_sums[lane] = sum;
                GroupMemoryBarrierWithGroupSync();
                for (uint stride = 32u; stride > 0u; stride >>= 1u) {
                    if (lane < stride) g_sums[lane] += g_sums[lane + stride];
                    GroupMemoryBarrierWithGroupSync();
                }
                if (lane == 0u) {
                    float4 value = g_sums[0] * float4(BOUNCE_PI, BOUNCE_PI, BOUNCE_PI, 1.0f) / float(count);
                    outputIrradiance[uint2(tile)] = value;
                    if (phase > 0u) {
                        historyBuf.Store4(address * 32u, receiverKey);
                        historyBuf.Store4(address * 32u + 16u, uint4(wbPackHalf2x16(value.xy), wbPackHalf2x16(value.zw), 0u, 0u));
                    }
                    tileWorkState = 1u;
                }
            }
        }
    }

    if (lane == 0u) {
        workBuf.Store(tileIndex * 4u, tileWorkState);
    }

    // Count only traced path segments. History hits, rejected directions,
    // guide construction and shadow tests do not contribute.
    if ((counts.w & 0x400u) != 0u) {
        g_sharedCounts[lane] = primaryRays;
        g_sums[lane].x = float(secondaryRays);
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (lane < stride) {
                g_sharedCounts[lane] += g_sharedCounts[lane + stride];
                g_sums[lane].x += g_sums[lane + stride].x;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u) {
            uint at = grid.x * grid.y + 2u * tileIndex;
            workBuf.Store2(at * 4u, uint2(g_sharedCounts[0], uint(g_sums[0].x)));
        }
    }
}

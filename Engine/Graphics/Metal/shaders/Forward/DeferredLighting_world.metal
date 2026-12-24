// DeferredLighting_world.metal — Native Metal port of frozen Vulkan
// DeferredLighting.frag (PRIMAL_WORLD_LIGHTS & PRIMAL_WORLD_SHADOW_ATLAS).
// Metal argument table slots:
//   Buffers:  0=viewData, 1=sceneData, 2=worldLights, 3..6=geometry(TLAS/BLAS/Tri/Inst),
//             7=hitSurfaces, 8=hitGeometry, 9=worldGrid, 10=worldShadowViews,
//             11=worldSun, 12=metalMeta  (max buffer slot = 12 << 31)
//   Textures: 2=albedo, 3=normal, 4=orm, 5=depth, 7=ssao, 9=surfaceEmission,
//             10=irradiance/diffuseSky, 11=prefilter, 12=brdfLUT, 18=displaySky,
//             19=worldShadowDepth (depth2d), 20..23=worldSunDepth0..3
//   Sampler:  8=defaultSampler

#include <metal_stdlib>
using namespace metal;

#include "../Lumen/WorldLightsCommon.metal"
#include "../Lumen/WorldLightAudit.metal"

struct WorldDeferredVertexOut {
    float4 position [[position]];
    float2 uv;
};

struct WorldDeferredSceneData {
    float4x4 model;
    float4   lightPos;
    float4   lightColor;
    float4   reflectionPlane;
    float4   reflectionPlane2;
    float4   reflectionPlane3;
    float4x4 previousModel;
    float2   jitter;
    float2   previousJitter;
    float    time;
    float    _timePad;
    float4   viewPos;
    float4x4 shadowMatrix0;
    float4x4 shadowMatrix1;
    float4x4 shadowMatrix2;
    float4x4 shadowMatrix3;
    float4   shadowParams;
    float4   ambientLight;
};

struct WorldDeferredViewData {
    float4x4 viewProjection;
    float4x4 invViewProjection;
};

struct WorldDeferredMRT {
    float4 direct      [[color(0)]];
    float4 environment [[color(1)]];
};

static inline float3 wlEvaluateProceduralSky(float3 rayDir, float3 sunDir, float3 sunColor) {
    float3 d = normalize(rayDir);
    float up = clamp(d.y, 0.0f, 1.0f);
    float3 zenith  = float3(0.18f, 0.38f, 0.78f);
    float3 horizon = float3(0.68f, 0.78f, 0.90f);
    float3 ground  = float3(0.10f, 0.09f, 0.08f);
    float3 sky = mix(horizon, zenith, pow(up, 0.55f));
    if (d.y < 0.0f) sky = mix(horizon * 0.4f, ground, clamp(-d.y * 4.0f, 0.0f, 1.0f));
    float sunCos = max(dot(d, normalize(sunDir)), 0.0f);
    float sunLuma = max(dot(sunColor, float3(0.2126f, 0.7152f, 0.0722f)), 1e-4f);
    float3 sunTint = sunColor / sunLuma;
    sky += sunTint * (pow(sunCos, 64.0f) * 0.8f + pow(sunCos, 1024.0f) * 8.0f);
    return sky;
}

static inline float wlDistributionGGX(float3 N, float3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0f);
    float denom = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
    return a2 / (3.14159265359f * denom * denom + 1e-7f);
}

static inline float wlGeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0f;
    float k = (r * r) / 8.0f;
    return NdotV / (NdotV * (1.0f - k) + k + 1e-7f);
}

static inline float wlGeometrySmith(float3 N, float3 V, float3 L, float roughness) {
    return wlGeometrySchlickGGX(max(dot(N, V), 0.0f), roughness) *
           wlGeometrySchlickGGX(max(dot(N, L), 0.0f), roughness);
}

static inline float3 wlFresnelSchlick(float cosTheta, float3 F0) {
    return F0 + (1.0f - F0) * pow(clamp(1.0f - cosTheta, 0.0f, 1.0f), 5.0f);
}

static inline float3 wlFresnelSchlickRoughness(float cosTheta, float3 F0, float roughness) {
    return F0 + (max(float3(1.0f - roughness), F0) - F0) * pow(clamp(1.0f - cosTheta, 0.0f, 1.0f), 5.0f);
}

#if (!defined(PRIMAL_GI_PAIRED_POINTS) || PRIMAL_GI_PAIRED_POINTS) && !defined(PRIMAL_P4_LIGHT_AUDIT)
#define GI_EXACT_POINT_PAIRS
// A calibrated unshadowed point has one analytic sample. Keep this
// backend's BRDF, distance window, debug mode and addition order.
static inline float3 exactPoint(float4 pos, float4 color, float3 world, float3 N, float3 V, float3 F0,
                float3 albedo, float nonMetal, float roughness, float a2,
                float nv, float geometryV, bool irradianceOnly) {
    float3 delta = pos.xyz - world;
    float d2 = dot(delta, delta);
    if (d2 <= 1e-12 || (pos.w > 0.0 && d2 >= pos.w * pos.w) || color.w <= 0.0) return float3(0.0);
    float3 L = delta * rsqrt(d2);
    float nl = dot(N, L);
    if (nl <= 0.0) return float3(0.0);
    float attenuation = 1.0 / max(d2, 1e-4);
    if (pos.w > 0.0) attenuation *= 1.0 - smoothstep(0.8, 1.0, sqrt(d2) / pos.w);
    float3 incoming = color.rgb * (color.w * attenuation);
    if (irradianceOnly) return incoming * nl;
    float3 h = V + L;
    h *= rsqrt(max(dot(h, h), 1e-12));
    float nh = max(dot(N, h), 0.0);
    float d = nh * nh * (a2 - 1.0) + 1.0;
    float distribution = a2 / (3.14159265359f * d * d + 1e-7f);
    float3 f = wlFresnelSchlick(max(dot(h, V), 0.0), F0);
    float3 spec = distribution * (geometryV * wlGeometrySchlickGGX(nl, roughness)) * f /
                (4.0 * nv * nl + 0.001);
    float3 lambert = (float3(1.0) - f) * nonMetal * albedo / 3.14159265359f;
    return (lambert + spec) * incoming * nl;
}
#endif

static inline WorldDeferredMRT evaluateWorldDeferred(
    WorldDeferredVertexOut in,
    constant WorldDeferredViewData& viewData,
    constant WorldDeferredSceneData& sceneData,
    texture2d<float> albedoTex,
    texture2d<float> normalTex,
    texture2d<float> ormTex,
    depth2d<float> depthTex,
    texture2d<float> ssaoTex,
    texture2d<float> surfaceEmissionTex,
    texturecube<float> irradianceMap,
    texturecube<float> prefilterMap,
    texture2d<float> brdfLUT,
    texturecube<float> displaySky,
    sampler defaultSampler,
    thread WorldLightContext& ctx,
    bool useAtlas,
    depth2d<float> worldShadowDepth,
    texture2d<float> sun0,
    texture2d<float> sun1,
    texture2d<float> sun2,
    texture2d<float> sun3)
{
    WorldDeferredMRT out;
    out.direct = float4(0.0f, 0.0f, 0.0f, 1.0f);
    out.environment = float4(0.0f, 0.0f, 0.0f, 0.0f);

    constexpr sampler nearest(coord::normalized, filter::nearest, mip_filter::none, address::clamp_to_edge);
    float depth = depthTex.sample(nearest, in.uv);

    if (depth >= 1.0f) {
        if (sceneData.shadowParams.z == 14.0f || sceneData.shadowParams.z == 15.0f) {
            return out;
        }
        float2 ndcBg = float2(in.uv.x * 2.0f - 1.0f, 1.0f - in.uv.y * 2.0f);
        float4 farPosH = viewData.invViewProjection * float4(ndcBg, 1.0f, 1.0f);
        float3 farPos = farPosH.xyz / max(abs(farPosH.w), 1e-6f);
        float3 skyDir = normalize(farPos - sceneData.viewPos.xyz);
        if (sceneData.ambientLight.x >= 0.0f) {
            float3 bg = sceneData.ambientLight.x > 0.5f
                ? displaySky.sample(defaultSampler, skyDir, level(0.0f)).rgb
                : float3(0.0f);
            out.direct = float4(bg, 1.0f);
            return out;
        }
        float3 sky = wlEvaluateProceduralSky(skyDir, sceneData.lightPos.xyz, sceneData.lightColor.rgb);
        out.direct = float4(sky, 1.0f);
        return out;
    }

    float3 albedo = albedoTex.sample(defaultSampler, in.uv).rgb;
    float3 normalEnc = normalTex.sample(defaultSampler, in.uv).xyz;
    float4 orm = ormTex.sample(defaultSampler, in.uv);

    // Match the jitter used to rasterize this GBuffer (mirrors DeferredLighting.frag:394-399).
    float2 ndcXY = float2(in.uv.x * 2.0f - 1.0f, 1.0f - in.uv.y * 2.0f) - sceneData.jitter;
    float4 worldPosH = viewData.invViewProjection * float4(ndcXY, depth, 1.0f);
    float3 worldPos = worldPosH.xyz / max(worldPosH.w, 1e-6f);

    float3 N = normalize(normalEnc * 2.0f - 1.0f);
    float ssaoVal = ssaoTex.sample(defaultSampler, in.uv).r;
    float ao = (ssaoVal > 0.0f) ? ssaoVal : 1.0f;
    float roughness = max(orm.g, 0.04f);
    float metallic = orm.b;

    if (sceneData.shadowParams.z >= 10.5f && sceneData.shadowParams.z < 13.5f) {
        if (sceneData.shadowParams.z < 11.5f) albedo = float3(0.5f);
        else if (sceneData.shadowParams.z < 12.5f) N = float3(0.0f, 1.0f, 0.0f);
        else roughness = 1.0f;
    }
    if (sceneData.shadowParams.z == 1.0f) {
        out.direct = float4(N * 0.5f + 0.5f, 1.0f);
        return out;
    }
    if (sceneData.shadowParams.z == 4.0f) {
        out.direct = float4(albedo, 1.0f);
        return out;
    }
    if (sceneData.shadowParams.x > 0.05f && sceneData.shadowParams.x < 0.35f) {
        out.direct = float4(albedo, 1.0f);
        return out;
    }

    float3 V = normalize(sceneData.viewPos.xyz - worldPos);
    float3 F0 = mix(float3(0.04f), albedo, metallic);
    float NdotV = max(dot(N, V), 0.0f);

    float3 Lo = float3(0.0f);
    WorldLightCandidates candidates = wlLightCandidates(ctx, worldPos);
#ifdef GI_EXACT_POINT_PAIRS
    float pointA = roughness * roughness;
    float pointA2 = pointA * pointA;
    float pointGeometryV = wlGeometrySchlickGGX(NdotV, roughness);
    float pointDiffuse = 1.0 - metallic;
#endif
#ifdef PRIMAL_P4_LIGHT_AUDIT
    uint2 pixel = uint2(in.position.xy);
    uint2 stepXY = max(uint2(albedoTex.get_width(), albedoTex.get_height()) / 4u, uint2(1u));
    uint2 cell = pixel / stepXY;
    uint probe = all(cell < 4u) && all(pixel % stepXY == 0u) ? cell.x + 4u * cell.y : 16u;
    device uint* audit = wlAuditQuery(ctx, candidates, 0u, worldPos, pixel, 0u, probe);
#endif
    for (uint ordinal = 0u; ordinal < candidates.count; ++ordinal) {
        uint i = wlCandidateIndex(ctx, candidates, ordinal);
#ifdef GI_EXACT_POINT_PAIRS
        // Full scans, including overflow, use canonical analytic ordinals.
        // Never advance a merged grid cursor or pair across a mesh emitter.
        if (candidates.first == 0u && ordinal + 1u < candidates.analytic) {
            uint4 firstID = ctx.worldLights->records[i].identity;
            uint4 secondID = ctx.worldLights->records[i + 1u].identity;
            if (firstID.y == 1u && firstID.z == 0u && firstID.w != 0u &&
                secondID.y == 1u && secondID.z == 0u && secondID.w != 0u) {
                float3 first = exactPoint(ctx.worldLights->records[i].positionRange, ctx.worldLights->records[i].colorIntensity,
                    worldPos, N, V, F0, albedo, pointDiffuse, roughness, pointA2, NdotV, pointGeometryV,
                    sceneData.shadowParams.z == 14.0);
                float3 second = exactPoint(ctx.worldLights->records[i + 1u].positionRange, ctx.worldLights->records[i + 1u].colorIntensity,
                    worldPos, N, V, F0, albedo, pointDiffuse, roughness, pointA2, NdotV, pointGeometryV,
                    sceneData.shadowParams.z == 14.0);
                Lo += first;
                Lo += second;
                ++ordinal;
                continue;
            }
        }
#endif
#ifdef PRIMAL_P4_LIGHT_AUDIT
        bool shaded = false;
#endif
        uint sampleCount = wlLightSampleCount(ctx, i);
        for (uint sampleIndex = 0u; sampleIndex < sampleCount; ++sampleIndex) {
            float3 towardLight, incoming;
            if (!wlSampleCore(ctx, i, sampleIndex, worldPos, N, useAtlas,
                              worldShadowDepth, sun0, sun1, sun2, sun3,
                              towardLight, incoming)) continue;
#ifdef PRIMAL_P4_LIGHT_AUDIT
            shaded = true;
#endif
            float nl = max(dot(N, towardLight), 0.0f);
            if (sceneData.shadowParams.z == 14.0f) {
                Lo += incoming * nl;
                continue;
            }
            float3 halfSum = V + towardLight;
            float3 halfVector = halfSum * rsqrt(max(dot(halfSum, halfSum), 1e-12f));
            float3 f = wlFresnelSchlick(max(dot(halfVector, V), 0.0f), F0);
            float3 spec = wlDistributionGGX(N, halfVector, roughness) *
                          wlGeometrySmith(N, V, towardLight, roughness) * f /
                          (4.0f * NdotV * nl + 0.001f);
            float3 lambert = (float3(1.0f) - f) * (1.0f - metallic) * albedo / 3.14159265359f;
            Lo += (lambert + spec) * incoming * nl;
        }
#ifdef PRIMAL_P4_LIGHT_AUDIT
        wlAuditCandidate(audit, ctx, ordinal, i, shaded);
#endif
    }
#ifdef PRIMAL_P4_LIGHT_AUDIT
    wlAuditLinear(audit, Lo);
#endif

    float3 surfaceLe = surfaceEmissionTex.sample(defaultSampler, in.uv, level(0.0f)).rgb;
    if (sceneData.shadowParams.z == 15.0f) {
        out.direct = float4(surfaceLe, 1.0f);
        return out;
    }
    if (sceneData.shadowParams.z != 14.0f) Lo += surfaceLe;

    float3 skyE = wlSkyIrradiance(ctx, irradianceMap, defaultSampler, worldPos, N);
    float3 skyDiffuse = (float3(1.0f) - wlFresnelSchlickRoughness(NdotV, F0, roughness)) *
                        (1.0f - metallic) * albedo / 3.14159265359f;
    Lo += (sceneData.shadowParams.z == 14.0f) ? skyE : (skyDiffuse * skyE);
    out.direct = float4(Lo, 1.0f);

    if (sceneData.shadowParams.z == 14.0f || sceneData.ambientLight.a < 0.5f) {
        return out;
    }

    float3 Fil = wlFresnelSchlickRoughness(NdotV, F0, roughness);
    float3 R = reflect(-V, N);
    float lod = clamp(roughness, 0.0f, 1.0f) * float(max(prefilterMap.get_num_mip_levels(), 1u) - 1u);
    float3 prefilteredColor = prefilterMap.sample(defaultSampler, R, level(lod)).rgb;
    float2 brdf = brdfLUT.sample(defaultSampler, float2(NdotV, roughness)).rg;
    float3 specularIBL = prefilteredColor * (Fil * brdf.x + brdf.y) * 0.35f;

    if (sceneData.ambientLight.a > 1.5f) {
        out.environment = float4(specularIBL * clamp(orm.r, 0.0f, 1.0f), 1.0f);
    } else {
        out.environment = float4(specularIBL * ao, 1.0f);
    }
    return out;
}

fragment WorldDeferredMRT fragmentLighting_world(
    WorldDeferredVertexOut in [[stage_in]],
    constant WorldDeferredViewData& viewData [[buffer(0)]],
    constant WorldDeferredSceneData& sceneData [[buffer(1)]],
    device const WorldLightsBuffer* worldLights [[buffer(2)]],
    device const GeometryNode* geometryTop [[buffer(3)]],
    device const GeometryNode* geometryBottom [[buffer(4)]],
    device const GeometryTriangle* geometryTriangles [[buffer(5)]],
    device const GeometryInstance* geometryInstances [[buffer(6)]],
    device const uint* hitSurfaces [[buffer(7)]],
    device const uint* hitGeometry [[buffer(8)]],
    device WLGridWord* worldGrid [[buffer(9)]],
    constant WorldLightMetalMeta& metalMeta [[buffer(12)]],

    texture2d<float> albedoTex [[texture(2)]],
    texture2d<float> normalTex [[texture(3)]],
    texture2d<float> ormTex [[texture(4)]],
    depth2d<float> depthTex [[texture(5)]],
    texture2d<float> ssaoTex [[texture(7)]],
    texture2d<float> surfaceEmissionTex [[texture(9)]],
    texturecube<float> irradianceMap [[texture(10)]],
    texturecube<float> prefilterMap [[texture(11)]],
    texture2d<float> brdfLUT [[texture(12)]],
    texturecube<float> displaySky [[texture(18)]],
    sampler defaultSampler [[sampler(8)]]
) {
    WorldLightContext ctx{};
    ctx.worldLights = worldLights;
    ctx.geometryTop = geometryTop;
    ctx.geometryBottom = geometryBottom;
    ctx.geometryTriangles = geometryTriangles;
    ctx.geometryInstances = geometryInstances;
    ctx.hitSurfaces = hitSurfaces;
    ctx.hitGeometry = hitGeometry;
    ctx.worldGrid = worldGrid;
    ctx.meta = metalMeta;
    ctx.hasShadowAtlas = false;
    ctx.hasSunBounds = false;
    ctx.emitterEndpoint = uint2(0xffffffffu);
    return evaluateWorldDeferred(in, viewData, sceneData,
                                 albedoTex, normalTex, ormTex, depthTex, ssaoTex,
                                 surfaceEmissionTex, irradianceMap, prefilterMap, brdfLUT,
                                 displaySky, defaultSampler, ctx, false,
                                 depthTex, albedoTex, albedoTex, albedoTex, albedoTex);
}

fragment WorldDeferredMRT fragmentLighting_world_atlas(
    WorldDeferredVertexOut in [[stage_in]],
    constant WorldDeferredViewData& viewData [[buffer(0)]],
    constant WorldDeferredSceneData& sceneData [[buffer(1)]],
    device const WorldLightsBuffer* worldLights [[buffer(2)]],
    device const GeometryNode* geometryTop [[buffer(3)]],
    device const GeometryNode* geometryBottom [[buffer(4)]],
    device const GeometryTriangle* geometryTriangles [[buffer(5)]],
    device const GeometryInstance* geometryInstances [[buffer(6)]],
    device const uint* hitSurfaces [[buffer(7)]],
    device const uint* hitGeometry [[buffer(8)]],
    device WLGridWord* worldGrid [[buffer(9)]],
    device const WorldShadowPage* worldShadowViews [[buffer(10)]],
    device const WorldSunShadowBuffer* worldSun [[buffer(11)]],
    constant WorldLightMetalMeta& metalMeta [[buffer(12)]],

    texture2d<float> albedoTex [[texture(2)]],
    texture2d<float> normalTex [[texture(3)]],
    texture2d<float> ormTex [[texture(4)]],
    depth2d<float> depthTex [[texture(5)]],
    texture2d<float> ssaoTex [[texture(7)]],
    texture2d<float> surfaceEmissionTex [[texture(9)]],
    texturecube<float> irradianceMap [[texture(10)]],
    texturecube<float> prefilterMap [[texture(11)]],
    texture2d<float> brdfLUT [[texture(12)]],
    texturecube<float> displaySky [[texture(18)]],
    depth2d<float> worldShadowDepth [[texture(19)]],
    texture2d<float> worldSunDepth0 [[texture(20)]],
    texture2d<float> worldSunDepth1 [[texture(21)]],
    texture2d<float> worldSunDepth2 [[texture(22)]],
    texture2d<float> worldSunDepth3 [[texture(23)]],
    sampler defaultSampler [[sampler(8)]]
) {
    WorldLightContext ctx{};
    ctx.worldLights = worldLights;
    ctx.geometryTop = geometryTop;
    ctx.geometryBottom = geometryBottom;
    ctx.geometryTriangles = geometryTriangles;
    ctx.geometryInstances = geometryInstances;
    ctx.hitSurfaces = hitSurfaces;
    ctx.hitGeometry = hitGeometry;
    ctx.worldGrid = worldGrid;
    ctx.worldShadowViews = worldShadowViews;
    ctx.worldSun = worldSun;
    ctx.meta = metalMeta;
    ctx.hasShadowAtlas = true;
    ctx.hasSunBounds = true;
    ctx.emitterEndpoint = uint2(0xffffffffu);
    return evaluateWorldDeferred(in, viewData, sceneData,
                                 albedoTex, normalTex, ormTex, depthTex, ssaoTex,
                                 surfaceEmissionTex, irradianceMap, prefilterMap, brdfLUT,
                                 displaySky, defaultSampler, ctx, true,
                                 worldShadowDepth, worldSunDepth0, worldSunDepth1, worldSunDepth2, worldSunDepth3);
}

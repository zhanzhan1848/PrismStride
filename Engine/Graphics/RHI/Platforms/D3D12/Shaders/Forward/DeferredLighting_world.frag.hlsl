// Frozen V5 multi-light DeferredLighting fragment shader for D3D12 (HLSL 2021).
// Compiled into Forward/DeferredLighting_world.frag.cso and (with -DPRIMAL_WORLD_SHADOW_ATLAS=1)
// Forward/DeferredLighting_world_atlas.frag.cso.

#define WORLD_TABLE_REG         t20
#define WORLD_GEOM_TOP_REG      t21
#define WORLD_GEOM_BOTTOM_REG   t22
#define WORLD_GEOM_TRIS_REG     t23
#define WORLD_GEOM_INST_REG     t24
#define WORLD_SURFACE_TABLE_REG t33
#define WORLD_SURFACE_GEOM_REG  t34
#define WORLD_GRID_REG          t36

#ifdef PRIMAL_WORLD_SHADOW_ATLAS
#define WORLD_ATLAS_VIEWS_REG   t25
#define WORLD_ATLAS_DEPTH_REG   t26
#define WORLD_CSM_REG           t27
#define WORLD_SUN_DEPTH0_REG    t28
#define WORLD_SUN_DEPTH1_REG    t29
#define WORLD_SUN_DEPTH2_REG    t30
#define WORLD_SUN_DEPTH3_REG    t31
#endif

#include "../Lumen/WorldLightsCommon.hlsli"
#include "../Lumen/WorldLightAudit.hlsli"

cbuffer ViewData : register(b0, space0) {
    row_major float4x4 viewProjection    : packoffset(c0);
    row_major float4x4 invViewProjection : packoffset(c4);
};

cbuffer SceneData : register(b1, space0) {
    row_major float4x4 model           : packoffset(c0);
    float4 lightPos                    : packoffset(c4);
    float4 lightColor                  : packoffset(c5);
    float4 reflectionPlane             : packoffset(c6);
    float4 reflectionPlane2            : packoffset(c7);
    float4 reflectionPlane3            : packoffset(c8);
    row_major float4x4 previousModel   : packoffset(c9);
    float2 jitter                      : packoffset(c13);
    float2 previousJitter              : packoffset(c13.z);
    float  time                        : packoffset(c14);
    float  timePad                     : packoffset(c14.y);
    float4 viewPos                     : packoffset(c15);
    row_major float4x4 shadowMatrix0   : packoffset(c16);
    row_major float4x4 shadowMatrix1   : packoffset(c20);
    row_major float4x4 shadowMatrix2   : packoffset(c24);
    row_major float4x4 shadowMatrix3   : packoffset(c28);
    float4 shadowParams                : packoffset(c32);
    float4 ambientLight                : packoffset(c33);
};

Texture2D<float4>   albedoTex          : register(t2, space0);
Texture2D<float4>   normalTex          : register(t3, space0);
Texture2D<float4>   ormTex             : register(t4, space0);
Texture2D<float4>   depthTex           : register(t5, space0);
Texture2D<float4>   ssaoTex            : register(t7, space0);
SamplerState        defaultSampler     : register(s8, space0);
Texture2D<float4>   surfaceEmissionTex : register(t9, space0);
TextureCube<float4> irradianceMap      : register(t10, space0);
TextureCube<float4> prefilterMap       : register(t11, space0);
Texture2D<float4>   brdfLUT            : register(t12, space0);
TextureCube<float4> displaySky         : register(t35, space0);

struct StageInput {
    float2 inUv      : TEXCOORD0;
    float4 fragCoord : SV_Position;
};

struct StageOutput {
    float4 outColor               : SV_Target0;
    float4 outEnvironmentSpecular : SV_Target1;
};

float3 wlEvaluateProceduralSky(float3 dir, float3 sunDir, float3 sunColor) {
    float3 d = normalize(dir);
    float up = clamp(d.y, 0.0f, 1.0f);
    float3 sky = lerp(float3(4.40f, 4.20f, 3.80f), float3(5.50f, 5.76f, 6.00f), pow(up, 0.45f));
    float sunCos = max(dot(d, normalize(sunDir)), 0.0f);
    float sunLuma = max(dot(sunColor, float3(0.2126f, 0.7152f, 0.0722f)), 1e-4f);
    float3 sunTint = sunColor / sunLuma;
    sky += sunTint * (pow(sunCos, 64.0f) * 0.8f + pow(sunCos, 1024.0f) * 8.0f);
    return sky;
}

float wlDistributionGGX(float3 N, float3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0f);
    float denom = (NdotH * NdotH * (a2 - 1.0f) + 1.0f);
    return a2 / max(WL_PI * denom * denom, 1e-6f);
}

float wlGeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0f;
    float k = (r * r) / 8.0f;
    return NdotV / max(NdotV * (1.0f - k) + k, 1e-6f);
}

float wlGeometrySmith(float3 N, float3 V, float3 L, float roughness) {
    return wlGeometrySchlickGGX(max(dot(N, V), 0.0f), roughness) *
           wlGeometrySchlickGGX(max(dot(N, L), 0.0f), roughness);
}

float3 wlFresnelSchlick(float cosTheta, float3 F0) {
    return F0 + (1.0f - F0) * pow(clamp(1.0f - cosTheta, 0.0f, 1.0f), 5.0f);
}

#if (!defined(PRIMAL_GI_PAIRED_POINTS) || PRIMAL_GI_PAIRED_POINTS) && !defined(PRIMAL_P4_LIGHT_AUDIT)
#define GI_EXACT_POINT_PAIRS
// A calibrated unshadowed point has one analytic sample. Keep this
// backend's BRDF, distance window, debug mode and addition order.
float3 exactPoint(float4 pos, float4 color, float3 world, float3 N, float3 V, float3 F0,
                float3 albedo, float nonMetal, float roughness, float a2,
                float nv, float geometryV, bool irradianceOnly) {
    float3 delta = pos.xyz - world;
    float d2 = dot(delta, delta);
    if (d2 <= 1e-12 || (pos.w > 0.0 && d2 >= pos.w * pos.w) || color.w <= 0.0) return float3(0.0, 0.0, 0.0);
    float3 L = delta * rsqrt(d2);
    float nl = dot(N, L);
    if (nl <= 0.0) return float3(0.0, 0.0, 0.0);
    float attenuation = 1.0 / max(d2, 1e-4);
    if (pos.w > 0.0) attenuation *= 1.0 - smoothstep(0.8, 1.0, sqrt(d2) / pos.w);
    float3 incoming = color.rgb * (color.w * attenuation);
    if (irradianceOnly) return incoming * nl;
    float3 h = V + L;
    h *= rsqrt(max(dot(h, h), 1e-12));
    float nh = max(dot(N, h), 0.0);
    float d = nh * nh * (a2 - 1.0) + 1.0;
    float distribution = a2 / max(WL_PI * d * d, 1e-6f);
    float3 f = wlFresnelSchlick(max(dot(h, V), 0.0), F0);
    float3 spec = distribution * (geometryV * wlGeometrySchlickGGX(nl, roughness)) * f /
                (4.0 * nv * nl + 0.001);
    float3 lambert = (float3(1.0, 1.0, 1.0) - f) * nonMetal * albedo / WL_PI;
    return (lambert + spec) * incoming * nl;
}
#endif

float3 wlFresnelSchlickRoughness(float cosTheta, float3 F0, float roughness) {
    return F0 + (max(float3(1.0f - roughness, 1.0f - roughness, 1.0f - roughness), F0) - F0) *
                pow(clamp(1.0f - cosTheta, 0.0f, 1.0f), 5.0f);
}

StageOutput main(StageInput input) {
    StageOutput output;
    output.outColor = float4(0.0f, 0.0f, 0.0f, 1.0f);
    output.outEnvironmentSpecular = float4(0.0f, 0.0f, 0.0f, 1.0f);

    float depth = depthTex.Sample(defaultSampler, input.inUv).r;
    if (depth >= 1.0f) {
        if (shadowParams.z == 14.0f || shadowParams.z == 15.0f) {
            return output;
        }
        float2 skyNdc = float2(input.inUv.x * 2.0f - 1.0f, 1.0f - input.inUv.y * 2.0f);
        float4 pFar = mul(float4(skyNdc, 1.0f, 1.0f), invViewProjection);
        float3 skyDir = normalize(pFar.xyz / max(pFar.w, 1e-6f) - viewPos.xyz);
        if (ambientLight.x >= 0.0f) {
            float3 background = (ambientLight.x > 0.5f)
                ? max(displaySky.SampleLevel(defaultSampler, skyDir, 0.0f).rgb, float3(0.0f, 0.0f, 0.0f))
                : float3(0.0f, 0.0f, 0.0f);
            output.outColor = float4(background, 1.0f);
            return output;
        }
        float3 sky = wlEvaluateProceduralSky(skyDir, lightPos.xyz, lightColor.rgb);
        output.outColor = float4(sky, 1.0f);
        return output;
    }

    float3 albedo = albedoTex.Sample(defaultSampler, input.inUv).rgb;
    float3 normalEnc = normalTex.Sample(defaultSampler, input.inUv).xyz;
    float4 orm = ormTex.Sample(defaultSampler, input.inUv);

    float2 ndcXY = float2(input.inUv.x * 2.0f - 1.0f, 1.0f - input.inUv.y * 2.0f) - jitter;
    float4 worldPosH = mul(float4(ndcXY, depth, 1.0f), invViewProjection);
    float3 worldPos = worldPosH.xyz / max(worldPosH.w, 1e-6f);

    float3 N = normalize(normalEnc * 2.0f - 1.0f);
    float ssaoVal = ssaoTex.Sample(defaultSampler, input.inUv).r;
    float ao = (ssaoVal > 0.0f) ? ssaoVal : 1.0f;
    float roughness = max(orm.g, 0.04f);
    float metallic = orm.b;

    if (shadowParams.z >= 10.5f && shadowParams.z < 13.5f) {
        if (shadowParams.z < 11.5f) albedo = float3(0.5f, 0.5f, 0.5f);
        else if (shadowParams.z < 12.5f) N = float3(0.0f, 1.0f, 0.0f);
        else roughness = 1.0f;
    }
    if (shadowParams.z == 1.0f) {
        output.outColor = float4(N * 0.5f + 0.5f, 1.0f);
        return output;
    }
    if (shadowParams.z == 4.0f || (shadowParams.x > 0.05f && shadowParams.x < 0.35f)) {
        output.outColor = float4(albedo, 1.0f);
        return output;
    }

    float3 V = normalize(viewPos.xyz - worldPos);
    float3 F0 = lerp(float3(0.04f, 0.04f, 0.04f), albedo, metallic);
    float NdotV = max(dot(N, V), 0.0f);

    float3 Lo = float3(0.0f, 0.0f, 0.0f);
    WorldLightCandidates candidates = wlLightCandidates(worldPos);
#ifdef GI_EXACT_POINT_PAIRS
    float pointA = roughness * roughness;
    float pointA2 = pointA * pointA;
    float pointGeometryV = wlGeometrySchlickGGX(NdotV, roughness);
    float pointDiffuse = 1.0 - metallic;
#endif
#ifdef PRIMAL_P4_LIGHT_AUDIT
    uint width, height;
    albedoTex.GetDimensions(width, height);
    uint2 pixel = uint2(input.fragCoord.xy);
    uint2 stepXY = max(uint2(width, height) / 4u, 1u);
    uint2 cell = pixel / stepXY;
    uint probe = all(cell < 4u) && all(pixel % stepXY == 0u) ? cell.x + 4u * cell.y : 16u;
    uint audit = wlAuditQuery(candidates, worldPos, pixel, 0u, probe);
#endif
    for (uint ordinal = 0u; ordinal < candidates.count; ++ordinal) {
        uint i = wlCandidateIndex(candidates, ordinal);
#ifdef GI_EXACT_POINT_PAIRS
        // Full scans, including overflow, use canonical analytic ordinals.
        // Never advance a merged grid cursor or pair across a mesh emitter.
        if (candidates.first == 0u && ordinal + 1u < candidates.analytic) {
            uint4 firstID = wlLoadLight(i).identity;
            uint4 secondID = wlLoadLight(i + 1u).identity;
            if (firstID.y == 1u && firstID.z == 0u && firstID.w != 0u &&
                secondID.y == 1u && secondID.z == 0u && secondID.w != 0u) {
                float3 first = exactPoint(wlLoadLight(i).positionRange, wlLoadLight(i).colorIntensity,
                    worldPos, N, V, F0, albedo, pointDiffuse, roughness, pointA2, NdotV, pointGeometryV,
                    shadowParams.z == 14.0);
                float3 second = exactPoint(wlLoadLight(i + 1u).positionRange, wlLoadLight(i + 1u).colorIntensity,
                    worldPos, N, V, F0, albedo, pointDiffuse, roughness, pointA2, NdotV, pointGeometryV,
                    shadowParams.z == 14.0);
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
        uint sampleCount = wlLightSampleCount(i);
        for (uint s = 0u; s < sampleCount; ++s) {
            float3 towardLight, incoming;
            if (!wlSampleLight(i, s, worldPos, N, towardLight, incoming)) continue;
#ifdef PRIMAL_P4_LIGHT_AUDIT
            shaded = true;
#endif
            float nl = max(dot(N, towardLight), 0.0f);
            if (shadowParams.z == 14.0f) {
                Lo += incoming * nl;
                continue;
            }
            float3 halfSum = V + towardLight;
            float3 halfVec = halfSum * rsqrt(max(dot(halfSum, halfSum), 1e-12f));
            float3 f = wlFresnelSchlick(max(dot(halfVec, V), 0.0f), F0);
            float3 spec = wlDistributionGGX(N, halfVec, roughness) *
                          wlGeometrySmith(N, V, towardLight, roughness) * f /
                          (4.0f * NdotV * nl + 0.001f);
            float3 lambert = (1.0f - f) * (1.0f - metallic) * albedo / WL_PI;
            Lo += (lambert + spec) * incoming * nl;
        }
#ifdef PRIMAL_P4_LIGHT_AUDIT
        wlAuditCandidate(audit, ordinal, i, shaded);
#endif
    }
#ifdef PRIMAL_P4_LIGHT_AUDIT
    wlAuditLinear(audit, Lo);
#endif

    float3 surfaceLe = surfaceEmissionTex.SampleLevel(defaultSampler, input.inUv, 0.0f).rgb;
    if (shadowParams.z == 15.0f) {
        output.outColor = float4(surfaceLe, 1.0f);
        return output;
    }
    if (shadowParams.z != 14.0f) Lo += surfaceLe;

    float3 skyE = wlSkyIrradiance(irradianceMap, defaultSampler, worldPos, N);
    float3 skyDiffuse = (1.0f - wlFresnelSchlickRoughness(NdotV, F0, roughness)) *
                        (1.0f - metallic) * albedo / WL_PI;
    Lo += (shadowParams.z == 14.0f) ? skyE : (skyDiffuse * skyE);
    output.outColor = float4(Lo, 1.0f);

    if (shadowParams.z == 14.0f || ambientLight.a < 0.5f) {
        return output;
    }

    float3 Fil = wlFresnelSchlickRoughness(NdotV, F0, roughness);
    float3 R = reflect(-V, N);
    uint pw, ph, pLevels;
    prefilterMap.GetDimensions(0, pw, ph, pLevels);
    float lod = clamp(roughness, 0.0f, 1.0f) * float(max(pLevels, 1u) - 1u);
    float3 prefilteredColor = prefilterMap.SampleLevel(defaultSampler, R, lod).rgb;
    float2 brdf = brdfLUT.Sample(defaultSampler, float2(NdotV, roughness)).rg;
    float3 specularIBL = prefilteredColor * (Fil * brdf.x + brdf.y) * 0.35f;
    if (ambientLight.a > 1.5f) {
        output.outEnvironmentSpecular = float4(specularIBL * clamp(orm.r, 0.0f, 1.0f), 1.0f);
    } else {
        output.outEnvironmentSpecular = float4(specularIBL * ao, 1.0f);
    }
    return output;
}

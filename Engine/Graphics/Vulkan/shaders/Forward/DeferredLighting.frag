#version 450 core
#extension GL_GOOGLE_include_directive : require

// P1.1: 共享程序化天空（可见天空背景与 GI miss 项同源，路线图 P1.2）
#include "../Lumen/ShaderLib/SkyAtmosphere.glsl"

// T4.6.5 part 37 — Cook-Torrance PBR + IBL port of Metal
// `fragmentLighting_v3` (DeferredLighting.metal:197-290).
//
// Differences from Metal original:
//   - IBL: bindings 10/11/12 wired (irradiance cube + prefilter cube + brdfLUT
//     2D) via DeferredLightingModule SetIBLResources. When handles are
//     INVALID, C++ binds a 1x1 white fallback — sampling returns white, so
//     IBL term becomes white * albedo (slight bright tint). Production code
//     path uses real env map (TestVulkanSponzaRenderGraph loads sunset.hdr).
//   - No ACES tonemap: output HDR linear. Tonemap is the FinalBlit
//     module's responsibility (matches Metal fragmentBlit).
//   - Y convention: Vulkan NDC Y is unflipped at vertex stage; UV origin
//     is bottom-left (matches Blit.vert convention).
//   - Shadow: samples pre-filtered `shadowVisTex` directly (ShadowMapModule
//     output) rather than reprojecting via shadowMatrix0.
//
// Entry point: main.
//
// Descriptor layout (matches DeferredLightingModule::Initialize):
//   set 0 binding 0 = UniformBuffer ViewData (Vertex|Pixel)
//   set 0 binding 1 = UniformBuffer SceneData
//   set 0 binding 2 = SampledImage albedo
//   set 0 binding 3 = SampledImage normal
//   set 0 binding 4 = SampledImage orm
//   set 0 binding 5 = SampledImage depth
//   set 0 binding 6 = SampledImage shadowVisibility
//   set 0 binding 8 = Sampler
//   set 0 binding 9 = SampledImage fallback (unused)
//   set 0 binding 10 = SampledImage irradianceMap (cube, IBL)
//   set 0 binding 11 = SampledImage prefilterMap (cube, IBL)
//   set 0 binding 12 = SampledImage brdfLUT (2D, IBL)

#extension GL_EXT_samplerless_texture_functions : enable

const float PI = 3.14159265358979;

// T4.6.5 part 40.3: visual contrast tuning.
//   - DIRECT_INTENSITY: boosts direct light so lit regions read brighter.
//   - IBL_INTENSITY: scales overall IBL ambient (was 1.0 → too flat / wash).
//   - SHADOW_AMBIENT_SCALE: ambient is multiplied by
//     mix(SHADOW_AMBIENT_SCALE, 1.0, shadowVisibility), so shadowed pixels
//     get only SHADOW_AMBIENT_SCALE × IBL_INTENSITY → shadows read darker.
// T8.10h: 2.5→3.125 (+25%). User-audit: sunlit p95 ≈153/255 read as
// overcast; sunlit-region indirect share measured 32% (physical 15-25%).
// This knob scales SCREEN direct only — camera light_color also drives
// probe rays (×3.0 into the SC↔probe loop), so raising that instead would
// shift the loop equilibrium (T8.4 lesson).
// 2026-09-01 GI-观感恢复：按 8/14–8/28（直射校准前）的历史栈复原——
// DIRECT 2.5 × light_color 5.0 = 12.5 屏幕直射；IBL/阴影 ambient 维持
// part 40.3 压制值（该时代的阴影暖填充来自 ddgi_light_color=20 的探针
// 弹射，不是 skycolor 洗涤）。
// 2026-09-06 UE 参考对齐：跟随 Metal gpuDriven 校准值（EngineTest
// DeferredLighting.metal 54c9b8c2）——DIRECT_INTENSITY 2.5 → 5.0；
// IBL ambient 归零（Metal gpuDriven 同位置 ambient=0，环境光由 DDGI
// fusion 全权负责，避免第二环境光源把拱门阴影填亮）。
// 2026-09-10 C4 首旋钮：GI 修复（探针索引/步长封顶/C3.1）后室内拾亮，
// 直射相对冲击力下降（用户目测"直射偏弱"）。7.5 → 10.0（+33%）。
// 只缩放屏幕直射——不进探针回路，不移动 SC↔probe 平衡（T8.4 教训）。
const float DIRECT_INTENSITY   = 50.0;   // 2026-09-10 十七: 用户实验 20→50（SC 尺度同步 ×2.5，C2.1 单位统一保持）
// P2-A（sponza-gap-audit §4.8）: diffuse 与 specular IBL 分开门控。
// 旧 IBL_INTENSITY=0 同时压掉两路——为防 diffuse 环境光与 DDGI fusion 重复
// 累加而把镜面反射也一起归零，石材只剩漫反射响应。现在 diffuse 保持 0
// （DDGI 全权负责 diffuse ambient，2026-09-06 校准不变），specular 以低系
// 数开启：0.35 对照 HDR 天空 4.2-6.0 量级给出宽而弱的环境高光，能量可解释。
// 注意此处 IBL cube 是独立加载的 HDR 环境，与解析天空未做单位统一；后续
// 校准只动 IBL_SPECULAR_INTENSITY，不回退 diffuse 门。
const float IBL_DIFFUSE_INTENSITY  = 0.0;
// 2026-10-23（用户定调）：环境镜面 IBL 归零——lightmap 互斥态下它曾是
// E≈0 暗区的唯一光（§20"暗部 fill"，B/R≈0.97-1.58 的残蓝来源，§21
// DARKTINT 即为补偿它）。归零后无直射+无间接的暗区=物理真黑。
// [2026-11-02 合并回收轮] 恢复 dev 的 0.35：§24 归零是 lightmap 分支的
// 观感决策，但按"合回 dev 不影响原有功能"的合并条件，默认路径源码须与
// dev 逐位一致。lightmap 态的暗部环境光由 dev 新增的 fusion
// environment-specular 通道提供（2026-11-02 互斥收窄后 lightmap 态放行，
// 物理来源优于旧 fill），DARKTINT 仍在 composite 端兜底。§24 的最终
// 去留转 lightmap 态专项重议。
const float IBL_SPECULAR_INTENSITY = 0.35;
const float SHADOW_AMBIENT_SCALE = 0.05;
// P2（sponza-gap-reaudit §4.6）: 环境镜面遮挡与日光阴影分离。旧式把太阳
// shadowVisibility 直接乘进 IBL specular（mix(0.05,1,vis)），阴影内环境镜面
// 被同步压掉 95%——太阳转到阴影侧时本应来自天空/建筑的反射一同消失。
// 镜面分支改用独立地板 0.35（阴影内天空仍经由开口可见，拱腹掠射 sheen
// 不再被日光阴影抹掉）；这是缺乏方向性环境可见性项之前的保守 stand-in，
// 漫反射分支维持 0.05 压制语义不变（当前 diffuse IBL=0，实际无操作）。
const float SHADOW_SPECULAR_SCALE = 0.35;

#ifdef PRIMAL_WORLD_SHADOW_ATLAS
#define PRIMAL_WORLD_LIGHTS 1
#ifdef PRIMAL_WORLD_SCREEN_CACHE
#define WORLD_SCREEN_SUN_CACHE 37
#endif
#ifndef PRIMAL_WORLD_SCREEN_FAST
#define WORLD_CSM_BINDING 27
#define WORLD_ATLAS_VIEWS_BINDING 25
#define WORLD_ATLAS_DEPTH_BINDING 26
#endif
#endif
#ifdef PRIMAL_WORLD_LIGHTS
layout(set=0,binding=35) uniform textureCube displaySky;
#ifdef PRIMAL_WORLD_SCREEN_FAST
// Minimal single-sun ScreenSunCache fast-path declarations (zero BVH / cascade stack).
struct WorldLightRecord {
    vec4 positionRange;
    vec4 colorIntensity;
    vec4 directionOuter;
    vec4 coneBias;
    uvec4 identity;
    vec4 halfRightArea;
    vec4 halfUpSides;
};
layout(set=0, binding=20, std430) readonly buffer WorldLights {
    uvec4 header;
    WorldLightRecord records[];
} worldLights;
layout(set=0, binding=27, std430) readonly buffer WorldSunInfo {
    uvec4 owner;
} worldSun;
layout(set=0, binding=38, std430) buffer ScreenSunMissList {
    uint groupsX;
    uint groupsY;
    uint groupsZ;
    uint missCount;
    uint width;
    uint height;
    uint maxMisses;
    uint _pad;
    uint coords[];
} missList;
bool worldSunOwner(uint index, WorldLightRecord light) {
    return worldSun.owner.w == 0x43534d31u && worldSun.owner.x == index && worldSun.owner.y == light.identity.x;
}
int loadWorldSunScreen(uint index, WorldLightRecord light, vec3 world, vec3 normal);
#else
#define WORLD_TABLE_BINDING 20
#define WORLD_GRID_BINDING 36
#define GI_SURFACE_TABLE_BINDING 33
#define GI_SURFACE_GEOMETRY_BINDING 34
#define GI_LIGHT_TLAS_BINDING 21
#define GI_LIGHT_BLAS_BINDING 22
#define GI_LIGHT_TRIANGLE_BINDING 23
#define GI_LIGHT_INSTANCE_BINDING 24
#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
bool diClearPoint(vec3 world, vec3 normal, vec3 target, float bias);
#endif
#include "../Lumen/WorldLights.glsl"
#include "../Lumen/WorldSky.glsl"
#endif
#endif

layout(set = 0, binding = 0) uniform ViewData {
    mat4 viewProjection;
    mat4 invViewProjection;
};

// 2026-09-07 修复：对齐 C++ SceneData 416B 新布局（be0dcf12 字段重排——
// jitter/previousJitter 前移至 208/216，新增 time/viewPos，shadowMatrix
// 后移 240/304，尾部 ambientLight）。旧 384B 块使 shadowMatrix0/1 读到
// time/viewPos 字节 → Chebyshev 全域≈0 → 直射×0（Vulkan 无 Metal 的
// argument-length 校验，静默错位）。
layout(set = 0, binding = 1) uniform SceneData {
    mat4 model;
    vec4 lightPos;
    vec4 lightColor;
    vec4 reflectionPlane;
    vec4 reflectionPlane2;
    vec4 reflectionPlane3;
    mat4 previousModel;
    vec2 jitter;
    vec2 previousJitter;
    float time;
    float _timePad;
    vec4 viewPos;
    mat4 shadowMatrix0;
    mat4 shadowMatrix1;
    mat4 shadowMatrix2;  // P4.2: 级联 2
    mat4 shadowMatrix3;  // P4.2: 级联 3
    // x = shadow mode (0 = pre-filtered R8 visibility, 1 = VSM moments +
    // Chebyshev), y = cascade 0 split distance, zw unused.
    vec4 shadowParams;
    // rgb = scene ambient color, a = intensity.
    vec4 ambientLight;
};

layout(set = 0, binding = 2) uniform texture2D albedoTex;
layout(set = 0, binding = 3) uniform texture2D normalTex;
layout(set = 0, binding = 4) uniform texture2D ormTex;
layout(set = 0, binding = 5) uniform texture2D depthTex;
layout(set = 0, binding = 6) uniform texture2D shadowVisTex;
layout(set = 0, binding = 7) uniform texture2D ssaoTex;   // SSAO filter output (R16F, 1.0=unoccluded)
layout(set = 0, binding = 8) uniform sampler defaultSampler;
layout(set = 0, binding = 9) uniform texture2D surfaceEmissionTex;  // world-light Le, black for unextended materials
// T4.6.5 part 37: IBL resources (cube + 2D).
layout(set = 0, binding = 10) uniform textureCube irradianceMap;
layout(set = 0, binding = 11) uniform textureCube prefilterMap;
layout(set = 0, binding = 12) uniform texture2D brdfLUT;

// sun-audit P2 第二步: DDGI 探针深度可见性（PRIMAL_PROBE_OCC 变体专用；
// 其余变体不访问。绑定常驻有效——探针不可用时 params.counts=0 早退，
// SSBO 绑 dummy 1-float 缓冲）。
layout(std430, set = 0, binding = 18) readonly buffer ProbeDepthSSBO {
    float ddgiProbeDepthBuffer[];
};
layout(set = 0, binding = 19) uniform ProbeParamsUBO {
    vec4 probeOrigin_spacing;  // xyz = grid origin, w = spacing (wu)
    vec4 probeCounts;          // xyz = counts, w = total (0 = 不可用)
};

// 与 DDGIGIGather 的 gatherOctEncode 同式：8×8 octahedral mean/variance。
vec2 probeOctDepth(vec3 dir, uint pi) {
    float l1 = abs(dir.x) + abs(dir.y) + abs(dir.z);
    vec2 uv = dir.xy / max(l1, 1e-6);
    if (dir.z < 0.0) {
        uv = (1.0 - abs(uv.yx)) * mix(vec2(-1.0), vec2(1.0),
             greaterThanEqual(uv.xy, vec2(0.0)));
    }
    uv = uv * 0.5 + 0.5;
    ivec2 texel = ivec2(clamp(int(uv.x * 8.0), 0, 7), clamp(int(uv.y * 8.0), 0, 7));
    int idx = texel.y * 8 + texel.x;
    uint base = pi * 128u;   // DEPTH_FLOATS_PER_PROBE = 128（64 mean + 64 var）
    return vec2(ddgiProbeDepthBuffer[base + idx],
                ddgiProbeDepthBuffer[base + 64u + idx]);
}

// 最近探针 Chebyshev 可见性（DDGIGIGather.visibilityWeight 同式）。
// 返回 [0.2,1]；不可用返回 -1（调用方回退 stand-in）。
float probeSpecVisibility(vec3 P) {
    if (probeCounts.w < 0.5) return -1.0;
    vec3 gridf = (P - probeOrigin_spacing.xyz) / max(probeOrigin_spacing.w, 1e-4);
    vec3 c = clamp(floor(gridf + 0.5), vec3(0.0), probeCounts.xyz - vec3(1.0));
    uint pi = uint(c.x + c.y * probeCounts.x + c.z * probeCounts.x * probeCounts.y);
    vec3 probePos = probeOrigin_spacing.xyz + c * probeOrigin_spacing.w;
    vec3 toProbe = probePos - P;
    float dist = length(toProbe);
    vec2 mv = probeOctDepth(-toProbe, pi);  // 探针→点方向（gather 同口径）
    if (mv.y < 0.0001) return -1.0;
    float d = max(dist - mv.x, 0.0);
    float cheb = mv.y / (mv.y + d * d);
    return clamp(max(cheb * 2.0, 0.2), 0.0, 1.0);
}
// VSM blurred RG32 shadow moments per cascade (Chebyshev upper bound).
layout(set = 0, binding = 13) uniform texture2D shadowMoments0;
layout(set = 0, binding = 14) uniform texture2D shadowMoments1;
layout(set = 0, binding = 15) uniform texture2D shadowMoments2;  // P4.2
layout(set = 0, binding = 16) uniform texture2D shadowMoments3;  // P4.2
layout(set = 0, binding = 17) uniform texture2D translucentTex;  // P4.1 透光强度

layout(location = 0) in vec2 inUv;
#ifdef WORLD_SCREEN_SUN_CACHE
layout(set=0, binding=WORLD_SCREEN_SUN_CACHE, std430) buffer ScreenSunCache {
    uvec2 entries[];
} screenSun;
vec3 screenSampledNormal;
float screenSampledDepth;
int screenSunPixel = -1;
uvec2 screenSunKey;

int loadWorldSunScreen(uint index, WorldLightRecord light, vec3 world, vec3 normal) {
    screenSunPixel = -1;
    uint generation = uint(_timePad);
    if (generation == 0u || gl_HelperInvocation || !worldSunOwner(index, light) ||
        (worldSun.owner.z >> 8) == 0u || shadowParams.z == 12.0) return -1;
    ivec2 size = textureSize(normalTex, 0);
    if (screenSun.entries.length() <= 1 || screenSun.entries.length() != size.x * size.y) return -1;
    // The lighting pass uses filtered texture(). Its value can differ from
    // the source texel at silhouettes, so require an exact match before the
    // 24-bit UNorm key can represent the normal used for this ray.
    ivec2 source = clamp(ivec2(inUv * vec2(size)), ivec2(0), size - ivec2(1));
    vec3 rawNormal = texelFetch(normalTex, source, 0).rgb;
    if (any(notEqual(floatBitsToUint(rawNormal), floatBitsToUint(screenSampledNormal)))) return -1;
    uint depthBits = floatBitsToUint(screenSampledDepth);
    if (depthBits != floatBitsToUint(texelFetch(depthTex, source, 0).r)) return -1;
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    screenSunPixel = pixel.y * size.x + pixel.x;
    screenSunKey = uvec2(depthBits, packUnorm4x8(vec4(rawNormal, 0.0)) | (generation << 24));
    uvec2 saved = screenSun.entries[screenSunPixel];
    if (saved.x != screenSunKey.x || (saved.y & 0x7fffffffu) != screenSunKey.y) return -1;
    screenSunPixel = -1; // This pixel already holds the certified result.
    return int(saved.y >> 31);
}

void storeWorldSunScreen(uint index, WorldLightRecord light, vec3 world, vec3 normal, int visibility) {
    // One invocation shades each pixel of the fullscreen triangle. The matching
    // load set this private index only for the primary sun and exact receiver.
    if (screenSunPixel >= 0 && visibility >= 0 && visibility <= 1)
        screenSun.entries[screenSunPixel] = screenSunKey | uvec2(0u, uint(visibility) << 31);
    screenSunPixel = -1;
}
#endif
#ifdef PRIMAL_WORLD_SCREEN_AUDIT
#include "ScreenSunAudit.glsl"
#endif
layout(location = 0) out vec4 outColor;
// Separate display reflection from the direct radiance sampled by GI.
layout(location = 1) out vec4 outEnvironmentSpecular;

// Chebyshev upper bound for VSM — mirrors RHIShaderFunctions.glsl
// ChebyshevUpperBound (minVariance = VSM_MIN_VARIANCE = 2e-5, light-bleed
// reduction via smoothstep 0.05..1.0).
float chebyshevVisibility(vec2 moments, float t) {
    if (t <= moments.x) return 1.0;
    float variance = moments.y - (moments.x * moments.x);
    variance = max(variance, 0.00002);
    float d = t - moments.x;
    float pMax = variance / (variance + d * d);
    return smoothstep(0.05, 1.0, pMax);
}

// PBR helpers — translated from
// Engine/Graphics/Metal/shaders/CommonFunction.metal:256-293 +
// Engine/Graphics/RHI/Shaders/RHIShaderPBR.metal:124-150.

float DistributionGGX(vec3 N, vec3 H, float a) {
    float a2 = a * a * a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float nom = a2;
    float denom = NdotH2 * (a2 - 1.0) + 1.0;
    denom = PI * denom * denom;
    return nom / denom;
}

float GeometrySchlickGGX(float NdotV, float k) {
    float r = k + 1.0;
    float a = (r * r) / 8.0;
    return NdotV / (NdotV * (1.0 - k) + k);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float k) {
    return GeometrySchlickGGX(max(dot(N, V), 0.0), k)
         * GeometrySchlickGGX(max(dot(N, L), 0.0), k);
}

vec3 FresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// T4.6.5 part 37: roughness-aware Fresnel for IBL (mirror Metal
// FresnelSchlickRoughness in RHIShaderPBR.metal). The roughness term blends
// F0 toward 1.0 as roughness increases — gives metals a softer grazing tint.
vec3 FresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0)
         * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 SamplePrefilteredEnvironment(vec3 direction, float roughness) {
    // The prefilter bake distributes roughness over every mip in the bound
    // view. Query that view rather than assuming a five-level allocation.
    float maxLod = float(max(textureQueryLevels(samplerCube(prefilterMap, defaultSampler)) - 1, 0));
    return textureLod(samplerCube(prefilterMap, defaultSampler), direction,
                      clamp(roughness, 0.0, 1.0) * maxLod).rgb;
}

#ifdef PRIMAL_WORLD_LIGHT_SAMPLING
// WLS1 follows the WLG1 cell lists. No table for explicit full traversal,
// WLG2 or short lists. Keep exact local lists when the grid reduced the set.
const uint lightDraws = 8u;
uint lightSamplingTable(WorldLightCandidates list, out uint exactCount) {
    exactCount = 0u;
    uint size = uint(worldGrid.words.length());
    if (size < 20u || worldGrid.words[0] != 0x574c4731u ||
        list.analytic != worldAnalyticCount() || worldGrid.words[3] != list.analytic) return 0u;
    uint base = 20u + 2u * 512u + worldGrid.words[13];
    if (base + 3u > size || worldGrid.words[base] != 0x574c5331u) return 0u;
    exactCount = worldGrid.words[base + 1u];
    if (exactCount + lightDraws >= list.analytic ||
        size != base + 3u + exactCount + 2u * (list.analytic - exactCount)) return 0u;
    return base;
}

uint lightHash(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}

// Return the original 1/(8*p) weight using the full quantized interval,
// including when the interval straddles a sampling boundary.
uint pointForTicket(uint cdf, uint count, uint ticket, out float weight) {
#ifdef PRIMAL_WORLD_LIGHT_STABLE
    // This PSO requires a verified uniform CDF even on a history miss.
    uint rank = ((ticket >> 16u) * count +
                 ((((ticket & 65535u) + 1u) * count - 1u) >> 16u)) >> 11u;
    uint step24 = uint(reflectionPlane2.w) - 1u;
    uint wide = uint((((rank + 1u) * step24) & 0xffffffu) < step24);
    weight = 16777216.0 / float(worldGrid.words[cdf] + wide);
    return worldGrid.words[cdf + 2u * rank + 1u];
#else
    uint lo = 0u, hi = count - 1u;
    // Near-uniform lists usually resolve in two reads. Always check against
    // the real CDF before using the estimate, even for equal-power lights.
    uint guess = min(uint(float(ticket) * (float(count) / 134217728.0)), hi);
    uint offset = cdf + 2u * guess;
    uint first = guess == 0u ? 0u : worldGrid.words[offset - 2u];
    uint end = worldGrid.words[offset];
    if (ticket >= first && ticket < end) {
        weight = 16777216.0 / float(end - first);
        return worldGrid.words[offset + 1u];
    }
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (ticket < worldGrid.words[cdf + 2u * mid]) hi = mid;
        else lo = mid + 1u;
    }
    uint at = cdf + 2u * lo;
    uint begin = lo == 0u ? 0u : worldGrid.words[at - 2u];
    weight = 16777216.0 / float(worldGrid.words[at] - begin);
    return worldGrid.words[at + 1u];
#endif
}

#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
float photometricWindow(float d2, float radius) {
    float attenuation = 1.0 / max(d2, 1e-4);
    if (radius > 0.0) attenuation *= 1.0 - smoothstep(0.8, 1.0, sqrt(d2) / radius);
    return attenuation;
}

// Retain only the two scalars used to normalize and shade the winner.
// The guide keeps its clamped distance even for a rejected light.
float pointScore(vec4 pos, vec3 world, vec3 normal, out vec2 factors) {
    vec3 d = pos.xyz - world;
    float r2 = dot(d, d);
    float d2 = max(r2, 1e-12);
    float invDistance = inversesqrt(d2);
    float attenuation = photometricWindow(d2, pos.w);
    bool valid = r2 > 1e-12 && (pos.w <= 0.0 || r2 < pos.w * pos.w);
    factors = vec2(invDistance, valid ? attenuation : 0.0);
    float cosine = max(dot(normal, d), 0.0) * invDistance;
    return reflectionPlane3.z * cosine * attenuation;
}
#endif

// Unoccluded point irradiance is only a proposal. The selected light still
// uses current visibility and the full material response.
float pointGuide(uint index, vec3 world, vec3 normal) {
#if defined(PRIMAL_WORLD_LIGHT_NEIGHBOR) && (defined(PRIMAL_WORLD_LIGHT_STABLE) || defined(PRIMAL_WORLD_SHADOWED_POINTS))
    // These PSOs are only dispatched for equal-power photometric points.
    vec2 unused;
    return pointScore(worldLights.records[index].positionRange, world, normal, unused);
#else
#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
    WorldLightRecord light;
    light.positionRange = worldLights.records[index].positionRange;
    if (reflectionPlane3.z > 0.0) {
        vec2 unused;
        return pointScore(light.positionRange, world, normal, unused);
    }
#else
    WorldLightRecord light = worldLights.records[index];
#endif
    vec3 delta = light.positionRange.xyz - world;
    float d2 = max(dot(delta, delta), 1e-12);
    float cosine = max(dot(normal, delta), 0.0) * inversesqrt(d2);
    float radius = light.positionRange.w;
#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
    light.identity.w = worldLights.records[index].identity.w;
    light.colorIntensity = worldLights.records[index].colorIntensity;
#endif
    float attenuation;
    if (light.identity.w != 0u) {
        attenuation = 1.0 / max(d2, 1e-4);
        if (radius > 0.0) attenuation *= 1.0 - smoothstep(0.8, 1.0, sqrt(d2) / radius);
    } else {
        attenuation = radius > 0.0 ? max(1.0 - d2 / (radius * radius), 0.0) : 0.0;
    }
    vec4 c = light.colorIntensity;
    return max(max(c.r, c.g), max(c.b, 0.0)) * c.w * cosine * attenuation;
#endif
}

// A spatially sorted CDF permits finer subintervals without more shadow rays.
// Select one occurrence per stratum, including repeated indices.
const uint guideBits = 3u;
const uint guideCount = 1u << guideBits;

#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
uint neighborPoint(uint draw, uvec4 indices, vec4 baseWeight, vec3 world, vec3 normal, out float weight);
#else
float freshGuide;
#endif
#ifndef PRIMAL_WORLD_SHADOWED_POINTS
vec2 winnerFactors; // current draw only, never written to reservoir history
#endif
uint diCount = 0u, diScramble, diPhase, diKey;

bool diClearPoint(vec3 world, vec3 normal, vec3 target, float bias) {
    return diCount != 0u && lightPointInBox(world, normal, target, bias, model[0].xyz, model[1].xyz);
}
#endif
uint guidedPoint(uint cdf, uint count, uint draw, uint key, vec3 world, vec3 normal, out float weight) {
#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
    if (diCount > 1u) {
        uvec4 indices;
        vec4 baseWeight;
#ifdef PRIMAL_WORLD_LIGHT_STABLE
        // Rotate three evenly spaced tickets inside each of the eight
        // strata. Each is uniform on the 24-bit lattice (gaps differ by 1).
        uint shift = (lightHash(diScramble + draw) ^ diPhase) >> 8u;
        uvec3 tickets = (draw << 24u) | ((shift + uvec3(0u, 0x555555u, 0xaaaaabu)) & 0xffffffu);
        // Stable dispatch has already verified every quantized CDF endpoint.
        // Invert just the three sampled intervals, including the fractional carry.
        uvec3 rank = ((tickets >> 16u) * count +
                      ((((tickets & 65535u) + 1u) * count - 1u) >> 16u)) >> 11u;
        uvec3 at = cdf + 2u * rank;
        indices = uvec3(worldGrid.words[at.x + 1u], worldGrid.words[at.y + 1u],
                        worldGrid.words[at.z + 1u]).xyzz;
        uint step24 = uint(reflectionPlane2.w) - 1u;
        uvec3 wide = uvec3(lessThan(((rank + 1u) * step24) & 0xffffffu, uvec3(step24)));
        baseWeight = (16777216.0 / vec3(uvec3(worldGrid.words[cdf]) + wide)).xyzz;
#else
#if defined(PRIMAL_WORLD_LIGHT_NEIGHBOR) && defined(PRIMAL_WORLD_SHADOWED_POINTS)
        // Only the high 22 bits of each byte rotation enter its quarter.
        // The phase affects those bits alone, leaving draw and quarter intact.
        uint h = lightHash(diScramble + draw);
        uvec4 offsets = uvec4(h >> 10u, (h >> 2u) & 0x3fffffu,
                              ((h & 65535u) << 6u) | (h >> 26u),
                              ((h & 255u) << 14u) | (h >> 18u));
        uvec4 tickets = ((draw << 24u) | (diPhase >> 10u)) ^
                        ((uvec4(0u, 1u, 2u, 3u) << 22u) | offsets);
#else
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
        // Four uniform rotations of one scrambled word. Use a different
        // leading byte in each quarter and an independent RIS draw below.
        uint h = lightHash(diScramble + draw);
        uvec4 offsets = uvec4(h, (h << 8u) | (h >> 24u), (h << 16u) | (h >> 16u), (h << 24u) | (h >> 8u));
#else
        // Four lanes of lightHash. Fetch all CDF entries before following record indices.
        uvec4 offsets = uvec4(diScramble + 4u * draw) + uvec4(0u, 1u, 2u, 3u);
        offsets ^= offsets >> 16u;
        offsets *= 0x7feb352du;
        offsets ^= offsets >> 15u;
        offsets *= 0x846ca68bu;
        offsets ^= offsets >> 16u;
#endif
        uvec4 tickets = uvec4(draw << 24u) | (uvec4(0u, 1u, 2u, 3u) << 22u) | ((offsets ^ diPhase) >> 10u);
#endif
        if (reflectionPlane2.w != 0.0) {
            // Invert floor(k * 2^27 / count). Split ((ticket + 1) * count - 1)
            // at bit 16 to keep both products in uint for up to 4096 lights.
            uvec4 rank = ((tickets >> 16u) * count +
                          ((((tickets & 65535u) + 1u) * count - 1u) >> 16u)) >> 11u;
            uvec4 at = cdf + 2u * rank;
            indices = uvec4(worldGrid.words[at.x + 1u], worldGrid.words[at.y + 1u],
                            worldGrid.words[at.z + 1u], worldGrid.words[at.w + 1u]);
            uint step24 = uint(reflectionPlane2.w) - 1u;
            // The fractional carry is the extra tick of a wider interval.
            uvec4 wide = uvec4(lessThan(((rank + 1u) * step24) & 0xffffffu, uvec4(step24)));
            baseWeight = 16777216.0 / vec4(uvec4(worldGrid.words[cdf]) + wide);
        } else {
            indices.x = pointForTicket(cdf, count, tickets.x, baseWeight.x);
            indices.y = pointForTicket(cdf, count, tickets.y, baseWeight.y);
            indices.z = pointForTicket(cdf, count, tickets.z, baseWeight.z);
            indices.w = pointForTicket(cdf, count, tickets.w, baseWeight.w);
        }
#endif
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
        return neighborPoint(draw, indices, baseWeight, world, normal, weight);
#else
        vec4 score;
#ifndef PRIMAL_WORLD_SHADOWED_POINTS
        vec2 a, b, c, d;
        if (reflectionPlane3.z > 0.0) {
            score = baseWeight * vec4(
                pointScore(worldLights.records[indices.x].positionRange, world, normal, a),
                pointScore(worldLights.records[indices.y].positionRange, world, normal, b),
                pointScore(worldLights.records[indices.z].positionRange, world, normal, c),
                pointScore(worldLights.records[indices.w].positionRange, world, normal, d));
        } else
#endif
        {
            score = baseWeight * vec4(pointGuide(indices.x, world, normal), pointGuide(indices.y, world, normal),
                                      pointGuide(indices.z, world, normal), pointGuide(indices.w, world, normal));
        }
        float total = dot(score, vec4(1.0));
        vec4 q = total > 0.0 ? mix(vec4(0.25), score / total, 0.98) : vec4(0.25);
        float u = float(lightHash(key + guideCount) >> 8u) / 16777216.0;
        uint pick = u < q.x ? 0u : u < q.x + q.y ? 1u : u < q.x + q.y + q.z ? 2u : 3u;
#ifndef PRIMAL_WORLD_SHADOWED_POINTS
        if (reflectionPlane3.z > 0.0)
            winnerFactors = pick == 0u ? a : pick == 1u ? b : pick == 2u ? c : d;
#endif
        freshGuide = score[pick] / baseWeight[pick];
        weight = baseWeight[pick] / (4.0 * q[pick]);
        return indices[pick];
#endif
    }
    // Cold and disoccluded pixels still draw from all eight spatial strata.
    // Keep just the scores and reconstruct the winning ticket after selection.
    vec4 first, second;
    for (uint g = 0u; g < 2u; ++g) {
        vec4 scores;
        for (uint k = 0u; k < 4u; ++k) {
            uint sub = 4u * g + k;
            uint ticket = (draw << 24u) | (sub << (24u - guideBits)) |
                          (lightHash(key + sub) >> (8u + guideBits));
            float w;
            uint index = pointForTicket(cdf, count, ticket, w);
            scores[k] = w * pointGuide(index, world, normal);
        }
        if (g == 0u) first = scores;
        else second = scores;
    }
    float total = dot(first, vec4(1.0)) + dot(second, vec4(1.0));
    float u = float(lightHash(key + guideCount) >> 8u) / 16777216.0;
    vec4 uniformQ = vec4(1.0 / float(guideCount));
    vec4 q = total > 0.0 ? mix(uniformQ, first / total, 0.98) : uniformQ;
    float firstMass = dot(q, vec4(1.0));
    uint sub = 0u;
    if (u >= firstMass) {
        u -= firstMass;
        sub = 4u;
        q = total > 0.0 ? mix(uniformQ, second / total, 0.98) : uniformQ;
    }
    uint pick = u < q.x ? 0u : u < q.x + q.y ? 1u : u < q.x + q.y + q.z ? 2u : 3u;
    sub += pick;
    uint ticket = (draw << 24u) | (sub << (24u - guideBits)) |
                  (lightHash(key + sub) >> (8u + guideBits));
    uint index = pointForTicket(cdf, count, ticket, weight);
    weight /= float(guideCount) * q[pick];
    return index;
#else
    const uint groups = guideCount / 4u;
    const uint candidates = guideCount;
    uvec4 indices[guideCount / 4u];
    vec4 baseWeight[guideCount / 4u], score[guideCount / 4u];
    float total = 0.0;
    for (uint g = 0u; g < groups; ++g) {
        for (uint k = 0u; k < 4u; ++k) {
            uint sub = 4u * g + k;
            uint ticket = (draw << 24u) | (sub << (24u - guideBits)) |
                          (lightHash(key + sub) >> (8u + guideBits));
            float w;
            uint index = pointForTicket(cdf, count, ticket, w);
            indices[g][k] = index;
            baseWeight[g][k] = w;
            score[g][k] = w * pointGuide(index, world, normal);
        }
        total += dot(score[g], vec4(1.0));
    }
    // One independent draw across all candidates. Do not renormalize within
    // a group: the inverse weight needs the unconditional selection probability.
    float u = float(lightHash(key + guideCount) >> 8u) / 16777216.0;
    vec4 uniformQ = vec4(1.0 / float(candidates));
    vec4 q = total > 0.0 ? mix(uniformQ, score[0] / total, 0.98) : uniformQ;
    uint g = 0u;
    float firstMass = dot(q, vec4(1.0));
    if (u >= firstMass) {
        u -= firstMass;
        g = 1u;
        q = total > 0.0 ? mix(uniformQ, score[1] / total, 0.98) : uniformQ;
    }
    uint pick = u < q.x ? 0u : u < q.x + q.y ? 1u : u < q.x + q.y + q.z ? 2u : 3u;
    weight = baseWeight[g][pick] / (float(candidates) * q[pick]);
    return indices[g][pick];
#endif
}

#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
// One reservoir per spatial stratum. Shared confidence preserves the sum
// even when moving lights change Morton order between strata.
// Store each stratum in a contiguous plane for adjacent fragment lanes.
// Plane 0 stores positive clip W (16 bits), octahedral normal (6+6) and M (4).
// Planes 1..4 hold pairs of low words. Planes 5..6 hold groups of high bytes.
layout(set=0, binding=37, std430) readonly buffer PreviousDI { uint previousDI[]; };
layout(set=0, binding=38, std430) writeonly buffer CurrentDI { uint currentDI[]; };
uint diPixel, diSource, diArea, diKept = 0u;
#ifndef PRIMAL_WORLD_LIGHT_NEIGHBOR
uint diWriteLow, diWriteHigh;
#else
uint diWriteLow = 0u, diWriteHigh = 0u;
uint diNeighbor;
float diNeighborMass = 0.0;
#ifdef PRIMAL_WORLD_SHADOW_ATLAS
// Read only the history planes needed by this stratum.
#define DI_STREAM_HISTORY
#ifdef PRIMAL_WORLD_LIGHT_STABLE
uvec2 diLowPair, diHighPair;
#endif
#else
uvec4 diNeighborLow;
uvec2 diNeighborHigh;
#endif
#endif
#ifndef DI_STREAM_HISTORY
uvec4 diReadLow;
uvec2 diReadHigh;
#endif

vec2 foldNormal(vec2 v) {
    return (1.0 - abs(v.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(v, vec2(0.0)));
}

uint receiverTag(float w, vec3 n) {
    n /= dot(abs(n), vec3(1.0));
    vec2 oct = n.z < 0.0 ? foldNormal(n.xy) : n.xy;
    uvec2 code = uvec2(round(oct * 31.5 + 31.5));
    uint depth = (floatBitsToUint(w) + 0x4000u) >> 15u;
    return (diCount << 28u) | (code.x << 22u) | (code.y << 16u) | depth;
}

uint previousConfidence(vec3 world, vec3 normal) {
    if (reflectionPlane2.y == 0.0) return 0u;
    vec4 clip = previousModel * vec4(world, 1.0);
    if (clip.w <= 0.0) return 0u;
    vec2 uv = (clip.xy / clip.w + previousJitter) * vec2(0.5, -0.5) + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThanEqual(uv, vec2(1.0)))) return 0u;
    uvec2 p = uvec2(uv * reflectionPlane3.xy);
    diSource = p.y * uint(reflectionPlane3.x) + p.x;
    uint tag = previousDI[diSource];
    float w = uintBitsToFloat((tag & 65535u) << 15u);
    if (tag == 0u || abs(w - clip.w) > max(0.01, 0.015 * clip.w)) return 0u;
    vec2 oct = vec2((tag >> 22u) & 63u, (tag >> 16u) & 63u) / 31.5 - 1.0;
    vec3 n = vec3(oct, 1.0 - abs(oct.x) - abs(oct.y));
    if (n.z < 0.0) n.xy = foldNormal(oct);
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
    // One previous-frame neighbor per receiver, rotating to avoid fixed pairs.
    // Equal packed normals let both histories share the center's normal test.
#ifdef PRIMAL_WORLD_LIGHT_STABLE
    // Vary the reach as well as the direction to disperse shared ancestors.
    const ivec2 offsets[4] = ivec2[4](ivec2(2,1), ivec2(-1,4), ivec2(-4,-3), ivec2(3,-2));
#else
    const ivec2 offsets[4] = ivec2[4](ivec2(2,1), ivec2(-1,2), ivec2(-2,-1), ivec2(1,-2));
#endif
    // Reflect by parity to spread shared history across the four quadrants.
    // The offset parity is fixed for this frame, so this remains a permutation.
    ivec2 delta = offsets[uint(reflectionPlane2.x) & 3u] * (1 - 2 * ivec2(p.yx & 1u));
    uvec2 q = uvec2(ivec2(p) + delta);
    if (all(lessThan(q, uvec2(reflectionPlane3.xy)))) {
        diNeighbor = q.y * uint(reflectionPlane3.x) + q.x;
        uint other = previousDI[diNeighbor];
        float z = uintBitsToFloat((other & 65535u) << 15u);
        if (((other ^ tag) & 0x0fff0000u) == 0u && abs(z - clip.w) <= max(0.01, 0.015 * clip.w))
            diNeighborMass = 0.5 * float(min(min(other, tag) >> 28u, 7u));
    }
#endif
    return dot(normalize(n), normal) >= 0.95 ? min(tag >> 28u, 7u) : 0u;
}

#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
float neighborTarget(uint index, vec3 world, vec3 normal) {
#if defined(PRIMAL_WORLD_LIGHT_STABLE) && defined(PRIMAL_WORLD_SHADOWED_POINTS)
    // The shadowed loop benefits from the original distance window.
    return max(pointGuide(index, world, normal), 1e-6);
#else
#if !defined(PRIMAL_WORLD_LIGHT_STABLE) && !defined(PRIMAL_WORLD_SHADOWED_POINTS)
    if (reflectionPlane3.z > 0.0)
#endif
    {
        // Proposal only. The winner still uses the exact photometric window.
        vec4 pos = worldLights.records[index].positionRange;
        vec3 d = pos.xyz - world;
        float inv = inversesqrt(max(dot(d, d), 1e-12));
        float t = clamp(4.0 * (pos.w * inv - 1.0), 0.0, 1.0);
        // The linear-distance fade parameter is 5t/(4+t).
#ifdef PRIMAL_WORLD_LIGHT_STABLE
        // Approximate the whole smoothstep with t²(3-2t) + (85/64)t²(1-t)².
        // The correction fits the midpoint and leaves both endpoint slopes zero.
        float fade = pos.w > 0.0 ? t * t * ((1.328125 * t - 4.65625) * t + 4.328125) : 1.0;
#else
        float fade = pos.w > 0.0 ? smoothstep(0.0, 1.0, t + (2.0 / 9.0) * t * (1.0 - t)) : 1.0;
#endif
        float nl = max(dot(normal, d), 0.0) * inv;
        return max(reflectionPlane3.z * nl * (min(inv * inv, 1e4) * fade), 1e-6);
    }
#ifndef PRIMAL_WORLD_LIGHT_STABLE
    return max(pointGuide(index, world, normal), 1e-6);
#endif
#endif
}

uint neighborPoint(uint draw, uvec4 indices, vec4 baseWeight, vec3 world, vec3 normal, out float weight) {
#ifndef DI_STREAM_HISTORY
    // Decode both canonical indices and weights together from the planes
    // fetched before the light loop. No previous-frame visibility is reused.
    uint pair = draw >> 1u, group = draw >> 2u;
    uvec2 lo = uvec2(diReadLow[pair], diNeighborLow[pair]) >> (16u * (draw & 1u));
    uvec2 hi = uvec2(diReadHigh[group], diNeighborHigh[group]) >> (8u * (draw & 3u));
#elif defined(PRIMAL_WORLD_LIGHT_STABLE)
    // Each low word serves two consecutive strata, each high word four.
    // Draws visit strata 0..7 in order, so the first draw fills both pairs.
    if ((draw & 1u) == 0u) {
        uint source = diNeighborMass > 0.0 ? diNeighbor : diSource;
        uint low = (1u + (draw >> 1u)) * diArea;
        diLowPair = uvec2(previousDI[low + diSource], previousDI[low + source]);
        if ((draw & 3u) == 0u) {
            uint high = (5u + (draw >> 2u)) * diArea;
            diHighPair = uvec2(previousDI[high + diSource], previousDI[high + source]);
        }
    }
    uvec2 lo = diLowPair >> (16u * (draw & 1u));
    uvec2 hi = diHighPair >> (8u * (draw & 3u));
#else
    // Leave the moving loop free of inter-draw dependencies. A rejected
    // neighbor aliases the valid center, with zero weight in either loop.
    uint source = diNeighborMass > 0.0 ? diNeighbor : diSource;
    uint low = (1u + (draw >> 1u)) * diArea;
    uint high = (5u + (draw >> 2u)) * diArea;
    uvec2 lo = uvec2(previousDI[low + diSource], previousDI[low + source]) >> (16u * (draw & 1u));
    uvec2 hi = uvec2(previousDI[high + diSource], previousDI[high + source]) >> (8u * (draw & 3u));
#endif
    uvec2 old = lo & 4095u;
    // Each high byte is the exponent. The low word carries four mantissa bits.
    vec2 oldWeight = uintBitsToFloat(((hi & 255u) << 23u) | ((lo & 0xf000u) << 7u));

#ifdef PRIMAL_WORLD_LIGHT_STABLE
    // The three proposals contribute half a sample in total. Both
    // histories keep their original share of M-1 across every stratum.
    vec4 target = vec3(neighborTarget(indices.x, world, normal),
                       neighborTarget(indices.y, world, normal),
                       neighborTarget(indices.z, world, normal)).xyzz;
    vec4 fresh = vec4((baseWeight.xyz * (0.5 / 3.0)) * target.xyz, 0.0);
#else
    // One RIS draw. Each fresh quarter represents 1/4 of one sample.
    // Both histories split M-1 identically in every stratum, even after a
    // Morton reorder. All six targets are evaluated at the current receiver.
    vec4 target = vec4(neighborTarget(indices.x, world, normal),
                       neighborTarget(indices.y, world, normal),
                       neighborTarget(indices.z, world, normal),
                       neighborTarget(indices.w, world, normal));
    vec4 fresh = (0.25 * baseWeight) * target;
#endif
    float center = neighborTarget(old.x, world, normal);
#if defined(PRIMAL_WORLD_LIGHT_STABLE) || defined(PRIMAL_WORLD_SHADOWED_POINTS)
    // Reuse only this receiver's guide. Keep the two reservoir weights separate.
    float nearTarget = old.x == old.y ? center : neighborTarget(old.y, world, normal);
#else
    float nearTarget = neighborTarget(old.y, world, normal);
#endif
    float b = (float(diCount - 1u) - diNeighborMass) * oldWeight.x * center;
    float c = diNeighborMass * oldWeight.y * nearTarget;
    float total = dot(fresh, vec4(1.0)) + (b + c);
    float u = float(lightHash(diKey + (guideCount + 1u) * lightDraws + draw) >> 8u) / 16777216.0;
    float r = u * total;
    bool keep = r < b + c, useNeighbor = r < c;
    r -= b + c;
    // Select the index and target with the same prefix comparisons.
    bool first = r < fresh.x, left = r < fresh.x + fresh.y;
    bool third = r < fresh.x + fresh.y + fresh.z;
    uint selected = keep ? (useNeighbor ? old.y : old.x)
                         : left ? (first ? indices.x : indices.y) : (third ? indices.z : indices.w);
    float selectedTarget = keep ? (useNeighbor ? nearTarget : center)
                                : left ? (first ? target.x : target.y) : (third ? target.z : target.w);
    // Pack both audit counters in one sum. The neighbor stride is 9 counts of 16.
    diKept += uint(keep) + (useNeighbor ? 144u : 0u);
#ifdef PRIMAL_WORLD_LIGHT_STABLE
    weight = total / ((float(diCount) - 0.5) * selectedTarget);
#else
    weight = total / (float(diCount) * selectedTarget);
#endif
    return selected;
}
#endif

uint temporalPoint(uint fresh, uint draw, uint key, vec3 world, vec3 normal, inout float weight) {
    if (diCount == 0u) return fresh;
    uint selected = fresh;
    uint lowPlane = (1u + (draw >> 1u)) * diArea;
    uint highPlane = (5u + (draw >> 2u)) * diArea;
#ifndef PRIMAL_WORLD_LIGHT_NEIGHBOR
    uint byteShift = 8u * (draw & 3u);
    if (diCount > 1u) {
        // Store canonical indices, not CDF ranks. The normalized weight already
        // includes the probability of the guided draw and the stratum width.
        uint low = diReadLow[draw >> 1u] >> (16u * (draw & 1u));
        uint old = low & 4095u;
        uint bits = ((diReadHigh[draw >> 2u] >> byteShift) & 255u) << 4u | ((low >> 12u) & 15u);
        float oldWeight = uintBitsToFloat(bits << 19u);
        float t0 = max(freshGuide, 1e-6);
#ifdef PRIMAL_WORLD_SHADOWED_POINTS
        float t1 = max(pointGuide(old, world, normal), 1e-6);
#else
        vec2 oldFactors;
        float t1 = reflectionPlane3.z > 0.0
            ? pointScore(worldLights.records[old].positionRange, world, normal, oldFactors)
            : pointGuide(old, world, normal);
        t1 = max(t1, 1e-6);
#endif
        float a = weight * t0;
        float b = float(diCount - 1u) * oldWeight * t1;
        float u = float(lightHash(key + (guideCount + 1u) * lightDraws + draw) >> 8u) / 16777216.0;
        bool keep = u * (a + b) < b;
        selected = keep ? old : fresh;
#ifndef PRIMAL_WORLD_SHADOWED_POINTS
        if (keep && reflectionPlane3.z > 0.0) winnerFactors = oldFactors;
#endif
        weight = (a + b) / (float(diCount) * (keep ? t1 : t0));
        diKept += uint(keep);
    }
#endif
    // Draws are processed in order. Keep all 12 canonical index bits and
    // round the positive weight to its full exponent and four mantissa bits.
    uint bits = (floatBitsToUint(weight) + 0x40000u) >> 19u;
    uint low = ((bits & 15u) << 12u) | selected;
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
    // Newest stratum at the top. After two halfwords or four bytes all
    // older strata have shifted out, leaving the original plane layout.
    diWriteLow = (diWriteLow >> 16u) | (low << 16u);
    diWriteHigh = (diWriteHigh >> 8u) | ((bits >> 4u) << 24u);
    if ((draw & 1u) != 0u) {
        currentDI[lowPlane + diPixel] = diWriteLow;
        if ((draw & 2u) != 0u) currentDI[highPlane + diPixel] = diWriteHigh;
    }
#else
    if ((draw & 1u) == 0u) diWriteLow = low;
    else currentDI[lowPlane + diPixel] = diWriteLow | (low << 16u);
    if (byteShift == 0u) diWriteHigh = 0u;
    diWriteHigh |= (bits >> 4u) << byteShift;
    if (byteShift == 24u) currentDI[highPlane + diPixel] = diWriteHigh;
#endif
    return selected;
}
#endif

uint sampledLightIndex(uint base, uint exactCount, uint analytic, uint ordinal,
                       vec3 world, vec3 normal, out float weight) {
    weight = 1.0;
    if (ordinal < exactCount) return worldGrid.words[base + 3u + ordinal];
    uint draw = ordinal - exactCount;
    if (draw >= lightDraws) return analytic + draw - lightDraws; // exact mesh emitters

#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
    uint key = diKey;
#else
    uvec2 pixel = uvec2(gl_FragCoord.xy);
    uint seed = worldGrid.words[base + 2u];
    uint frame = uint(reflectionPlane2.x);
    uint key = lightHash(pixel.x | (pixel.y << 16u)) ^ lightHash(seed + 0x9e3779b9u * frame);
#endif
    uint cdf = base + 3u + exactCount;
#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
    uint fresh = guidedPoint(cdf, analytic - exactCount, draw, key + (guideCount + 1u) * draw, world, normal, weight);
    return temporalPoint(fresh, draw, key, world, normal, weight);
#else
    return guidedPoint(cdf, analytic - exactCount, draw, key + (guideCount + 1u) * draw, world, normal, weight);
#endif
}
#endif

#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
vec3 diDiffuse;
vec2 diGGX;
#endif
vec3 worldLightResponse(vec3 towardLight, vec3 incoming, vec3 N, vec3 V, vec3 F0,
                        vec3 albedo, float metallic, float roughness, float NdotV, float geometryV) {
    float nl = max(dot(N, towardLight), 0.0);
    if (shadowParams.z == 14.0) return incoming * nl;
    vec3 halfSum = V + towardLight;
    vec3 halfVector = halfSum * inversesqrt(max(dot(halfSum, halfSum), 1e-12));
#if defined(PRIMAL_WORLD_SHADOWED_POINTS) && !defined(PRIMAL_WORLD_LIGHT_NEIGHBOR)
    vec3 f = FresnelSchlick(max(dot(halfVector, V), 0.0), F0);
    vec3 spec = DistributionGGX(N, halfVector, roughness) *
                (geometryV * GeometrySchlickGGX(nl, roughness)) * f /
                (4.0 * NdotV * nl + 0.001);
    vec3 lambert = (vec3(1.0) - f) * (1.0 - metallic) * albedo / PI;
#else
    // Keep the Schlick fifth power and the specular scale scalar until
    // the final RGB products.
    float oneMinus = clamp(1.0 - dot(halfVector, V), 0.0, 1.0);
    float square = oneMinus * oneMinus;
    vec3 f = F0 + (1.0 - F0) * (square * square * oneMinus);
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
    // Combine the GGX, masking and response denominators before dividing.
    float nh = max(dot(N, halfVector), 0.0);
    float d = nh * nh * diGGX.x + 1.0;
    float g = nl * (1.0 - roughness) + roughness;
    float scale = (diGGX.y * nl) / ((PI * d * d) * g * (4.0 * NdotV * nl + 0.001));
#else
    float scale = DistributionGGX(N, halfVector, roughness) *
                  (geometryV * GeometrySchlickGGX(nl, roughness)) / (4.0 * NdotV * nl + 0.001);
#endif
    vec3 spec = f * scale;
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
    vec3 lambert = (vec3(1.0) - f) * diDiffuse;
#else
    vec3 lambert = (vec3(1.0) - f) * ((1.0 - metallic) * albedo / PI);
#endif
#endif
    return (lambert + spec) * incoming * nl;
}
#endif

#if PRIMAL_GI_PAIRED_POINTS && defined(WORLD_GRID_BINDING) && !defined(PRIMAL_WORLD_LIGHT_SAMPLING) && !defined(PRIMAL_P4_LIGHT_AUDIT) && !defined(WORLD_GRID_AUDIT)
#define GI_EXACT_POINT_PAIRS
// A calibrated unshadowed point has one analytic sample. Keep this
// backend's BRDF, distance window, debug mode and addition order.
vec3 exactPoint(vec4 pos, vec4 color, vec3 world, vec3 N, vec3 V, vec3 F0,
                vec3 albedo, float nonMetal, float roughness, float a2,
                float nv, float geometryV, bool irradianceOnly) {
    vec3 delta = pos.xyz - world;
    float d2 = dot(delta, delta);
    if (d2 <= 1e-12 || (pos.w > 0.0 && d2 >= pos.w * pos.w) || color.w <= 0.0) return vec3(0.0);
    vec3 L = delta * inversesqrt(d2);
    float nl = dot(N, L);
    if (nl <= 0.0) return vec3(0.0);
    float attenuation = 1.0 / max(d2, 1e-4);
    if (pos.w > 0.0) attenuation *= 1.0 - smoothstep(0.8, 1.0, sqrt(d2) / pos.w);
    vec3 incoming = color.rgb * (color.w * attenuation);
    if (irradianceOnly) return incoming * nl;
    vec3 h = V + L;
    h *= inversesqrt(max(dot(h, h), 1e-12));
    float nh = max(dot(N, h), 0.0);
    float d = nh * nh * (a2 - 1.0) + 1.0;
    float distribution = a2 / (PI * d * d);
    vec3 f = FresnelSchlick(max(dot(h, V), 0.0), F0);
    vec3 spec = distribution * (geometryV * GeometrySchlickGGX(nl, roughness)) * f /
                (4.0 * nv * nl + 0.001);
    vec3 lambert = (vec3(1.0) - f) * nonMetal * albedo / PI;
    return (lambert + spec) * incoming * nl;
}
#endif

#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
uint diTag = 0u;
void deferredLighting() {
    diPixel = uint(gl_FragCoord.y) * uint(reflectionPlane3.x) + uint(gl_FragCoord.x);
    diArea = uint(reflectionPlane3.x) * uint(reflectionPlane3.y);
#else
void main() {
#endif
#ifdef PRIMAL_WORLD_SCREEN_AUDIT
    markScreenSunAudit(0u);
#endif
    outEnvironmentSpecular = vec4(0.0);
#ifdef PRIMAL_D3D12_DEFERRED_DIAGNOSTICS
    // Only the scene constant buffer is required for the draw diagnostics.
    if (shadowParams.z == 8.0 || shadowParams.z == 9.0) {
        outColor = (shadowParams.z == 8.0) ? vec4(vec3(0.5), 1.0)
            : vec4(gl_FragCoord.xy / vec2(2560.0, 1440.0), 0.0, 1.0);
        return;
    }
#endif
    vec4 albedoV = texture(sampler2D(albedoTex, defaultSampler), inUv);
    vec3 albedo = albedoV.rgb;
    vec3 normalEnc = texture(sampler2D(normalTex, defaultSampler), inUv).rgb;
    vec3 orm = texture(sampler2D(ormTex, defaultSampler), inUv).rgb;
    // P2-B: ORM.a 现在携带 per-instance 透光材质掩码（GBuffer 写入：
    // 石材/水体/unlit=0，布料实例>0）。旧 GBuffer 全家族写常数 1.0，
    // 透光项无法区分材质——石墙背光面也会被加"透光"。
    float transmissionMask = texture(sampler2D(ormTex, defaultSampler), inUv).a;
    float depth = texture(sampler2D(depthTex, defaultSampler), inUv).r;
#ifdef WORLD_SCREEN_SUN_CACHE
    screenSampledNormal = normalEnc;
    screenSampledDepth = depth;
#endif


    // 2026-09-06 P1 天空接入：背景像素写程序化天空（原输出黑底）。
    // B15 (2026-09-11)：常数 ×2.0 重标——旧值按 passthrough ×0.26 线性直出
    // 标定（可见开口 ~182-210/255），B10.5 换 ACES×0.10 后同一 HDR 值显示
    // 只有 ~123/255。目标回到 UE 参考 ~210/255： zenith 2.88×0.10=0.288 →
    // ACES≈0.41 → gamma ≈0.67（123）；×2.0 → 0.576 → ACES≈0.70 → ≈0.85
    // （216）。只影响可见天空像素的显示——探针 GI 供给走独立的
    // DDGI_SKY_COLOR×SkyColor.x 门（C3.3），此改动不进 GI 回路。
    if (depth >= 1.0) {
#ifdef PRIMAL_WORLD_SCREEN_AUDIT
        markScreenSunAudit(1u);
#endif
        if (shadowParams.z > 0.5 && shadowParams.z < 10.5) {
            outColor = vec4(0.0, 0.0, 0.0, 1.0);
            return;
        }
        vec2 skyNdc = vec2(inUv.x * 2.0 - 1.0, 1.0 - inUv.y * 2.0);
#ifdef PRIMAL_WORLD_LIGHTS
        skyNdc -= jitter;
#endif
        vec4 pFar = invViewProjection * vec4(skyNdc, 1.0, 1.0);
        vec3 skyDir = normalize(pFar.xyz / max(pFar.w, 1e-6) - viewPos.xyz);
        // P1.1: 内联程序化天空 → 共享 EvaluateSky（含前向散射日晕），
        // 数值与原实现一致；GI miss 项经同文件 EvaluateSkyBase 统一档位。
        // sun-audit §7 P2: 日晕色度跟随太阳线性色（Y 归一保能量档）。
#ifdef PRIMAL_WORLD_LIGHTS
        if (shadowParams.z == 14.0 || shadowParams.z == 15.0) {
            outColor = vec4(0,0,0,1);
            return;
        }
        if (ambientLight.x >= 0.0) {
            vec3 background = ambientLight.x > 0.5
                ? textureLod(samplerCube(displaySky,defaultSampler),skyDir,0.0).rgb : vec3(0.0);
            outColor = vec4(background,1.0);
            return;
        }
#endif
        vec3 sky = EvaluateSky(skyDir, normalize(lightPos.xyz), lightColor.rgb);
        outColor = vec4(sky, 1.0);
        return;
    }

    // Reconstruct world position. Y is FLIPPED (1 - uv.y*2) to match naga's
    // auto-inserted Y-negate in the WGSL GBuffer raster — the same
    // convention ShadowFilter.comp uses (T4.6.5 part 40.2) and the Metal
    // original uses. The previous unflipped port mirrored world-space Y:
    // every shadow lookup sampled the mirrored location, inverting the
    // apparent light direction.
    vec2 ndcXY = vec2(inUv.x * 2.0 - 1.0, 1.0 - inUv.y * 2.0);
#ifdef PRIMAL_WORLD_LIGHTS
    // Match the jitter used to rasterize this exact GBuffer. Ignoring it can
    // place an oblique receiver behind its own triangle every few frames.
    ndcXY -= jitter;
#endif
    vec4 ndc = vec4(ndcXY, depth, 1.0);
    vec4 worldPosH = invViewProjection * ndc;
    vec3 worldPos = worldPosH.xyz / max(worldPosH.w, 1e-6);

    // Decode GBuffer.
    vec3 N = normalize(normalEnc * 2.0 - 1.0);
    // SSAO: read filter output at full-res. If SSAO pass is disabled, texture
    // falls back to white (1.0 = unoccluded) — no darkening.
    vec4 ssao = texture(sampler2D(ssaoTex, defaultSampler), inUv);
    float ao = (ssao.r > 0.0) ? ssao.r : 1.0;
    float roughness = max(orm.g, 0.04);
    float metallic = orm.b;

    // sun-audit P2 材质消融（PRIMAL_MATERIAL_ABLATION → shadowParams.z+10
    // 编码，与 PRIMAL_LIGHTING_DEBUG 互斥；layout 零变更）：
    //   11 = gray_albedo（反照率 → 0.5 灰，定位强饱和来源）
    //   12 = flat_normal（法线 → 常量上向量，定位法线驱动的高频明暗）
    //   13 = fixed_roughness(=1)（完全粗糙，定位镜面太阳辉点）
    // 只消融直射光照响应的材质输入；GI 供给（SC 缓存）保持真实材质，
    // 避免同时改掉 GI 弹射源。
    if (shadowParams.z >= 10.5) {
        if (shadowParams.z < 11.5) albedo = vec3(0.5);
        else if (shadowParams.z < 12.5) N = vec3(0.0, 1.0, 0.0);
        else if (shadowParams.z < 13.5) roughness = 1.0;
    }

    // Light + view vectors.
    vec3 V = normalize(viewPos.xyz - worldPos);
    vec3 L = normalize(lightPos.xyz);  // directional light
    vec3 H = normalize(V + L);

    // F0 mix: dielectric 0.04 → metal albedo.
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    // Cook-Torrance specular BRDF.
    float NDF = DistributionGGX(N, H, roughness);
    float G = GeometrySmith(N, V, L, roughness);
    vec3 F = FresnelSchlick(max(dot(H, V), 0.0), F0);
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    vec3 specular = (NDF * G * F) / (4.0 * NdotV * NdotL + 0.001);

    // Energy-conserving diffuse.
    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);
    vec3 diffuse = kD * albedo / PI;

    // Shadow visibility.
    //   mode 0 (PCSS): ShadowMapModule's pre-filtered R8 visibility texture.
    //   mode 0.5 (PRIMAL_SHADOW_VIS_DEBUG): PCSS vis sampled normally, then
    //          output as grayscale — visualizes the ShadowFilter output
    //          (×(1/0.26) pre-compensates the tonemap passthrough exposure).
    //   mode 1 (VSM): project worldPos into the cascade's light clip space,
    //                 sample blurred (z, z²) moments, Chebyshev upper bound.
    // Cascade selection is BOUNDS-based with fallback (cascade 0 → 1 → lit),
    // mirroring ShadowFilter.comp — a distance split leaves a hard boundary
    // where the cascade-0 ortho box (30 world units) ends.
    // The Y-flip (0.5 - y*0.5) matches naga's auto-inserted OpFNegate on
    // gl_Position.y in ShadowDepth.wgsl (T4.6.5 part 40.1 — the same fix the
    // PCSS path needed; regressing it mirrors the shadow map vertically).
    float shadowVisibility;
    if (shadowParams.x > 0.75) {
        shadowVisibility = 1.0;
        // Cascade 0
        vec4 clip0 = shadowMatrix0 * vec4(worldPos, 1.0);
        vec3 sc0 = clip0.xyz / clip0.w;
        vec2 uv0 = vec2(sc0.x * 0.5 + 0.5, 0.5 - sc0.y * 0.5);
        bool inCascade0 = uv0.x >= 0.0 && uv0.x <= 1.0 && uv0.y >= 0.0 && uv0.y <= 1.0 &&
                          sc0.z >= 0.0 && sc0.z <= 1.0;
        if (inCascade0) {
            vec2 moments = texture(sampler2D(shadowMoments0, defaultSampler), uv0).xy;
            shadowVisibility = chebyshevVisibility(moments, sc0.z);
        } else {
            // Cascade 1
            vec4 clip1 = shadowMatrix1 * vec4(worldPos, 1.0);
            vec3 sc1 = clip1.xyz / clip1.w;
            vec2 uv1 = vec2(sc1.x * 0.5 + 0.5, 0.5 - sc1.y * 0.5);
            bool inCascade1 = uv1.x >= 0.0 && uv1.x <= 1.0 && uv1.y >= 0.0 && uv1.y <= 1.0 &&
                              sc1.z >= 0.0 && sc1.z <= 1.0;
            if (inCascade1) {
                vec2 moments = texture(sampler2D(shadowMoments1, defaultSampler), uv1).xy;
                shadowVisibility = chebyshevVisibility(moments, sc1.z);
            } else {
                // P4.2: 级联 2/3（由近到远）
                vec4 clip2 = shadowMatrix2 * vec4(worldPos, 1.0);
                vec3 sc2 = clip2.xyz / clip2.w;
                vec2 uv2 = vec2(sc2.x * 0.5 + 0.5, 0.5 - sc2.y * 0.5);
                bool inCascade2 = uv2.x >= 0.0 && uv2.x <= 1.0 && uv2.y >= 0.0 && uv2.y <= 1.0 &&
                                  sc2.z >= 0.0 && sc2.z <= 1.0;
                if (inCascade2) {
                    vec2 moments = texture(sampler2D(shadowMoments2, defaultSampler), uv2).xy;
                    shadowVisibility = chebyshevVisibility(moments, sc2.z);
                } else {
                    vec4 clip3 = shadowMatrix3 * vec4(worldPos, 1.0);
                    vec3 sc3 = clip3.xyz / clip3.w;
                    vec2 uv3 = vec2(sc3.x * 0.5 + 0.5, 0.5 - sc3.y * 0.5);
                    if (uv3.x >= 0.0 && uv3.x <= 1.0 && uv3.y >= 0.0 && uv3.y <= 1.0 &&
                        sc3.z >= 0.0 && sc3.z <= 1.0) {
                        vec2 moments = texture(sampler2D(shadowMoments3, defaultSampler), uv3).xy;
                        shadowVisibility = chebyshevVisibility(moments, sc3.z);
                    }
                    // 全部越界：lit
                }
            }
        }
    } else {
        shadowVisibility = texture(sampler2D(shadowVisTex, defaultSampler), inUv).r;
    }
    // B16 (2026-09-11): 曾加 vis<0.03 噪声门——已回退。锁相机 noAll+gate A/B
    // 证明拱腹"室内暖光"是 PCSS 大面积泄漏（vis≈0.1-0.3，见 SurfaceCache/
    // ShadowFilter 排查），不是 <3% 的预滤波底噪，此门无效且经 prevColor
    // 供给回路引入不可控的均衡漂移。真正的修复在 PCSS 链（ShadowDepth bias /
    // ShadowFilter blocker 搜索），见后续 B17。

    // Raw diagnostics: no exposure, gamma, GI, or temporal filtering.
    // （z+10 = 材质消融档，不是诊断视图——消融走完整光照，此处必须放行）
    if (shadowParams.z > 0.5 && shadowParams.z < 10.5) {
        vec3 diagnostic = normalEnc;
        if (shadowParams.z == 2.0) diagnostic = vec3(NdotL);
        if (shadowParams.z == 3.0) diagnostic = vec3(shadowVisibility);
        if (shadowParams.z == 4.0) diagnostic = albedo;
        // R49（2026-11-22）：Load 对照模式——D3D12 上 z=4（Sample albedo）与
        // z=3（Sample vis）双双全零而纹理内容活（dump 面）、签名自洽、
        // ShadowFilter 的 SampleLevel 活。z=6/7 用 texelFetch（无采样器，
        // 与探针同机制）采样同一批纹理：z=6 活而 z=4 零 → 采样器侧死
        // （deferred set 的采样器表物化/绑定）；z=6 亦零 → SRV 描述符投递
        // 死（set 区段槽位）。canonical（z=0）行为零变化。
        if (shadowParams.z == 6.0) diagnostic = texelFetch(albedoTex, ivec2(gl_FragCoord.xy), 0).rgb;
        if (shadowParams.z == 7.0) {
            ivec2 visSize = textureSize(shadowVisTex, 0);
            ivec2 scrSize = textureSize(albedoTex, 0);
            ivec2 vp2 = ivec2(vec2(gl_FragCoord.xy) * (vec2(visSize) / max(vec2(scrSize), vec2(1.0))));
            diagnostic = vec3(texelFetch(shadowVisTex, clamp(vp2, ivec2(0), visSize - ivec2(1)), 0).r);
        }
#ifndef PRIMAL_D3D12_DEFERRED_DIAGNOSTICS
        if (shadowParams.z == 8.0) diagnostic = vec3(0.5);
        if (shadowParams.z == 9.0) diagnostic = vec3(gl_FragCoord.xy / vec2(2560.0, 1440.0), 0.0);
#endif
        if (shadowParams.z == 5.0) {
            // sun-audit P2: IBL ambient 项直出（环境镜面解耦 A/B 测量）。
            // IBL_DIFFUSE_INTENSITY=0 时 = 纯环境镜面；可见性处理与主路径
            // 同分支（stand-in 地板或 PRIMAL_SPEC_OCC 的 GTAO 遮挡）。
            vec3 dFil = FresnelSchlickRoughness(max(dot(N, V), 0.0), F0, roughness);
            vec3 dR = reflect(-V, N);
            vec3 dPre = SamplePrefilteredEnvironment(dR, roughness);
            vec2 dBrdf = texture(sampler2D(brdfLUT, defaultSampler),
                                 vec2(max(dot(N, V), 0.0), roughness)).rg;
            vec3 dSpecIBL = dPre * (dFil * dBrdf.x + dBrdf.y);
#if defined(PRIMAL_PROBE_OCC)
            float dPv = probeSpecVisibility(worldPos);
            float dVis2 = dPv < 0.0 ? mix(SHADOW_SPECULAR_SCALE, 1.0, shadowVisibility) : dPv;
            diagnostic = dSpecIBL * IBL_SPECULAR_INTENSITY * dVis2;
#elif defined(PRIMAL_SPEC_OCC)
            const float dOcc = clamp(pow(max(dot(N, V), 0.0) + ao, 4.0) - 1.0 + ao, 0.0, 1.0);
            diagnostic = dSpecIBL * IBL_SPECULAR_INTENSITY * dOcc;
#else
            diagnostic = dSpecIBL * IBL_SPECULAR_INTENSITY
                       * mix(SHADOW_SPECULAR_SCALE, 1.0, shadowVisibility) * ao;
#endif
        }
        outColor = vec4(diagnostic, 1.0);
        return;
    }

    // PRIMAL_SHADOW_VIS_DEBUG (mode 0.5): PCSS branch above ran normally —
    // direct-output its result so the ShadowFilter output is visible on
    // screen without RenderDoc. ×(1/0.26) pre-compensates the tonemap
    // passthrough CAL_EXPOSURE so grayscale reads at native visibility.
    if (shadowParams.x > 0.25 && shadowParams.x < 0.75) {
        outColor = vec4(vec3(shadowVisibility) * 3.8461, 1.0);
        return;
    }
    // mode 0.25 (PRIMAL_GBUFFER_ALBEDO_DEBUG): raw GBuffer albedo, no
    // lighting — verifies the texture sRGB decode path end to end.
    if (shadowParams.x > 0.05 && shadowParams.x < 0.25) {
        outColor = vec4(albedo, 1.0);
        return;
    }

#ifdef PRIMAL_WORLD_LIGHTS
    vec3 Lo = vec3(0.0);
#ifdef PRIMAL_WORLD_SCREEN_FAST
    // Exact single-sun fast path when ScreenSunCache is already populated:
    // shade hits with zero BVH/cascade stack pressure and record any cache misses
    // for exact resolution by the follow-up indirect point draw.
    if ((worldLights.header.x & 0xffffu) == 2u && worldLights.header.y > 0u) {
        WorldLightRecord light = worldLights.records[0];
        if (light.identity.y == 0u && light.colorIntensity.w > 0.0 &&
            dot(light.directionOuter.xyz, light.directionOuter.xyz) >= 1e-12) {
            vec3 towardLight = -normalize(light.directionOuter.xyz);
            float nl = max(dot(N, towardLight), 0.0);
            if (nl > 0.0) {
                int vis = 1;
                if (light.identity.z != 0u) {
                    bool ready = worldLights.header.z == 1u;
                    bool screenSun = ready && (worldSun.owner.z >> 8) != 0u && worldSunOwner(0u, light);
                    vis = screenSun ? loadWorldSunScreen(0u, light, worldPos, N) : -1;
                }
                if (vis < 0) {
                    if (!gl_HelperInvocation) {
                        uint slot = atomicAdd(missList.missCount, 1u);
                        if (slot < missList.maxMisses) {
                            if ((slot & 63u) == 0u) atomicAdd(missList.groupsX, 1u);
                            ivec2 px = ivec2(gl_FragCoord.xy);
                            missList.coords[slot] = (uint(px.y) << 16u) | (uint(px.x) & 0xffffu);
                        }
                    }
                } else if (vis == 1) {
                    vec3 incoming = light.colorIntensity.rgb * light.colorIntensity.w;
                    vec3 halfSum = V + towardLight;
                    vec3 halfVector = halfSum * inversesqrt(max(dot(halfSum, halfSum), 1e-12));
                    vec3 f = FresnelSchlick(max(dot(halfVector, V), 0.0), F0);
                    vec3 spec = DistributionGGX(N, halfVector, roughness) *
                                GeometrySmith(N, V, towardLight, roughness) * f /
                                (4.0 * NdotV * nl + 0.001);
                    vec3 lambert = (vec3(1.0) - f) * (1.0 - metallic) * albedo / PI;
                    Lo += (lambert + spec) * incoming * nl;
                }
            }
        }
    }
    vec3 surfaceLe = textureLod(sampler2D(surfaceEmissionTex,defaultSampler),inUv,0.0).rgb;
    if (shadowParams.z == 15.0) { outColor=vec4(surfaceLe,1.0); return; }
    if (shadowParams.z != 14.0) Lo += surfaceLe;
    shadowVisibility = 1.0;
#else
#ifdef PRIMAL_WORLD_SCREEN_AUDIT
    // Surface arrived at the real light loop. Backfacing receivers and other
    // receivers without a primary-sun visibility query retain this marker.
    markScreenSunAudit(2u);
#endif
    WorldLightCandidates candidates=worldLightCandidates(worldPos);
#ifdef GI_EXACT_POINT_PAIRS
    float pointA2 = roughness * roughness * roughness * roughness;
    float pointGeometryV = GeometrySchlickGGX(NdotV, roughness);
    float pointDiffuse = 1.0 - metallic;
#endif
#ifdef PRIMAL_P4_LIGHT_AUDIT
    uvec2 pixel = uvec2(gl_FragCoord.xy);
    uvec2 stepXY = max(uvec2(textureSize(albedoTex, 0)) / 4u, uvec2(1u));
    uvec2 cell = pixel / stepXY;
    uint probe = all(lessThan(cell, uvec2(4u))) && all(equal(pixel % stepXY, uvec2(0u)))
        ? cell.x + 4u * cell.y : 16u;
    worldAuditQuery(candidates, worldPos, pixel, 0u, probe);
#endif
#if defined(PRIMAL_P8D_DENSE_POINTS) && defined(PRIMAL_WORLD_LIGHT_SAMPLING)
    uint dense = densePointTable(candidates);
    bool exactPoints = dense != 0u;
#endif
#ifdef PRIMAL_WORLD_LIGHT_SAMPLING
    uint exactCount;
    uint table = lightSamplingTable(candidates, exactCount);
#ifdef PRIMAL_P8D_DENSE_POINTS
    if (dense != 0u) {
        // Decide before drawing tickets. A missed near light cannot be
        // detected by inspecting winners. Exact pixels leave diTag zero.
        uint end = uint(worldGrid.words.length());
        vec3 lo = uintBitsToFloat(uvec3(worldGrid.words[end-6u], worldGrid.words[end-5u], worldGrid.words[end-4u]));
        vec3 hi = uintBitsToFloat(uvec3(worldGrid.words[end-3u], worldGrid.words[end-2u], worldGrid.words[end-1u]));
        const float guardMetres = 2.5;
        exactPoints = all(greaterThanEqual(worldPos, lo - guardMetres)) &&
                      all(lessThanEqual(worldPos, hi + guardMetres));
        if (!exactPoints) {
            table = dense;
            exactCount = 2u;
        }
    }
#endif
    if (table != 0u) candidates.count = exactCount + lightDraws + (candidates.count - candidates.analytic);
#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
    if (table != 0u) {
        uvec2 pixel = uvec2(gl_FragCoord.xy);
        uint pixelHash = lightHash(pixel.x | (pixel.y << 16u));
        uint frame = uint(reflectionPlane2.x), seed = worldGrid.words[table + 2u];
        diKey = pixelHash ^ lightHash(seed + 0x9e3779b9u * frame);
#if defined(PRIMAL_WORLD_LIGHT_NEIGHBOR) && !defined(PRIMAL_WORLD_LIGHT_STABLE)
        // Interleave the four ticket quarters within each 2x2 block. Keep
        // the final reservoir draw independent per pixel and per frame.
        uint lane = (pixel.x & 1u) ^ (3u * (pixel.y & 1u));
        pixelHash = lightHash((pixel.x >> 1u) | ((pixel.y >> 1u) << 16u));
        diPhase = bitfieldReverse((frame & 7u) ^ lane);
#else
        diPhase = bitfieldReverse(frame & 7u);
#endif
        diScramble = pixelHash ^ lightHash(seed + 0x85ebca6bu * (frame >> 3u) + 0xc2b2ae35u);
    }
    if (table != 0u && candidates.analytic <= 4096u) {
        diCount = 1u + previousConfidence(worldPos, N);
#ifndef DI_STREAM_HISTORY
        if (diCount > 1u) {
            // Fetch once before the independent selection/shading loop.
            for (uint k = 0u; k < 4u; ++k) diReadLow[k] = previousDI[(k + 1u) * diArea + diSource];
            diReadHigh = uvec2(previousDI[5u * diArea + diSource], previousDI[6u * diArea + diSource]);
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
            if (diNeighborMass > 0.0) {
                for (uint k = 0u; k < 4u; ++k) diNeighborLow[k] = previousDI[(k + 1u) * diArea + diNeighbor];
                diNeighborHigh = uvec2(previousDI[5u * diArea + diNeighbor], previousDI[6u * diArea + diNeighbor]);
            } else {
                // A zero-mass neighbor uses valid center data without a per-draw check.
                diNeighborLow = diReadLow;
                diNeighborHigh = diReadHigh;
            }
#endif
        }
#endif
        diTag = receiverTag(1.0 / worldPosH.w, N);
    }
#endif
#endif
#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
    // WLS1 keeps the strongest point exact alongside every non-point.
    // A lone exact entry and no mesh tail make the whole loop single-sample.
    bool pointsOnly = table != 0u && exactCount == 1u && candidates.count == 1u + lightDraws;
    // The hero remains exact. For a homogeneous sampled tail, compile the
    // shadowed loop separately so the unshadowed variant stays traversal-free.
#ifdef PRIMAL_WORLD_SHADOWED_POINTS
    bool simplePoints = pointsOnly && reflectionPlane3.z > 0.0;
#else
    bool simplePoints = pointsOnly && reflectionPlane3.z > 0.0 && reflectionPlane3.w != 0.0;
#endif
#ifdef PRIMAL_P8D_DENSE_POINTS
    if (dense != 0u && table != 0u && reflectionPlane3.z > 0.0 && reflectionPlane3.w != 0.0)
        simplePoints = true;
    uint generalCount = exactPoints ? 1u : (simplePoints ? exactCount : candidates.count);
#else
    uint generalCount = simplePoints ? 1u : candidates.count;
#endif
    float geometryV = GeometrySchlickGGX(NdotV, roughness);
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
    // View and material terms are fixed for the exact and sampled lights.
    float alpha2 = roughness * roughness * roughness * roughness;
    diGGX = vec2(alpha2 - 1.0, alpha2 * geometryV);
    diDiffuse = (1.0 - metallic) * albedo / PI;
#endif
    for (uint ordinal=0u; ordinal<generalCount; ++ordinal) {
#else
    for (uint ordinal=0u; ordinal<candidates.count; ++ordinal) {
#endif
#ifdef PRIMAL_WORLD_LIGHT_SAMPLING
        float weight = 1.0;
        uint i;
        if (table != 0u) i = sampledLightIndex(table, exactCount, candidates.analytic, ordinal, worldPos, N, weight);
        else i = worldCandidateIndex(candidates, ordinal);
#else
        uint i=worldCandidateIndex(candidates,ordinal);
#endif
#ifdef GI_EXACT_POINT_PAIRS
        // Full scans, including overflow, use canonical analytic ordinals.
        // Never advance a merged grid cursor or pair across a mesh emitter.
        if (candidates.first == 0u && ordinal + 1u < candidates.analytic) {
            if (simpleWorldPoint(i) && simpleWorldPoint(i + 1u)) {
                vec3 first = exactPoint(worldLights.records[i].positionRange, worldLights.records[i].colorIntensity,
                    worldPos, N, V, F0, albedo, pointDiffuse, roughness, pointA2, NdotV, pointGeometryV,
                    shadowParams.z == 14.0);
                vec3 second = exactPoint(worldLights.records[i + 1u].positionRange, worldLights.records[i + 1u].colorIntensity,
                    worldPos, N, V, F0, albedo, pointDiffuse, roughness, pointA2, NdotV, pointGeometryV,
                    shadowParams.z == 14.0);
                Lo += first;
                Lo += second;
                ++ordinal;
                continue;
            }
        }
#endif
#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
        uint samples = pointsOnly ? 1u : worldLightSampleCount(i);
        for (uint sampleIndex = 0u; sampleIndex < samples; ++sampleIndex) {
#else
        for (uint sampleIndex = 0u; sampleIndex < worldLightSampleCount(i); ++sampleIndex) {
#endif
            vec3 towardLight, incoming;
            if (!worldLightSample(i, sampleIndex, worldPos, N, towardLight, incoming)) continue;
#ifdef PRIMAL_WORLD_LIGHT_SAMPLING
            incoming *= weight;
#endif
#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
            Lo += worldLightResponse(towardLight, incoming, N, V, F0, albedo, metallic, roughness, NdotV, geometryV);
#else
            float nl = max(dot(N, towardLight), 0.0);
            if (shadowParams.z == 14.0) {
                Lo += incoming * nl;
                continue;
            }
            vec3 halfSum = V + towardLight;
            vec3 halfVector = halfSum * inversesqrt(max(dot(halfSum, halfSum), 1e-12));
            vec3 f = FresnelSchlick(max(dot(halfVector, V), 0.0), F0);
            vec3 spec = DistributionGGX(N, halfVector, roughness) *
                        GeometrySmith(N, V, towardLight, roughness) * f /
                        (4.0 * NdotV * nl + 0.001);
            vec3 lambert = (vec3(1.0) - f) * (1.0 - metallic) * albedo / PI;
            Lo += (lambert + spec) * incoming * nl;
#endif
        }
    }
#if defined(PRIMAL_P8D_DENSE_POINTS) && defined(PRIMAL_WORLD_LIGHT_SAMPLING)
    if (exactPoints) {
        // Factor all material-only terms out of the exact sum. The incident
        // radiance, masking, GGX and Fresnel use the same full precision inputs.
        vec3 baseDiffuse = (1.0 - metallic) * albedo / PI;
        float a2 = roughness * roughness * roughness * roughness;
        float ggxView = a2 * geometryV;
        for (uint i=1u; i<candidates.analytic; ++i) {
            vec4 pos = worldLights.records[i].positionRange;
            vec3 delta = pos.xyz - worldPos;
            float d2 = dot(delta, delta);
            float cosine = dot(N, delta);
            if (cosine <= 0.0 || d2 <= 1e-12 || (pos.w > 0.0 && d2 >= pos.w * pos.w)) continue;
            vec4 c = worldLights.records[i].colorIntensity;
            float invD = inversesqrt(d2);
            float nl = cosine * invD;
            float window = pos.w > 0.0 ? 1.0 - smoothstep(0.8, 1.0, sqrt(d2) / pos.w) : 1.0;
            vec3 energy = c.rgb * (max(c.w, 0.0) * nl * window / max(d2, 1e-4));
            if (shadowParams.z == 14.0) {
                Lo += energy;
                continue;
            }
            vec3 h = V + delta * invD;
            h *= inversesqrt(max(dot(h, h), 1e-12));
            float nh = max(dot(N, h), 0.0);
            float d = nh * nh * (a2 - 1.0) + 1.0;
            float g = nl * (1.0 - roughness) + roughness;
            float spec = (ggxView * nl) / ((PI * d * d) * g * (4.0 * NdotV * nl + 0.001));
            float u = clamp(1.0 - dot(h, V), 0.0, 1.0);
            float u2 = u * u;
            vec3 f = F0 + (1.0 - F0) * (u2 * u2 * u);
            Lo += (baseDiffuse + f * (spec - baseDiffuse)) * energy;
        }
    }
#endif
#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
    if (simplePoints) {
        for (uint draw = 0u; draw < lightDraws; ++draw) {
            float weight;
#ifdef PRIMAL_P8D_DENSE_POINTS
            uint i = sampledLightIndex(table, exactCount, candidates.analytic, draw + exactCount, worldPos, N, weight);
#else
            uint i = sampledLightIndex(table, 1u, candidates.analytic, draw + 1u, worldPos, N, weight);
#endif
            vec4 pos = worldLights.records[i].positionRange;
            vec4 c = worldLights.records[i].colorIntensity;
            vec3 delta = pos.xyz - worldPos;
#ifdef PRIMAL_WORLD_SHADOWED_POINTS
            float d2 = dot(delta, delta);
            if (d2 <= 1e-12 || (pos.w > 0.0 && d2 >= pos.w * pos.w)) continue;
            vec3 towardLight = delta * inversesqrt(d2);
            float attenuation = photometricWindow(d2, pos.w);
#else
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
            // Keep six pairs of shading factors out of the draw's live state.
            pointScore(pos, worldPos, N, winnerFactors);
#else
            if (diCount <= 1u) pointScore(pos, worldPos, N, winnerFactors);
#endif
            vec3 towardLight = delta * winnerFactors.x;
            float attenuation = winnerFactors.y;
#endif
            if (attenuation <= 0.0 || dot(N, towardLight) <= 0.0 || c.w <= 0.0) continue;
#ifdef PRIMAL_WORLD_SHADOWED_POINTS
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
            // Keep only the shaded RGB live across the atlas and BVH queries.
            // Accumulate it only after visibility is confirmed.
            vec3 incoming = c.rgb * (c.w * attenuation) * weight;
            vec3 contribution = worldLightResponse(towardLight, incoming, N, V, F0, albedo,
                                                   metallic, roughness, NdotV, geometryV);
#endif
            if (worldLights.records[i].identity.z != 0u) {
                if (worldLights.header.z != 1u) continue;
                WorldLightRecord point;
                point.positionRange = pos;
                point.identity = worldLights.records[i].identity;
                point.coneBias = worldLights.records[i].coneBias;
                float bias = point.coneBias.y;
                int vis = worldAtlasVisibility(i, point, worldPos, N);
                if (vis < 0) {
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
                    // The empty-box proof and the fallback ray use the same biased segment.
                    vec3 normal, origin;
                    if (!lightRayOrigin(worldPos, N, bias, normal, origin)) continue;
                    vec3 segment = pos.xyz - origin;
                    float distanceToLight = length(segment);
                    if (!lightFinite1(distanceToLight) || distanceToLight <= 0.0 ||
                        dot(segment, normal) <= 0.0) continue;
                    float margin = max(2e-5, 2e-6 * distanceToLight);
                    vec3 clearance = min(min(origin, pos.xyz) - model[0].xyz, model[1].xyz - max(origin, pos.xyz));
                    if (diCount != 0u && all(greaterThan(clearance, vec3(margin)))) {
                        vis = 1;
                    } else if (lightSceneAvailable(true) && lightFinite3(pos.xyz) &&
                               any(notEqual(pos.xyz, worldPos)) && dot(normal, delta) > 0.0) {
                        vis = lightSegmentVisibility(origin, segment / distanceToLight, distanceToLight);
                    }
#else
                    vis = diClearPoint(worldPos, N, pos.xyz, bias) ? 1
                        : analyticLocalVisibility(worldPos, N, pos.xyz, bias, true);
#endif
                }
                if (vis != 1) continue;
            }
#endif
#if defined(PRIMAL_WORLD_LIGHT_NEIGHBOR) && defined(PRIMAL_WORLD_SHADOWED_POINTS)
            Lo += contribution;
#else
            vec3 incoming = c.rgb * (c.w * attenuation) * weight;
            Lo += worldLightResponse(towardLight, incoming, N, V, F0, albedo, metallic, roughness, NdotV, geometryV);
#endif
        }
    }
#endif
#ifdef PRIMAL_P4_LIGHT_AUDIT
    worldAuditLinear(Lo);
#endif
    vec3 surfaceLe = textureLod(sampler2D(surfaceEmissionTex,defaultSampler),inUv,0.0).rgb;
    if (shadowParams.z == 15.0) { outColor=vec4(surfaceLe,1.0); return; }
    if (shadowParams.z != 14.0) Lo += surfaceLe;
    vec3 skyE = worldSkyIrradiance(irradianceMap, defaultSampler, worldPos, N);
    vec3 skyDiffuse = (vec3(1.0) - FresnelSchlickRoughness(NdotV, F0, roughness)) *
                      (1.0 - metallic) * albedo / PI;
    Lo += shadowParams.z == 14.0 ? skyE : skyDiffuse * skyE;
    // World-space environment visibility is independent of the legacy sun.
    shadowVisibility = 1.0;
    if (shadowParams.z == 14.0) {
        outColor = vec4(Lo, 1.0);
        return;
    }
#endif
#else
    vec3 Lo = (diffuse + specular) * lightColor.rgb * NdotL * shadowVisibility
            * DIRECT_INTENSITY;

    // P4.1: 布帘透光——阴影区背光透射合成。ShadowFilter 输出的透光强度
    // 已含厚度衰减与背面因子；shadowParams.w = 全局透光系数
    // （PRIMAL_TONE_TRANSLUCENCY，默认 0 = 关闭，画面零变化）。
    // P2-B: 再乘 ORM.a 材质掩码——只有标注为透光的薄布料实例生效，
    // 石墙系数严格为 0（不再依赖全局开关单独兜底材质区分）。
    {
        float trans = texture(sampler2D(translucentTex, defaultSampler), inUv).r
                    * shadowParams.w * transmissionMask;
        Lo += albedo * lightColor.rgb * trans * DIRECT_INTENSITY;
    }

#endif
    outColor = vec4(Lo, 1.0);
#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
    // Optional capture only. High nibble = M, low nibble = historical winners.
    if (reflectionPlane2.z != 0.0) {
#ifdef PRIMAL_WORLD_LIGHT_NEIGHBOR
        outColor.a = float((diCount << 4u) + diKept);
#else
        outColor.a = float((diCount << 4u) | diKept);
#endif
    }
#endif
    if (ambientLight.a < 0.5) return;

    // T4.6.5 part 37: IBL ambient (image-based lighting).
    // Mirror Metal fragmentLighting_v3 lines 270-287. Cube samples use the
    // shared defaultSampler (linear + repeat — fine for env maps). Prefilter
    // uses textureLod with roughness across the actual bound mip range.
    vec3 Fil = FresnelSchlickRoughness(max(dot(N, V), 0.0), F0, roughness);
    vec3 kSil = Fil;
    vec3 kDil = (vec3(1.0) - kSil) * (1.0 - metallic);

    vec3 irradiance = texture(samplerCube(irradianceMap, defaultSampler), N).rgb;
    vec3 diffuseIBL = irradiance * albedo;

    vec3 R = reflect(-V, N);
    vec3 prefilteredColor = SamplePrefilteredEnvironment(R, roughness);
    vec2 brdf = texture(sampler2D(brdfLUT, defaultSampler),
                        vec2(max(dot(N, V), 0.0), roughness)).rg;
    vec3 specularIBL = prefilteredColor * (Fil * brdf.x + brdf.y);

    if (ambientLight.a > 1.5) {
        // The environment BRDF is separated from geometric visibility. The
        // latter is measured along the reflection lobe before post composite.
        // Keep only material micro-occlusion here: no sun-shadow/SSAO proxy.
        outEnvironmentSpecular = vec4(specularIBL * IBL_SPECULAR_INTENSITY * clamp(orm.r,0.0,1.0), 1.0);
        return;
    }

    // T4.6.5 part 40.3: scale overall IBL down, and further crush ambient in
    // shadowed pixels so the shadow side reads darker against lit regions.
    // P2-A: per-branch gating — diffuse off (DDGI owns ambient), specular on.
    // P2（reaudit §4.6）: 镜面/漫反射分支使用各自的阴影地板——太阳阴影不再
    // 直接决定环境镜面可见性。
    float ambientVisibility = mix(SHADOW_AMBIENT_SCALE, 1.0, shadowVisibility);
    float specularVisibility = mix(SHADOW_SPECULAR_SCALE, 1.0, shadowVisibility);
#if defined(PRIMAL_PROBE_OCC)
    // sun-audit P2 第二步（PRIMAL_SPEC_OCC=2 → PROBE_OCC 编译变体）：以
    // DDGI 探针 Chebyshev 可见性（真实方向几何遮挡）替换 GTAO 饱和近似
    // ——消除高 N·V+ao 处 specOcc≡1 的局限。探针不可用时回退 stand-in。
    float pv = probeSpecVisibility(worldPos);
    specularVisibility = pv < 0.0 ? mix(SHADOW_SPECULAR_SCALE, 1.0, shadowVisibility) : pv;
    vec3 ambient = (kDil * diffuseIBL * IBL_DIFFUSE_INTENSITY * ambientVisibility) * ao
                 + specularIBL * IBL_SPECULAR_INTENSITY * specularVisibility;
#elif defined(PRIMAL_SPEC_OCC)
    // sun-audit P2 环境镜面解耦第一步（PRIMAL_SPEC_OCC 变体，编译期 -D）：
    // 以屏幕空间可见性（GTAO AO）+ N·V 的 GTAO 镜面遮挡近似**替换**太阳
    // shadowVisibility 代理——固定天空旋转太阳时环境镜面不再仅因太阳入
    // 阴影而骤降（审计验收线）。直射镜面（Cook-Torrance specular）仍用
    // shadowVisibility（直射本应被太阳阴影遮蔽）。遮挡公式自带 ao 项，
    // 故本分支不再外乘 ao。
    const float specOcc = clamp(pow(max(dot(N, V), 0.0) + ao, 4.0) - 1.0 + ao, 0.0, 1.0);
    vec3 ambient = (kDil * diffuseIBL * IBL_DIFFUSE_INTENSITY * ambientVisibility) * ao
                 + specularIBL * IBL_SPECULAR_INTENSITY * specOcc;
#else
    vec3 ambient = (kDil * diffuseIBL * IBL_DIFFUSE_INTENSITY * ambientVisibility
                  + specularIBL * IBL_SPECULAR_INTENSITY * specularVisibility)
                 * ao;
#endif

#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
    outColor.rgb = Lo;
#else
    outColor = vec4(Lo, 1.0);
#endif
    outEnvironmentSpecular = vec4(ambient, 1.0);
}

#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
void main() {
    deferredLighting();
    // Sky, diagnostics, short lists and exact fallbacks leave a zero tag.
    currentDI[diPixel] = diTag;
}
#endif

#version 450 core
#ifdef PRIMAL_SURFACE_TRANSPORT
#extension GL_EXT_samplerless_texture_functions : require
#endif
// Vulkan Lumen FusionIndirect — GLSL port of DeferredLighting.metal::fragmentFusionIndirect.
// Entry point: fusion_indirect  (glslangValidator --source-entrypoint main -e fusion_indirect)
//
// Full-res pass: pre-combine GI sources + albedo + ssao -> indirect contribution.
// DDGI remains a half-res low-frequency input, while full-res SPGI/albedo are
// preserved at receiver edges instead of being destructively downsampled.

#extension GL_EXT_samplerless_texture_functions : enable
#ifdef GI_NO_ALL
#define GI_NO_DDGI
#define GI_NO_SPGI
#define GI_NO_SSGI
#endif
//
// Flat descriptor bindings (Metal has implicit samplers; Vulkan needs explicit):
//   binding 0 = SampledImage  ssgiColor
//   binding 1 = SampledImage  ddgiColor
//   binding 2 = SampledImage  spgiColor
//   binding 3 = SampledImage  albedoTex
//   binding 4 = SampledImage  ssaoTex
//   binding 5 = Sampler       defaultSampler  (Vulkan-only)

layout(location = 0) in vec2 inUv;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform texture2D ssgiColor;
layout(set = 0, binding = 1) uniform texture2D ddgiColor;
layout(set = 0, binding = 2) uniform texture2D spgiColor;
layout(set = 0, binding = 3) uniform texture2D albedoTex;
layout(set = 0, binding = 4) uniform texture2D ssaoTex;
layout(set = 0, binding = 5) uniform sampler defaultSampler;

// GI 能量根治方案 Phase 1.1: GI 融合增益 debug 旋钮（UBO）。
// CPU 端默认写入 1.0（物理恒等）——gain 仅为调试旋钮，显示增益永不进入
// 反馈回路；PRIMAL_GI_INDIRECT_GAIN 可调（0..8，设 3.0 回滚旧行为）。
// WRC 计划 Stream C1（Fusion 档位化）：第二个 float = 像素级 GI 来源
// mode switch——0=旧逐像素置信度混合（legacy/A-B 行为），
// 1=High/Ultra 档按 SPGI confidence 在 DDGI 与 SPGI 间替换，
// 2=Medium 档只读 DDGI。CPU 端由 axes.use_screen_probes 档位结构驱动
//（use_screen_probes 决定 SPGI 是否运行，mode switch 只决定像素读哪路；
// 两条线正交）。
layout(set = 0, binding = 6) uniform GiGainUBO {
    float giIndirectGain;
    float fusionMode;
#ifdef PRIMAL_SURFACE_TRANSPORT
    float depthUpsample;
#endif
};

#ifdef PRIMAL_SURFACE_TRANSPORT
// Binding 4 carries the sampled G-buffer depth in this mode. Gather uses
// fullTexel = floor((tile + 0.5) * fullSize / gridSize), i.e. the odd
// pixel on each axis for a 2x grid. Reconstruct at those sample locations
// and suppress cross-surface taps in relative view depth.
vec3 reconstructDiffuse(vec2 uv) {
    ivec2 size = textureSize(ssaoTex, 0);
    ivec2 grid = textureSize(sampler2D(ddgiColor, defaultSampler), 0);
    if (any(notEqual(size, 2 * grid)))
        return texture(sampler2D(ddgiColor, defaultSampler), uv).rgb;
    ivec2 pixel = clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1);
    float depth = texelFetch(ssaoTex, pixel, 0).r;
    if (depth >= 1.0) return vec3(0.0);
    vec2 pos = (vec2(pixel) - 1.0) * 0.5;
    ivec2 base = ivec2(floor(pos));
    vec2 f = fract(pos);
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1);
        vec2 w = mix(1.0 - f, f, vec2(offset));
        if (w.x * w.y <= 0.0) continue;
        ivec2 q = clamp(base + offset, ivec2(0), grid - 1);
        float z = texelFetch(ssaoTex, q * 2 + 1, 0).r;
        float delta = (z - depth) / max(1.0 - depth, 1e-6);
        float weight = w.x * w.y / (1.0 + 1024.0 * delta * delta);
        sum += weight * texelFetch(sampler2D(ddgiColor, defaultSampler), q, 0).rgb;
        total += weight;
    }
    // No matching surface on the half-resolution lattice. Avoid
    // amplifying an arbitrary outlier on a thin silhouette.
    if (total < 0.02)
        return textureLod(sampler2D(ddgiColor, defaultSampler), uv, 0.0).rgb;
    return sum / total;
}
#endif

void fusion_indirect() {
    vec4 ssgi4   = texture(sampler2D(ssgiColor, defaultSampler), inUv);
#ifdef PRIMAL_SURFACE_TRANSPORT
    vec3 ddgi    = depthUpsample > 0.5 ? reconstructDiffuse(inUv)
                                     : texture(sampler2D(ddgiColor, defaultSampler), inUv).rgb;
#else
    vec3 ddgi    = texture(sampler2D(ddgiColor, defaultSampler), inUv).rgb;
#endif
    vec4 spgi4   = texture(sampler2D(spgiColor, defaultSampler), inUv);
#ifdef GI_NO_DDGI
    ddgi = vec3(0.0);
#endif
#ifdef GI_NO_SPGI
    spgi4 = vec4(0.0);
#endif
    vec3 albedo  = texture(sampler2D(albedoTex, defaultSampler), inUv).rgb;
#ifndef PRIMAL_SURFACE_TRANSPORT
    float ssao   = texture(sampler2D(ssaoTex, defaultSampler), inUv).r;
    if (ssao <= 0.0) ssao = 1.0;
#endif
    // SSAO is a local contact-shadow approximation, not a validity mask for
    // probe lighting.  Let it shape DDGI without erasing the low-frequency
    // coloured bounce in the heavily occluded second-floor arcades.
    // 2026-09-06 UE 参考对齐：跟随 Metal 校准（54c9b8c2）——遮挡区 AO 压制
    // 加强，暗拱内部不再被 GI 填充抬亮。
    // B9: `indirect *= ao` stays removed (GTAO double-occludes near-field GI
    // that probe visibility already attenuates). The former pow/mix `ao`
    // computation was a dead variable — deleted so nobody reintroduces it by
    // accident; ssao only feeds debug views from here.

    vec3 ssgi_irr  = ssgi4.rgb;
    float ssgi_hit  = ssgi4.a;

    // GI_ISOLATE A/B (M8/T8.7): compile-time variants that zero one GI source
    // each — identifies which path actually feeds a pixel region.
#ifdef GI_NO_SSGI
    ssgi_irr = vec3(0.0);
    ssgi_hit = 0.0;
#endif

    // SSGI confidence: alpha stores average hit distance in world units
    // (max_trace_distance = 30). Normalize against the trace cap, not a
    // hardcoded 2.0 (which zeroed out nearly all SSGI contribution since
    // typical hit distances are 5-20 units). Also clamp hit to [0, 30] to
    // guard against garbage values from the temporal/filter pipeline.
    float ssgi_hit_norm = clamp(ssgi_hit, 0.0, 30.0) / 30.0;
    float ssgi_conf = clamp(1.0 - ssgi_hit_norm * 0.7, 0.3, 1.0);

    // Both probe sources carry irradiance in the same units. spgi_w is the
    // existing SPGI confidence/validity channel, shared by the source
    // replacement and SSGI degradation below. Selecting only brighter samples
    // would bias feedback, so low-confidence SPGI falls back to DDGI.
    float spgi_w = clamp(spgi4.a, 0.0, 0.9);

    albedo = clamp(albedo, vec3(0.0), vec3(1.0));

    // WRC 计划 Stream C1: mode switch（档位化）。High/Ultra keeps the
    // low-frequency DDGI estimate where SPGI confidence is missing, then
    // replaces it continuously with SPGI as confidence rises. Both values are
    // irradiance, so this is a unit-preserving blend. SSGI follows the same
    // confidence, from 0.25 with no SPGI support to 0.15 at full support.
    // Medium remains DDGI-only; mode 0 keeps the legacy confidence blend.
    vec3 gi;
    float ssgiBlend;
    if (fusionMode < 0.5) {
        gi = mix(ddgi, spgi4.rgb, spgi_w);
        ssgiBlend = mix(0.25, 0.15, spgi_w);
    } else if (fusionMode < 1.5) {
        gi = mix(ddgi, spgi4.rgb, spgi_w);
        ssgiBlend = mix(0.25, 0.15, spgi_w);
    } else {
        gi = ddgi;
        ssgiBlend = 0.25;
    }
    gi += ssgi_irr * ssgi_conf * ssgiBlend;


    // No constant ambient floor: indirect energy comes from the traced caches.

    // B3: indirect follows the direct chain's Lambert law (albedo/π·E).
    // B9: the full-stack `indirect *= ao` is removed — GTAO double-occluded
    // the near-field GI (probe visibility already attenuated it) while the
    // far-field floor above keeps its AO modulation (its only visibility cue).
    vec3 indirect = albedo * gi * giIndirectGain * 0.31830988;
    outColor = vec4(indirect, 1.0);
}

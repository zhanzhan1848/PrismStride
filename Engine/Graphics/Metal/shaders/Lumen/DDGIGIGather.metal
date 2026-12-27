// === DDGI GI Gather Shader (8-Probe Trilinear SH L0+L1, Vulkan legacy parity) ===
// T8.13 Vulkan↔Metal sync (2026-08-28): body rewritten to the CURRENT Vulkan
// DDGIGIGather.comp legacy route (C) — the path the Vulkan baseline numbers
// (52.5/46.9/97.2/24.7) were measured on:
//   - plain 8-probe trilinear SH (canonical basis, matches the projection).
//     Deviation from the Vulkan SH9 baseline: per-pixel evaluation keeps only
//     L0+L1 (32 buffer reads/pixel stays inside Apple Silicon's practical
//     budget; the cooperative tile path it replaced selected ONE probe cell
//     per 8x8 screen tile and produced jagged grid seams). L2 restauration is
//     pending a cheap-per-pixel load strategy.
//   - NO visibility/normal weighting, NO static-sky fallback, NO confidence
//     gate, NO cross-bilateral, NO temporal accumulation (the Vulkan legacy
//     path has none of these; leak safety lives in the probe content)
//   - diffuse output = radiance × π (PROBE_SH_RAD_TO_IRRAD) with an absolute
//     sky-leak floor (0.05, 0.05, 0.06) only when ambient is enabled
//   - glossy output = R-lobe radiance blended to the diffuse limit by
//     roughness², alpha = NdotV (DFG happens in FusionComposite)
//   - outside the near grid: dim ambient (0.03, 0.03, 0.035) — the far
//     volume's explicit Metal bindings are deferred in GIGatherModule, so the
//     two-stage far fallback stays Vulkan-only for now.
//
// Apple Silicon structure: cooperative threadgroup staging of the 8 surrounding
// probes' SH (72 float3), (8,8) tiles, no early returns before barriers. The
// representative cell is selected deterministically so depth discontinuities
// cannot make the tile's GI choice vary from frame to frame.
//
// PAIRED-CHANGE note (from the Vulkan file): never apply the π factor inside
// SurfaceCacheLightEval's probe gather — its loop gain budget was calibrated
// without it; this correction is for the screen end only.

#include <metal_stdlib>
using namespace metal;

struct StaticProbeData {
    float4 GridOrigin;
    uint3  GridCounts;
    float  Spacing;
    float3 _pad0;
    float4 SkySH[9];
};

#define TG_PROBE_COUNT 8
#define SH_COEFF_COUNT 9
#define TILE_SIZE 8
#define DEPTH_RES 8
#define DEPTH_TEXELS 64
#define DEPTH_FLOATS_PER_PROBE (DEPTH_TEXELS * 2u)

struct TGProbe {
    float3 sh[SH_COEFF_COUNT];
};

// Screen consumers need cosine-weighted irradiance E(N) = π·L̄; the stored SH
// is RADIANCE (mcWeight = 4π/N). Applied at the diffuse output only.
constant float PROBE_SH_RAD_TO_IRRAD = 3.14159265f;

// B4: radiance→irradiance per-band constants (Ramamoorthi): A0 = π for L0,
// A1 = 2π/3 for L1. The old path scaled BOTH bands by π — the L1 band was
// over-counted by 1.5×, exaggerating directional GI (colored banding).
// B1: SH9 evaluation — all 9 coefficients from the DDGI irradiance buffer
// (which is already SH9 on both backends). Per-band radiance→irradiance:
// A0=π, A1=2π/3, A2=π/4 (Ramamoorthi).
// Phase 1b（GI 能量所有权修复）: 评基单源 = Vulkan ShaderLib/EvalLib.glsl
// （evalProbeIrradianceSH9）。注意本函数输出是 E 尺度（因子已乘 π），与
// EvalLib 的 E/π 约定差一个 PROBE_SH_RAD_TO_IRRAD——改任一处必须对表。
static float3 evalSH9Irradiance(thread const float3 sh[9], float3 d) {
    float x = d.x, y = d.y, z = d.z;
    float nxy = x*y, nyz = y*z, nzx = z*x;
    float nxx = x*x, nyy = y*y, nzz = z*z;
    return sh[0] * 0.88622692f                       // π  × 0.28209479
         + sh[1] * (-1.02332674f * y)                // (2π/3) × 0.48860251
         + sh[2] * ( 1.02332674f * z)
         + sh[3] * (-1.02332674f * x)
         + sh[4] * ( 0.85826450f * nxy)              // (π/4) × 1.09254843
         + sh[5] * (-0.85826450f * nyz)
         + sh[6] * ( 0.24770795f * (3.0f*nzz - 1.0f)) // (π/4) × 0.31539157
         + sh[7] * (-0.85826450f * nzx)
         + sh[8] * ( 0.42913225f * (nxx - nyy));     // (π/4) × 0.54627421
}

// B1: SH9 radiance evaluation (specular lobe path — no A_l correction).
// Phase 1b: 单源 = Vulkan ShaderLib/EvalLib.glsl evalProbeRadianceSH9
// （DDGI real-SH 投影约定同款；复制实现，注释互指）。
static float3 evalSH9Canonical(thread const float3 sh[9], float3 d) {
    float x = d.x, y = d.y, z = d.z;
    float nxy = x*y, nyz = y*z, nzx = z*x;
    float nxx = x*x, nyy = y*y, nzz = z*z;
    return sh[0] * 0.28209479f
         + sh[1] * (-0.48860251f * y)
         + sh[2] * ( 0.48860251f * z)
         + sh[3] * (-0.48860251f * x)
         + sh[4] * ( 1.09254843f * nxy)
         + sh[5] * (-1.09254843f * nyz)
         + sh[6] * ( 0.31539157f * (3.0f*nzz - 1.0f))
         + sh[7] * (-1.09254843f * nzx)
         + sh[8] * ( 0.54627421f * (nxx - nyy));
}

// Phase 1b: EvalLib.glsl evalProbeIrradianceSH9 的 E/π twin（远场 far-path
// 消费端 ×PROBE_SH_RAD_TO_IRRAD(π) 还原 E——与近场 evalSH9Irradiance 的
// E 尺度区分；复制实现，注释互指）。
static float3 evalSH9IrradianceOverPi(thread const float3 sh[9], float3 n) {
    const float x = n.x, y = n.y, z = n.z;
    const float xy = x*y, yz = y*z, zx = z*x;
    const float xx = x*x, yy = y*y, zz = z*z;
    return sh[0] * 0.28209479f
         + sh[1] * (-0.48860251f * 0.6666667f * y)   // B4: A1 = 2π/3 (÷π)
         + sh[2] * ( 0.48860251f * 0.6666667f * z)
         + sh[3] * (-0.48860251f * 0.6666667f * x)
         + sh[4] * ( 1.09254843f * 0.25f * xy)       // B4: A2 = π/4 (÷π)
         + sh[5] * (-1.09254843f * 0.25f * yz)
         + sh[6] * ( 0.31539157f * 0.25f * (3.0f*zz - 1.0f))
         + sh[7] * (-1.09254843f * 0.25f * zx)
         + sh[8] * ( 0.54627421f * 0.25f * (xx - yy));
}

static float3 evalSH4Irradiance(thread const float3 sh[4], float3 d) {
    float x = d.x, y = d.y, z = d.z;
    return sh[0] * 0.88622692f       // π  × 0.28209479
         + sh[1] * (-1.02332674f * y) // (2π/3) × 0.48860251
         + sh[2] * ( 1.02332674f * z)
         + sh[3] * (-1.02332674f * x);
}

static float3 evalSH4Canonical(thread const float3 sh[4], float3 d) {
    float x = d.x, y = d.y, z = d.z;
    // L0+L1 keeps the per-pixel path to 32 buffer reads (8 probes × 4
    // coefficients), within Apple Silicon's practical buffer-read budget.
    // The signs exactly match DDGIUpdateIrradiance's projection basis.
    return sh[0] * 0.28209479f
         + sh[1] * (-0.48860251f * y)
         + sh[2] * ( 0.48860251f * z)
         + sh[3] * (-0.48860251f * x);
}

// 2026-09-05：移植 Vulkan route-A 的可见性/法线加权（DDGIGIGather.comp
// sampleNearProbeDepth + visibilityWeight）。此前 Metal gather 无可见性
// 测试——墙后探针漏光，跨平台对比偏亮且 GI 出现在不该亮的区域。
float2 gatherOctEncode(float3 d) {
    float l1norm = abs(d.x) + abs(d.y) + abs(d.z);
    float2 u = d.xy / l1norm;
    float2 s = float2(u.x >= 0.0f ? 1.0f : -1.0f, u.y >= 0.0f ? 1.0f : -1.0f);
    if (d.z < 0.0f) u = (1.0f - abs(float2(u.y, u.x))) * s;
    return u * 0.5f + 0.5f;
}

float2 sampleNearProbeDepth(uint probeIdx, float3 dir, device const float* depthBuf) {
    float2 uv = gatherOctEncode(dir);
    uint2 texel = uint2(clamp(uint(uv.x * float(DEPTH_RES)), 0u, uint(DEPTH_RES - 1u)),
                        clamp(uint(uv.y * float(DEPTH_RES)), 0u, uint(DEPTH_RES - 1u)));
    uint octIdx = texel.y * uint(DEPTH_RES) + texel.x;
    uint base = probeIdx * DEPTH_FLOATS_PER_PROBE;
    return float2(depthBuf[base + octIdx], depthBuf[base + uint(DEPTH_TEXELS) + octIdx]);
}

float visibilityWeight(float distToProbe, float mean, float variance, float spacing) {
    float dist = max(distToProbe - mean, 0.0f);
    if (variance < 0.0001f) return 1.0f;
    float cheb = variance / (variance + dist * dist);
    return clamp(max(cheb * 2.0f, 0.2f), 0.0f, 1.0f);
}

// Map the gather centre exactly. A normalised float can round to either
// side of a GBuffer texel boundary at even downsampling ratios.
static uint2 gatherSourceTexel(uint2 tid, uint2 grid, uint2 source) {
    return ((2u * tid + 1u) * source) / (2u * grid);
}

kernel void ddgi_gi_gather(
    uint2 tid [[thread_position_in_grid]],
    depth2d<float, access::sample> depthTex [[texture(0)]],
    texture2d<float, access::sample> normalTex [[texture(1)]],
    texture2d<float, access::read_write> outputTex [[texture(2)]],
    texture2d<float, access::sample> historyTex [[texture(3)]],   // unused (Vulkan legacy: temporal disabled)
    texture2d<float, access::sample> ormTex [[texture(4)]],
    texture2d<float, access::write> specularTex [[texture(5)]],

    constant float4* viewCB                [[buffer(0)]],
    constant float4& probeOriginSpacing    [[buffer(1)]],
    constant float4* probeCountsData       [[buffer(2)]], // counts, camera position, debug
    device const float3* staticSkySHBuffer [[buffer(3)]],         // DEAD (F4/D5): never read — (void)'d below. Binding kept for layout stability.
    device const float* staticSkyFactor    [[buffer(4)]],         // unused
    constant StaticProbeData& staticProbe  [[buffer(5)]],         // unused
    device const float* confidenceBuffer   [[buffer(6)]],         // unused
    device const float* ddgiDepthBuffer    [[buffer(8)]],

    // T3.6/D1: flat 多 volume（原 7 near irr / 9 dup / 10 far irr / 11 far
    // params 双槽删除）。flatIrradiance = 全部 volume 的 9 vec4/probe 探针
    // 顺序拼接（描述符绑 offset 256 跳过头部）；fvCB = 每volume
    // origin/spacing + counts/probeOffset + meta.x=count。与 Vulkan
    // DDGIGIGather.comp binding 17/18 同构。
    device const float4* flatIrradiance    [[buffer(10)]],
    constant float4* fvCB                  [[buffer(11)]], // [0..3]=origin+spacing, [4..7]=counts+probeOffset, [8]=meta
    // 2026-09-17 P0（probe-selection-density-audit §5.1 末段）：近场 volume
    // 重定位后有效起点（ddgi_trace_sdf 发布，w=1.0 有效）。八面体深度图记录
    // 自该物理起点，可见性 distToProbe 必须同起点测量；w=0 回退逻辑格点。
    // 与 Vulkan DDGIGIGather.comp binding 19 对等。
    device const float4* relocatedOrigins  [[buffer(12)]],
    // GI 根治 Phase 3.2: flat openSky 统计（Vulkan binding 20 对等）。
    device const float* flatOpenSky        [[buffer(13)]]
) {
    float4 probeCountsCB = probeCountsData[0];
    uint width = outputTex.get_width();
    uint height = outputTex.get_height();
    const uint2 grid(width, height);

    bool inBounds = (tid.x < width && tid.y < height);
    float depth = 0.0f;
    float2 uv = float2(0.0f);
    float3 worldPos = float3(0.0f);
    float3 normal = float3(0.0f, 1.0f, 0.0f);
    float3 gp = float3(0.0f);
    bool active = false;

    if (inBounds) {
        uv = (float2(tid) + 0.5f) / float2(width, height);
        depth = depthTex.read(gatherSourceTexel(tid, grid, uint2(depthTex.get_width(), depthTex.get_height())));
        if (depth < 1.0f) {
            float4x4 invVP = float4x4(viewCB[0], viewCB[1], viewCB[2], viewCB[3]);
            float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
            float4 worldPosH = invVP * float4(ndc, depth, 1.0f);
            worldPos = worldPosH.xyz / worldPosH.w;

            float3 n = normalTex.read(gatherSourceTexel(tid, grid, uint2(normalTex.get_width(), normalTex.get_height()))).xyz;
            n = normalize(n * 2.0f - 1.0f);
            if (isnormal(n.x) && isnormal(n.y) && isnormal(n.z))
                normal = n;

            float3 origin = probeOriginSpacing.xyz;
            float spacing = probeOriginSpacing.w;
            gp = (worldPos - origin) / spacing;

            float3 gridMax = float3(float(probeCountsCB.x - 1.0f),
                                    float(probeCountsCB.y - 1.0f),
                                    float(probeCountsCB.z - 1.0f));
            active = all(gp >= float3(0.0f)) && all(gp <= gridMax);
        }
    }

    uint3 counts = uint3(uint(probeCountsCB.x), uint(probeCountsCB.y), uint(probeCountsCB.z));

    // ========================================================================
    // Phase 1: per-pixel output — T3.6/D1 flat 多 volume 路由（与 Vulkan
    // DDGIGIGather.comp route B 同构）。逐像素选择"包含该点且 spacing 最细"
    // 的 volume（平局取低索引 → near=volume 0 优先）：
    //   sel==0 → 近场数学（可见性/法线加权 + spec 输出；B1 ×2.5 已于 C3.4 回撤）
    //   sel>0  → 纯三线性远场数学（spec 清零）
    //   sel<0  → 网外/天空 dim ambient
    // ========================================================================
    constant float4* fvOrg = fvCB;       // [0..3] origin+spacing
    constant float4* fvCnt = fvCB + 4;   // [4..7] counts+probeOffset
    float4 fvMeta = fvCB[8];
    int sel = -1;
    float selSpacing = 0.0f;
    if (fvMeta.x > 0.5f && inBounds && depth < 1.0f) {
        const int n = int(fvMeta.x);
        for (int v = 0; v < n; ++v) {
            const float sp = fvOrg[v].w;
            if (sp <= 0.0f) continue;   // spacing=0 = 未用槽
            const float3 g = (worldPos - fvOrg[v].xyz) / sp;
            const float3 gmax = fvCnt[v].xyz - 1.0f;
            if (all(g >= float3(0.0f)) && all(g <= gmax)) {
                if (sel < 0 || sp < selSpacing) { sel = v; selSpacing = sp; }
            }
        }
    }

    // Negative cameraPos.w disables ambient floors while preserving sample validity.
    const bool ambientDisabled = probeCountsData[1].w < 0.0f;
    const float3 outsideAmbient = ambientDisabled ? float3(0.0f) : float3(0.03f, 0.03f, 0.035f);
    if (inBounds && sel < 0) {
        outputTex.write(float4(outsideAmbient, 1.0f), tid);
        specularTex.write(float4(0.0f), tid);
    }

    if (inBounds && sel == 0) {
        // Select the trilinear cell per pixel. The previous cooperative path
        // selected one representative cell for the whole 8x8 screen tile;
        // pixels crossing a world-space probe boundary then combined their own
        // fractional weights with another pixel's probe indices, producing the
        // visible jagged checker/grid seams.
        uint nearOff = uint(fvCnt[0].w);   // flat SSBO probe 偏移（近场恒 0，仍按表读）
        uint3 b0 = uint3(clamp(floor(gp), float3(0.0f), float3(counts - 1u)));
        uint3 b1 = min(b0 + 1u, counts - 1u);
        uint3 pc[8];
        pc[0] = uint3(b0.x, b0.y, b0.z); pc[1] = uint3(b1.x, b0.y, b0.z);
        pc[2] = uint3(b0.x, b1.y, b0.z); pc[3] = uint3(b1.x, b1.y, b0.z);
        pc[4] = uint3(b0.x, b0.y, b1.z); pc[5] = uint3(b1.x, b0.y, b1.z);
        pc[6] = uint3(b0.x, b1.y, b1.z); pc[7] = uint3(b1.x, b1.y, b1.z);

        float3 fracGp = fract(gp);
        float fx = fracGp.x, fy = fracGp.y, fz = fracGp.z;

        float tw[8];
        tw[0] = (1.0f - fx) * (1.0f - fy) * (1.0f - fz);
        tw[1] = fx           * (1.0f - fy) * (1.0f - fz);
        tw[2] = (1.0f - fx) * fy           * (1.0f - fz);
        tw[3] = fx           * fy           * (1.0f - fz);
        tw[4] = (1.0f - fx) * (1.0f - fy) * fz;
        tw[5] = fx           * (1.0f - fy) * fz;
        tw[6] = (1.0f - fx) * fy           * fz;
        tw[7] = fx           * fy           * fz;

        float3 result = float3(0.0f);

        float3 resultRadiance = float3(0.0f);   // B4: specular-side radiance
        float totalW = 0.0f;

        // T4.3 glossy: reflection-vector SH9 with the same plain trilinear
        // weights; roughness widens the lobe towards the diffuse limit.
        // buffer(2) starts at GIGatherCB offset 80; the camera is at 96.
        // viewCB[4] is the probe-grid origin, not the camera.
        float3 camPos = probeCountsData[1].xyz;
        float3 V = normalize(camPos - worldPos);
        float NdotV = clamp(dot(normal, V), 0.05f, 1.0f);
        float3 R = reflect(-V, normal);
        uint2 ormPixel = gatherSourceTexel(tid, grid, uint2(ormTex.get_width(), ormTex.get_height()));
        float roughness = clamp(ormTex.read(ormPixel).g, 0.04f, 1.0f);

        float3 reflResult = float3(0.0f);

        // 可见性/法线加权的低频保底分量（burial 掩埋探针不参与）——
        // 细薄几何（布料/栏杆）否则会把携带彩色反弹的邻居探针拒掉塌成黑。
        float3 lowFrequencyGI = float3(0.0f);
        float lowFrequencyW = 0.0f;
        float bestBaseWeight = 0.0f;
        float3 bestIrr = float3(0.0f);
        // 探针选择偏置：沿法线推 5% 间距，避免表面像素选中墙内探针。
        float3 biasedPos = worldPos + normal * probeOriginSpacing.w * 0.05f;

        // GI 根治 Phase 3.2: 天空可见性分类（Vulkan DDGIGIGather.comp 孪生）。
        // fvCB[8].y = 分类开关；像素 openSky = 邻域三线性探针逃逸占比。
        constant float4& fvMeta = fvCB[8];
        const bool classifyEnable = fvMeta.y > 0.5f;
        float pixOpen = 0.0f;
        float pixOpenW = 0.0f;
        if (classifyEnable) {
            for (uint q = 0u; q < 8u; ++q) {
                if (tw[q] < 0.01f) continue;
                uint qIdx = pc[q].x + pc[q].y * counts.x + pc[q].z * counts.x * counts.y;
                pixOpen += flatOpenSky[(nearOff + qIdx)*2u] * tw[q];
                pixOpenW += tw[q];
            }
            if (pixOpenW > 0.0f) pixOpen /= pixOpenW;
        }

        for (uint p = 0u; p < 8u; ++p) {
            if (tw[p] < 0.01f) continue;
            uint pIdx = pc[p].x + pc[p].y * counts.x + pc[p].z * counts.x * counts.y;
            uint shBase = nearOff + pIdx * SH_COEFF_COUNT;
            float3 sh[9];
            for (uint i = 0u; i < 9u; ++i)
                sh[i] = flatIrradiance[shBase + i].xyz;   // C3.4: B1 ×2.5 探针校准回撤——原始根因（miss 单位源分叉）已由 escape/exhausted 分档修复闭合，双端 trace/finalize/投影语义逐行对齐后平台校准系数失去存在理由（T3 A/B：gather_avg 3.22→≈1.3×L0 比值与 Vulkan 对齐）

            // B1: SH9 evaluation at the pixel's surface normal.
            float3 irr = evalSH9Irradiance(sh, normal);

            float w = tw[p];
            // Phase 3.2: 探针露天度 × 像素封闭度 → 一致度衰减（孪生）。
            float classify = 1.0f;
            if (classifyEnable) {
                float pOpen = flatOpenSky[(nearOff + pIdx)*2u];
                float skyness = smoothstep(0.35f, 0.65f, pOpen);
                float enclosed = 1.0f - smoothstep(0.05f, 0.25f, pixOpen);
                classify = 1.0f - skyness * enclosed * 0.85f;
            }
            w *= classify;
            float insidePenalty = 1.0f;
            float burial = 1.0f;
            {
                float3 probePos = probeOriginSpacing.xyz + float3(pc[p]) * probeOriginSpacing.w;
                // P0 坐标契约（w 分类：1.0 本格 / 0.5 借格 / 0 未 trace）：
                // 八面体深度图记录自重定位后的物理起点，distToProbe 必须同起点
                // 测量；借格探针 SH 描述借来格环境——可见性通过后仍打半权。
                float originState = 0.0f;
                if (relocatedOrigins[pIdx].w > 0.25f) {
                    probePos = relocatedOrigins[pIdx].xyz;
                    originState = relocatedOrigins[pIdx].w;
                }
                float3 toProbeVec = probePos - biasedPos;
                float distToProbe = length(toProbeVec);
                float3 toProbe = toProbeVec / max(distToProbe, 1e-5f);
                // 法线项连续保留（0.2 底）——全拒会在薄/双面几何处产生
                // 探针尺寸的未点亮格。
                float normalWeight = mix(0.2f, 1.0f,
                    clamp((dot(normal, toProbe) + 0.5f) / 0.7f, 0.0f, 1.0f));
                float2 depthMV = sampleNearProbeDepth(pIdx, -toProbe, ddgiDepthBuffer);
                if (depthMV.x < probeOriginSpacing.w * 0.2f) {
                    insidePenalty = mix(0.2f, 1.0f,
                        smoothstep(0.0f, 0.2f, depthMV.x / probeOriginSpacing.w));
                    burial = mix(0.1f, 1.0f,
                        smoothstep(0.0f, 0.2f, depthMV.x / probeOriginSpacing.w));
                }
                float nwSoft = max(normalWeight, 0.40f);
                float vw = max(visibilityWeight(distToProbe, depthMV.x, depthMV.y,
                                                probeOriginSpacing.w), 0.38f);
                // 借格半权：其 SH 不是原格位的独立测量（审计 §5.3-4）。
                vw *= mix(0.5f, 1.0f, step(0.75f, originState));
                w *= nwSoft * vw * insidePenalty;
            }

            lowFrequencyGI += irr * tw[p] * burial * classify;
            lowFrequencyW += tw[p] * burial * classify;
            if (tw[p] > bestBaseWeight) { bestBaseWeight = tw[p]; bestIrr = irr; }

            result += irr * w;          // B4: irradiance units (diffuse)
            resultRadiance += evalSH9Canonical(sh, normal) * w;   // specular keeps radiance units
            totalW += w;

            // Reuse the same four loads for the reflection direction.
            reflResult += evalSH9Canonical(sh, R) * w;
        }
        if (totalW > 0.0f) {
            result /= totalW;
            resultRadiance /= totalW;
            reflResult /= totalW;
        } else {
            // 深度数据异常时的防御回退：正常路径权重连续非零。
            result = bestIrr;
        }
        if (lowFrequencyW > 0.0f) {
            lowFrequencyGI /= lowFrequencyW;
            // 45% 可见性抗拒漏光 + 55% 低频保底（细薄几何的探针被
            // Chebyshev 拒掉时近距反弹仍保留）。
            float lowFrequencyBlend = fvMeta.w >= 0.0f
                ? clamp(fvMeta.w, 0.0f, 1.0f) : 0.55f;
            result = mix(result, lowFrequencyGI, lowFrequencyBlend);
        }
        // Preserve aggregate visibility after normalized probe interpolation;
        // otherwise uniformly rejected probes divide back to full energy.
        const float visibilityConfidence = clamp(
            totalW / max(lowFrequencyW, 1e-4f), 0.0f, 1.0f);
        result *= visibilityConfidence;

        // Radiance-unit base for the specular blend (pre-correction scale);
        // the diffuse output gets the radiance→irradiance factor instead.
        const float3 nearFloor = ambientDisabled ? float3(0.0f) : float3(0.05f, 0.05f, 0.06f);
        float3 radBase = max(resultRadiance, nearFloor);

        // Glossy output: RGB = lobe radiance, A = NdotV (DFG in FusionComposite).
        // Keep SH contributions signed until the lobe is resolved. Negative
        // radiance in the filtered glossy texture would subtract diffuse light.
        float3 specIrr = max(mix(reflResult, radBase, roughness * roughness), float3(0.0f));
        specularTex.write(float4(specIrr, NdotV), tid);

        float3 diffOut = max(result, nearFloor);   // B4: irradiance built in-band

        // Vulkan legacy parity: the probe/SC chain owns temporal convergence.
        // An additional screen-space EMA masks the triple-buffer phase bug and
        // ghosts during camera motion, so publish the gathered value directly.
        outputTex.write(float4(diffOut, 1.0f), tid);
    }

    if (inBounds && sel > 0) {
        // T3.6/D1: sel>0 远场数学（与 Vulkan legacy 远场/flat sel>0 同构）——
        // 纯 8-probe 三线性 SH9，无可见性加权，spec 清零。SH 读 flat SSBO。
        uint volOff = uint(fvCnt[sel].w);
        uint3 fb0 = uint3(clamp(floor((worldPos - fvOrg[sel].xyz) / selSpacing),
                                float3(0.0f), fvCnt[sel].xyz - 1.0f));
        uint3 fb1 = min(fb0 + 1u, uint3(fvCnt[sel].xyz) - 1u);
        float3 ffrac = fract((worldPos - fvOrg[sel].xyz) / selSpacing);
        float ffx = ffrac.x, ffy = ffrac.y, ffz = ffrac.z;

        float ftw[8];
        ftw[0] = (1.0f - ffx) * (1.0f - ffy) * (1.0f - ffz);
        ftw[1] = ffx           * (1.0f - ffy) * (1.0f - ffz);
        ftw[2] = (1.0f - ffx) * ffy           * (1.0f - ffz);
        ftw[3] = ffx           * ffy           * (1.0f - ffz);
        ftw[4] = (1.0f - ffx) * (1.0f - ffy) * ffz;
        ftw[5] = ffx           * (1.0f - ffy) * ffz;
        ftw[6] = (1.0f - ffx) * ffy           * ffz;
        ftw[7] = ffx           * ffy           * ffz;

        uint3 fpc[8];
        fpc[0] = uint3(fb0.x, fb0.y, fb0.z); fpc[1] = uint3(fb1.x, fb0.y, fb0.z);
        fpc[2] = uint3(fb0.x, fb1.y, fb0.z); fpc[3] = uint3(fb1.x, fb1.y, fb0.z);
        fpc[4] = uint3(fb0.x, fb0.y, fb1.z); fpc[5] = uint3(fb1.x, fb0.y, fb1.z);
        fpc[6] = uint3(fb0.x, fb1.y, fb1.z); fpc[7] = uint3(fb1.x, fb1.y, fb1.z);

        // DDGI radiance-SH9 basis — matches DDGIUpdateIrradiance's
        // projection (L1 x/y and L2 yz/xz minus signs, band-6 zonal).
        // Phase 1b: 展开 → EvalLib 同款 E/π twin（单源 = Vulkan
        // ShaderLib/EvalLib.glsl evalProbeIrradianceSH9；复制实现注释互指）。
        float3 fresult = float3(0.0f);
        float ftotalW = 0.0f;
        for (uint p = 0; p < 8u; ++p) {
            if (ftw[p] < 0.01f) continue;
            uint pIdx = fpc[p].x + fpc[p].y * uint(fvCnt[sel].x)
                      + fpc[p].z * uint(fvCnt[sel].x) * uint(fvCnt[sel].y);
            float3 sh[9];
            for (int i = 0; i < 9; ++i)
                sh[i] = flatIrradiance[(volOff + pIdx) * 9u + uint(i)].xyz;
            float3 irr = evalSH9IrradianceOverPi(sh, normal);
            fresult += irr * ftw[p];
            ftotalW += ftw[p];
        }
        if (ftotalW > 0.0f) {
            fresult /= ftotalW;
            const float3 farFloor = ambientDisabled ? float3(0.0f) : float3(0.02f, 0.02f, 0.025f);
            fresult = max(fresult * PROBE_SH_RAD_TO_IRRAD, farFloor);
            outputTex.write(float4(fresult, 1.0f), tid);
            specularTex.write(float4(0.0f), tid);
        } else {
            outputTex.write(float4(outsideAmbient, 1.0f), tid);
            specularTex.write(float4(0.0f), tid);
        }
    }

    (void)staticSkySHBuffer;
    (void)staticSkyFactor;
    (void)staticProbe;
    (void)confidenceBuffer;
    (void)historyTex;
}

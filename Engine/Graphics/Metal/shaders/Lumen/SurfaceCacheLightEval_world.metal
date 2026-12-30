// SurfaceCacheLightEval_world.metal — Native Metal port of frozen Vulkan
// SurfaceCacheLightEval.comp (PRIMAL_WORLD_LIGHTS & PRIMAL_WORLD_SHADOW_ATLAS).
// Metal argument table slots:
//   Textures: 0=albedo, 1=normal, 2=emissive, 3=lighting_out, 4=prev_lighting,
//             5=depth, 6=indirect_out, 7=nodirect_out,
//             8=diffuseSky, 9=worldShadowDepth, 10..13=worldSunDepth0..3
//   Buffers:  1=params, 2=cards, 3=lights(legacy), 4=card_dispatch, 5=shadow_vis,
//             6=ddgi_irradiance, 7=ddgi_depth, 8=ddgi_opensky,
//             9=worldLights, 10..13=geometry(TLAS/BLAS/Tri/Inst),
//             14=hitSurfaces, 15=hitGeometry, 16=worldGrid,
//             17=worldShadowViews, 18=worldSun, 19=metalMeta
//   Sampler:  0=skySampler

#include <metal_stdlib>
using namespace metal;
#include "CommonTypes.metal"
#include "Lumen/SurfaceCacheData.metal"
#define SC_RETAINED_SUN
#include "Lumen/WorldLightsCommon.metal"

constant uint WL_SC_DEPTH_RES = 8u;
constant uint WL_SC_DEPTH_TEXELS = 64u;
constant uint WL_SC_DEPTH_FLOATS_PER_PROBE = 128u;

static inline float2 wlScGatherOctEncode(float3 d) {
    float l1norm = abs(d.x) + abs(d.y) + abs(d.z);
    float2 u = d.xy / l1norm;
    float2 s = float2(u.x >= 0.0f ? 1.0f : -1.0f, u.y >= 0.0f ? 1.0f : -1.0f);
    if (d.z < 0.0f) u = (1.0f - abs(float2(u.y, u.x))) * s;
    return u * 0.5f + 0.5f;
}

static inline float2 wlScSampleProbeDepthMV(uint probeIdx, float3 dirToSurface,
                                            device const float* ddgi_depth_buffer) {
    float2 uv = wlScGatherOctEncode(dirToSurface);
    uint2 texel = uint2(clamp(uint(uv.x * float(WL_SC_DEPTH_RES)), 0u, WL_SC_DEPTH_RES - 1u),
                        clamp(uint(uv.y * float(WL_SC_DEPTH_RES)), 0u, WL_SC_DEPTH_RES - 1u));
    uint octIdx = texel.y * WL_SC_DEPTH_RES + texel.x;
    uint base = probeIdx * WL_SC_DEPTH_FLOATS_PER_PROBE;
    return float2(ddgi_depth_buffer[base + octIdx],
                  ddgi_depth_buffer[base + WL_SC_DEPTH_TEXELS + octIdx]);
}

static inline float wlScVisibilityWeight(float distToProbe, float mean, float variance) {
    float dist = max(distToProbe - mean, 0.0f);
    if (variance < 0.0001f) return 1.0f;
    float cheb = variance / (variance + dist * dist);
    return clamp(max(cheb * 2.0f, 0.2f), 0.0f, 1.0f);
}

static inline float3 wlEvalProbeIrradianceSH9(thread const float3 sh[9], float3 n) {
    const float x = n.x, y = n.y, z = n.z;
    const float xy = x * y, yz = y * z, zx = z * x;
    const float xx = x * x, yy = y * y, zz = z * z;
    return sh[0] * 0.28209479f
         + sh[1] * (-0.48860251f * 0.6666667f * y)
         + sh[2] * ( 0.48860251f * 0.6666667f * z)
         + sh[3] * (-0.48860251f * 0.6666667f * x)
         + sh[4] * ( 1.09254843f * 0.25f * xy)
         + sh[5] * (-1.09254843f * 0.25f * yz)
         + sh[6] * ( 0.31539157f * 0.25f * (3.0f * zz - 1.0f))
         + sh[7] * (-1.09254843f * 0.25f * zx)
         + sh[8] * ( 0.54627421f * 0.25f * (xx - yy));
}

static inline float3 wlGatherProbeIrradiance(float3 wpos, float3 N, thread bool& inVolume,
                                             constant FlattenedLightingParams& params,
                                             device const float4* ddgi_irradiance,
                                             device const float* ddgi_depth_buffer,
                                             device const float* ddgi_opensky_buffer) {
    inVolume = false;
    if (params.ddgi_counts_valid.w == 0u) return float3(0.0f);
    float3 org = params.ddgi_origin_spacing.xyz;
    float spacing = max(params.ddgi_origin_spacing.w, 0.01f);
    int3 counts = int3(params.ddgi_counts_valid.xyz);
    float3 gp = (wpos - org) / spacing;
    float3 gridMax = float3(counts - 1);
    if (any(gp < float3(0.0f)) || any(gp > gridMax)) return float3(0.0f);
    inVolume = true;

    int3 b0 = clamp(int3(floor(gp)), int3(0), counts - 1);
    int3 b1 = min(b0 + 1, counts - 1);
    float3 fr = clamp(fract(gp), float3(0.0f), float3(1.0f));

    float pixOpen = 0.0f, pixOpenW = 0.0f;
    if (params.radiosity_gate.w != 0u) {
        for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) {
            float tw = mix(1.0f - fr.x, fr.x, float(x))
                     * mix(1.0f - fr.y, fr.y, float(y))
                     * mix(1.0f - fr.z, fr.z, float(z));
            if (tw <= 0.0f) continue;
            int3 pc = int3(mix(float3(b0), float3(b1), float3(float(x), float(y), float(z))));
            uint pidx = uint(pc.x) + uint(counts.x) * (uint(pc.y) + uint(counts.y) * uint(pc.z));
            pixOpen += ddgi_opensky_buffer[pidx * 2u] * tw;
            pixOpenW += tw;
        }
        if (pixOpenW > 0.0f) pixOpen /= pixOpenW;
    }

    float3 accVis = float3(0.0f), accLow = float3(0.0f);
    float visW = 0.0f, lowW = 0.0f;
    for (int z = 0; z < 2; ++z)
    for (int y = 0; y < 2; ++y)
    for (int x = 0; x < 2; ++x) {
        float tw = mix(1.0f - fr.x, fr.x, float(x))
                 * mix(1.0f - fr.y, fr.y, float(y))
                 * mix(1.0f - fr.z, fr.z, float(z));
        if (tw <= 0.0f) continue;
        int3 pc = int3(mix(float3(b0), float3(b1), float3(float(x), float(y), float(z))));
        uint pidx = uint(pc.x) + uint(counts.x) * (uint(pc.y) + uint(counts.y) * uint(pc.z));
        float3 sh[9];
        for (uint k = 0u; k < 9u; ++k) sh[k] = ddgi_irradiance[pidx * 9u + k].xyz;
        float3 irrad = max(wlEvalProbeIrradianceSH9(sh, N), float3(0.0f));
        if (any(isnan(irrad)) || any(isinf(irrad))) continue;

        float3 ppos = org + float3(pc) * spacing;
        float3 toProbe = ppos - wpos;
        float dist = length(toProbe);
        float3 dirToProbe = toProbe / max(dist, 0.001f);
        float wBackface = clamp(dot(dirToProbe, N) * 0.5f + 0.5f, 0.05f, 1.0f);
        wBackface *= wBackface;

        float wVis = 1.0f;
        if (params.radiosity_gate.z != 0u) {
            float2 mv = wlScSampleProbeDepthMV(pidx, -dirToProbe, ddgi_depth_buffer);
            wVis = wlScVisibilityWeight(dist, mv.x, mv.y);
        }
        float wSky = 1.0f;
        if (params.radiosity_gate.w != 0u) {
            float pOpen = ddgi_opensky_buffer[pidx * 2u];
            float diff = abs(pOpen - pixOpen);
            wSky = exp(-diff * diff * 12.0f);
        }
        float w = tw * wBackface * wVis * wSky;
        accVis += irrad * w;
        visW += w;
        accLow += irrad * (tw * wSky);
        lowW += tw * wSky;
    }

    float3 result = float3(0.0f);
    if (visW > 0.0001f && lowW > 0.0001f) {
        result = mix(accLow / lowW, accVis / visW, 0.45f);
    } else if (visW > 0.0001f) {
        result = accVis / visW;
    } else if (lowW > 0.0001f) {
        result = accLow / lowW;
    }
    return min(result * 3.14159265f, float3(64.0f));
}

static inline float wlScRadiosityWeight(uint bits) {
    return bits != 0u ? as_type<float>(bits) : 0.25f;
}

static inline void evaluateSurfaceCacheWorld(
    uint global_tid,
    texture2d<float, access::read>  albedo_atlas,
    texture2d<float, access::read>  normal_atlas,
    texture2d<float, access::read>  emissive_atlas,
    texture2d<float, access::write> lighting_out,
    texture2d<float, access::read>  depth_atlas,
    texture2d<float, access::read>  indirect_out,
    texture2d<float, access::write> nodirect_out,
    constant FlattenedLightingParams& params,
    device const SurfaceCacheCard*    cards,
    device const CardDispatchInfo*    card_dispatch,
    device const float4*              ddgi_irradiance,
    device const float*               ddgi_depth_buffer,
    device const float*               ddgi_opensky_buffer,
    texturecube<float>                diffuseSky,
    sampler                           skySampler,
    thread WorldLightContext&         ctx,
    bool                              useAtlas,
    depth2d<float>                    worldShadowDepth,
    texture2d<float>                  sun0,
    texture2d<float>                  sun1,
    texture2d<float>                  sun2,
    texture2d<float>                  sun3)
{
    if (global_tid >= params.total_texels) return;

    uint lo = 0u, hi = params.card_count;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (card_dispatch[mid].texel_offset + card_dispatch[mid].texel_count <= global_tid)
            lo = mid + 1u;
        else
            hi = mid;
    }
    if (lo >= params.card_count) return;

    uint local_texel = global_tid - card_dispatch[lo].texel_offset;
    uint res = card_dispatch[lo].resolution;
    uint2 atlas_uv = uint2(card_dispatch[lo].atlas_offset_x + (local_texel % res),
                           card_dispatch[lo].atlas_offset_y + (local_texel / res));
    uint card_idx = card_dispatch[lo].card_index;

    float4 albedo = albedo_atlas.read(atlas_uv);
    float depth = depth_atlas.read(atlas_uv).r;
    if (albedo.a < 0.5f || !isfinite(depth) || depth < 0.0f || !all(isfinite(albedo))) {
        lighting_out.write(float4(0.0f), atlas_uv);
        nodirect_out.write(float4(0.0f), atlas_uv);
        return;
    }

    float3 normal = octDecode(normal_atlas.read(atlas_uv).rg);
    float3 emissive = emissive_atlas.read(atlas_uv).rgb;
    uint surfaceOwner = cards[card_idx].mesh_instance_id;
    if (wlEmitterExplicit(ctx, surfaceOwner) || wlLightOwnsEmitter(ctx, surfaceOwner)) {
        emissive = float3(0.0f);
    }

    float3 world_pos = cardTexelToWorld(atlas_uv, max(depth, 0.0f), cards[card_idx]);

    float3 direct_light = wlSkyIrradiance(ctx, diffuseSky, skySampler, world_pos, normal);
    if (!useAtlas) {
        ctx.scSunLeaf = card_dispatch[lo]._pad[1];
        ctx.scSunStamp = card_dispatch[lo]._pad[0] & ~1u;
        ctx.scSunIndex = atlas_uv.y * params.sc_params.atlas_size + atlas_uv.x;
    }
    WorldLightCandidates candidates = wlLightCandidates(ctx, world_pos);
    for (uint ordinal = 0u; ordinal < candidates.count; ++ordinal) {
        uint i = wlCandidateIndex(ctx, candidates, ordinal);
        uint sc = wlLightSampleCount(ctx, i);
        for (uint sampleIndex = 0u; sampleIndex < sc; ++sampleIndex) {
            float3 towardLight, incoming;
            if (wlSampleCore(ctx, i, sampleIndex, world_pos, normal, useAtlas,
                             worldShadowDepth, sun0, sun1, sun2, sun3,
                             towardLight, incoming)) {
                direct_light += incoming * max(dot(normal, towardLight), 0.0f);
            }
        }
    }

    bool probeInVolume = false;
    float3 E_indirect = wlGatherProbeIrradiance(world_pos, normal, probeInVolume, params,
                                                ddgi_irradiance, ddgi_depth_buffer, ddgi_opensky_buffer);
    E_indirect *= params.probe_feed_bootstrap;

    float3 tileRadiance = float3(0.0f);
    if (params.radiosity_gate.x != 0u) {
        float3 tileVal = indirect_out.read(atlas_uv).rgb;
        if (!any(isnan(tileVal)) && !any(isinf(tileVal))) {
            tileRadiance = clamp(tileVal, float3(0.0f), float3(64.0f)) * wlScRadiosityWeight(params.radiosity_gate.y);
        }
    }

    float3 indirect_radiance = (albedo.rgb / 3.14159265f) * E_indirect + tileRadiance;
    float3 direct_radiance = (albedo.rgb / 3.14159265f) * direct_light;
    float3 total_radiance = direct_radiance + indirect_radiance + emissive;
    if (any(isnan(total_radiance)) || any(isinf(total_radiance))) total_radiance = float3(0.0f);

    lighting_out.write(float4(total_radiance, 1.0f), atlas_uv);
    nodirect_out.write(float4(indirect_radiance + emissive, 1.0f), atlas_uv);
}

kernel void surfaceCacheLightEval_world(
    uint global_tid [[thread_position_in_grid]],
    texture2d<float, access::read>  albedo_atlas   [[texture(0)]],
    texture2d<float, access::read>  normal_atlas   [[texture(1)]],
    texture2d<float, access::read>  emissive_atlas [[texture(2)]],
    texture2d<float, access::write> lighting_out   [[texture(3)]],
    texture2d<float, access::read>  depth_atlas    [[texture(5)]],
    texture2d<float, access::read>  indirect_out   [[texture(6)]],
    texture2d<float, access::write> nodirect_out   [[texture(7)]],
    texturecube<float>              diffuseSky     [[texture(8)]],
    sampler                         skySampler     [[sampler(0)]],

    constant FlattenedLightingParams& params         [[buffer(1)]],
    device const SurfaceCacheCard*    cards          [[buffer(2)]],
    device const CardDispatchInfo*    card_dispatch  [[buffer(4)]],
    device uint*                      sunRays         [[buffer(5)]],
    device const float4*              ddgi_irradiance [[buffer(6)]],
    device const float*               ddgi_depth_buffer [[buffer(7)]],
    device const float*               ddgi_opensky_buffer [[buffer(8)]],
    device const WorldLightsBuffer*   worldLights    [[buffer(9)]],
    device const GeometryNode*        geometryTop    [[buffer(10)]],
    device const GeometryNode*        geometryBottom [[buffer(11)]],
    device const GeometryTriangle*    geometryTriangles [[buffer(12)]],
    device const GeometryInstance*    geometryInstances [[buffer(13)]],
    device const uint*                hitSurfaces    [[buffer(14)]],
    device const uint*                hitGeometry    [[buffer(15)]],
    device const uint*                worldGrid      [[buffer(16)]],
    constant WorldLightMetalMeta&     metalMeta      [[buffer(19)]])
{
    WorldLightContext ctx{};
    ctx.scSunRays = sunRays;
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
    depth2d<float> dummyDepth;
    texture2d<float> dummyTex;
    evaluateSurfaceCacheWorld(global_tid, albedo_atlas, normal_atlas, emissive_atlas,
                              lighting_out, depth_atlas, indirect_out, nodirect_out,
                              params, cards, card_dispatch,
                              ddgi_irradiance, ddgi_depth_buffer, ddgi_opensky_buffer,
                              diffuseSky, skySampler, ctx, false,
                              dummyDepth, dummyTex, dummyTex, dummyTex, dummyTex);
}

kernel void surfaceCacheLightEval_world_atlas(
    uint global_tid [[thread_position_in_grid]],
    texture2d<float, access::read>  albedo_atlas   [[texture(0)]],
    texture2d<float, access::read>  normal_atlas   [[texture(1)]],
    texture2d<float, access::read>  emissive_atlas [[texture(2)]],
    texture2d<float, access::write> lighting_out   [[texture(3)]],
    texture2d<float, access::read>  depth_atlas    [[texture(5)]],
    texture2d<float, access::read>  indirect_out   [[texture(6)]],
    texture2d<float, access::write> nodirect_out   [[texture(7)]],
    texturecube<float>              diffuseSky     [[texture(8)]],
    depth2d<float>                  worldShadowDepth [[texture(9)]],
    texture2d<float>                worldSunDepth0 [[texture(10)]],
    texture2d<float>                worldSunDepth1 [[texture(11)]],
    texture2d<float>                worldSunDepth2 [[texture(12)]],
    texture2d<float>                worldSunDepth3 [[texture(13)]],
    sampler                         skySampler     [[sampler(0)]],

    constant FlattenedLightingParams& params         [[buffer(1)]],
    device const SurfaceCacheCard*    cards          [[buffer(2)]],
    device const CardDispatchInfo*    card_dispatch  [[buffer(4)]],
    device const float4*              ddgi_irradiance [[buffer(6)]],
    device const float*               ddgi_depth_buffer [[buffer(7)]],
    device const float*               ddgi_opensky_buffer [[buffer(8)]],
    device const WorldLightsBuffer*   worldLights    [[buffer(9)]],
    device const GeometryNode*        geometryTop    [[buffer(10)]],
    device const GeometryNode*        geometryBottom [[buffer(11)]],
    device const GeometryTriangle*    geometryTriangles [[buffer(12)]],
    device const GeometryInstance*    geometryInstances [[buffer(13)]],
    device const uint*                hitSurfaces    [[buffer(14)]],
    device const uint*                hitGeometry    [[buffer(15)]],
    device const uint*                worldGrid      [[buffer(16)]],
    device const WorldShadowPage*     worldShadowViews [[buffer(17)]],
    device const WorldSunShadowBuffer* worldSun      [[buffer(18)]],
    constant WorldLightMetalMeta&     metalMeta      [[buffer(19)]])
{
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
    evaluateSurfaceCacheWorld(global_tid, albedo_atlas, normal_atlas, emissive_atlas,
                              lighting_out, depth_atlas, indirect_out, nodirect_out,
                              params, cards, card_dispatch,
                              ddgi_irradiance, ddgi_depth_buffer, ddgi_opensky_buffer,
                              diffuseSky, skySampler, ctx, true,
                              worldShadowDepth, worldSunDepth0, worldSunDepth1, worldSunDepth2, worldSunDepth3);
}

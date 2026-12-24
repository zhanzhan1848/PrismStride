// WorldDeferredLighting.wgsl — Frozen V5 multi-light deferred direct lighting
// for Dawn Native & Browser WebGPU.
// Total storage buffers = 6 (1 in group 0 + 5 in group 1), strictly <= WebGPU floor of 8.
// #include "Lumen/WorldLightsCommon.wgsl"

struct WorldDeferredParams {
    inverseVP: mat4x4<f32>,
    camera: vec4<f32>,        // xyz = camera world pos, w = exposure/unused
    sunHint: vec4<f32>,       // xyz = primary sun dir (toward surface), w = skyEnabled (0 or 1)
    sunColor: vec4<f32>,      // rgb = primary sun color for sky halo, w = useCSMForSun0 (0 or 1)
    atlasMeta: vec4<u32>,     // x = shadowPageSide (e.g. 256), y = shadowPageCols (4), z = flags, w = unused
}

@group(0) @binding(0) var depthTex: texture_depth_2d;
@group(0) @binding(1) var normalsTex: texture_2d<f32>;
@group(0) @binding(2) var ormTex: texture_2d<f32>;
@group(0) @binding(3) var albedoTex: texture_2d<f32>;
@group(0) @binding(4) var csmShadowTex: texture_2d<f32>;
@group(0) @binding(5) var localShadowAtlas: texture_depth_2d;
@group(0) @binding(6) var linearClamp: sampler;
@group(0) @binding(7) var outputColor: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var<uniform> params: WorldDeferredParams;
@group(0) @binding(9) var<storage, read> shadowPages: array<WorldShadowPage>;

fn fresnelSchlick(cosTheta: f32, F0: vec3<f32>) -> vec3<f32> {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

fn distributionGGX(N: vec3<f32>, H: vec3<f32>, a2: f32) -> f32 {
    let NdotH = max(dot(N, H), 0.0);
    let d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (WL_PI * d * d);
}

fn geometrySchlickGGX(NdotV: f32, a: f32) -> f32 {
    let k = a;
    return NdotV / (NdotV * (1.0 - k) + k);
}

// Shared by every direct sample at this pixel. Keep the original GGX and
// diffuse operation order for both the scalar and paired paths.
struct DeferredBRDF {
    albedo: vec3<f32>,
    nonMetal: f32,
    F0: vec3<f32>,
    roughness: f32,
    a2: f32,
    NdotV: f32,
    geometryV: f32,
}

fn evalPBRDirect(brdf: DeferredBRDF, N: vec3<f32>, V: vec3<f32>,
                 L: vec3<f32>, incoming: vec3<f32>) -> vec3<f32> {
    let NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) { return vec3<f32>(0.0); }
    let H = normalize(V + L);
    let F = fresnelSchlick(max(dot(H, V), 0.0), brdf.F0);
    let geometry = brdf.geometryV * geometrySchlickGGX(NdotL, brdf.roughness);
    let specular = distributionGGX(N, H, brdf.a2) * geometry * F
        / (4.0 * brdf.NdotV * NdotL + 0.001);
    let diffuse = (vec3<f32>(1.0) - F) * brdf.nonMetal * brdf.albedo / WL_PI;
    return (diffuse + specular) * incoming * NdotL;
}

const PRIMAL_GI_PAIRED_POINTS = true;

fn pairablePoint(light: WorldLightRecord) -> bool {
    return light.identity.y == 1u && light.identity.z == 0u && light.identity.w == 1u;
}

// Only the unshadowed photometric point case of wlSampleLightBVH.
fn evalPoint(light: WorldLightRecord, position: vec3<f32>, brdf: DeferredBRDF,
             N: vec3<f32>, V: vec3<f32>) -> vec3<f32> {
    let delta = light.positionRange.xyz - position;
    let d2 = dot(delta, delta);
    let radius = light.positionRange.w;
    if (d2 <= 1e-12 || (radius > 0.0 && d2 >= radius * radius) || light.colorIntensity.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    var attenuation = 1.0 / max(d2, 1e-4);
    if (radius > 0.0) {
        attenuation *= 1.0 - smoothstep(0.8, 1.0, sqrt(d2) / radius);
    }
    if (attenuation <= 0.0) { return vec3<f32>(0.0); }
    let incoming = light.colorIntensity.rgb * (light.colorIntensity.w * attenuation);
    return evalPBRDirect(brdf, N, V, delta * inverseSqrt(d2), incoming);
}

fn measuredSky(direction: vec3<f32>, sun: vec3<f32>, color: vec3<f32>) -> vec3<f32> {
    let sky = mix(vec3<f32>(4.40, 4.20, 3.80), vec3<f32>(5.50, 5.76, 6.00), pow(clamp(direction.y, 0.0, 1.0), 0.45));
    let lum = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    let reference = vec3<f32>(1.0, 0.85, 0.6);
    var halo = reference;
    if (lum > 1e-4) {
        halo = color * (dot(reference, vec3<f32>(0.2126, 0.7152, 0.0722)) / lum);
    }
    return sky + halo * pow(clamp(dot(direction, sun), 0.0, 1.0), 16.0) * 1.2;
}

// Conservative 3x3 local shadow atlas blocker check (mirrors WorldShadowAtlas.glsl).
// Returns 0 if provably occluded, -1 to fall back to exact BVH.
fn wlAtlasBlocker(index: u32, light: WorldLightRecord, world: vec3<f32>, normal: vec3<f32>) -> i32 {
    let pageCount = min(wlShadowPageCount(), arrayLength(&shadowPages));
    if (pageCount == 0u || params.atlasMeta.x < 16u) { return -1; }
    let side = i32(params.atlasMeta.x);
    let cols = max(params.atlasMeta.y, 1u);
    let receiver = world + normalize(normal) * light.coneBias.y;
    for (var i = 0u; i < pageCount; i++) {
        let page = shadowPages[i];
        if (page.owner.x != index || page.owner.y != light.identity.x || page.owner.w != light.identity.y) {
            continue;
        }
        let clip = page.vp * vec4<f32>(receiver, 1.0);
        if (!(clip.w > 0.0)) { continue; }
        let ndc = clip.xyz / clip.w;
        let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
        let margin = 2.0 / f32(side);
        if (ndc.z <= 0.0 || ndc.z >= 1.0 || any(uv < vec2<f32>(margin)) || any(uv >= vec2<f32>(1.0 - margin))) {
            continue;
        }
        let base = vec2<i32>(i32(i % cols), i32(i / cols)) * side + vec2<i32>(uv * f32(side));
        var hi = 0.0;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                hi = max(hi, textureLoad(localShadowAtlas, base + vec2<i32>(dx, dy), 0));
            }
        }
        if (ndc.z > hi + 1e-6) { return 0; }
        return -1;
    }
    return -1;
}

@compute @workgroup_size(8, 8, 1)
fn world_deferred_direct(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(outputColor);
    if (any(gid.xy >= size)) { return; }
    let pixel = vec2<i32>(gid.xy);
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(size);
    let z = textureLoad(depthTex, pixel, 0);
    let worldH = params.inverseVP * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
    let position = worldH.xyz / max(worldH.w, 1e-6);

    if (z >= 1.0) {
        if (params.sunHint.w > 0.5) {
            let sunDir = normalize(-params.sunHint.xyz);
            let sky = measuredSky(normalize(position - params.camera.xyz), sunDir, params.sunColor.rgb);
            textureStore(outputColor, pixel, vec4<f32>(sky, 1.0));
        } else {
            textureStore(outputColor, pixel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        }
        return;
    }

    let nRaw = textureLoad(normalsTex, pixel, 0).xyz * 2.0 - 1.0;
    let nLen = length(nRaw);
    if (nLen <= 1e-5) {
        textureStore(outputColor, pixel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let N = nRaw / nLen;
    let V = normalize(params.camera.xyz - position);
    let orm = textureLoad(ormTex, pixel, 0).rgb;
    let base = textureLoad(albedoTex, pixel, 0).rgb;
    let csmVis = textureSampleLevel(csmShadowTex, linearClamp, uv, 0.0).r;

    let roughness = max(orm.g, 0.04);
    let NdotV = max(dot(N, V), 0.0);
    let brdf = DeferredBRDF(base, 1.0 - orm.b, mix(vec3<f32>(0.04), base, orm.b),
                            roughness, roughness * roughness * roughness * roughness,
                            NdotV, geometrySchlickGGX(NdotV, roughness));
    var totalDirect = vec3<f32>(0.0);
    var candidates = wlCandidates(position);
    // P4_AUDIT_DEFERRED
    let ready = worldLights.header.z == 1u;

    for (var ordinal = 0u; ordinal < candidates.count; ordinal++) {
        let li = wlCandidateIndex(&candidates, ordinal);
        let light = wlRecord(li);
        let ltype = light.identity.y;

        // The indexed WLG2 merge has a mutable cursor. Only full-table routes
        // admit direct lookahead. Sum the two independent results in table order.
        if (PRIMAL_GI_PAIRED_POINTS && candidates.route != 1u && ordinal + 1u < candidates.count && pairablePoint(light)) {
            let next = wlRecord(ordinal + 1u);
            if (pairablePoint(next)) {
                let first = evalPoint(light, position, brdf, N, V);
                let second = evalPoint(next, position, brdf, N, V);
                totalDirect += first;
                totalDirect += second;
                ordinal++;
                continue;
            }
        }

        // Primary sun with CSM fast path when requested by host (Sponza mode)
        if (ltype == 0u && li == 0u && params.sunColor.w > 0.5) {
            if (dot(light.directionOuter.xyz, light.directionOuter.xyz) < 1e-12 || light.colorIntensity.w <= 0.0) { continue; }
            let L = -normalize(light.directionOuter.xyz);
            let vis = select(1.0, csmVis, light.identity.z != 0u);
            let incoming = light.colorIntensity.rgb * (light.colorIntensity.w * vis);
            totalDirect += evalPBRDirect(brdf, N, V, L, incoming);
            continue;
        }

        // Local shadow atlas conservative reject for shadow-casting Point/Spot lights
        if ((ltype == 1u || ltype == 2u) && light.identity.z != 0u && ready && wlShadowPageCount() > 0u) {
            if (wlAtlasBlocker(li, light, position, N) == 0) {
                continue;
            }
        }

        let sCount = wlLightSampleCount(li);
        for (var s = 0u; s < sCount; s++) {
            let sample = wlSampleLightBVH(li, s, position, N);
            if (sample.valid) {
                totalDirect += evalPBRDirect(brdf, N, V, sample.L, sample.incoming);
            }
        }
    }

    textureStore(outputColor, pixel, vec4<f32>(totalDirect, 1.0));
}

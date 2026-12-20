// Appended to DDGIMeasuredRadiance.wgsl for Play. Reuse the first hit and
// its measured distance, replacing only radiance from moving surfaces.
struct PlayShadow {
    inverseVP: mat4x4f,
    lightVP: array<mat4x4f, 4>,
    lightDirection: vec4f,
    texelSize: vec2f,
    depthTexelSize: vec2f,
    quality: u32,
    width: u32,
    height: u32,
    sunTanHalfAngle: f32,
    cascade: array<vec4f, 4>,
}
@group(0) @binding(9) var<uniform> sun: PlayShadow;
@group(0) @binding(10) var shadow0: texture_depth_2d;
@group(0) @binding(11) var shadow1: texture_depth_2d;
@group(0) @binding(12) var shadow2: texture_depth_2d;
@group(0) @binding(13) var shadow3: texture_depth_2d;

// Match the surface cache's four depth comparisons and UV convention.
fn playPCF(tex: texture_depth_2d, uv: vec2f, depth: f32) -> f32 {
    let size = vec2i(textureDimensions(tex));
    let base = vec2i(floor(uv * vec2f(size) - .5));
    let a = max(base, vec2i(0));
    let b = min(base + 1, size - 1);
    let samples = vec4f(textureLoad(tex, a, 0), textureLoad(tex, vec2i(b.x, a.y), 0),
                        textureLoad(tex, vec2i(a.x, b.y), 0), textureLoad(tex, b, 0));
    return dot(select(vec4f(0), vec4f(1), vec4f(depth) <= samples), vec4f(.25));
}

fn playSunVisibility(world: vec3f, normal: vec3f) -> f32 {
    for (var c = 0u; c < 4u; c++) {
        let offset = normal * (.75 * sun.cascade[c].x);
        let clip = sun.lightVP[c] * vec4f(world + offset, 1);
        if (clip.w <= 1e-6) { continue; }
        let ndc = clip.xyz / clip.w;
        if (any(abs(ndc.xy) > vec2f(1)) || ndc.z < 0 || ndc.z > 1) { continue; }
        let uv = ndc.xy * vec2f(.5, -.5) + .5;
        let depth = ndc.z - .0015;
        switch c {
            case 0u: { return playPCF(shadow0, uv, depth); }
            case 1u: { return playPCF(shadow1, uv, depth); }
            case 2u: { return playPCF(shadow2, uv, depth); }
            default: { return playPCF(shadow3, uv, depth); }
        }
    }
    return -1;
}

@compute @workgroup_size(64)
fn play_radiance(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= params.counts.x || i >= arrayLength(&hits) || i >= arrayLength(&rays) ||
        i >= arrayLength(&result) || i >= arrayLength(&audit)) { return; }
    let hit = hits[i];
    // e1.w is zero for static geometry. Dynamic triangles carry 1 + linear
    // RGB8 as an exact integer-valued float, including a valid black surface.
    if (hit.e1.w < 1 || hit.e1.w > 16777216 || !finite(hit.e1.w) ||
        hit.identity.x != 1u || hit.identity.w != hit.identity.y + 2u ||
        hit.measured.x < 0 || !finite4(hit.measured)) { return; }
    let ray = rays[i];
    let world = ray.origin.xyz + ray.direction.xyz * hit.measured.x;
    if (!finite3(world)) { return; }
    // The geometry pass orients this unit normal toward the probe, including
    // back-facing drapes. Local lights are integrated by WorldBounceReference.
    let normal = hit.measured.yzw;
    let cosine = max(dot(normal, -sun.lightDirection.xyz), 0);
    var visibility = 0.0;
    if (cosine > 0) {
        visibility = playSunVisibility(world, normal);
        if (visibility < 0) {
            result[i] = vec4f(0, 0, 0, hit.measured.x);
            audit[i] = vec4u(3u, 0xffffffffu, bitcast<u32>(1e30), 0u);
            return;
        }
    }
    let albedo = unpack4x8unorm(u32(hit.e1.w) - 1u).rgb;
    // Same 150-lux white sun and Lambertian factor as SurfaceCacheLighting.
    result[i] = vec4f(albedo * (150.0 * .318309886 * cosine * visibility), hit.measured.x);
    audit[i] = vec4u(5u, hit.identity.y, hit.identity.z, 0u);
}

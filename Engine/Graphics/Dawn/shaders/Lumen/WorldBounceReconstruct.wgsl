// WorldBounceReconstruct.wgsl — Frozen V5 fine-field temporal + curved-surface
// bilateral reconstruction for Dawn Native & Browser WebGPU.
// Total storage buffers = 1 (history field), strictly <= WebGPU floor of 8.

struct BounceView {
    inverseViewProjection: mat4x4<f32>,
    jitter: vec4<f32>,
    counts: vec4<u32>,
    forward: array<mat4x4<f32>, 16>,
    poses: array<vec4<f32>, 16>,
}

@group(0) @binding(0) var receiverDepth: texture_depth_2d;
@group(0) @binding(1) var receiverNormal: texture_2d<f32>;
@group(0) @binding(2) var coarseSamples: texture_2d<f32>;
@group(0) @binding(3) var reconstructed: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> frame: BounceView;
@group(0) @binding(5) var<storage, read> field: array<vec4<u32>>;

fn octDecode(uv: vec2<f32>) -> vec3<f32> {
    let f = uv * 2.0 - 1.0;
    var n = vec3<f32>(f, 1.0 - abs(f.x) - abs(f.y));
    if (n.z < 0.0) {
        n = vec3<f32>((1.0 - abs(n.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0)), n.z);
    }
    return normalize(n);
}

fn worldAt(pixel: vec2<f32>, depth: f32, dims: vec2<f32>) -> vec3<f32> {
    let ndc = (pixel + 0.5) / dims * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0) - frame.jitter.xy;
    let h = frame.inverseViewProjection * vec4<f32>(ndc, depth, 1.0);
    return h.xyz / h.w;
}

struct PlaneInfo {
    valid: bool,
    plane: vec3<f32>,
    step: f32,
}

fn receiverPlane(p: vec2<i32>, z: f32, full: vec2<i32>, world: vec3<f32>) -> PlaneInfo {
    var out: PlaneInfo;
    out.valid = false;
    out.plane = vec3<f32>(0.0, 1.0, 0.0);
    out.step = 0.0;
    var axis: array<vec3<f32>, 2>;
    for (var i = 0; i < 2; i++) {
        let d = select(vec2<i32>(0, 1), vec2<i32>(1, 0), i == 0);
        let lo = p - 2 * d;
        let hi = p + 2 * d;
        var left = lo.x >= 0 && lo.y >= 0;
        var right = hi.x < full.x && hi.y < full.y;
        if (!left && !right) { return out; }
        let zl1 = textureLoad(receiverDepth, clamp(p - d, vec2<i32>(0), full - 1), 0);
        let zl2 = textureLoad(receiverDepth, clamp(lo, vec2<i32>(0), full - 1), 0);
        let zr1 = textureLoad(receiverDepth, clamp(p + d, vec2<i32>(0), full - 1), 0);
        let zr2 = textureLoad(receiverDepth, clamp(hi, vec2<i32>(0), full - 1), 0);
        left = left && zl1 < 1.0 && zl2 < 1.0;
        right = right && zr1 < 1.0 && zr2 < 1.0;
        if (!left && !right) { return out; }
        let el = abs((z - zl1) - (zl1 - zl2));
        let er = abs((z - zr1) - (zr1 - zr2));
        let useLeft = left && (!right || el < er);
        let pickP = select(hi, lo, useLeft);
        let pickZ = select(zr2, zl2, useLeft);
        axis[i] = worldAt(vec2<f32>(pickP), pickZ, vec2<f32>(full)) - world;
    }
    out.step = 0.5 * max(length(axis[0]), length(axis[1]));
    let plane = cross(axis[0], axis[1]);
    let len2 = dot(plane, plane);
    if (!(len2 > 1e-20)) { return out; }
    out.plane = plane * inverseSqrt(len2);
    out.valid = true;
    return out;
}

// In Play the light snapshot often changes every frame. At one valid phase
// each receiver has very few rays, with a repeating 8x8 rank pattern. Blend
// adjoining periods with complementary smooth weights instead of moving a
// box of equally weighted samples across the screen.
fn reconstructDynamic(world: vec3f, n: vec3f, g: vec3f, footprint: f32,
                      stepPx: f32, fine: vec2i, phases: u32) -> vec4f {
    // Shrink the area as history fills, keeping the total tap budget bounded.
    let radius = 8.0 * inverseSqrt(f32(phases));
    let span = 16.0 * radius * stepPx;
    var sum = vec4f(0);
    var total = 0.0;
    var support = 0.0;
    for (var h = 0u; h < 16u; h++) {
        let ph = frame.poses[h];
        if (ph.z < 0.5) { continue; }
        let clip = frame.forward[h] * vec4f(world, 1.0);
        if (clip.w <= 0.0) { continue; }
        let uv = (clip.xy / clip.w + ph.xy) * vec2f(0.5, -0.5) + 0.5;
        let off = vec2f((f32(h) + 0.5) / 16.0, fract(f32(reverseBits(h)) * 2.3283064365386963e-10 + 1.0 / 32.0));
        let center = uv * vec2f(fine) - off;
        let lo = max(vec2i(floor(center - radius)) + 1, vec2i(0));
        let hi = min(vec2i(ceil(center + radius)), fine);
        for (var y = lo.y; y < hi.y; y++) {
            let wy = 1.0 - smoothstep(0.0, radius, abs(f32(y) - center.y));
            for (var x = lo.x; x < hi.x; x++) {
                let idx = 2u * (u32(fine.x * fine.y) * h + u32(y * fine.x + x));
                if (idx + 1u >= arrayLength(&field)) { continue; }
                let key = field[idx];
                if (key.w == 0u) { continue; }
                let delta = bitcast<vec3f>(key.xyz) - world;
                let len2 = dot(delta, delta);
                let sn = normalize(unpack4x8unorm(key.w).xyz * 2.0 - 1.0);
                let nd = dot(sn, n);
                if (nd < 0.5 || len2 > span * span) { continue; }
                let v = field[idx + 1u];
                let sg = octDecode(unpack2x16unorm(v.z));
                let dist = max(abs(dot(g, delta)), abs(dot(sg, delta)));
                let tol = max(0.001, 2.0 * footprint + 0.006 * sqrt(len2));
                let plane = smoothstep(0.80, 0.95, dot(g, sg)) * (1.0 - smoothstep(tol, 2.0 * tol, dist));
                let curve = 0.5 * abs(dot(n + sn, delta));
                let curveTol = max(0.002, 3.0 * footprint + 0.015 * sqrt(len2));
                let curved = 0.15 * (1.0 - smoothstep(curveTol, 2.0 * curveTol, curve));
                let wx = 1.0 - smoothstep(0.0, radius, abs(f32(x) - center.x));
                let w = wx * wy * smoothstep(0.5, 0.97, nd) * max(plane, curved);
                let sample = vec4f(unpack2x16float(v.x), unpack2x16float(v.y));
                // A single ray may hit a surface very close to a point light.
                // Robust averaging limits its leverage but preserves uniform HDR.
                let peak = max(sample.r, max(sample.g, sample.b));
                let weight = w / (1.0 + peak / 32.0);
                sum += weight * sample;
                total += weight;
                support += w;
            }
        }
    }
    // Fade sparse support instead of borrowing a tile average across a silhouette.
    return sum * (min(support, 1.0) / max(total, 1e-6));
}

@compute @workgroup_size(8, 8, 1)
fn world_bounce_reconstruct(@builtin(global_invocation_id) gid: vec3<u32>) {
    let xy = vec2<i32>(gid.xy);
    let extent = vec2<i32>(textureDimensions(reconstructed));
    if (xy.x >= extent.x || xy.y >= extent.y) { return; }

    let full = vec2<i32>(textureDimensions(receiverDepth));
    let grid = vec2<i32>(textureDimensions(coarseSamples));
    let uv = (vec2<f32>(xy) + 0.5) / vec2<f32>(extent);
    let pixel = min(vec2<i32>(uv * vec2<f32>(full)), full - 1);
    let depth = textureLoad(receiverDepth, pixel, 0);
    var result = vec4<f32>(0.0);

    if (depth < 1.0) {
        let world = worldAt(vec2<f32>(pixel), depth, vec2<f32>(full));
        let n = normalize(2.0 * textureLoad(receiverNormal, pixel, 0).xyz - 1.0);
        let dx = length(worldAt(vec2<f32>(pixel) + vec2<f32>(1.0, 0.0), depth, vec2<f32>(full)) - world);
        let dy = length(worldAt(vec2<f32>(pixel) + vec2<f32>(0.0, 1.0), depth, vec2<f32>(full)) - world);
        let footprint = max(0.0001, max(dx, dy));
        let pi = receiverPlane(pixel, depth, full, world);
        var g = select(n, pi.plane, pi.valid);
        if (dot(g, n) < 0.0) { g = -g; }
        let stepPx = max(pi.step, footprint);

        if ((frame.counts.w & 0x200u) != 0u) {
            let fine = grid * 8;
            var validPhases = 0u;
            for (var h = 0u; h < 16u; h++) {
                if (frame.poses[h].z > 0.5) { validPhases++; }
            }
            if ((frame.counts.w & 0x400u) != 0u && validPhases > 0u) {
                textureStore(reconstructed, xy, reconstructDynamic(world, n, g, footprint, stepPx, fine, validPhases));
                return;
            }
            var total = 0.0;
            let fieldLen = arrayLength(&field);
            if (validPhases < 16u && validPhases > 0u) {
                let tileSpan2 = 10000.0 * stepPx * stepPx;
                for (var h = 0u; h < 16u; h++) {
                    let ph = frame.poses[h];
                    if (ph.z < 0.5) { continue; }
                    let clip = frame.forward[h] * vec4<f32>(world, 1.0);
                    if (clip.w <= 0.0) { continue; }
                    let puv = (clip.xy / clip.w + ph.xy) * vec2<f32>(0.5, -0.5) + 0.5;
                    let off = vec2<f32>((f32(h) + 0.5) / 16.0, fract(f32(reverseBits(h)) * 2.3283064365386963e-10 + 1.0 / 32.0));
                    let tileBase = clamp(vec2<i32>(floor(puv * vec2<f32>(fine) - off)) - 3, vec2<i32>(0), fine - 8);
                    for (var y = 0; y < 8; y++) {
                        for (var x = 0; x < 8; x++) {
                            let q = tileBase + vec2<i32>(x, y);
                            let idx = 2u * (u32(fine.x * fine.y) * h + u32(q.y * fine.x + q.x));
                            if (idx + 1u >= fieldLen) { continue; }
                            let key = field[idx];
                            if (key.w == 0u) { continue; }
                            let keyPos = vec3<f32>(bitcast<f32>(key.x), bitcast<f32>(key.y), bitcast<f32>(key.z));
                            let delta = keyPos - world;
                            let len2 = dot(delta, delta);
                            let sn = normalize(unpack4x8unorm(key.w).xyz * 2.0 - 1.0);
                            let nd = dot(sn, n);
                            if (nd < 0.65 || len2 > tileSpan2) { continue; }
                            let v = field[idx + 1u];
                            let sg = octDecode(unpack2x16unorm(v.z));
                            let dist = max(abs(dot(g, delta)), abs(dot(sg, delta)));
                            let tol = max(0.001, 2.0 * footprint + 0.006 * sqrt(len2));
                            if (dot(g, sg) < 0.90 || dist >= 2.0 * tol) { continue; }
                            let w = smoothstep(0.65, 0.97, nd) * (1.0 - smoothstep(tol, 2.0 * tol, dist));
                            result += w * vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
                            total += w;
                        }
                    }
                }
            } else if (validPhases >= 16u) {
                let maxSpan2 = 256.0 * stepPx * stepPx;
                for (var h = 0u; h < 16u; h++) {
                    let ph = frame.poses[h];
                    if (ph.z < 0.5) { continue; }
                    let clip = frame.forward[h] * vec4<f32>(world, 1.0);
                    if (clip.w <= 0.0) { continue; }
                    let puv = (clip.xy / clip.w + ph.xy) * vec2<f32>(0.5, -0.5) + 0.5;
                    let base = vec2<i32>(floor(puv * vec2<f32>(fine) - 0.5));
                    for (var y = 0; y <= 1; y++) {
                        for (var x = 0; x <= 1; x++) {
                            let q = base + vec2<i32>(x, y);
                            if (q.x < 0 || q.y < 0 || q.x >= fine.x || q.y >= fine.y) { continue; }
                            let idx = 2u * (u32(fine.x * fine.y) * h + u32(q.y * fine.x + q.x));
                            if (idx + 1u >= fieldLen) { continue; }
                            let key = field[idx];
                            if (key.w == 0u) { continue; }
                            let keyPos = vec3<f32>(bitcast<f32>(key.x), bitcast<f32>(key.y), bitcast<f32>(key.z));
                            let delta = keyPos - world;
                            let len2 = dot(delta, delta);
                            let sn = normalize(unpack4x8unorm(key.w).xyz * 2.0 - 1.0);
                            let nd = dot(sn, n);
                            if (nd < 0.65 || len2 > maxSpan2) { continue; }
                            let v = field[idx + 1u];
                            let sg = octDecode(unpack2x16unorm(v.z));
                            let dist = max(abs(dot(g, delta)), abs(dot(sg, delta)));
                            let tol = max(0.001, 2.0 * footprint + 0.006 * sqrt(len2));
                            if (dot(g, sg) < 0.90 || dist >= 2.0 * tol) { continue; }
                            let w = smoothstep(0.65, 0.97, nd) * (1.0 - smoothstep(tol, 2.0 * tol, dist));
                            result += w * vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
                            total += w;
                        }
                    }
                }
                if (total < 24.0) {
                    var curvedResult = vec4<f32>(0.0);
                    var curvedTotal = 0.0;
                    let disoccSpan2 = 784.0 * stepPx * stepPx;
                    for (var h = 0u; h < 16u; h++) {
                        let ph = frame.poses[h];
                        if (ph.z < 0.5) { continue; }
                        let clip = frame.forward[h] * vec4<f32>(world, 1.0);
                        if (clip.w <= 0.0) { continue; }
                        let puv = (clip.xy / clip.w + ph.xy) * vec2<f32>(0.5, -0.5) + 0.5;
                        let base = vec2<i32>(floor(puv * vec2<f32>(fine) - 0.5));
                        for (var y = -1; y <= 2; y++) {
                            for (var x = -1; x <= 2; x++) {
                                let q = base + vec2<i32>(x, y);
                                if (q.x < 0 || q.y < 0 || q.x >= fine.x || q.y >= fine.y) { continue; }
                                let idx = 2u * (u32(fine.x * fine.y) * h + u32(q.y * fine.x + q.x));
                                if (idx + 1u >= fieldLen) { continue; }
                                let key = field[idx];
                                if (key.w == 0u) { continue; }
                                let keyPos = vec3<f32>(bitcast<f32>(key.x), bitcast<f32>(key.y), bitcast<f32>(key.z));
                                let delta = keyPos - world;
                                let len2 = dot(delta, delta);
                                let sn = normalize(unpack4x8unorm(key.w).xyz * 2.0 - 1.0);
                                let nd = dot(sn, n);
                                if (nd < 0.65 || len2 > disoccSpan2) { continue; }
                                let v = field[idx + 1u];
                                let dist = 0.5 * abs(dot(n + sn, delta));
                                let tol = max(0.002, 3.0 * footprint + 0.015 * sqrt(len2));
                                if (dist >= 2.0 * tol) { continue; }
                                let w = smoothstep(0.65, 0.97, nd) * (1.0 - smoothstep(tol, 2.0 * tol, dist));
                                curvedResult += w * vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
                                curvedTotal += w;
                            }
                        }
                    }
                    if (curvedTotal > total) {
                        result = curvedResult;
                        total = curvedTotal;
                    }
                }
            }
            if (total <= 1e-5 && (frame.counts.w & 0xffu) > 0u) {
                let curH = (frame.counts.w & 0xffu) - 1u;
                let ph = frame.poses[curH];
                if (ph.z > 0.5) {
                    let off = vec2<f32>((f32(curH) + 0.5) / 16.0,
                                        fract(f32(reverseBits(curH)) * 2.3283064365386963e-10 + 1.0 / 32.0));
                    let base = clamp(vec2<i32>(floor(uv * vec2<f32>(fine) - off)) - 3, vec2<i32>(0), fine - 8);
                    let fallbackSpan2 = 2500.0 * stepPx * stepPx;
                    for (var y = 0; y < 8; y++) {
                        for (var x = 0; x < 8; x++) {
                            let q = base + vec2<i32>(x, y);
                            let idx = 2u * (u32(fine.x * fine.y) * curH + u32(q.y * fine.x + q.x));
                            if (idx + 1u >= fieldLen) { continue; }
                            let key = field[idx];
                            if (key.w == 0u) { continue; }
                            let keyPos = vec3<f32>(bitcast<f32>(key.x), bitcast<f32>(key.y), bitcast<f32>(key.z));
                            let delta = keyPos - world;
                            let len2 = dot(delta, delta);
                            let sn = normalize(unpack4x8unorm(key.w).xyz * 2.0 - 1.0);
                            let nd = dot(sn, n);
                            if (nd < 0.50 || len2 > fallbackSpan2) { continue; }
                            let v = field[idx + 1u];
                            let dist = 0.5 * abs(dot(n + sn, delta));
                            let tol = max(0.003, 4.0 * footprint + 0.02 * sqrt(len2));
                            if (dist >= 2.0 * tol) { continue; }
                            let w = max(nd, 0.1) * (1.0 - smoothstep(tol, 2.0 * tol, dist));
                            result += w * vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
                            total += w;
                        }
                    }
                }
            }
            if (total > 0.0) {
                result /= total;
                textureStore(reconstructed, xy, result);
                return;
            }
        }

        // Coarse bilateral fallback
        let gxy = vec2<f32>(uv * vec2<f32>(grid) - 0.5);
        let base = vec2<i32>(floor(gxy));
        var wsum = 0.0;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let q = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), grid - 1);
                let sp = min(vec2<i32>((vec2<f32>(q) + 0.5) / vec2<f32>(grid) * vec2<f32>(full)), full - 1);
                let sz = textureLoad(receiverDepth, sp, 0);
                if (sz >= 1.0) { continue; }
                let sw = worldAt(vec2<f32>(sp), sz, vec2<f32>(full));
                let sn = normalize(2.0 * textureLoad(receiverNormal, sp, 0).xyz - 1.0);
                let nd = dot(sn, n);
                if (nd < 0.5) { continue; }
                let delta = sw - world;
                let planeDist = abs(dot(g, delta));
                let tol = max(0.02, 4.0 * footprint + 0.02 * length(delta));
                let w = smoothstep(0.5, 0.95, nd) * (1.0 - smoothstep(tol, 2.0 * tol, planeDist));
                if (w > 0.0) {
                    result += w * textureLoad(coarseSamples, q, 0);
                    wsum += w;
                }
            }
        }
        if (wsum > 0.0) { result /= wsum; }
    }
    textureStore(reconstructed, xy, result);
}

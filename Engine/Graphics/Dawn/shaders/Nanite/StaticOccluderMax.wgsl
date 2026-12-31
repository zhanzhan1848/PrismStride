// Normal depth, clear = 1. The dedicated occlusion pyramid preserves the
// farthest depth, including holes. HZBCopy sanitizes inputs at mip zero.
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(16, 16, 1)
fn generate_hzb_mip_level(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = textureDimensions(dst);
    if (any(gid.xy >= dim)) { return; }

    let lo = gid.xy * 2u;
    let last = textureDimensions(src, 0) - vec2<u32>(1u);
    let hi = min(lo + vec2<u32>(1u), last);
    var far = max(max(textureLoad(src, lo, 0).x, textureLoad(src, hi, 0).x),
                  max(textureLoad(src, vec2<u32>(hi.x, lo.y), 0).x,
                      textureLoad(src, vec2<u32>(lo.x, hi.y), 0).x));

    // Native mip dimensions round down. The last cell absorbs an odd tail
    // so a source pixel p maps to min(p >> level, mip_dimensions - 1).
    let tail = (gid.xy + vec2<u32>(1u) == dim) & (hi < last);
    if (tail.x) {
        far = max(far, max(textureLoad(src, vec2<u32>(last.x, lo.y), 0).x,
                           textureLoad(src, vec2<u32>(last.x, hi.y), 0).x));
    }
    if (tail.y) {
        far = max(far, max(textureLoad(src, vec2<u32>(lo.x, last.y), 0).x,
                           textureLoad(src, vec2<u32>(hi.x, last.y), 0).x));
    }
    if (all(tail)) { far = max(far, textureLoad(src, last, 0).x); }
    textureStore(dst, gid.xy, vec4<f32>(far, 0.0, 0.0, 0.0));
}

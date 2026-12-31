// Included only in the Vulkan Player's Stage 4 variants. Binding 8 holds
// current, static-only MAX depth here. The screen-space MIN chain is separate.
fn static_occluded(clip: vec4<f32>, rows: mat4x4<f32>, radius: f32,
                   error: vec4<f32>, dw: f32) -> bool {
    // Expand Stage 4's error bound to include the perspective divide and
    // jittered projection. A sphere reaching the eye or near plane stays.
    let epsilon = 64.0 / 8388608.0;
    let rounding = 2.0 * error + vec4<f32>(epsilon);
    let min_w = clip.w - dw - error.w - epsilon;
    if (!(min_w > 1e-5)) { return false; }

    // For a local offset q, bound (row_i - ndc_i * row_w) dot q / w.
    // Using rows of VP * world preserves the bound under shear. The raster
    // jitter adds a constant to NDC and cancels in the offset calculation.
    let ndc = clip.xyz / clip.w;
    let rw = rows[3].xyz;
    let support = radius * vec3<f32>(
        length(rows[0].xyz - ndc.x * rw),
        length(rows[1].xyz - ndc.y * rw),
        length(rows[2].xyz - ndc.z * rw));
    let delta = (support + rounding.xyz + abs(ndc) * rounding.w) / min_w;
    let nearest = ndc.z - delta.z - 1e-5;
    let uv = (ndc.xy + uniforms.static_hzb_jitter) * vec2<f32>(0.5, -0.5) + 0.5;
    let lower = uv - 0.5 * delta.xy;
    let upper = uv + 0.5 * delta.xy;
    if (!(nearest > 0.0 && nearest < 1.0 && all(lower >= vec2<f32>(0.0)) &&
          all(upper <= vec2<f32>(1.0)))) { return false; }

    // Include one pixel around the entire footprint. Both endpoints are
    // inclusive. An odd mip folds its last source column/row into the last
    // destination cell, so clamp *both* endpoints after scaling.
    let dims = uniforms.static_hzb_size;
    let lo = vec2<u32>(max(floor(lower * vec2<f32>(dims)) - 1.0, vec2<f32>(0.0)));
    let hi = min(vec2<u32>(ceil(upper * vec2<f32>(dims))), dims - 1u);
    let span = hi - lo;
    // Two adjacent cells at level L cover at most 3 * 2^L - 1 pixels
    // including an odd tail. Start no more than two levels below the fit.
    let log_span = firstLeadingBit(max(1u, max(span.x, span.y)));
    var level = max(1u, log_span) - 1u;
    while (level < uniforms.static_hzb_levels) {
        let shift = vec2<u32>(level);
        let last = max(dims >> shift, vec2<u32>(1u)) - 1u;
        let a = min(lo >> shift, last);
        let b = min(hi >> shift, last);
        if (all(b - a <= vec2<u32>(1u))) {
            // Every covered cell must be closer. A single clear pixel (1)
            // prevents rejection. Never sample a filtered depth.
            let mip = i32(level);
            let ua = vec2<i32>(a);
            let ub = vec2<i32>(b);
            let z = vec4<f32>(
                textureLoad(hzb_texture, ua, mip).r,
                textureLoad(hzb_texture, vec2<i32>(ub.x, ua.y), mip).r,
                textureLoad(hzb_texture, vec2<i32>(ua.x, ub.y), mip).r,
                textureLoad(hzb_texture, ub, mip).r);
            return all(z >= vec4<f32>(0.0)) && all(z < vec4<f32>(nearest));
        }
        level++;
    }
    return false;
}

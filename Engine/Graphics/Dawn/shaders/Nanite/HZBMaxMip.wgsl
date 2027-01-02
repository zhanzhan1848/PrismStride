// HZBMaxMip.wgsl — Conservative MAX-depth HZB reduction for Stage B1 occlusion culling.
//
// Standard-Z convention (0 = near, 1 = far): an occludee whose nearest depth
// exceeds the FARTHEST (MAX) occluder depth across all covered pixels is
// guaranteed occluded. When a source dimension is odd (src_dim = 2 * dst_dim + 1),
// output pixel i spans source pixels [2i, 2i + 2], so we conservatively reduce
// the extra column/row/corner as well (3x2, 2x3, or 3x3).
//
// Bindings (mirrors HZBMip.wgsl / HZBSystem::hzb_descriptor_layout_):
//   0: texture_2d<f32>                     — source mip (R32_Float color view)
//   1: texture_storage_2d<r32float, write> — target mip (StorageImage)
//
// Workgroup size: 16x16x1.

@group(0) @binding(0) var src_mip: texture_2d<f32>;
@group(0) @binding(1) var dst_mip: texture_storage_2d<r32float, write>;

@compute @workgroup_size(16, 16, 1)
fn generate_hzb_max_mip_level(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dim = textureDimensions(dst_mip);
    if (gid.x >= dst_dim.x || gid.y >= dst_dim.y) { return; }

    let src_dim = textureDimensions(src_mip, 0);
    let src_base = gid.xy * 2u;
    let src_max = vec2<u32>(
        select(0u, src_dim.x - 1u, src_dim.x > 0u),
        select(0u, src_dim.y - 1u, src_dim.y > 0u)
    );

    let d00 = textureLoad(src_mip, min(src_base,                     src_max), 0).r;
    let d10 = textureLoad(src_mip, min(src_base + vec2<u32>(1u, 0u), src_max), 0).r;
    let d01 = textureLoad(src_mip, min(src_base + vec2<u32>(0u, 1u), src_max), 0).r;
    let d11 = textureLoad(src_mip, min(src_base + vec2<u32>(1u, 1u), src_max), 0).r;

    var max_d = max(max(d00, d10), max(d01, d11));

    let extra_x = src_dim.x > dst_dim.x * 2u;
    let extra_y = src_dim.y > dst_dim.y * 2u;
    if (extra_x) {
        let d20 = textureLoad(src_mip, min(src_base + vec2<u32>(2u, 0u), src_max), 0).r;
        let d21 = textureLoad(src_mip, min(src_base + vec2<u32>(2u, 1u), src_max), 0).r;
        max_d = max(max_d, max(d20, d21));
    }
    if (extra_y) {
        let d02 = textureLoad(src_mip, min(src_base + vec2<u32>(0u, 2u), src_max), 0).r;
        let d12 = textureLoad(src_mip, min(src_base + vec2<u32>(1u, 2u), src_max), 0).r;
        max_d = max(max_d, max(d02, d12));
    }
    if (extra_x && extra_y) {
        let d22 = textureLoad(src_mip, min(src_base + vec2<u32>(2u, 2u), src_max), 0).r;
        max_d = max(max_d, d22);
    }

    textureStore(dst_mip, gid.xy, vec4<f32>(max_d, 0.0, 0.0, 0.0));
}

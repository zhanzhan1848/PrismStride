"""Build the Vulkan Player's world-light shader bundle from engine sources."""
from pathlib import Path
import argparse
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VK = ROOT / 'Engine/Graphics/Vulkan/shaders'
sys.dont_write_bytecode = True
sys.path.insert(0, str(VK / 'Nanite'))
from build_world_surface import surface_fragment, masked_shadow, ordered_shadow, build_masked_visibility
from build_builtin_scene_shaders import build_vulkan_multilight
from build_surface_transport_spv import build_surface_transport
from build_vulkan_tangent_frame_spv import HELPER as unpack_tangent, replace_once


def player_fragment():
    source = (VK / 'Nanite/GPUDrivenDraw.wgsl').read_text(encoding='utf-8')
    # The baseline is also a hash-qualified Sponza experiment input. Derive the
    # Player fragment from the same material layout and UV decode.
    # Only vertex normals get the UNORM16 rounding allowance. Legacy tangents
    # also call unpack_normal and must keep their original fallback.
    source = replace_once(source, 'unpack_normal(element.normal, element.color_t_sign)',
                          'unpack_vertex_normal(element.normal, element.color_t_sign)')
    source += '''
fn unpack_vertex_normal(packed: u32, signs: u32) -> vec3<f32> {
    let xy = vec2<f32>(f32(packed >> 16u), f32(packed & 65535u)) * (2.0 / 65535.0) - vec2<f32>(1.0);
    let d = dot(xy, xy);
    // Rounding XY to UNORM16 can raise length squared to (1 + sqrt(2)/65535)^2.
    if (d > 1.0 && d <= 1.000044) { return normalize(vec3<f32>(xy, 0.0)); }
    return unpack_normal(packed, signs);
}
'''
    # This module also supplies the world's vertex entry. Retain the old
    # convention for unmarked rows, even in a mixed scene.
    start = source.index('    let tangent = unpack_normal(element.tangent, element.color_t_sign);')
    end = source.index('    // Flip V', start)
    source = source[:start] + '''    let slot_frame = material_id != 0xffffffffu &&
        (material_data[material_id * 12u + 11u] & 8u) != 0u;
    var tangent = unpack_normal(element.tangent, element.color_t_sign);
    var tangent_sign = select(1.0, -1.0, (element.color_t_sign & 0xff000000u) != 0u);
    if (slot_frame || uniforms.pad2_2 != 0u) {
        tangent = unpack_tangent(element.tangent, element.color_t_sign);
        tangent_sign = select(1.0, -1.0, (element.color_t_sign & 0x01000000u) != 0u);
    }

''' + source[end:] + '\n' + unpack_tangent
    source = replace_once(source, '    var world_normal = normalize(normal_matrix * normal);',
                          '''    var world_normal = normalize(normal_matrix * normal);
    if (slot_frame) {
        world_normal = normalize((transpose(inst.inverse_world_matrix) * vec4<f32>(normal, 0.0)).xyz);
        if (determinant(normal_matrix) < 0.0) { tangent_sign = -tangent_sign; }
    }''')
    # Match the visibility pass: apply jitter to the projection columns
    # before transforming the view position. Keep the same order for history.
    start = source.index('    out.position = uniforms.proj_matrix * view_pos;')
    end = source.index('    } else {', source.index('        let prevClip =', start))
    source = source[:start] + '''    out.position = raster_projection(uniforms.proj_matrix, uniforms.jitter) * view_pos;
    out.current_clip = out.position;
    if (uniforms.has_prev_frame != 0u) {
        out.previous_clip = raster_projection(uniforms.prev_proj_matrix, uniforms.prev_jitter) *
                            (uniforms.prev_view_matrix * world_pos);
''' + source[end:] + '''
fn raster_projection(matrix: mat4x4<f32>, jitter: vec2<f32>) -> mat4x4<f32> {
    var proj = matrix;
    for (var col = 0u; col < 4u; col++) {
        let c = proj[col];
        proj[col] = vec4<f32>(c.xy + jitter * c.w, c.zw);
    }
    return proj;
}
'''
    start = source.index('    // Double-sided normal orientation')
    end = source.index('    let scaled_uv = fract(in.uv * mat.uv_scale);', start)
    source = source[:start] + '''    // Orient the geometric normal towards the eye in either view convention.
    // clip.w = k * viewZ + b. The ECS perspective camera has b = 1,
    // so its rays meet at viewZ = -b/k. Only k = 0 gives parallel rays.
    var N = normalize(in.normal);
    var geomN = cross(dpdy(in.world_pos), dpdx(in.world_pos));
    let viewPos = (uniforms.view_matrix * vec4<f32>(in.world_pos, 1.0)).xyz;
    let viewGeom = (uniforms.view_matrix * vec4<f32>(geomN, 0.0)).xyz;
    let k = uniforms.proj_matrix[2].w;
    var toEye = vec3<f32>(0.0, 0.0, -viewPos.z);
    if (k != 0.0) {
        toEye = vec3<f32>(-viewPos.xy, -viewPos.z - uniforms.proj_matrix[3].w / k);
    }
    if (dot(viewGeom, toEye) < 0.0) { geomN = -geomN; }
    if (dot(N, geomN) < 0.0) { N = -N; }
    let T = normalize(in.tangent);
    var B = normalize(cross(N, T));
    let mat = load_material(in.material_id);
    if ((uniforms.pad2_2 != 0u || (mat.flags & 8u) != 0u) &&
        dot(cross(normalize(in.normal), T), in.bitangent) < 0.0) {
        B = -B;
    }

''' + source[end:]
    # 0xffffffff is the valid no-texture material index (white times authored tint).
    old = '    } else {\n        // Bad idx → RED'
    if source.count(old) != 1:
        raise ValueError('Unrecognized Vulkan material texture fallback')
    return source.replace(old, '    } else if (mat.albedo_texture_idx != 0xFFFFFFFFu) {\n        // Bad idx → RED')


def world_albedo_mips(source, surface):
    """Only opaque base colour may use minified data. Coverage and emission stay at mip zero."""
    entry = "fn gpu_driven_fragment_shader(in: VSOutput, @builtin(front_facing) is_front: bool) -> FSOutput {"
    source = replace_once(source, entry, entry + """
    // Differentiate continuous coordinates before fract, discard and divergent material branches.
    let albedo_dx = dpdx(in.uv);
    let albedo_dy = dpdy(in.uv);""")
    original = """        albedo_sample = textureSampleLevel(albedo_textures, texture_sampler,
                                           scaled_uv, mat.albedo_texture_idx, 0.0);"""
    # Flag 4 clips coverage and flag 2 stores an inverse emission mask in alpha.
    protected = "(mat.flags & 6u) != 0u"
    if surface:
        protected += " || (record != 0u && (material_data[record] & 2u) != 0u)"
    return replace_once(source, original, """        if (""" + protected + """) {
            albedo_sample = textureSampleLevel(albedo_textures, texture_sampler,
                                               scaled_uv, mat.albedo_texture_idx, 0.0);
        } else {
            albedo_sample = textureSampleGrad(albedo_textures, texture_sampler,
                                              scaled_uv, mat.albedo_texture_idx,
                                              albedo_dx * mat.uv_scale, albedo_dy * mat.uv_scale);
        }""")


def shaded_fragment(source):
    """Keep the shaded VS/FS pair free of meshlet debug interpolants."""
    start = source.index('    // === Debug visualization override ===')
    source = source[:start] + source[source.index('    return out;', start):]
    for a, b in (('    // Object-space normal captured BEFORE', '    // World-space position for'),
                 ('    // Capture object-space normal BEFORE', '    var world_normal = normalize(')):
        start = source.index(a)
        source = source[:start] + source[source.index(b, start):]
    for location, name in ((5, 'meshlet_id'), (6, 'triangle_id'), (7, 'mesh_id')):
        field = f'    @location({location}) @interpolate(flat) {name}: u32,\n'
        source = replace_once(source, field, '')
    source, count = re.subn(r'^ +out\.(meshlet_id|triangle_id|mesh_id|object_normal) = [^;]+;\n',
                            '', source, flags=re.M)
    if count != 7 or 'uniforms.debug_mode' in source:
        raise ValueError('Unexpected Player debug varyings')
    return source


def opaque_fragment(source, surface):
    """Specialize only the two coverage tests. Keep the complete shaded outputs."""
    if surface:
        source = replace_once(source, '    if (!surface_covered(record, scaled_uv)) { discard; }', '')
    source = replace_once(source,
                          '    if ((mat.flags & 4u) != 0u && albedo_sample.a < 0.5) { discard; }', '')
    if re.search(r'\bdiscard\b', source):
        raise ValueError('Unexpected coverage test in opaque Player fragment')
    return source


def player_culling(source, width):
    # dw already includes the verified sphere extent and outward rounding.
    # Retain spheres touching the eye plane or crossing it.
    source = replace_once(source,
                          'if (clip.w > dw && any(abs(clip.xy) > guard * (clip.w + dw) + dxy)) {',
                          'if (clip.w < -dw || (clip.w > dw && any(abs(clip.xy) > guard * (clip.w + dw) + dxy))) {')
    if width == 64:
        return source
    if width != 256:
        raise ValueError('Unsupported stable compaction width')
    # Each invocation scans one contiguous slice. Keep the divisor and the
    # stable entry point in sync without resizing other stages or backends.
    source = replace_once(source, '@workgroup_size(64, 1, 1)\nfn stage6_compact_stable',
                          f'@workgroup_size({width}, 1, 1)\nfn stage6_compact_stable')
    return replace_once(source, 'let width = (total + 63u) / 64u;',
                        f'let width = (total + {width - 1}u) / {width}u;')


def static_culling(source, helper):
    # Append just the Player Stage 4 constants. The first word reuses the
    # original tail padding so other modules retain the common prefix.
    source = replace_once(source, '// Matches C++ CullingConstants (284 bytes rounded to 288).',
                          '// Player static MAX depth variant (304 bytes).')
    source = replace_once(source, '    clip_guard_y: f32,', '''    clip_guard_y: f32,
    static_hzb_levels: u32,
    static_hzb_jitter: vec2<f32>,
    static_hzb_size: vec2<u32>,''')
    anchor = '                }\n                cluster_world_center = world_center_4.xyz;'
    # Keep the side-plane test's force-pass and verified-sphere guards. The
    # CPU marks only qualified static rows. Keep all large prepass seeds.
    return replace_once(source, anchor, '''                    if (uniforms.static_hzb_levels != 0u && inst.meta1.y == 1u && r <= 2.0 &&
                        static_occluded(clip, rows, r, error, dw)) {
                        continue;
                    }
''' + anchor) + '\n' + helper


def dag_culling(source, traversal):
    # Stage 0 clears the visibility rows. The BVH walk publishes meshlet and
    # draw IDs into those rows, then expansion and stable scatter consume them.
    source = replace_once(source, 'cluster_refs: array<ClusterRef>;', 'dag: array<vec4<u32>>;')
    source = replace_once(source, """        var lod_level: u32 = 0u;
        if (!force_pass_all) {
            lod_level = load_instance_vis(instance_id).lod_level;
        }""", """        // Stage 3 is disabled. Word 3 carries a draw ID for DAG rows.
        var draw_id = 0xffffffffu;""")
    source = replace_once(source, '                                  lod_level, uniforms.frame_index,',
                          '                                  draw_id, uniforms.frame_index,')
    source = replace_once(source, '            if (meshlet_idx < uniforms.total_meshlet_count) {', """            if (batch && inst.meta1.y == 2u) {
                meshlet_idx = cluster_visibility[cluster_map_idx * 12u + 1u];
                if (meshlet_idx >= uniforms.total_meshlet_count) { continue; }
                draw_id = cluster_visibility[cluster_map_idx * 12u + 3u];
            }
            if (meshlet_idx < uniforms.total_meshlet_count) {""")
    source = replace_once(source, 'inst.meta1.y == 1u && r <= 2.0 &&',
                          '((inst.meta1.y == 1u && r <= 2.0) || inst.meta1.y == 2u) &&')
    source = replace_once(source, '            let global_id = uniforms.global_cluster_base + id;',
                          """            let draw_id = cluster_visibility[i * 12u + 3u];
            let global_id = select(draw_id, uniforms.global_cluster_base + id, draw_id == 0xffffffffu);""")
    # Private DAG headers carry both a fitted sphere and box, sharing a
    # center. Intersect their support bounds before the perspective divide.
    # A radius cube for ordinary headers leaves their sphere unchanged.
    source = replace_once(source, 'let dw = r * length(rows[3].xyz) + error.w;', """let half_box = select(vec3<f32>(r), m.cone0.xyz, inst.meta1.y == 2u);
                    let dw = min(r * length(rows[3].xyz), dot(half_box, abs(rows[3].xyz))) + error.w;""")
    source = replace_once(source, 'let dxy = r * vec2<f32>(length(rows[0].xyz), length(rows[1].xyz)) + error.xy;',
                          """let dxy = min(r * vec2<f32>(length(rows[0].xyz), length(rows[1].xyz)),
                                  vec2<f32>(dot(half_box, abs(rows[0].xyz)), dot(half_box, abs(rows[1].xyz)))) + error.xy;""")
    source = replace_once(source, 'static_occluded(clip, rows, r, error, dw)',
                          'static_occluded(clip, rows, r, error, dw, half_box)')
    source = replace_once(source, 'error: vec4<f32>, dw: f32) -> bool {',
                          'error: vec4<f32>, dw: f32, half_box: vec3<f32>) -> bool {')
    source = replace_once(source, 'let support = radius * vec3<f32>(', 'let sphere_support = radius * vec3<f32>(')
    source = replace_once(source, 'let delta = (support + rounding.xyz', """let support = min(sphere_support, vec3<f32>(
        dot(half_box, abs(rows[0].xyz - ndc.x * rw)),
        dot(half_box, abs(rows[1].xyz - ndc.y * rw)),
        dot(half_box, abs(rows[2].xyz - ndc.z * rw))));
    let delta = (support + rounding.xyz""")
    return source + '\n' + traversal


def ordered_vertex(source):
    # A plain ID (including an entire batch that fell back to 384) is segment 0.
    source = replace_once(source, '@builtin(vertex_index) vertex_id: u32,',
                          '@builtin(vertex_index) segment_vertex: u32,')
    return replace_once(source, 'let global_cluster_id = compact_cluster_ids[instance_id];',
                        '''let encoded = compact_cluster_ids[instance_id];
    let global_cluster_id = encoded & 0x00ffffffu;
    let vertex_id = segment_vertex + (encoded >> 24u) * 63u;''')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('destination', type=Path)
    parser.add_argument('--naga', default='naga')
    parser.add_argument('--glslang', default='glslangValidator')
    args = parser.parse_args()
    out = args.destination
    for folder in ('Nanite', 'Forward', 'Lumen'):
        (out / folder).mkdir(parents=True, exist_ok=True)
    build_vulkan_multilight(out / 'Forward/DeferredMultiLightArray.frag.spv', args.naga)
    build_surface_transport(out / 'Lumen', args.glslang)
    equirect = ROOT / 'Engine/Graphics/Dawn/shaders/IBL_EquirectangularToCube.wgsl'
    subprocess.run([args.naga, equirect, out / 'IBL_EquirectangularToCube.spv'], check=True)
    wgsl = out / 'Nanite/GPUDrivenDrawWorld.frag.wgsl'
    base = player_fragment()
    wgsl.write_text(base, encoding='utf-8')
    surface = out / 'Nanite/GPUDrivenDrawWorldSurface.frag.wgsl'
    surface.write_text(surface_fragment(base), encoding='utf-8')
    shaded = out / 'Nanite/GPUDrivenDrawWorldShaded.frag.wgsl'
    shaded_surface = out / 'Nanite/GPUDrivenDrawWorldSurfaceShaded.frag.wgsl'
    ordered = out / 'Nanite/GPUDrivenDrawWorldOrdered63.vert.wgsl'
    normal_view = shaded_fragment(base)
    ordered.write_text(ordered_vertex(normal_view), encoding='utf-8')
    shaded.write_text(normal_view, encoding='utf-8')
    surface_view = surface_fragment(normal_view)
    shaded_surface.write_text(surface_view, encoding='utf-8')
    # Emit separate modules so the normal Player bundle remains byte-identical.
    for is_surface, label, full, shaded_src in (
            (False, 'World', base, normal_view),
            (True, 'WorldSurface', surface.read_text(encoding='utf-8'), surface_view)):
        for suffix, src in (('', full), ('Shaded', shaded_src), ('Opaque', opaque_fragment(shaded_src, is_surface))):
            variant = out / 'Nanite' / f'GPUDrivenDraw{label}{suffix}Mips.frag.wgsl'
            variant.write_text(world_albedo_mips(src, is_surface), encoding='utf-8')
            subprocess.run([args.naga, variant, variant.with_suffix('.spv')], check=True)
    nanite = ROOT / 'Engine/Graphics/Dawn/shaders/Nanite'
    culling = (nanite / 'GPUCullingPipeline.wgsl').read_text(encoding='utf-8')
    cull64 = player_culling(culling, 64)
    cull256 = player_culling(culling, 256)
    occlusion = (nanite / 'StaticOcclusion.wgsl').read_text(encoding='utf-8')
    traversal = (nanite / 'StaticDag.wgsl').read_text(encoding='utf-8')
    shadow = (nanite / 'ShadowDepth.wgsl').read_text(encoding='utf-8')
    segments = ordered_shadow(shadow)
    for name, source in (('GPUDrivenDrawWorldOpaque.frag', opaque_fragment(normal_view, False)),
                         ('GPUDrivenDrawWorldSurfaceOpaque.frag', opaque_fragment(surface_view, True)),
                         ('GPUCullingPipeline64', cull64),
                         ('GPUCullingPipeline256', cull256),
                         ('GPUCullingPipelineHZB64', static_culling(cull64, occlusion)),
                         ('GPUCullingPipelineHZB256', static_culling(cull256, occlusion)),
                         ('GPUCullingPipelineDag64', dag_culling(static_culling(cull64, occlusion), traversal)),
                         ('GPUCullingPipelineDag256', dag_culling(static_culling(cull256, occlusion), traversal)),
                         ('ShadowDepthMasked', masked_shadow(shadow)),
                         ('ShadowDepthOrdered63', segments),
                         ('ShadowDepthMaskedOrdered63', masked_shadow(segments))):
        variant = out / 'Nanite' / (name + '.wgsl')
        variant.write_text(source, encoding='utf-8')
        subprocess.run([args.naga, variant, variant.with_suffix('.spv')], check=True)
    subprocess.run([args.glslang, '--quiet', '-V', VK / 'ShadowMerge.comp', '-o', out / 'ShadowMerge.spv'], check=True)
    build_masked_visibility(out / 'Nanite', args.glslang)
    card = VK / 'Nanite/CardCapture.frag'
    subprocess.run([args.glslang, '--quiet', '-V', '-DPRIMAL_SURFACE_MATERIAL=1', card, '-o',
                    out / 'Nanite/CardCapture_surface.frag.spv'], check=True)
    for source, name in ((wgsl, 'GPUDrivenDrawWorld.frag.spv'),
                         (surface, 'GPUDrivenDrawWorldSurface.frag.spv'),
                         (shaded, 'GPUDrivenDrawWorldShaded.frag.spv'),
                         (ordered, 'GPUDrivenDrawWorldOrdered63.vert.spv'),
                         (shaded_surface, 'GPUDrivenDrawWorldSurfaceShaded.frag.spv'),
                         (VK / 'Nanite/EditorTextureCopy.wgsl', 'EditorTextureCopy.spv'),
                         (nanite / 'StaticOccluderDepth.wgsl', 'StaticOccluderDepth.spv'),
                         (nanite / 'StaticOccluderMax.wgsl', 'StaticOccluderMax.spv'),
                         (nanite / 'ShadowCulling.wgsl', 'ShadowCulling.spv'),
                         (nanite / 'ShadowDepth.wgsl', 'ShadowDepth.spv'),
                         (nanite / 'ShadowBlit.wgsl', 'ShadowBlit.spv'),
                         (nanite / 'GlobalSDFVoxelization.wgsl', 'GlobalSDFVoxelization.spv')):
        subprocess.run([args.naga, source, out / 'Nanite' / name], check=True)
    for name, entry in (('SSGITrace', 'ssgi_trace'), ('SSGIFilter', 'ssgi_filter'),
                        ('SSGITemporal', 'ssgi_temporal'),
                        ('ScreenProbeTraceFinalize', 'screen_probe_trace_finalize'),
                        ('SSRTrace', 'ssr_trace'), ('SSRComposite', 'ssr_composite'),
                        ('SSAOFilter', 'ssao_filter'),
                        ('SurfaceCachePageClear', 'surface_cache_page_clear'),
                        ('DDGIUpdateIrradiance', 'ddgi_update_irradiance'),
                        ('DDGIUpdateDepth', 'ddgi_update_depth'), ('DDGIGIGather', 'ddgi_gi_gather'),
                        ('DDGITraceSDF', 'ddgi_trace_sdf'), ('DDGITraceFinalize', 'ddgi_trace_finalize'),
                        ('TAA', 'taa_main')):
        subprocess.run([args.glslang, '--quiet', '-V', '--source-entrypoint', 'main', '-e', entry,
                        '-D' + entry + '=main', VK / 'Lumen' / (name + '.comp'),
                        '-o', out / 'Lumen' / (name + '.comp.spv')], check=True)
    subprocess.run([args.glslang, '--quiet', '-V', '--source-entrypoint', 'main', '-e', 'ddgi_gi_gather',
                    '-Dddgi_gi_gather=main', '-DDDGI_SDF_BORROWED_SUPPORT', VK / 'Lumen/DDGIGIGather.comp',
                    '-o', out / 'Lumen/DDGIGIGather_sdf.comp.spv'], check=True)
    reconstruct = VK / 'Lumen/WorldBounceReconstruct.comp'
    subprocess.run([args.glslang, '--quiet', '-V', reconstruct, '-o', out / 'Lumen/WorldBounceReconstruct.comp.spv'], check=True)
    bounce = VK / 'Lumen/WorldBounceReference.comp'
    subprocess.run([args.glslang, '--quiet', '-V', bounce, '-o', out / 'Lumen/WorldBounceReference.comp.spv'], check=True)
    for suffix, define in (('world', 'PRIMAL_WORLD_LIGHTS'), ('world_atlas', 'PRIMAL_WORLD_SHADOW_ATLAS'),
                           ('world_shadowmap', 'PRIMAL_WORLD_SHADOW_ATLAS')):
        for folder, name, stage in (('Forward', 'DeferredLighting', 'frag'), ('Lumen', 'SurfaceCacheLightEval', 'comp')):
            source = VK / folder / f'{name}.{stage}'
            command = [args.glslang, '--quiet', '-V', '-D' + define]
            if suffix == 'world_shadowmap':
                command += ['-DPRIMAL_WORLD_SHADOW_MAP']
            if stage == 'comp':
                command += ['--source-entrypoint', 'main', '-e', 'surface_cache_light_eval', '-Dsurface_cache_light_eval=main']
            subprocess.run(command + [source, '-o', out / folder / f'{name}_{suffix}.{stage}.spv'], check=True)
    screen = VK / 'Forward/DeferredLighting.frag'
    subprocess.run([args.glslang, '--quiet', '-V', '-DPRIMAL_WORLD_LIGHTS',
                    '-DPRIMAL_WORLD_RECEIVER_CACHE', screen, '-o',
                    out / 'Forward/DeferredLighting_world_screen.frag.spv'], check=True)
    for suffix, diagnostic in (('screen', []), ('screen_audit', ['-DPRIMAL_WORLD_SCREEN_AUDIT'])):
        subprocess.run([args.glslang, '--quiet', '-V', '-DPRIMAL_WORLD_SHADOW_ATLAS',
                        '-DPRIMAL_WORLD_SCREEN_CACHE', *diagnostic, screen, '-o',
                        out / 'Forward' / f'DeferredLighting_world_atlas_{suffix}.frag.spv'], check=True)


if __name__ == '__main__':
    main()

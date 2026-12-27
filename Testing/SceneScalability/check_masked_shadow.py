"""Check sun depth and the lit wall behind an alpha-cut panel."""
import argparse
import json
from pathlib import Path
from struct import pack_into, unpack_from

from check_dispatch_limit import entity
from check_draw_capture import require
from check_material_layers import texture
from check_material_normals import quad
from check_meshlet_identity import SIZE, render
from check_player_window import fixture_env, rgba
from report import raw_bytes


def check(player, backend, root, texture_mask=False):
    root.mkdir(parents=True)
    scene = '# primal-runtime-scene v2\n' + entity('camera', '0 0 -5', 'camera 0 52 0.1 80 1')
    scene += entity('sun', '0 0 -4', 'light 0 8 1 1 1 10 0 0 1 v2_rad_half 1 1')
    for name, x, opacity in [('solid', -1.25, 1), ('cut', 1.25, 0)]:
        mesh = bytearray(quad(1))
        binding = f'mesh "{name}.mesh"'
        if texture_mask:
            del mesh[-52:]  # No SMAT. Test the two sides of the 0.5 cutoff.
            texture(root / f'{name}.texture', (255, 255, 255), flags=0x102, alpha=127 + opacity)
            binding += f'\ntex_material 0 0 "{name}.texture"'
        else:
            pack_into('<ffI', mesh, -28, opacity, .5, 3)
        (root / f'{name}.mesh').write_bytes(mesh)
        scene += entity(name, f'{x} 0 0', binding)
    wall = quad(1)
    (root / 'wall.mesh').write_bytes(wall[:-52] if texture_mask else wall)
    scene += entity('wall', '0 0 1.5', 'scl 4 2.6 1\nmesh "wall.mesh"')
    (root / 'panels.primalrun').write_text(scene)
    world = root / 'panels.primalworld'
    world.write_text('# primal-runtime-world v1\nproject mask\nentry test\nscene test "panels.primalrun"\n')
    draw = root / 'draw'
    env = fixture_env(False)
    if texture_mask:
        env['PRIMAL_WORLD_TEXTURE_MASKS'] = '1'
    # Read only the center of each cascade. Light-space X runs opposite screen X.
    extents = (12, 30, 90, 270)
    rois = [f'WorldSunDepth/Cascade{i}@896,896,256,256' for i in range(len(extents))]
    env.update(PRIMAL_LIGHT_SHADOW_PAGES='1', PRIMAL_RENDER_SCALE='1',
               LUMEN_COMPARE_DIR=str(draw), LUMEN_COMPARE_FRAMES='1',
               LUMEN_COMPARE_PASSES='WorldSunDepth', LUMEN_COMPARE_TEXTURE_ROIS=';'.join(rois))
    render(player, backend, world, root, env)
    frame = draw / 'frame-1'
    meta = json.loads((frame / 'capture.json').read_text())
    require(meta['complete'] and meta['completion_checked'], 'Incomplete sun depth capture')
    depths = []
    for i, extent in enumerate(extents):
        r, = [v for v in meta['resources'] if v['name'] == f'Cascade{i}']
        data = raw_bytes(draw, frame / r['file'])
        dx = round(1.25 * 1024 / extent)
        depths.append([unpack_from('<f', data, 4 * (128 * 256 + x))[0] for x in (128-dx, 128, 128+dx)])

    # The transparent panel should expose the same illuminated wall as the gap.
    pixels = rgba(root / 'final/frame_0000.png', SIZE)
    solid, gap, cut = [unpack_from('3B', pixels, 4 * (SIZE[0] * 96 + x)) for x in (80, 128, 166)]
    result = dict(cut_gap_solid_depths=depths, solid=solid, gap=gap, cut=cut)
    (root / 'mask.json').write_text(json.dumps(result, indent=2))
    require(all(0 < panel < wall < 1 and abs(hole - wall) < 1e-5 for hole, wall, panel in depths),
            f'Unexpected masked sun depths: {depths}')
    require(min(gap) > 0 and min(solid) > max(gap) and max(abs(a-b) for a, b in zip(gap, cut)) <= 3,
            f'Unexpected receiver colours: {result}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend', choices=('metal', 'vulkan', 'd3d12'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--texture-mask', action='store_true', help='Use explicitly clipped RGBA8 textures without SMAT')
    args = parser.parse_args()
    check(args.player.resolve(), args.backend, args.output.resolve(), args.texture_mask)

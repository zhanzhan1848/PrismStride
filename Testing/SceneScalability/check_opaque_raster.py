"""Check Vulkan Player coverage specialization against real GBuffer depth."""
import argparse
import json
from pathlib import Path
from struct import pack_into, unpack_from

from check_dispatch_limit import entity
from check_draw_capture import require
from check_material_layers import texture
from check_material_normals import quad
from check_meshlet_identity import SIZE, render
from check_player_window import fixture_env
from report import capture, raw_bytes


def check(player, root, case):
    root.mkdir(parents=True)
    scene = '# primal-runtime-scene v2\n' + entity('camera', '0 0 -5', 'camera 0 52 0.1 80 1')
    scene += entity('sun', '0 0 -4', 'light 0 8 1 1 1 10 0 0 1 v2_rad_half 1 1')
    surface = case in ('surface', 'masked', 'alpha-surface')
    for name, x, alpha in [('left', -1.25, 128), ('right', 1.25, 127)]:
        mesh = bytearray(quad(1))
        if not surface:
            del mesh[-52:]  # No SMAT
        if case == 'masked' and name == 'right':
            pack_into('<ffI', mesh, -28, 0, .5, 3)
        (root / f'{name}.mesh').write_bytes(mesh)
        binding = f'mesh "{name}.mesh"'
        if case != 'masked':
            # Only the last panel requests alpha clipping. A nonzero alpha
            # channel on an untagged material must not disable the fast path.
            flags = 0x102 if case.startswith('alpha') and name == 'right' else 2
            texture(root / f'{name}.texture', (255, 255, 255), flags=flags, alpha=alpha)
            binding += f'\ntex_material 0 0 "{name}.texture"'
        scene += entity(name, f'{x} 0 0', binding)
    (root / 'wall.mesh').write_bytes(quad(1)[:-52])
    scene += entity('wall', '0 0 1.5', 'scl 4 2.6 1\nmesh "wall.mesh"')
    (root / 'test.primalrun').write_text(scene)
    world = root / 'test.primalworld'
    world.write_text('# primal-runtime-world v1\nproject coverage\nentry test\nscene test "test.primalrun"\n')
    draw = root / 'draw'
    env = fixture_env(False)
    env.update(PRIMAL_RENDER_SCALE='1', PRIMAL_NANITE_RASTER_STATS='1',
               PRIMAL_WORLD_TEXTURE_MASKS='0' if case == 'alpha' else '1',
               LUMEN_COMPARE_DIR=str(draw), LUMEN_COMPARE_FRAMES='1', LUMEN_COMPARE_PASSES='GI.GBuffer')
    text = render(player, 'vulkan', world, root, env)
    frame = draw / 'frame-1'
    meta = json.loads((frame / 'capture.json').read_text())
    require(meta['complete'] and meta['completion_checked'], 'Incomplete GBuffer capture')
    capture.archive(argparse.Namespace(output=draw, clean=True))
    depth, = [r for r in meta['resources'] if r['name'] == 'depth']
    require(depth['format'] == 78 and depth['bpp'] == 4, 'Expected D32')
    data = raw_bytes(draw, frame / depth['file'])
    w, h = depth['width'], depth['height']
    left, gap, right = [unpack_from('<f', data, 4 * ((h // 2) * w + x * w // SIZE[0]))[0]
                        for x in (80, 128, 166)]
    opaque = case in ('plain', 'surface')
    masked = case in ('masked', 'alpha-texture')
    clip = case in ('alpha', 'alpha-surface')
    expected = (f'shaded=true opaque={opaque} surface={surface or masked} '
                f'masked={masked} alpha_clip={clip}').lower()
    require(expected in text, f'Unexpected coverage path, expected {expected}, see {root}/player.log')
    require(0 < left < gap < 1 and abs(right - (left if opaque else gap)) < 1e-5,
            f'Incorrect depth in {case}: {left}, {gap}, {right}')
    print(case, left, gap, right)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    for mode in ('plain', 'surface', 'masked', 'alpha', 'alpha-surface', 'alpha-texture'):
        check(args.player.resolve(), args.output.resolve() / mode, mode)

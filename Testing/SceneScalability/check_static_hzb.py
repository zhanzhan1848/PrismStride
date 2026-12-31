"""Check Vulkan static occlusion across batches, including holes in masked coverage."""
import argparse
import json
from pathlib import Path
from struct import pack, pack_into, unpack_from
import subprocess

from check_dispatch_limit import entity, tile
from check_draw_capture import require
from check_material_layers import texture
from check_material_normals import quad
from check_meshlet_identity import render
from check_player_window import fixture_env
from report import capture, raw_bytes


def cook_marker(cooker, root):
    # quad() has a named scene header followed by one complete submesh and
    # an optional SMAT trailer. The offline tool consumes the single-LOD
    # container. Use exactly the same submesh bytes for both marker owners.
    root.mkdir(parents=True)
    body = quad(1)[36:-52]
    marker = root / 'marker.mesh'
    marker.write_bytes(pack('<IfII', 1, 0., 1, len(body)) + body)
    full = root / 'full'
    subprocess.run([cooker, full, marker], check=True, timeout=30)
    sidecar, = full.glob('*.pdag')
    data = sidecar.read_bytes()
    require(unpack_from('<4s6I', data) == (b'PDG1', 1, 6, 1, 1, 1, 1),
            'Expected a single MSHL, BVH root, group and ordered leaf')
    (root / 'missing').mkdir()
    (root / 'corrupt').mkdir()
    (root / 'corrupt' / sidecar.name).write_bytes(data[:-1])
    return marker


def fixture(root, case, marker=None):
    root.mkdir(parents=True)
    (root / 'grid.mesh').write_bytes(tile())
    (root / 'marker.mesh').write_bytes(marker.read_bytes() if marker else quad(1)[:-52])
    # The culler verifies radii in mesh-local coordinates. Scale the cooked
    # vertices of the blocker, not its world transform.
    panel = bytearray(quad(1))
    for i in range(6):
        offset = 36 + 36 + i * 12  # scene mesh header, then LOD header
        x, y = unpack_from('<2f', panel, offset)
        pack_into('<2f', panel, offset, 2 * x, 2 * y)
    pack_into('<f', panel, panel.index(b'MSHL') + 64, 2.56)
    binding = 'mesh "panel.mesh"'
    if case == 'masked':
        pack_into('<ffI', panel, -28, 0, .5, 3)
    elif case in ('alpha', 'alpha-texture'):
        del panel[-52:]
        texture(root / 'panel.texture', (255, 255, 255), flags=0x102, alpha=127)
        binding += '\ntex_material 0 0 "panel.texture"'
    (root / 'panel.mesh').write_bytes(panel)
    scene = '# primal-runtime-scene v2\n'
    scene += entity('camera', '0 0 -5', 'camera 0 52 0.1 80 1')
    scene += entity('sun', '0 0 -4', 'light 0 8 1 1 1 10 0 0 1 v2_rad_half 1 1')
    # 271 * 369 hidden clusters put the blocker last in batch 0. Both
    # markers are in batch 1. Only the middle one can be occluded.
    scene += ''.join(entity(f'grid{i}', '0 0 -8', 'mesh "grid.mesh"') for i in range(271))
    scene += entity('panel', '0 0 0', binding)
    scene += entity('behind', '0 0 2', 'scl .25 .25 .25\nmesh "marker.mesh"')
    scene += entity('beside', '2.6 0 0', 'scl .25 .25 .25\nmesh "marker.mesh"')
    (root / 'test.primalrun').write_text(scene)
    world = root / 'test.primalworld'
    world.write_text('# primal-runtime-world v1\nproject hzb\nentry test\nscene test "test.primalrun"\n')
    return world


def check(player, world, case, enabled, dag=None):
    mode = 'on' if enabled else 'off'
    root = world.parent / (f'dag-{dag}-{mode}' if dag else mode)
    root.mkdir()
    draw = root / 'draw'
    env = fixture_env(False)
    env.update(PRIMAL_SHADER_ROOT=str(player.parent), PRIMAL_BATCH_VISIBILITY='1', PRIMAL_BATCH_FRUSTUM='1',
               PRIMAL_NANITE_STATIC_HZB=str(int(enabled)), PRIMAL_NANITE_RASTER_STATS='1',
               PRIMAL_WORLD_TEXTURE_MASKS='0' if case == 'alpha' else '1', PRIMAL_RENDER_SCALE='1',
               LUMEN_COMPARE_DIR=str(draw), LUMEN_COMPARE_FRAMES='1', LUMEN_COMPARE_PASSES='Culling.Order,GI.GBuffer')
    env.pop('PRIMAL_NANITE_DAG_DIR', None)
    if dag:
        env.update(PRIMAL_NANITE_DAG_DIR=str(world.parent.parent / 'dag' / dag),
                   PRIMAL_NANITE_DAG_PIXEL_ERROR='0')
    text = render(player, 'vulkan', world, root, env)
    frame = draw / 'frame-1'
    meta = json.loads((frame / 'capture.json').read_text())
    require(meta['complete'] and meta['completion_checked'], 'Incomplete GPU capture')
    capture.archive(argparse.Namespace(output=draw, clean=True))
    # Geometry preload is independent of material coverage. Masked and
    # alpha-clipped batches must retain the original IDs and skip traversal.
    walked = dag == 'full' and case == 'opaque'
    require(('[DagWalk] slot=' in text) == walked, f'Unexpected DAG traversal, see {root}/player.log')
    if walked:
        require('[StaticDag] owners=2 leaves=2 clusters=2 groups=2 ' in text and
                ' tasks=2 batches=2 ' in text, f'Incomplete marker hierarchy, see {root}/player.log')
    elif dag in ('missing', 'corrupt'):
        require('[StaticDag] owners=' not in text, f'Unexpected sidecar accepted in {root}')
    active = enabled and case == 'opaque'
    require(('[StaticHZB] slot=' in text) == active and (not active or ' seeds=1 segments=1 ' in text),
            f'Unexpected static HZB path, see {root}/player.log')
    expected = dict(opaque='opaque=true surface=true masked=false alpha_clip=false',
                    masked='opaque=false surface=true masked=true alpha_clip=false',
                    alpha='opaque=false surface=false masked=false alpha_clip=true')
    coverage = 'masked' if case == 'alpha-texture' else case
    require('shaded=true ' + expected[coverage] in text, f'Incorrect coverage path, see {root}/player.log')
    order = {r['name']: raw_bytes(draw, frame / r['file']) for r in meta['resources'] if r['pass'] == 'Culling.Order'}
    # The original map has 100002 entries. The two DAG owners append one
    # draw record each. Culling must remove only the hidden owner, even
    # though both instances use identical source geometry in another batch.
    first = 100002 if walked else 100000
    for i, ids in enumerate(((99999,), (first + 1,) if active else (first, first + 1))):
        args = unpack_from('<4I', order[f'draw-{i}'])
        words = unpack_from(f'<{len(ids)}I', order[f'ids-{i}'])
        require(args == (63, len(ids), 0, 0) and words == ids, f'Incorrect draw {i}: {args}, {words} in {root}')
    depth, = [r for r in meta['resources'] if r['name'] == 'depth' and r['pass'] == 'GI.GBuffer']
    require((depth['format'], depth['bpp']) == (78, 4), 'Expected D32')
    data = raw_bytes(draw, frame / depth['file'])
    w, h = depth['width'], depth['height']
    center, = unpack_from('<f', data, 4 * (h // 2 * w + w // 2))
    require(0 < center < 1, f'Missing center geometry in {root}')
    print(case, root.name, 'culled', int(active), 'center', center)
    return data, center


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dag-cooker', type=Path, metavar='STATIC_CLUSTER_DAG',
                        help='Also test a cooked marker, masked coverage and missing or invalid DAG files')
    args = parser.parse_args()
    depths = {}
    marker = cook_marker(args.dag_cooker.resolve(), args.output.resolve() / 'dag') if args.dag_cooker else None
    for case in ('opaque', 'masked', 'alpha', 'alpha-texture'):
        world = fixture(args.output.resolve() / case, case, marker)
        baseline = check(args.player.resolve(), world, case, False)
        require(check(args.player.resolve(), world, case, True) == baseline, f'HZB changed {case} depth')
        if marker:
            variants = [('full', True)]
            if case == 'opaque':
                variants.extend([('full', False), ('missing', True), ('corrupt', True)])
            for dag, enabled in variants:
                require(check(args.player.resolve(), world, case, enabled, dag) == baseline,
                        f'DAG changed {case} depth ({dag}, HZB={enabled})')
        depths[case] = baseline[1]
    require(depths['opaque'] < depths['masked'] == depths['alpha'] == depths['alpha-texture'], 'Cutouts should reveal the rear marker')

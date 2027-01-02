"""Check Vulkan MAX-HZB across batches and complementary DAG draws through cutouts."""
import subprocess
import argparse
import json
import shutil
from pathlib import Path
from struct import pack_into, unpack_from

from check_dispatch_limit import entity, tile
from check_draw_capture import require, commands
from check_material_layers import texture
from check_material_normals import quad
from check_meshlet_identity import render
from check_player_window import fixture_env
from report import capture, raw_bytes


def fixture(root, case, cooker=None, *, skinned=False):
    root.mkdir(parents=True)
    (root / 'grid.mesh').write_bytes(tile())
    (root / 'marker.mesh').write_bytes(quad(1)[:-52])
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
    if cooker:
        # Add a resident DAG to the same 100k+ leaf scene. The complete
        # visible cut must fit one draw even across the A2 capacity limit.
        scene += ''.join(entity(f'grid{i}', '0 0 -8', 'mesh "grid.mesh"') for i in range(271))
        obj = root / 'witness.obj'
        obj.write_text('o witness\nv -1 -1 0\nv -1 1 0\nv 1 1 0\nv 1 -1 0\n'
                       'vn 0 0 -1\nf 1//1 2//1 3//1\nf 1//1 3//1 4//1\n')
        subprocess.run([cooker, '--pipeline', obj, root / 'witness.mesh', '--no-lod', '--cluster-dag'],
                       check=True, capture_output=True)
        scene += entity('witness', '-2.6 0 0', 'scl .25 .25 .25\nmesh "witness.mesh"')
    else:
        scene += ''.join(entity(f'grid{i}', '0 0 -8', 'mesh "grid.mesh"') for i in range(271))
    scene += entity('panel', '0 0 0', binding)
    scene += entity('behind', '0 0 2', 'scl .25 .25 .25\nmesh "marker.mesh"')
    scene += entity('beside', '2.6 0 0', 'scl .25 .25 .25\nmesh "marker.mesh"')
    if skinned:
        # Keep the pose fixed so depth history is valid. The character and
        # the static marker occupy the same occluded region in batch 1.
        assets = Path(__file__).resolve().parents[1] / 'CharacterAnimation/fixtures'
        for name in ('bar.mesh', 'bar.skel', 'bar.anims'):
            shutil.copyfile(assets / name, root / name)
        scene += entity('animated', '0 0 2', 'scl .15 .15 .15\nmesh "bar.mesh"\n'
                        'animation "bar.skel" "bar.anims" 0 0 1')
    (root / 'test.primalrun').write_text(scene)
    world = root / 'test.primalworld'
    world.write_text('# primal-runtime-world v1\nproject hzb\nentry test\nscene test "test.primalrun"\n')
    return world


def check(player, world, case, enabled, dag=False, *, skinned=False):
    root = world.parent / ('on' if enabled else 'off')
    root.mkdir()
    draw = root / 'draw'
    env = fixture_env(False)
    env.update(TAA_OFF='1', PRIMAL_P0_STATS='1', PRIMAL_SHADER_ROOT=str(player.parent), PRIMAL_BATCH_VISIBILITY='1', PRIMAL_BATCH_FRUSTUM='1',
               PRIMAL_OCCLUSION=str(int(enabled)), PRIMAL_NANITE_RASTER_STATS='1',
               PRIMAL_WORLD_TEXTURE_MASKS='0' if case == 'alpha' else '1', PRIMAL_RENDER_SCALE='1',
               LUMEN_COMPARE_DIR=str(draw), LUMEN_COMPARE_FRAMES='2', LUMEN_COMPARE_PASSES='Culling.Order,GI.GBuffer')
    text = render(player, 'vulkan', world, root, env, 2)
    frame = draw / 'frame-2'
    meta = json.loads((frame / 'capture.json').read_text())
    require(meta['complete'] and meta['completion_checked'], 'Incomplete GPU capture')
    capture.archive(argparse.Namespace(output=draw, clean=True))
    marker = 'cluster MAX-HZB active' if dag else 'Stage 5 MAX-HZB active'
    if dag:
        require('NaniteCulling NaniteSceneRender HZBBuild NaniteHzbPass2Cull NaniteHzbPass2Draw '
                'HZBBuildPass2 GlobalSDF_Voxelization' in text, f'Incomplete camera prefix in {root}')
        require('ClusterDAG 4-way BVH GPU traversal ready' in text and
                text.count('[NaniteRaster] frame=1 ') == (2 if enabled else 1), f'Missing DAG draw in {root}')
    require((marker in text) == enabled,
            f'Unexpected MAX-HZB path, see {root}/player.log')
    expected = dict(opaque='opaque=true surface=true masked=false alpha_clip=false',
                    masked='opaque=false surface=true masked=true alpha_clip=false',
                    alpha='opaque=false surface=false masked=false alpha_clip=true')
    coverage = 'masked' if case == 'alpha-texture' else case
    require('shaded=true ' + expected[coverage] in text, f'Incorrect coverage path, see {root}/player.log')
    order = {r['name']: raw_bytes(draw, frame / r['file']) for r in meta['resources'] if r['pass'] == 'Culling.Order'}
    if dag:
        active = 4 - sum(n for _, n, _, _ in commands(order['draw']))
        require(active == int(enabled and case == 'opaque'), 'Unexpected DAG pass 1 membership')
    else:
        active = sum(n for _, n, _, _ in commands(order['draw-1'])) == 1 + int(skinned)
        require(active == (enabled and case == 'opaque'), 'Lost visible geometry through a cutout')
        second = (100001,) if active else (100000, 100001)
        if skinned:
            second += (100002,)
        for i, ids in enumerate(((99999,), second)):
            args = commands(order[f'draw-{i}'])
            lookup = {(271, 369): 99999, (272, 370): 100000, (273, 370): 100001, (274, 371): 100002}
            words = tuple(lookup[unpack_from('<II', order[f'ids-{i}'], j * 8)] for j in range(len(ids)))
            require(sum(n for _, n, _, _ in args) == len(ids) and words == ids, f'Incorrect draw {i}: {args}, {words} in {root}')
    depth, = [r for r in meta['resources'] if r['name'] == 'depth' and r['pass'] == 'GI.GBuffer']
    require((depth['format'], depth['bpp']) == (78, 4), 'Expected D32')
    data = raw_bytes(draw, frame / depth['file'])
    w, h = depth['width'], depth['height']
    center, = unpack_from('<f', data, 4 * (h // 2 * w + w // 2))
    require(0 < center < 1, f'Missing center geometry in {root}')
    print('dag' if dag else 'skinned' if skinned else 'batch', case, root.name, 'culled', int(active), 'center', center)
    return data, center


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    depths = {}
    for case in ('opaque', 'masked', 'alpha', 'alpha-texture'):
        world = fixture(args.output.resolve() / case, case)
        baseline = check(args.player.resolve(), world, case, False)
        require(check(args.player.resolve(), world, case, True) == baseline, f'HZB changed {case} depth')
        depths[case] = baseline[1]
        world = fixture(args.output.resolve() / ('dag-' + case), case, args.player.resolve().parent / 'ContentToolsCLI')
        reference = check(args.player.resolve(), world, case, False, dag=True)
        require(check(args.player.resolve(), world, case, True, dag=True) == reference,
                f'Two-pass MAX-HZB changed {case} depth')
    require(depths['opaque'] < depths['masked'] == depths['alpha'] == depths['alpha-texture'], 'Cutouts should reveal the rear marker')
    world = fixture(args.output.resolve() / 'skinned', 'opaque', skinned=True)
    baseline = check(args.player.resolve(), world, 'opaque', False, skinned=True)
    require(check(args.player.resolve(), world, 'opaque', True, skinned=True) == baseline,
            'MAX-HZB changed depth in the mixed skinned batch')

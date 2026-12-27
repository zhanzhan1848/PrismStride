"""Compare a local shadow page and four sun cascades across a dispatch boundary."""
import argparse
import hashlib
import json
from pathlib import Path
from struct import unpack_from
import subprocess

from check_dispatch_limit import entity, tile
from check_player_window import fixture_env, rgba
from report import capture


def run(player, api, out, grouped, blocked):
    # Only the packing changes between the reference and the split draw.
    # The wall is cluster 0. The off-camera box is the sole cluster of the
    # last main batch, between the spot light and the center of the wall.
    out.mkdir(parents=True)
    (out / 'tile.mesh').write_bytes(tile(group=20 if grouped else 1))
    scene = '# primal-runtime-scene v2\n'
    scene += entity('camera', '0 0 -5', 'camera 0 52 0.1 80 1')
    scene += entity('spot', '-3.6 0 -4.5', 'light 2 250 1 .1 .05 12 .65 .85 1 v2_rad_half 1 1')
    scene += entity('sun', '0 0 -2', 'light 0 1 .1 .2 1 10 0 0 1 v2_rad_half 1 1')
    scene += entity('wall', '0 0 1.5', 'scl 8 5 .2\nbuiltin box')
    scene += ''.join(entity(f'grid{i}', f'{(i%17-8)*.5} {(i//17-8)*.5} -8', 'mesh "tile.mesh"')
                     for i in range(271))
    scene += entity('block', '-2.7 0 -3' if blocked else '-9 0 -3', 'scl .35 .5 .2\nbuiltin box')
    (out / 'page.primalrun').write_text(scene)
    world = out / 'page.primalworld'
    world.write_text('# primal-runtime-world v1\nproject limit\nentry test\nscene test "page.primalrun"\n')
    env = fixture_env(True)
    env.update(PRIMAL_BATCH_VISIBILITY='0' if grouped else '1', PRIMAL_RENDER_SCALE='1',
               PRIMAL_WORLD_LIGHTS='1', PRIMAL_LIGHT_SHADOW_PAGES='1', PRIMAL_VK_SUN_INTERVALS='0',
               PRIMAL_VK_WORLD_SKY_SAMPLES='0', LUMEN_COMPARE_DIR=str(out / 'draw'), LUMEN_COMPARE_FRAMES='1',
               LUMEN_COMPARE_PASSES='WorldLightShadowRaster,SurfaceCache.WorldLights,WorldSunDepth,DeferredLighting')
    log = out / 'player.log'
    with log.open('wb') as stream:
        subprocess.run([player, '--backend', api, '--world', world, '--world-gi', '--debug', '--offscreen',
                        '--fixed', '--width', '256', '--height', '192', '--dryrun', '1', '--save-dir', out / 'slots',
                        '--record', out / 'final', '--record-frames', '1'], env=env, check=True,
                       stdout=stream, stderr=subprocess.STDOUT, timeout=100)
    text = log.read_text(errors='replace')
    if (f'pages=1 caster_clusters={5151 if grouped else 100001} ' not in text or
            f'draws_per_page={1 if grouped else 11}\n' not in text or 'VUID-' in text or 'MTLCommandBufferError' in text):
        raise ValueError(f'Unexpected page draw or GPU error, see {log}')
    frame = out / 'draw/frame-1'
    meta = json.loads((frame / 'capture.json').read_text())
    if not (meta['completion_checked'] and meta['complete'] and meta['engine_frame'] == 0):
        raise ValueError(f'Incomplete first frame in {out}')
    resources = {(i['pass'], i['name']): i['file'] for i in meta['resources']}

    def read(stage, name):
        return (frame / resources[stage, name]).read_bytes()

    lights = read('SurfaceCache.WorldLights', 'table')
    view = read('SurfaceCache.WorldLights', 'local_shadow_views')
    sun = read('SurfaceCache.WorldLights', 'sun_cascades')
    spot_id, sun_id = (unpack_from('<I', lights, 16 + i * 112 + 64)[0] for i in range(2))
    if (unpack_from('<4I', lights) != (2, 2, 1, 1) or unpack_from('<4I', view, 64) != (0, spot_id, 0, 2)
            or unpack_from('<4I', sun) != (1, sun_id, 4, 0x43534D31)):
        raise ValueError(f'Expected one spot page and four owned sun cascades in {out}')

    # Reproduce the page's 3x3 depth test at the biased wall center.
    atlas = read('WorldLightShadowRaster', 'WorldLightShadowAtlas')
    vp = unpack_from('<16f', view)
    z = 1.4 - unpack_from('<f', lights, 16 + 13*4)[0]
    x, y, depth, w = (vp[8+i]*z + vp[12+i] for i in range(4))
    u, v = int(128*(1+x/w)), int(128*(1-y/w))
    farthest = max(unpack_from('<f', atlas, 4*((v+j)*1024 + u+i))[0] for j in range(-1, 2) for i in range(-1, 2))
    if (depth/w > farthest + 1e-6) != blocked:
        raise ValueError(f'Incorrect spot occlusion at ({u}, {v}) in {out}')
    pixels = rgba(out / 'final/frame_0000.png', (256, 192))
    hashes = [hashlib.sha256(read('WorldSunDepth', f'Cascade{i}')).hexdigest() for i in range(4)]
    hashes += [hashlib.sha256(data).hexdigest() for data in (atlas, read('DeferredLighting', 'DeferredOutput'), pixels)]
    return hashes, pixels[4*(96*256 + 128)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend', choices=('metal', 'vulkan'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    reference = run(args.player, args.backend, root / 'reference', True, True)
    split = run(args.player, args.backend, root / 'split', False, True)
    opened = run(args.player, args.backend, root / 'open', False, False)
    if split != reference or opened[1] <= split[1]:
        raise ValueError(f'Expected identical split shadows and a brighter unblocked wall in {root}')
    print(args.backend, 'all five depth maps, deferred lighting and final frame match, center red', split[1], '->', opened[1])
    capture.archive(argparse.Namespace(output=root, clean=True))

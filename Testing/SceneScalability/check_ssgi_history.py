"""Compare SSGI against the current spatial filter on startup, motion and a camera cut."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from check_dispatch_limit import entity
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'DynamicGI'))
from player_world_lights import rgba


def inspect(root):
    rows = []
    for frame in range(4):
        directory = root / 'draw' / f'frame-{frame + 1}'
        capture = json.loads((directory / 'capture.json').read_text())
        taa = json.loads((directory / 'taa-inputs.json').read_text())
        if not (capture['complete'] and capture['completion_checked'] and
                capture['engine_frame'] == taa['engine_frame'] == frame and
                taa['history_valid'] == frame % 2):
            raise ValueError(f'Unexpected frame or camera history in {directory}')
        resources = {r['name']: r for r in capture['resources'] if r['pass'] == 'LumenSSGI'}

        def pixels(name):
            r = resources[name]
            data = (directory / r['file']).read_bytes()
            if not (r['status'] == 'captured' and r['format'] == 55 and
                    (r['width'], r['height']) == (taa['width'], taa['height']) and
                    len(data) == r['width'] * r['height'] * 8):
                raise ValueError(f'Expected a complete RGBA16F {name} in {directory}')
            # The lamp is red. Hit distance alone is not evidence of indirect light.
            values = memoryview(data).cast('H')
            if not any(v & 0x7fff for v in values[::4]) or any(v & 0x7c00 == 0x7c00 for v in values):
                raise ValueError(f'Empty or non-finite {name} in {directory}')
            return memoryview(data).cast('Q')

        spatial = pixels('LumenSSGI_Filter')
        temporal = pixels(f'LumenSSGI_Temporal_{frame % 3}')
        changed = sum(a != b for a, b in zip(spatial, temporal))
        red_changed = any((a ^ b) & 0x7fff for a, b in zip(spatial, temporal))
        final = rgba(root / 'final' / f'frame_{frame:04d}.png', (256, 192))
        peak = [max(final[c::4]) for c in range(3)]
        rows.append(dict(frame=frame, history=taa['history_valid'], changed_pixels=changed,
                         red_changed=red_changed, peak_rgb=peak))
    (root / 'ssgi.json').write_text(json.dumps(rows, indent=2))
    if any((not row['red_changed']) if row['history'] else row['changed_pixels'] for row in rows):
        raise ValueError(f'Expected exact spatial output on startup and cut, blending on motion: {rows}')
    # A cleared environment must not add a white sky as the probes warm up.
    if any(r < 128 or max(g, b) > 16 for r, g, b in (row['peak_rgb'] for row in rows)):
        raise ValueError(f'Expected red illumination from the only lamp: {rows}')
    return rows


def check(player, backend, root):
    root.mkdir(parents=True)
    scene = root / 'input.primalrun'
    text = '# primal-runtime-scene v2\n'
    text += entity('camera', '0 0 -5', 'camera 0 52 0.1 80 1')
    text += entity('lamp', '0 0 -2.5', 'light 1 1000 1 0 0 8 0 0 1 v2_rad_half 0 1')
    for i in range(8):
        text += entity(f'box{i}', f'{i % 4 * 2 - 3} {i // 4 * 2 - 1} 0', 'builtin box')
    text += 'seqmeta 60 4\nseqpos "camera"\n'
    for frame, x in enumerate((0, 0.04, 1.65, 1.69)):
        text += f'seqposkey {frame} {x} 0 -5 0 0 0 1 1 1 1\n'
    scene.write_text(text, encoding='utf-8')
    env = dict(os.environ, SSGI_FORCE='1', PRIMAL_RENDER_SCALE='1', PRIMAL_TONE_ADAPT='0',
               PRIMAL_TONE_EV='0', LUMEN_COMPARE_DIR=str(root / 'draw'),
               LUMEN_COMPARE_FRAMES='1,2,3,4', LUMEN_COMPARE_PASSES='LumenSSGI,TAAPass.Inputs')
    env.setdefault('PRIMAL_SHADER_ROOT', str(Path(__file__).resolve().parents[2]))
    with (root / 'player.log').open('wb') as log:
        subprocess.run([player, '--backend', backend, '--scene', scene, '--world-gi', '--debug',
                        '--offscreen', '--fixed', '--dryrun', '4', '--width', '256', '--height', '192',
                        '--record', root / 'final', '--record-frames', '4'],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
    text = (root / 'player.log').read_text(errors='replace')
    if (f'active RHI backend={backend}' not in text or '[Vulkan validation] ERROR:' in text
            or len(list((root / 'final').glob('frame_*.png'))) != 4):
        raise ValueError(f'Invalid Player run, see {root / "player.log"}')
    print(backend, inspect(root))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend', choices=('metal', 'vulkan'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    check(args.player, args.backend, args.output)

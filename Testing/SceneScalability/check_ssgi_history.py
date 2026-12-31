"""Compare SSGI against the current spatial filter on startup, motion and a camera cut."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from check_dispatch_limit import entity
from report import capture
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'DynamicGI'))
from player_world_lights import rgba


def inspect(root, width=256):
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
        final = rgba(root / 'final' / f'frame_{frame:04d}.png', (width, 192))
        peak = [max(final[c::4]) for c in range(3)]
        rows.append(dict(frame=frame, history=taa['history_valid'], changed_pixels=changed,
                         red_changed=red_changed, peak_rgb=peak,
                         spatial_sha=hashlib.sha256(spatial).hexdigest(),
                         temporal_sha=hashlib.sha256(temporal).hexdigest()))
    (root / 'ssgi.json').write_text(json.dumps(rows, indent=2))
    if any((not row['red_changed']) if row['history'] else row['changed_pixels'] for row in rows):
        raise ValueError(f'Expected exact spatial output on startup and cut, blending on motion: {rows}')
    # A cleared environment must not add a white sky as the probes warm up.
    if any(r < 128 or max(g, b) > 16 for r, g, b in (row['peak_rgb'] for row in rows)):
        raise ValueError(f'Expected red illumination from the only lamp: {rows}')
    return rows


def check(player, backend, root, *, width=256, grid=None):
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
    if grid:
        # The offscreen Player preset supersamples at 2x. Exercise the odd
        # column in the actual filter target, verified below at initialization.
        env['PRIMAL_RENDER_SCALE'] = '0.5'
    if grid == 'default':
        env.pop('PRIMAL_SSGI_FILTER_GRID', None)
    elif grid == 'legacy':
        env['PRIMAL_SSGI_FILTER_GRID'] = '0'
    with (root / 'player.log').open('wb') as log:
        subprocess.run([player, '--backend', backend, '--scene', scene, '--world-gi', '--debug',
                        '--offscreen', '--fixed', '--dryrun', '4', '--width', str(width), '--height', '192',
                        '--record', root / 'final', '--record-frames', '4'],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
    text = (root / 'player.log').read_text(errors='replace')
    if (f'active RHI backend={backend}' not in text or '[Vulkan validation] ERROR:' in text
            or len(list((root / 'final').glob('frame_*.png'))) != 4):
        raise ValueError(f'Invalid Player run, see {root / "player.log"}')
    rows = inspect(root, width)
    if grid:
        capture.archive(argparse.Namespace(output=root / 'draw', clean=True))
        group_width = 16 if grid == 'default' else 8
        groups = (width + group_width - 1) // group_width
        if not any(f'[LumenSSGI] Initialized ({width}x192,' in line and
                   line.endswith(f'filter_groups_x={groups}') for line in text.splitlines()):
            raise ValueError(f'Expected {groups} filter groups across {width} pixels in {root}')
    print(backend, rows)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend', choices=('metal', 'vulkan'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--check-filter-grid', action='store_true',
                        help='Compare Vulkan 16x8 and legacy filter dispatch at width 257')
    args = parser.parse_args()
    if args.check_filter_grid:
        if args.backend != 'vulkan':
            parser.error('--check-filter-grid requires Vulkan')
        # Only the first column in the final 16-wide group is in bounds.
        def run(grid):
            return check(args.player, args.backend, args.output / grid, width=257, grid=grid)
        if run('legacy') != run('default'):
            raise ValueError('SSGI history or filter output changed with the Vulkan dispatch grid')
    else:
        check(args.player, args.backend, args.output)

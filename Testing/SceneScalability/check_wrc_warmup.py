"""Check the first valid world radiance cache update in an unlit scene."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from check_dispatch_limit import entity
from check_player_window import rgba


def check(player, backend, root):
    root.mkdir(parents=True)
    scene = root / 'dark.primalrun'
    scene.write_text('# primal-runtime-scene v2\n' +
                     entity('camera', '0 0 -5', 'camera 0 52 0.1 80 1') +
                     entity('receiver', '0 0 0', 'builtin box'), encoding='utf-8')
    env = dict(os.environ, PRIMAL_SC_WARMUP_FRAMES='2', PRIMAL_RENDER_SCALE='.5',
               PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0', LUMEN_COMPARE_PASSES='WRC.Update',
               LUMEN_COMPARE_FRAMES='2,3', LUMEN_COMPARE_DIR=str(root / 'draw'))
    with (root / 'player.log').open('wb') as log:
        subprocess.run([player, '--backend', backend, '--world-gi', '--scene', scene, '--offscreen',
                        '--fixed', '--debug', '--dryrun', '4', '--width', '256', '--height', '192',
                        '--record', root / 'final'], stdout=log, stderr=subprocess.STDOUT,
                       check=True, env=env, timeout=90)
    log = (root / 'player.log').read_text(errors='replace')
    if (f'active RHI backend={backend}' not in log or '[Vulkan validation] ERROR:' in log
            or re.search(r'\[D3D12:validation\].*severity=(ERROR|CORRUPTION)', log)):
        raise ValueError(f'Invalid backend run in {root}')
    for frame in (1, 2):
        path = root / 'draw' / f'frame-{frame + 1}'
        data = json.loads((path / 'capture.json').read_text())
        if not (data['complete'] and data['completion_checked'] and data['engine_frame'] == frame):
            raise ValueError(f'Incomplete WRC update in {path}')
        buffers = {r['name']: (path / r['file']).read_bytes() for r in data['resources']
                   if r['pass'] == 'WRC.Update' and r['status'] == 'captured'}
        for prefix in ('', 'Far'):
            constants = buffers[prefix + 'constants']
            count, updates = struct.unpack_from('<I4xI', constants, 36)
            timing = struct.unpack_from('<II', constants, 56)
            meta = buffers[prefix + 'metadata']
            states = [state & 3 for state, in struct.iter_unpack('<8xI4x', meta)]
            valid = states.count(1)
            filled = valid + states.count(2)
            if (timing != (frame, 2) or len(states) != count or 3 in states
                    or filled != (updates if frame >= 2 else 0) or bool(valid) != (frame >= 2)):
                raise ValueError(f'{prefix} WRC frame {frame}, timing {timing}, valid {valid}/{count}, '
                                 f'filled {filled} of {updates} updates')
            print(backend, prefix or 'Near', frame, valid, count)
    # The next frame can consume the new cache. Valid black must remain black.
    pixels = rgba(root / 'final' / 'frame_0003.png', (256, 192))
    if any(any(pixels[c::4]) for c in range(3)):
        raise ValueError('Unexpected light from an unlit scene')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend', choices=('vulkan', 'd3d12'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    check(args.player, args.backend, args.output)

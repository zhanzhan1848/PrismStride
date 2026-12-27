"""Compare fixed and observation-only Nanite pool runs over 600 completed frames."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'DynamicGI'))
from player_world_lights import rgba


def run(player, world, backend, root, observe):
    root.mkdir(parents=True)
    env = dict(os.environ, PRIMAL_P1_PLAYER='1', PRIMAL_TONE_ADAPT='0',
               PRIMAL_TONE_EV='0', PRIMAL_RENDER_SCALE='.5')
    for key in ('PRIMAL_P8C', 'PRIMAL_P8C_OBSERVE', 'PRIMAL_P1_NANITE', 'PRIMAL_P1_SC'):
        env.pop(key, None)
    if backend == 'vulkan':
        env['PRIMAL_VK_MEM_BUDGET_DIAG'] = '1'
    if observe:
        env['PRIMAL_P8C_OBSERVE'] = '1'
    # The third capture occurs on frame 599. A three-image cap would exit early.
    with (root / 'player.log').open('wb') as log:
        subprocess.run([player, '--backend', backend, '--world', world, '--world-gi', '--debug',
                        '--offscreen', '--fixed', '--width', '256', '--height', '192', '--dryrun', '600',
                        '--record', root / 'final', '--record-every', '299', '--clock-trace', root / 'clock.csv',
                        '--save-dir', root / 'slots'], env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=900)
    text = (root / 'player.log').read_text(errors='replace')
    if (f'active RHI backend={backend}' not in text or '[Vulkan validation] ERROR:' in text
            or '[P8C]' in text or not re.search(
                r'\[P1Player\] event=before_shutdown .*frame=600 submitted=600 .*completed=600 failed=0\b', text)):
        raise ValueError(f'Expected a clean fixed-policy run in {root}')
    rows = [dict(re.findall(r'(\w+)=([\w-]+)', line))
            for line in text.splitlines() if '[P8CObserve]' in line]
    if len(rows) != (600 if observe else 0):
        raise ValueError(f'Unexpected observation count in {root}: {len(rows)}')
    return rows


def check(player, world, backend, output):
    fixed, observation = output / 'fixed', output / 'observe'
    run(player, world, backend, fixed, False)
    rows = run(player, world, backend, observation, True)
    for ticket, row in enumerate(rows, 1):
        sample = ticket - (ticket - 1) % 30
        known = row['source'] == 'vulkan'
        if (int(row['completed']) != ticket or int(row['sampled']) != sample or int(row['returned'])
                or row['source'] not in ('unknown', 'vulkan') or known != (int(row['budget']) > 0)
                or (known and (backend != 'vulkan' or int(row['heap']) < 0))
                or ((not known or not int(row['block'])) and int(row['candidate']))
                or any(row[key] != rows[0][key] for key in ('live', 'generation'))):
            raise ValueError(f'Invalid pressure observation at ticket {ticket}: {row}')
    frames = {}
    for i, ticket in enumerate((1, 300, 599)):
        path = Path('final') / f'frame_{i:04d}.png'
        pixels = rgba(fixed / path, (256, 192))
        if pixels == pixels[:4] * (256 * 192) or pixels != rgba(observation / path, (256, 192)):
            raise ValueError(f'Uniform or mismatched image at ticket {ticket}')
        frames[ticket] = hashlib.sha256(pixels).hexdigest()
    result = dict(backend=backend, completed=len(rows), samples=len({row['sampled'] for row in rows}),
                  sources=sorted({row['source'] for row in rows}), generation=int(rows[0]['generation']),
                  peak_candidate_bytes=max(int(row['candidate']) for row in rows),
                  returned_bytes=0, rgba_sha256=frames)
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('world', type=Path)
    parser.add_argument('backend', choices=('metal', 'vulkan'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    check(args.player, args.world, args.backend, args.output)

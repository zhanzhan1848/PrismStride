"""Compare fixed, observation-only and optional Vulkan pressure runs over 600 completed frames."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'DynamicGI'))
from player_world_lights import rgba


def run(player, world, backend, root, mode, page_draw):
    root.mkdir(parents=True)
    env = dict(os.environ, PRIMAL_P1_PLAYER='1', PRIMAL_TONE_ADAPT='0',
               PRIMAL_TONE_EV='0', PRIMAL_RENDER_SCALE='.5')
    for key in ('PRIMAL_P8C', 'PRIMAL_P8C_OBSERVE', 'PRIMAL_P1_NANITE', 'PRIMAL_P1_SC',
                'PRIMAL_P1_PAGE_DRAW', 'PRIMAL_P8C_TEST_CEILING'):
        env.pop(key, None)
    if backend == 'vulkan':
        env['PRIMAL_VK_MEM_BUDGET_DIAG'] = '1'
    if page_draw:
        env['PRIMAL_P1_PAGE_DRAW'] = '1'
    if mode == 'observe':
        env['PRIMAL_P8C_OBSERVE'] = '1'
    elif mode == 'pulse':
        env.update(PRIMAL_P8C='1', PRIMAL_P8C_TEST_CEILING='1')
    # Loaded captures include the first draw after the probe restores the pool.
    stride = '149' if page_draw else '299'
    with (root / 'player.log').open('wb') as log:
        subprocess.run([player, '--backend', backend, '--world', world, '--world-gi', '--debug',
                        '--offscreen', '--fixed', '--width', '256', '--height', '192', '--dryrun', '600',
                        '--record', root / 'final', '--record-every', stride, '--clock-trace', root / 'clock.csv',
                        '--save-dir', root / 'slots'], env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=900)
    text = (root / 'player.log').read_text(errors='replace')
    if (f'active RHI backend={backend}' not in text or '[Vulkan validation] ERROR:' in text
            or ('[P8C]' in text) != (mode == 'pulse') or ('[P8CObserve]' in text) != (mode == 'observe')
            or not re.search(
                r'\[P1Player\] event=before_shutdown .*frame=600 submitted=600 .*completed=600 failed=0\b', text)):
        raise ValueError(f'Expected a clean {mode} run in {root}')
    rows = [dict(re.findall(r'(\w+)=([\w-]+)', line))
            for line in text.splitlines() if '[P8CObserve]' in line or '[P8C]' in line]
    if len(rows) != (0 if mode == 'fixed' else 600):
        raise ValueError(f'Unexpected observation count in {root}: {len(rows)}')
    return rows


def check_pulse(root, rows):
    # Test ceiling starts on ticket 17. The final unknown interval ends at 147.
    release, restore = 16 + 120, 147 + 300
    changes = [(i, row['action']) for i, row in enumerate(rows, 1)
               if row['action'] not in ('hold', 'no_budget')]
    if changes != [(release, 'released'), (restore, 'restore')]:
        raise ValueError(f'Unexpected pool transitions: {changes}')
    freed = rows[release - 1]
    returned = int(freed['returned'])
    if (not returned or int(freed['last']) != release or int(freed['heap']) < 0
            or returned != int(freed['block']) or returned != int(freed['before']) - int(freed['after'])):
        raise ValueError(f'Expected a completed draw and one dedicated heap block: {freed}')
    refresh = (restore + 29) // 30 * 30 + 1
    for row in rows[restore:refresh - 1]:
        if row['action'] != 'no_budget' or int(row['heap']) != -1 or int(row['block']) or int(row['budget']):
            raise ValueError(f'Reused stale backing after recovery: {row}')
    if not int(rows[refresh - 1]['native']) or int(rows[refresh - 1]['heap']) < 0:
        raise ValueError('Missing heap sample for the new pool')
    draws = fallback = 0
    for ticket, row in enumerate(rows, 1):
        bypass = release < ticket <= restore
        submitted = int(row['draws']) - draws
        if (int(row['completed']) != ticket or int(row['sampled']) != ticket - (ticket - 1) % 30
                or int(row['live']) != (ticket < release or ticket >= restore)
                or int(row['generation']) != int(rows[0]['generation']) + (ticket >= restore)
                or (ticket != release and int(row['returned']))
                or int(row['fallback']) != fallback + bypass
                or (submitted != 0 if bypass else submitted <= 0)):
            raise ValueError(f'Invalid pressure step {ticket}: {row}')
        draws, fallback = int(row['draws']), int(row['fallback'])
    # The clock measures frame starts. Include the entire first restored draw.
    with (root / 'clock.csv').open() as stream:
        times = {int(r['render_frame']): int(r['elapsed_ns']) for r in csv.DictReader(stream)}
    elapsed = times[restore + 1] + times[restore + 2]
    if int(rows[restore]['uploads']) <= int(rows[restore - 1]['uploads']) or not 0 < elapsed <= 500_000_000:
        raise ValueError('Missing or late first restored upload')
    return dict(returned_bytes=returned, recovery_upper_ns=elapsed, fallback=fallback, draws=draws)


def check(player, world, backend, output, page_draw=False, pulse=False):
    page_draw = page_draw or pulse
    fixed, observation = output / 'fixed', output / 'observe'
    run(player, world, backend, fixed, 'fixed', page_draw)
    rows = run(player, world, backend, observation, 'observe', page_draw)
    draws = 0
    for ticket, row in enumerate(rows, 1):
        sample = ticket - (ticket - 1) % 30
        known = row['source'] == 'vulkan'
        if (int(row['completed']) != ticket or int(row['sampled']) != sample or int(row['returned'])
                or row['source'] not in ('unknown', 'vulkan') or known != (int(row['budget']) > 0)
                or (known and (backend != 'vulkan' or int(row['heap']) < 0))
                or ((not known or not int(row['block'])) and int(row['candidate']))
                or (page_draw and (not int(row['resident']) or not int(row['uploads'])
                    or int(row['draws']) <= draws or int(row['fallback'])))
                or any(row[key] != rows[0][key] for key in ('live', 'generation'))):
            raise ValueError(f'Invalid pressure observation at ticket {ticket}: {row}')
        draws = int(row['draws'])
    if pulse:
        active = output / 'pulse'
        recovery = check_pulse(active, run(player, world, backend, active, 'pulse', True))
    frames = {}
    for i, ticket in enumerate(range(1, 601, 149 if page_draw else 299)):
        path = Path('final') / f'frame_{i:04d}.png'
        pixels = rgba(fixed / path, (256, 192))
        if pixels == pixels[:4] * (256 * 192) or pixels != rgba(observation / path, (256, 192)):
            raise ValueError(f'Uniform or mismatched image at ticket {ticket}')
        if pulse and pixels != rgba(active / path, (256, 192)):
            raise ValueError(f'Pressure image mismatch at ticket {ticket}')
        frames[ticket] = hashlib.sha256(pixels).hexdigest()
    result = dict(backend=backend, completed=len(rows), samples=len({row['sampled'] for row in rows}),
                  sources=sorted({row['source'] for row in rows}), generation=int(rows[0]['generation']),
                  peak_candidate_bytes=max(int(row['candidate']) for row in rows),
                  returned_bytes=0, rgba_sha256=frames)
    if page_draw:
        result.update(draws=int(rows[-1]['draws']), uploads=int(rows[-1]['uploads']))
    if pulse:
        result['pulse'] = recovery
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('world', type=Path)
    parser.add_argument('backend', choices=('metal', 'vulkan'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--page-draw', action='store_true', help='Require real meshlet page submissions')
    parser.add_argument('--pulse', action='store_true', help='Also exercise the isolated Vulkan test ceiling with page draws')
    args = parser.parse_args()
    if args.pulse and args.backend != 'vulkan':
        parser.error('--pulse requires an isolated Vulkan build with PRIMAL_P8C_TEST_PROBE=ON')
    check(args.player, args.world, args.backend, args.output, args.page_draw, args.pulse)

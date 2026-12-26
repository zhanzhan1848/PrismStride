"""Check which world polled, ticked and rendered each fixed-step window submission."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess

WORLD = Path(__file__).resolve().parents[1] / 'WorldSession/project.primalworld'
# hall.lua and courtyard.lua switch at a step boundary, restoring the saved local clock.
SWITCHES = {4: ('courtyard', 0), 11: ('hall', 4), 13: ('courtyard', 7)}


def measure(output, backend):
    log = (output / 'player.log').read_text(errors='replace')
    if f'[player] active RHI backend={backend}' not in log:
        raise ValueError('Unexpected Player backend')
    events = [dict(re.findall(r'(\w+)=(\S+)', line.split('[Player.Stage]', 1)[1]))
              for line in log.splitlines() if '[Player.Stage]' in line]
    frames = [r for r in events if r['kind'] == 'frame']
    activations = [r for r in events if r['kind'] == 'world_active']
    with (output / 'clock.csv').open(newline='') as f:
        clock = list(csv.DictReader(f))
    if len(frames) != 15 or len(clock) != 15 or len(activations) != len(SWITCHES):
        raise ValueError('Incomplete Hall/Courtyard replay')

    gen, scene, local = 1, 'hall', 0
    result = []
    previous_end = 0
    for n, (row, tick) in enumerate(zip(frames, clock), 1):
        start, end = int(row['start_ns']), int(row['ns'])
        if not (0 < start < end and previous_end <= start):
            raise ValueError(f'Invalid frame times at {n}')
        previous_end = end
        if (int(row['frame']) != n or int(row['step']) != n or row['steps'] != row['scheduled'] or
                row['steps'] != '1' or int(row['poll_gen']) != gen or int(row['first_tick_gen']) != gen or
                int(tick['render_frame']) != n or int(tick['last_step']) != n or tick['step_count'] != '1' or
                tick['dropped_steps'] != '0' or tick['render_ok'] != row['render_ok'] or
                tick['blit_ok'] != row['blit_ok'] or row['render_ok'] != '1' or row['blit_ok'] != '1'):
            raise ValueError(f'Invalid poll, logic or submission at frame {n}')
        local += 1
        if n in SWITCHES:
            old_scene = scene
            scene, local = SWITCHES[n]
            active = activations[gen-1]
            gen += 1
            parts = [e for e in events if e.get('req') == active['req']]
            order = ['request_scene', 'request_dequeued', 'prepare', 'prepare_end', 'release',
                     'release_end', 'replace', 'inject', 'inject_end', 'world_active']
            if ([e['kind'] for e in parts] != order or any(e['ok'] != '1' for e in parts)
                    or any(e['scene'] != (old_scene if e['kind'].startswith('release') else scene)
                           for e in parts) or int(active['gen']) != gen):
                raise ValueError(f'Incomplete switch at frame {n}')
            times = {e['kind']: int(e['ns']) for e in parts}
            bounds = [start, *times.values(), end]
            phases = ('prepare', 'release', 'inject')
            if (bounds != sorted(bounds) or times['world_active'] == end or
                    any(times[k] == times[k+'_end'] for k in phases)):
                raise ValueError(f'Invalid switch timing at frame {n}')
            result.append(dict(first_submission=n,
                               request_to_active_ms=(times['world_active']-times['request_scene'])/1e6,
                               active_to_present_return_ms=(end-times['world_active'])/1e6,
                               **{k+'_ms': (times[k+'_end']-times[k])/1e6 for k in phases}))
        elif result and 'first_same_world_step' not in result[-1]:
            result[-1]['first_same_world_step'] = n
            # Dry runs also tick while unfocused. This does not certify keyboard input.
            result[-1]['window_not_suspended'] = row['active'] == '1'
        if (int(row['gen']) != gen or row['scene'] != scene or int(row['local_step']) != local
                or int(row['camera']) == 0xffffffff or row['pending_materials'] != '0'):
            raise ValueError(f'Wrong world or incomplete scene at frame {n}')
    return dict(backend=backend, measurement='fixed_step_submissions', switches=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True)
    with (out / 'player.log').open('wb') as log:
        subprocess.run([args.player, '--backend', args.backend, '--world', WORLD, '--save-dir', out / 'slots',
                        '--fixed', '--width', '320', '--height', '180', '--mode', '0', '--dryrun', '15',
                        '--clock-trace', out / 'clock.csv'], stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, PRIMAL_PLAYER_STAGE_TIMING='1'), check=True, timeout=90)
    summary = measure(out, args.backend)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == '__main__':
    main()

"""Optional macOS panel-world input replay. Keep timed and visual runs separate."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

from check_player_input import check as check_timing
from check_player_window import rgba

KEYS = ('13', '1', '0', '2')  # AppKit W, S, A, D
STRIDE = 6


def red_span(path):
    pixels = rgba(path, (1920, 1080))
    row = pixels[540 * 1920 * 4:541 * 1920 * 4]
    red = [x for x in range(1920) if row[4*x] > 120 and row[4*x] > 4 * max(row[4*x+1:4*x+3])]
    if not red or len(red) < .95 * (red[-1] - red[0] + 1):
        raise ValueError(f'Missing or fragmented red spot in {path}')
    return (red[0] + red[-1] + 1) / 2, red[-1] - red[0] + 1


def check_visual(directory, log):
    polls = re.findall(r'\[Player.InputPoll\] render_frame=(\d+) edge=(\d+) edges=1 ', log)
    if [int(edge) for _, edge in polls] != list(range(1, 9)):
        raise ValueError('Expected four separate movement presses and releases')
    frames = re.findall(r'\[Player.InputFrame\] render_frame=(\d+) .*? x=(\S+) y=\S+ z=(\S+) render_ok=1 blit_ok=1', log)
    if not frames or any(int(n) != i for i, (n, *_) in enumerate(frames, 1)):
        raise ValueError('Missing camera or submission record')
    # Frame i in the PNG sequence is submitted frame 1 + i * STRIDE.
    samples = []
    for i in range(0, len(frames), STRIDE):
        n, x, z = frames[i]
        path = directory / 'frames' / f'frame_{i // STRIDE:04d}.png'
        center, width = red_span(path)
        sample = dict(frame=int(n), path=str(path.relative_to(directory)), x=float(x), z=float(z),
                      center=center, width=width)
        if samples:
            prev = samples[-1]
            if ((center, width) == (prev['center'], prev['width']) and
                    math.hypot(sample['x'] - prev['x'], sample['z'] - prev['z']) > .02):
                raise ValueError(f'Camera moved but the spot did not at frame {n}')
        samples.append(sample)
        # Check every recorded pose, including motion between stops. A stale
        # picture can differ from its neighbour and still show the wrong pose.
        # The spot is at (-1.5, 1.5, 1.9), camera faces +Z, vfov=60°.
        depth = 1.9 - sample['z']
        expected_x = 960 + 540 * math.sqrt(3) * (-1.5 - sample['x']) / depth
        expected_width = samples[0]['width'] * (1.9 - samples[0]['z']) / depth
        if not (abs(center - expected_x) <= 6 and abs(width - expected_width) <= 12):
            raise ValueError(f'Spot does not match camera at {sample}, expected {expected_x=}, {expected_width=}')

    # Use the last settled sample between releases and the next press.
    stops = []
    edges = [int(n) for n, _ in polls]
    for start, end in zip([1] + edges[1::2], edges[::2] + [len(frames) + 1]):
        settled = [s for s in samples if start <= s['frame'] < end]
        if not settled:
            raise ValueError(f'No settled picture between frames {start} and {end}')
        stops.append(settled[-1])
    # W/S change spot size with depth. A/D shift its centre opposite the camera.
    motions = [('W', 'z', 1, 'width', 1), ('S', 'z', -1, 'width', -1),
               ('A', 'x', -1, 'center', 1), ('D', 'x', 1, 'center', -1)]
    for (key, axis, direction, feature, sign), prev, curr in zip(motions, stops, stops[1:]):
        if (curr[axis] - prev[axis]) * direction <= 0 or (curr[feature] - prev[feature]) * sign <= 12:
            raise ValueError(f'Wrong or missing {key} movement from {prev} to {curr}')
    return dict(stops=stops, samples=samples)


def run(args, visual):
    directory = args.output / ('visual' if visual else 'timing')
    directory.mkdir(parents=True)
    log = directory / 'player.log'
    env = dict(os.environ, PRIMAL_PLAYER_PRESENT_TIMING='1', PRIMAL_VK_PRESENT_TIMING='1',
               PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0', PRIMAL_RENDER_SCALE='.5',
               PRIMAL_GI_VIS_DIVISOR='4', PRIMAL_SC_RADIOSITY_STRIDE='4', PRIMAL_VK_WORLD_BOUNCE_REUSE='1',
               PRIMAL_VK_WORLD_BOUNCE_SAMPLES='256', PRIMAL_VK_WORLD_BOUNCE_SPACING='64', PRIMAL_VK_WORLD_SKY_SAMPLES='0')
    env.pop('LUMEN_COMPARE_DIR', None)  # The timed run must never read back diagnostic resources.
    command = [args.player, '--backend', args.backend, '--world-gi', '--world',
               args.rooms / 'panel-world/project.primalworld', '--fixed', '--width', '1920', '--height', '1080',
               '--logic-steps', '320' if visual else '470', '--clock-trace', directory / 'clock.csv']
    if args.render_hz:
        command += ['--render-hz', str(args.render_hz)]
    if visual:
        command += ['--record', directory / 'frames', '--record-every', str(STRIDE)]
    else:
        env['PRIMAL_PLAYER_STAGE_TIMING'] = '1'
    keys = KEYS if visual else KEYS * 2
    with log.open('wb') as stream:
        # Same macOS uptime clock as CACurrentMediaTime, unlike the logic trace.
        launch_ns = time.monotonic_ns()
        proc = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)

        def send(*action):
            # The helper verifies PID, executable and foreground app before keyDown.
            subprocess.run([args.input_helper, str(proc.pid), args.player, *action], check=True, timeout=6)

        assisted = False
        try:
            deadline = time.monotonic() + 60
            while proc.poll() is None and time.monotonic() < deadline:
                trace = log.read_bytes()
                if b'[Player.InputFrame]' in trace:
                    break
                # A background launch now pauses before the first simulation step.
                if not assisted and b'activity=awaiting_activation' in trace and b'activity=active' not in trace:
                    send('focus')
                    assisted = True
                time.sleep(.1)
            else:
                raise RuntimeError(f'No rendered frame, see {log}')
            time.sleep(.5)
            for key in keys:
                send('key', key, '.18')
                time.sleep(.38 if visual else .26)
            if proc.wait(timeout=40):
                raise RuntimeError(f'Player failed, see {log}')
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=16)

    text = log.read_text(errors='replace')
    if f'[player] active RHI backend={args.backend}' not in text or 'activity=suspended' in text:
        raise ValueError(f'Wrong backend or lost focus, see {log}')
    result = check_visual(directory, text) if visual else check_timing(directory, len(keys), launch_ns=launch_ns)
    result['render_hz'] = args.render_hz
    result['assisted_activation'] = assisted
    (directory / 'motion.json').write_text(json.dumps(result, indent=2))
    if not visual and result['first_control_displayed_frame'] is None:
        raise ValueError(f'No displayed frame with focus and a matching simulation step, see {log}')
    print(directory, result['stops'] if visual else result['p95_ms'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('player', 'rooms'):
        parser.add_argument(name, type=Path)
    parser.add_argument('backend', choices=('metal', 'vulkan'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--input-helper', type=Path, required=True)
    parser.add_argument('--render-hz', type=int, default=0, help='Player render cadence in Hz, 0 for uncapped')
    args = parser.parse_args()
    args.player, args.rooms, args.output = args.player.resolve(), args.rooms.resolve(), args.output.resolve()
    run(args, visual=False)
    run(args, visual=True)

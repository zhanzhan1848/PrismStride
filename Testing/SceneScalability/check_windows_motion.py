"""Verify Win32 Player movement and images. Targeted window messages, no latency verdict."""
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import re
import subprocess
import time

from check_player_motion import STRIDE, check_visual
from check_player_window import fixture_env

FRAMES = 120


def post_key(process, key, down):
    # No global input, foreground activation or mouse movement on the runner.
    user = ctypes.windll.user32
    user.FindWindowExW.restype = wintypes.HWND
    hwnd = None
    while hwnd := user.FindWindowExW(None, wintypes.HWND(hwnd), 'PrimalPlayerWindowHost', None):
        pid = wintypes.DWORD()
        window = wintypes.HWND(hwnd)
        user.GetWindowThreadProcessId(window, ctypes.byref(pid))
        if pid.value == process.pid and process.poll() is None:
            posted = ctypes.c_longlong()
            if not ctypes.windll.kernel32.QueryPerformanceCounter(ctypes.byref(posted)):
                raise ctypes.WinError()
            if not user.PostMessageW(window, 0x100 if down else 0x101, ord(key), 1 if down else 0xc0000001):
                raise ctypes.WinError()
            return posted.value
    raise RuntimeError('Missing owned Player window')


def replay(process, log, warmup=0):
    # FlyCameraControls uses elapsed time even in fixed-step mode. Release by
    # displacement and wait for a settled recorded frame before the next key.
    deadline = time.monotonic() + 120
    with log.open('rb') as stream:
        def pose():
            while process.poll() is None and time.monotonic() < deadline:
                line = stream.readline()
                if not line:
                    time.sleep(.005)
                    continue
                match = re.search(rb'\[Player.InputFrame\] render_frame=(\d+) .*? x=(\S+) y=\S+ z=(\S+) ', line)
                if match:
                    return int(match[1]), float(match[2]), float(match[3])
            raise RuntimeError(f'Motion replay did not finish, see {log}')

        posted = []
        frame, x, z = pose()
        while frame < warmup:
            frame, x, z = pose()
        for key in 'WSAD':
            settle = frame + STRIDE + 1
            while frame < settle:
                frame, x, z = pose()
            start = (x, z)
            posted.append(post_key(process, key, True))
            while max(abs(x - start[0]), abs(z - start[1])) < .48:
                frame, x, z = pose()
            posted.append(post_key(process, key, False))
        return posted


def verify(folder, backend):
    text = (folder / 'player.log').read_text(errors='replace')
    if f'active RHI backend={backend}' not in text:
        raise ValueError('Unexpected backend')
    frames = re.findall(r'\[Player.InputFrame\] render_frame=(\d+) logic_step=(\d+) ', text)
    if len(frames) != FRAMES or any(int(n) != i or n != step for i, (n, step) in enumerate(frames, 1)):
        raise ValueError('Missing or mismatched fixed-step frame')
    polls = re.findall(r'\[Player.InputPoll\] render_frame=(\d+) edge=(\d+) edges=1 ', text)
    logic = re.findall(r'\[Player.InputLogic\] render_frame=(\d+) edge=(\d+) .*? keys=(\d+) source=held', text)
    if [(n, edge) for n, edge, _ in logic] != polls or [int(k) for _, _, k in logic] != [1, 0, 4, 0, 2, 0, 8, 0]:
        raise ValueError('Expected separate W/S/A/D presses and releases consumed on their polled steps')
    result = check_visual(folder, text)
    result.update(backend=backend, source='Win32 window message replay', logic=logic, display_verified=False)
    (folder / 'motion.json').write_text(json.dumps(result, indent=2))
    print(backend, result['stops'])


def run(player, rooms, backend, folder):
    folder.mkdir(parents=True)
    env = fixture_env(False)
    env['PRIMAL_PLAYER_PRESENT_TIMING'] = '1'
    log = folder / 'player.log'
    command = [player, '--backend', backend, '--world-gi', '--world', rooms / 'panel-world/project.primalworld',
               '--fixed', '--width', '1920', '--height', '1080', '--dryrun', str(FRAMES),
               '--clock-trace', folder / 'clock.csv', '--record', folder / 'frames', '--record-every', str(STRIDE)]
    with log.open('wb') as stream, subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT) as p:
        try:
            replay(p, log)
            if p.wait(timeout=90):
                raise RuntimeError(f'Player failed, see {log}')
        finally:
            if p.poll() is None:
                p.terminate()
    verify(folder, backend)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('player', type=Path)
    cli.add_argument('rooms', type=Path)
    cli.add_argument('backend', choices=('vulkan', 'd3d12'))
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    run(args.player.resolve(), args.rooms.resolve(), args.backend, args.output.resolve())

"""Check Player window submission and the same frame's render target, separately from display timing."""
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


def check(player, rooms, backend, output):
    output.mkdir(parents=True)
    world = rooms / 'panel-world' / 'project.primalworld'
    env = dict(os.environ, PRIMAL_PRESENT_DIAG='1', PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0',
               PRIMAL_RENDER_SCALE='.5', PRIMAL_GI_VIS_DIVISOR='4', PRIMAL_SC_RADIOSITY_STRIDE='4',
               PRIMAL_VK_WORLD_BOUNCE_REUSE='1', PRIMAL_VK_WORLD_BOUNCE_SAMPLES='256',
               PRIMAL_VK_WORLD_BOUNCE_SPACING='64', PRIMAL_VK_WORLD_SKY_SAMPLES='0')
    backbuffer = output / 'backbuffer.png'
    if backend == 'd3d12':
        env.update(PRIMAL_PRESENT_CAPTURE_FRAME='40', PRIMAL_PRESENT_CAPTURE_PNG=str(backbuffer.resolve()))
    trace = output / 'clock.csv'
    log = output / 'player.log'
    # Match the room test at frames 1 and 40. Readback is excluded from timing runs.
    args = [player, '--backend', backend, '--world', world, '--world-gi', '--debug', '--fixed',
            '--width', '1920', '--height', '1080', '--dryrun', '40', '--clock-trace', trace,
            '--record', output / 'final', '--record-frames', '2', '--record-every', '39']
    with log.open('wb') as stream:
        subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True, timeout=160)
    text = log.read_text(errors='replace')
    if (f'[player] active RHI backend={backend}' not in text or '[Vulkan validation] ERROR:' in text
            or 'footprint exceeds destination buffer' in text or '[D3D12_RTPASS] color attachment SKIPPED' in text
            or re.search(r'\[D3D12:validation\].*severity=(ERROR|CORRUPTION)', text)):
        raise ValueError(f'Backend or validation failure in {log}')
    rows = list(csv.DictReader(trace.read_text().splitlines()))
    if len(rows) != 40 or any(int(r['render_frame']) != i or r['render_ok'] != '1' or r['blit_ok'] != '1'
                              for i, r in enumerate(rows, 1)):
        raise ValueError(f'Incomplete window replay in {trace}')
    if backend == 'metal':
        submitted = text.count('[blit_surface_and_present] presentDrawable + commit done')
    else:
        signal = ('[PlayerVulkanSurface] vkQueuePresentKHR' if backend == 'vulkan'
                  else '[PlayerD3D12Surface] DXGI Present')
        counts = re.findall(re.escape(signal) + r' successful=(\d+)', text)
        submitted = int(counts[-1]) if counts else 0
    if submitted != len(rows):
        raise ValueError(f'Expected {len(rows)} submissions, got {submitted} in {log}')

    image = output / 'final/frame_0001.png'
    pixels = rgba(image, (1920, 1080))
    center = 4 * (540 * 1920 + 960)
    red, green, blue = pixels[center:center + 3]
    if red < 120 or red <= 4 * max(green, blue):
        raise ValueError(f'Expected illuminated red panel at center of {image}')
    result = dict(backend=backend, submitted=submitted, target_rgb=[red, green, blue],
                  target_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                  world_sha256=hashlib.sha256(world.read_bytes()).hexdigest())
    if backend == 'd3d12':
        displayed = rgba(backbuffer, (1920, 1080))
        # FP16 to UNORM rounding can differ by one code. Check every RGB channel and the orientation.
        error = max(abs(a - b) for i, (a, b) in enumerate(zip(displayed, pixels)) if i % 4 != 3)
        if error > 1:
            raise ValueError(f'DXGI backbuffer differs from the render target by up to {error} levels')
        result.update(backbuffer_max_rgb_error=error, backbuffer_sha256=hashlib.sha256(backbuffer.read_bytes()).hexdigest())
    (output / 'submission.json').write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('rooms', type=Path)
    parser.add_argument('backend', choices=('vulkan', 'metal', 'd3d12'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    check(args.player.resolve(), args.rooms.resolve(), args.backend, args.output)

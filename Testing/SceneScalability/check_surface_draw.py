"""Trace two emissive submeshes from draw materials to the recorded offscreen frame."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import re
from struct import iter_unpack, pack_into, unpack_from
import subprocess

from check_dispatch_limit import entity
from check_draw_capture import decode, require
from check_player_window import fixture_env, rgba
from report import capture, raw_bytes


PANELS = ((8, 0, 0), (0, 0, 0), (0, 0, 8))


def patches(name, data, size, stride, fmt, expected, tolerance):
    """Check 3x3 interiors of the left panel, gap and right panel. Report their centers."""
    centers = []
    for x, target in zip((round(size * .38), size // 2, round(size * .62)), expected):
        for y in range(size // 2 - 1, size // 2 + 2):
            for i in range(x - 1, x + 2):
                value = unpack_from(fmt, data, (y * size + i) * stride)
                require(all(abs(a - b) <= tolerance for a, b in zip(value, target)),
                        f'{name} at {i},{y}: expected {target}, got {value}')
                if i == x and y == size // 2:
                    centers.append(value)
    return centers


def linear_errors(name, data, depth, size, panels):
    # Depth supplies coverage independently of emission. The panels lie on
    # opposite sides of the image and have no other light in this fixture.
    require(len(depth) == size * size, f'{name} and depth dimensions differ')
    errors = []
    counts = [0, 0]
    for i, rgb in enumerate(iter_unpack('<3e2x', data)):
        if depth[i] == 1:
            if any(rgb):
                raise ValueError(f'{name} outside the panels at {i % size},{i // size}: {rgb}')
            continue
        side = int(i % size >= size // 2)
        counts[side] += 1
        target = panels[side * 2]
        # Include leakage into the unlit channels, normalized by authored intensity.
        require(all(map(math.isfinite, rgb)), f'Nonfinite {name} at {i % size},{i // size}')
        errors.append(max(abs(a - b) for a, b in zip(rgb, target)) / max(target))
    require(min(counts) > 1000, f'Incomplete panel coverage for {name}: {counts}')
    errors.sort()
    p95, p99 = (errors[math.ceil(p * len(errors)) - 1] for p in (.95, .99))
    result = dict(covered=counts, p95=p95, p99=p99, maximum=errors[-1])
    require(p95 <= .01 and p99 <= .02 and errors[-1] <= .05, f'{name} linear error: {result}')
    return result


def check_buffers(frame, panels):
    resources = json.loads((frame / 'capture.json').read_text())['resources']
    result = {}
    # The gap is clear depth. Both panels face the camera and have no indirect contribution here.
    for stage, name, expected in [('GI.GBuffer', 'depth', ((.979896,), (1.,), (.979896,))),
                                  ('GI.GBuffer', 'emission', panels),
                                  ('DeferredLighting', 'DeferredOutput', panels),
                                  ('FusionIndirect', 'FusionIndirect', ((0, 0, 0),) * 3)]:
        matches = [r for r in resources if (r['pass'], r['name']) == (stage, name)]
        require(len(matches) == 1, f'Expected one {stage}/{name}, got {len(matches)}')
        r = matches[0]
        data = raw_bytes(frame.parent, frame / r['file'])
        depth = name == 'depth'
        fmt, stride = (78, 4) if depth else (55, 8)  # D32F / RGBA16F
        size = r['width']
        require(r['status'] == 'captured' and (r['format'], r['bpp']) == (fmt, stride)
                and r['height'] == size >= 256 and len(data) == r['bytes'] == size * size * stride,
                f'Invalid {stage}/{name} capture')
        result[name] = patches(name, data, size, stride, '<f' if depth else '<3e', expected,
                               .0005 if depth else .01)
        if depth:
            depths = memoryview(data).cast('f')
        elif name in ('emission', 'DeferredOutput'):
            result[name + '_relative_error'] = linear_errors(name, data, depths, size, panels)
    return result


def check_draw(draw, panels):
    report = {}
    decode(draw / 'frame-5', report, require_emission=True)
    rows = report['instances']
    require(sorted(report['visible_cluster_ids']) == [0, 1] and len(rows) == 2
            and all(r['visible'] == 1 and r['surface_flags'] & 1 for r in rows)
            and len({r['draw_material'] for r in rows}) == 2
            and [tuple(r['surface_emission']) for r in rows] == list(panels[::2]),
            f'Expected distinct red and blue panel draws, got {rows}')
    return report, check_buffers(draw / 'frame-5', panels)


def check(player, backend, root, levels):
    root.mkdir(parents=True)
    world = root / 'panel.primalworld'
    world.write_bytes(b'# primal-runtime-world v1\nproject panels\nentry test\nscene test "panel.primalrun"\n')
    scene = ('# primal-runtime-scene v2\nscene "Panel"\n'
             'env 0.05 0.05 0.05 1 0.7 0.75 0.8 10 200 0.01 0 0.2 0.4 0.8 0 2 1 0 0 0 0 0 0 0\n'
             + entity('camera', '0 0 -5', 'camera 0 60 0.1 1000 1')
             + entity('panel', '0 0 0', 'mesh "panel.mesh"'))
    (root / 'panel.primalrun').write_bytes(scene.encode())
    mesh = Path(__file__).with_name('fixtures') / 'panel.mesh.gz'
    cooked = bytearray(gzip.decompress(mesh.read_bytes()))
    panels = PANELS
    if levels:
        # SMAT v2 has three 36-byte rows. Only change the blue row's strength
        # in this copy, retaining the original 8/8 panel for legacy comparisons.
        require(unpack_from('<4sI', cooked, -8) == (b'SMAT', 124)
                and unpack_from('<2I', cooked, -124) == (2, 3), 'Unexpected panel SMAT')
        panels = (PANELS[0], PANELS[1], (0, 0, .25))
        pack_into('<f', cooked, -8 - 36 + 12, panels[2][2])
    (root / 'panel.mesh').write_bytes(cooked)
    draw = root / 'draw'
    env = fixture_env(False)
    env.pop('LUMEN_COMPARE_TEXTURE_ROIS', None)
    env.update(PRIMAL_RENDER_SCALE='1', LUMEN_COMPARE_DIR=str(draw), LUMEN_COMPARE_FRAMES='5',
               LUMEN_COMPARE_CULL_STAGES='1', LUMEN_COMPARE_PASSES=(
                   'Culling.AfterExpansion,Culling.AfterOcclusion,Culling.Result,GI.GBuffer,'
                   'DeferredLighting,FusionIndirect'))
    log = root / 'player.log'
    with log.open('wb') as stream:
        subprocess.run([player, '--backend', backend, '--debug', '--world', world, '--world-gi',
                        '--offscreen', '--width', '256', '--height', '256', '--fixed', '--dryrun', '5',
                        '--record', root / 'final', '--record-frames', '2', '--record-every', '4',
                        '--clock-trace', root / 'clock.csv', '--save-dir', root / 'slots'],
                       env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=90, check=True)
    text = log.read_text(errors='replace')
    require(f'active RHI backend={backend}' in text and '[Vulkan validation] ERROR:' not in text
            and not re.search(r'\[D3D12:validation\].*severity=(ERROR|CORRUPTION)', text), f'Invalid run: {log}')
    frames = list(csv.DictReader((root / 'clock.csv').read_text().splitlines()))
    require(len(frames) == 5 and all(row['render_frame'] == row['first_step'] == row['last_step'] == str(i)
            and row['step_count'] == row['render_ok'] == '1' and row['blit_ok'] == '-1'
            and row['dropped_steps'] == '0' for i, row in enumerate(frames, 1)), 'Unexpected offscreen clock')
    report, samples = check_draw(draw, panels)
    receipt = re.findall(r'\[DrawCapture\] completed_frame=(\d+) slot=(\d+) command=(\d+) fence=(\d+)', text)
    require(len(receipt) == 1, f'Expected one completed draw, got {receipt}')
    frame, slot, command, fence = map(int, receipt[0])
    require(frame == report['engine_frame'] == 4 and slot == report['culling']['slot'] == 1,
            'Draw completion does not match frame 5')
    report.update(command=command, fence=None if fence == 2**64 - 1 else fence,
                  completion='command_wait', logic_step=5)
    rows = report['instances']
    pixels = rgba(root / 'final/frame_0001.png', (256, 256))
    # EV0 uses 0.1 base exposure. ACES(.025), gamma 2.2 and saturation
    # 1.15 give blue 43 at the center, inside the vignette-free area.
    blue = 43 if levels else 255
    samples['final_rgb'] = patches('final', pixels, 256, 4, '<3B',
                                   ((255, 0, 0), (0, 0, 0), (0, 0, blue)), 6 if levels else 24)
    (draw / 'draw.json').write_text(json.dumps(report, indent=2))
    capture.archive(argparse.Namespace(output=draw, clean=True))
    summary = dict(backend=backend, engine_frame=frame, slot=slot, command=command, fence=report['fence'],
                   completion=report['completion'], logic_step=5, visible_cluster_ids=report['visible_cluster_ids'],
                   materials=[r['draw_material'] for r in rows],
                   emission=[r['surface_emission'] for r in rows], samples=samples)
    (root / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(backend, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend', choices=('vulkan', 'metal', 'd3d12'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--levels', action='store_true', help='Use linear red 8 and blue 0.25 for T12')
    args = parser.parse_args()
    check(args.player.resolve(), args.backend, args.output.resolve(), args.levels)

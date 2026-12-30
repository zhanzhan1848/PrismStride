"""Compare Player WLG1 lists and overflow fallback against a full light scan."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess

from player_graph_lights import BASE, HEADER, RECORD
from player_world_lights import rgba


OUTPUTS = {'direct': 'DeferredLighting/DeferredOutput', 'indirect': 'FusionIndirect/FusionIndirect',
           'composite': 'FusionComposite/FusionOutput'}
CARD = 'SurfaceCache.LightEval/lighting'


def points(count, sparse):
    lines = [BASE]
    for i in range(count):
        # Only the last light contributes red. Total power per channel stays
        # constant across dense counts, including the single-light reference.
        last = i == count - 1
        rgb = '1 1 0.5' if count == 1 else '1 0 0' if last else '0 1 0.5'
        flux = 100 if last else 100 / (count - 1)
        x = 3 * (i + 6) if sparse and not last else 0
        lines.append(f'entity\nname "lamp{i}"\npos {x} 0 -2.5\nlight 1 {flux:.10g} {rgb} 8 0 0 1 v2_rad_half 0 1\nend\n')
    return ''.join(lines)


def room():
    lines = [BASE]
    for x in (0, -1):
        # Three shadow-casting spots share one available projection page.
        lights = [('pos 1 0 -2\nrot 0.2 0.3 0', '2 36 0.1 0.2 0.4 8 0.25 0.65 1 v2_rad_half 1 1') if x else
                  ('rot 0.2 0.3 0', '0 1.2 0.1 0.2 0.4 0 0 0 1 v2_rad_half 1 1'),
                  (f'pos {x} 1 -2.5', '1 150 1 0.5 0.25 9 0 0 1 v2_rad_half 0 1'),
                  (f'pos {x} 0 -3', '2 32 0.2 1 0.3 7 0.3 0.5 1 v2_rad_half 1 1'),
                  (f'pos {x} 1 -2', '3 64 0.25 0.5 1 6 0 0 1 v3_rect 1 1.5 0.5 1 1')]
        for pose, light in lights:
            lines.append(f'entity\nname "light{len(lines)}"\n{pose}\nlight {light}\nend\n')
    for name, pos, size in [('floor', '0 -.6 0', '8 .2 9'), ('pillar', '1.55 .15 .35', '.65 1.3 .65'),
                            ('step', '-1.45 -.25 -.75', '1.2 .5 1.3'), ('rear', '0 1.5 2', '8 5 .2'),
                            ('left', '-3 1.5 0', '.2 5 9'), ('right', '3 1.5 0', '.2 5 9')]:
        lines.append(f'entity\nname "{name}"\npos {pos}\nscl {size}\nbuiltin box\nend\n')
    return ''.join(lines)


def render(exe, backend, scene, cap, out):
    out.mkdir()
    passes = ['DeferredLighting', 'FusionIndirect', 'FusionComposite', 'SurfaceCache.WorldLights',
              'SurfaceCache.LightCandidates']
    rois = [key + '@0,0,128,96' for key in OUTPUTS.values()]
    env = dict(os.environ, PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0', PRIMAL_RENDER_SCALE='.5',
               PRIMAL_VK_LIGHT_GRID=str(int(cap > 0)), PRIMAL_VK_LIGHT_CELL_CAPACITY=str(cap or 32),
               PRIMAL_VK_WORLD_SKY_SAMPLES='0', PRIMAL_LIGHT_SHADOW_PAGES='0')
    env.setdefault('PRIMAL_SHADER_ROOT', str(Path(__file__).resolve().parents[2] if backend == 'metal' else exe.parent))
    env.pop('PRIMAL_LIGHTING_DEBUG', None)
    if scene.stem == 'room8':
        env['PRIMAL_LIGHT_SHADOW_PAGES'] = '1'
        passes.append('SurfaceCache.LightEval')
        rois.append(CARD + '@0,0,256,256')
    env.update(LUMEN_COMPARE_DIR=str(out / 'draw'), LUMEN_COMPARE_FRAMES='4', LUMEN_COMPARE_LIGHT_CELLS='1',
               LUMEN_COMPARE_PASSES=','.join(passes), LUMEN_COMPARE_TEXTURE_ROIS=';'.join(rois))
    log = out / 'player.log'
    with log.open('wb') as stream:
        subprocess.run([exe, '--backend', backend, '--world-gi', '--offscreen', '--debug', '--scene', scene,
                        '--width', '128', '--height', '96', '--fixed', '--dryrun', '4',
                        '--record', out / 'final', '--record-frames', '4'], cwd=out, env=env,
                       stdout=stream, stderr=subprocess.STDOUT, timeout=120, check=True)
    text = log.read_text(errors='replace')
    assert f'[player] active RHI backend={backend}' in text and '[WorldLights] in-flight slot' not in text, log
    if backend == 'vulkan':
        assert 'Initialized with validation layers enabled' in text, log
        assert '[Vulkan validation] ERROR:' not in text and 'Validation Error' not in text, log


def check_cells(header, data, records):
    """Test omitted UIDs against cell bounds, independently of the rendered pixels."""
    words = struct.unpack('<20I', header)
    side, capacity, count = words[1:4]
    origin = struct.unpack_from('<3f', header, 16)
    inv = struct.unpack_from('<3f', header, 32)
    assert side == 8 and count == len(records) and all(x > 0 and math.isfinite(x) for x in inv)
    bounds = []
    for light in records:
        radius = light[3]
        if light[17] == 0 or radius <= 0:
            radius = math.inf
        elif light[17] == 3:
            # Enclose the four possible corners of the rectangular emitter.
            radius += max(math.hypot(*(light[20+i] + s * light[24+i] for i in range(3))) for s in (-1, 1))
        bounds.append((light[:3], radius))
    cursor = 20 + 2 * side**3
    overflow = 0
    for cell in range(side**3):
        start, size = struct.unpack_from('<2I', data, 8 * cell)
        assert start == cursor, cell
        if size == 0xffffffff:  # Shader enumerates the full table in this cell.
            overflow += 1
            continue
        assert size <= capacity
        indices = struct.unpack_from(f'<{size}I', data, 4 * (cursor - 20))
        cursor += size
        assert (not indices or indices[-1] < count) and all(x < y for x, y in zip(indices, indices[1:])), cell
        present = set(indices)
        xyz = (cell % side, cell // side % side, cell // (side * side))
        # Account for rounding in the two float32 operations used to look up the cell.
        pad = 4 * 2**-23 * side
        lo = [o + (x - pad) / v for o, x, v in zip(origin, xyz, inv)]
        hi = [o + (x + 1 + pad) / v for o, x, v in zip(origin, xyz, inv)]
        for i, (position, radius) in enumerate(bounds):
            if i not in present:
                nearest = [min(max(x, low), high) for x, low, high in zip(position, lo, hi)]
                assert math.dist(position, nearest) > radius, (cell, records[i][16])
    assert overflow == words[11] and cursor == 20 + 2 * side**3 + words[13] == 20 + len(data) // 4
    return side**3


def read_frame(out, backend, name, count, cap):
    folder = out / 'draw/frame-4'
    trace = json.loads((folder / 'capture.json').read_text())
    assert trace['complete'] and trace['completion_checked'], folder
    resources = {r['pass'] + '/' + r['name']: r for r in trace['resources'] if r['status'] == 'captured'}

    def raw(key):
        return (folder / resources[key]['file']).read_bytes()

    mixed = name == 'room8'
    table = raw('SurfaceCache.WorldLights/table')
    assert HEADER.unpack_from(table) == (2, count, 1, int(mixed)), folder
    records = list(RECORD.iter_unpack(table[HEADER.size:]))
    assert len(records) == count == len({r[16] for r in records}), folder
    types = [0, 1, 2, 3, 2, 1, 2, 3] if mixed else [1] * count
    assert [r[17:20] for r in records] == [(kind, int(kind != 1), 1) for kind in types], folder
    if not mixed and count > 1:
        assert records[-1][4:7] == (1, 0, 0) and records[-1][7] > 0, folder
    stats = dict(lights=count, snapshot_sha256=hashlib.sha256(table).hexdigest())
    if cap and count:
        header = raw('SurfaceCache.LightCandidates/counts')
        words = struct.unpack('<20I', header)
        assert words[0] == 0x574c4731 and words[2:4] == (cap, count), folder
        stats['checked_cells'] = check_cells(header, raw('SurfaceCache.LightCandidates/cells'), records)
        overflow = count > cap
        assert (words[11] > 0) == overflow, folder
        if not overflow:
            assert words[12] == (1 if name == 's8' else count) and words[13] > 0, folder
        stats.update(overflow_cells=words[11], peak=words[12], entries=words[13])
        if backend == 'vulkan':  # Metal does not write the atomic query counters.
            assert words[15] > 0 and (words[16] > 0) == overflow, folder
            stats.update(queries=words[15], fallback=words[16])
    images = {}
    for label, key in {**OUTPUTS, **({'card': CARD} if mixed else {})}.items():
        r = resources[key]
        size = (256, 256) if key == CARD else (128, 96)
        images[label] = raw(key)
        assert (r['width'], r['height']) == size and len(images[label]) == 8 * math.prod(size), folder
    images['rgb'] = rgba(out / 'final/frame_0003.png')
    return stats, images


def compare(ref, image, label):
    rgb = label == 'rgb'
    fmt = '<3Bx' if rgb else '<3e2x'
    errors = []
    lit = 0
    for a, b in zip(struct.iter_unpack(fmt, ref), struct.iter_unpack(fmt, image)):
        assert all(map(math.isfinite, a + b)), label
        lit += max(a) > .001
        errors.append(max(abs(x - y) / (1 if rgb else max(abs(x), .001)) for x, y in zip(a, b)))
    worst = max(errors)
    width = 256 if label == 'card' else 128
    y, x = divmod(errors.index(worst), width)
    p99 = sorted(errors)[math.ceil(.99 * len(errors)) - 1]
    passed = worst <= (1 if rgb else .002) and (label != 'direct' or p99 <= .001)
    return dict(maximum=worst, p99=p99, worst_pixel=[x, y], lit_pixels=lit, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('--backend', required=True, choices=['metal', 'vulkan'])
    parser.add_argument('--evidence', type=Path, required=True, help='New directory for frames, logs and results')
    parser.add_argument('--stress', action='store_true', help='Include sparse, odd and high light counts up to 10,000')
    args = parser.parse_args()
    root = args.evidence.resolve()
    root.mkdir(parents=True)
    cases = [('d256', 256, [256, 255]), ('room8', 8, [8, 1])]
    if args.stress:
        cases = [('d0', 0, [32]), ('d1', 1, [32]), ('d4', 4, [32]), ('s8', 8, [32]),
                 ('d128', 128, [128]), ('d255', 255, [255]), *cases,
                 ('d1024', 1024, [32]), ('d10000', 10000, [32])]
    results = {}
    equivalent = None
    for name, count, capacities in cases:
        scene = root / f'{name}.primalrun'
        scene.write_text(room() if name == 'room8' else points(count, name == 's8'))
        for cap in [0, *capacities]:
            out = root / f'{name}-{cap}'
            render(args.player.resolve(), args.backend, scene, cap, out)
            stats, images = read_frame(out, args.backend, name, count, cap)
            if not cap:
                reference, baseline = images, stats
                if name == 'd1':
                    equivalent = images['direct']
                continue
            assert baseline['snapshot_sha256'] == stats['snapshot_sha256'], out
            checks = {k: compare(reference[k], v, k) for k, v in images.items()}
            assert bool(checks['direct']['lit_pixels']) == bool(count), out
            if name == 'room8':
                assert checks['indirect']['lit_pixels'] and checks['card']['lit_pixels'], out
            elif equivalent is not None and name.startswith('d') and count > 1:
                # Catch energy lost or duplicated by both paths, including the red tail.
                checks['single_light'] = compare(equivalent, images['direct'], 'direct')
            results[out.name] = dict(**stats, checks=checks)
            (root / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
            if not all(metric['passed'] for metric in checks.values()):
                raise ValueError(f'{out.name} failed image comparison. See {root / "results.json"}')
            print(args.backend, out.name, 'PASS', flush=True)


if __name__ == '__main__':
    main()

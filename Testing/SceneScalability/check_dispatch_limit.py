"""Check the single-dispatch limit, its explicit refusal and optionally a batched replay."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
from struct import pack, unpack_from
import subprocess

from check_draw_capture import decode
from check_player_window import rgba
from report import capture, raw_bytes


def tile(group=1):
    # Repack the same triangles for a single-draw shadow reference. The
    # one-triangle layout is also used by check_meshlet_identity.py.
    n = 369
    positions, meshlets, triangles = bytearray(), bytearray(), bytearray()
    centers = []
    for i in range(n):
        x, y = (i % 21) * .02, (i // 21) * .02
        positions += pack('<9f', x, y, 0, x+.015, y, 0, x, y+.015, 0)
        centers.append((x+.005, y+.005, 0))
    for i in range(0, n, group):
        block = centers[i:i+group]
        count = len(block)
        center = block[count // 2]
        radius = max(math.dist(center, c) for c in block) + .012
        meshlets += pack('<4I11f', 3*i, len(triangles), 3*count, count, *center, 0, 0, 1, 1, *center, radius)
        triangles += bytes(range(3*count))
        triangles += bytes(-len(triangles) % 4)
    indices = pack(f'<{3*n}I', *range(3*n))
    body = (pack('<8If', 0, 0, 0, 0, 0, 3*n, 4, 3*n, 0.) + positions + indices
            + pack('<4sI', b'MSHL', len(range(0, n, group))) + meshlets + pack('<I', 3*n) + indices
            + pack('<I', len(triangles)) + triangles + b'SDF ' + bytes(48))
    return pack('<IfII', 1, 0., 1, len(body)) + body


def entity(name, position, component):
    return f'entity\nidentity {name}\nname "{name}"\npos {position}\n{component}\nend\n'


def decode_order(directory, *, reference=False, shadows=False):
    meta = json.loads((directory / 'capture.json').read_text())
    if not (meta['completion_checked'] and meta['complete'] and meta['ordinal'] == 1 and meta['engine_frame'] == 0):
        raise ValueError(f'Incomplete first-frame GPU readback in {directory}')
    archive = directory.parents[2] if shadows else directory.parent
    entries = {(r['pass'], r['name']): r for r in meta['resources']}
    if len(entries) != len(meta['resources']):
        raise ValueError(f'Duplicate capture entries in {directory}')

    def read(stage, name, words):
        r = entries.pop((stage, name))
        raw = raw_bytes(archive, directory / r['file'])
        if r['status'] != 'captured' or r['source_offset'] != 0 or not len(raw) == r['bytes'] == 4 * words:
            raise ValueError(f'Invalid {stage}/{name} in {directory}')
        return raw

    # Only the indirect instanceCount prefix of each main-view list is live.
    commands, ids = [], []
    main = [('', 5151, 2)] if reference else [('-0', 100000, 1), ('-1', 1, 1)]
    for suffix, capacity, count in main:
        args = unpack_from('<4I', read('Culling.Order', 'draw' + suffix, 4))
        if args != (384, count, 0, 0):
            raise ValueError(f'Unexpected main draw{suffix} {args} in {directory}')
        commands.append(args)
        ids.extend(unpack_from(f'<{count}I', read('Culling.Order', 'ids' + suffix, capacity)))
    if ids != ([5149, 5150] if reference else [99999, 100000]):
        raise ValueError(f'Unexpected global IDs {ids} in {directory}')
    report = dict(ordinal=1, engine_frame=0, indirect_args=commands, visible_cluster_ids=ids)
    maps = []
    if shadows:
        if not reference:
            counts = [10000] * 10 + [1]
            for cascade in range(4):
                for batch, count in enumerate(counts):
                    prefix = f'c{cascade}-b{batch}'
                    args = unpack_from('<4I', read('Shadow.Order', prefix + '-draw', 4))
                    block = read('Shadow.Order', prefix + '-ids', count)
                    start = batch * 10000
                    if args != (384, count, 0, 0) or block != pack(f'<{count}I', *range(start, start + count)):
                        raise ValueError(f'Incorrect shadow draw or cluster order for {prefix} in {directory}')
            report['shadow_batch_counts_per_cascade'] = counts
        for cascade in range(4):
            stage, name = f'ShadowBlit_C{cascade}', f'ShadowMap_C{cascade}_0'
            r = entries[stage, name]
            if (r['width'], r['height'], r['format']) != (2048, 2048, 22):
                raise ValueError(f'Expected 2048x2048 R32F in {stage} in {directory}')
            depth = read(stage, name, 2048 * 2048)
            if not any(0 <= z < 1 for z in memoryview(depth).cast('f')):
                raise ValueError(f'Empty {stage} in {directory}')
            maps.append(depth)
    if entries:
        raise ValueError(f'Unexpected draw outputs {list(entries)} in {directory}')
    return report, maps


def check(player, backend, root, *, batched=False, shadows=False):
    root.mkdir(parents=True)
    (root / 'tile.mesh').write_bytes(tile())
    # 271 x 369 = 99,999 cluster references behind the camera. Only the
    # final, directly illuminated box should survive in the first world.
    scene = '# primal-runtime-scene v2\n'
    scene += entity('camera', '0 0 -5', 'camera 0 52 0.1 80 1')
    scene += entity('lamp', '0 0 -2.5', 'light 1 1000 1 0 0 8 0 0 1 v2_rad_half 0 1')
    scene += ''.join(entity(f'grid{i}', f'{(i%17-8)*.5} {(i//17-8)*.5} -8', 'mesh "tile.mesh"')
                     for i in range(271))
    scene += entity('last', '0 0 0', 'builtin box')
    both = scene + entity('overflow', '1.5 0 0', 'builtin box')
    worlds = {100000: scene, 100001: both}
    runs = [('100000', 100000), ('100001', 100001)]
    if batched:
        runs.append(('100001-batched', 100001))
    if shadows:
        # 19 meshlets per tile (18 groups of 20 plus 9 triangles) and two boxes.
        (root / 'grouped.mesh').write_bytes(tile(group=20))
        worlds[5151] = both.replace('"tile.mesh"', '"grouped.mesh"')
        runs.extend([('shadows/reference', 5151), ('shadows/batched', 100001)])
    for count, content in worlds.items():
        world = root / f'{count}.primalworld'
        world.write_bytes(f'# primal-runtime-world v1\nproject limit\nentry test\nscene test "{count}.primalrun"\n'.encode())
        (root / f'{count}.primalrun').write_bytes(content.encode())

    for name, count in runs:
        out = root / name
        out.mkdir(parents=True)
        world = root / f'{count}.primalworld'
        env = dict(os.environ, PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0')
        env.pop('PRIMAL_BATCH_VISIBILITY', None)
        refuse = name == '100001'
        mode1 = name == '100001-batched'
        shadow = name.startswith('shadows/')
        reference = name == 'shadows/reference'
        if not refuse:
            env.update(LUMEN_COMPARE_DIR=str(out / 'draw'), LUMEN_COMPARE_FRAMES='1')
        if shadow:
            env.update(PRIMAL_WORLD_LIGHTS='1', LUMEN_COMPARE_PASSES=(
                'Culling.Order,Shadow.Order,ShadowBlit_C0,ShadowBlit_C1,ShadowBlit_C2,ShadowBlit_C3'))
            if not reference:
                env.update(PRIMAL_BATCH_VISIBILITY='1')
        elif mode1:
            env.update(PRIMAL_WORLD_LIGHTS='1', PRIMAL_BATCH_VISIBILITY='1', LUMEN_COMPARE_PASSES='Culling.Order')
        elif not refuse:
            env.update(LUMEN_COMPARE_CULL_STAGES='1', LUMEN_COMPARE_PASSES=(
                           'Culling.Result,Culling.AfterExpansion,Culling.AfterOcclusion,GI.GBuffer'))
        mode = ['--mode', '1', '--editor-mode', '0'] if mode1 else ['--world-gi']
        log = out / 'player.log'
        with log.open('wb') as stream:
            result = subprocess.run([player, '--backend', backend, '--debug', '--world', world,
                                     *mode, '--offscreen', '--width', '256', '--height', '192',
                                     '--fixed', '--dryrun', '1', '--record', out / 'final', '--record-frames', '1',
                                     '--clock-trace', out / 'clock.csv', '--save-dir', out / 'slots'],
                                    env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=90)
        text = log.read_text(errors='replace')
        frames = list(csv.DictReader((out / 'clock.csv').read_text().splitlines()))
        if (f'active RHI backend={backend}' not in text or len(frames) != 1
                or '[Vulkan validation] ERROR:' in text or re.search(r'\[D3D12:validation\].*severity=(ERROR|CORRUPTION)', text)):
            raise ValueError(f'Invalid Player run, see {log}')
        if refuse:
            refusal = '[GPUCulling] refusing out-of-range dispatch clusters=100001/100000 instances=273/10000'
            if (result.returncode != 4 or refusal not in text or frames[0]['render_ok'] != '0'
                    or any(out.rglob('*.png'))):
                raise ValueError(f'Expected explicit refusal without a picture, see {log}')
            print(backend, refusal)
            continue

        result.check_returncode()
        if mode1 or shadow:
            if (f'mode {1 if mode1 else 3}, pipeline runtime' not in text
                    or f'[NaniteDraw] draw_calls={1 if reference else 2} ' not in text
                    or 'Validation Error' in text or 'MTLCommandBufferError' in text):
                raise ValueError(f'Expected a clean runtime view, see {log}')
            report, maps = decode_order(out / 'draw/frame-1', reference=reference, shadows=shadow)
        else:
            report = {}
            decode(out / 'draw/frame-1', report)
            slot = report['culling']['slot']
            if f'[DrawCapture] completed_frame=0 slot={slot} command=' not in text:
                raise ValueError(f'Missing render completion, see {log}')
            if (report['culling']['cluster_refs'] != count or len(report['instances']) != 272
                    or report['visible_cluster_ids'] != [count-1] or not report['instances'][-1]['visible']):
                raise ValueError(f'Expected only final cluster 99999, see {log}')
        (out / 'draw/draw.json').write_text(json.dumps(report, indent=2))
        # Archive the pair together so identical shadow maps share one object.
        if not reference:
            capture.archive(argparse.Namespace(output=out.parent if shadow else out / 'draw', clean=True))
        pixels = rgba(out / 'final/frame_0000.png', (256, 192))
        # At 52 degrees vertical FOV the second center projects 59 pixels right.
        for x in ((128, 187) if mode1 or shadow else (128,)):
            offset = (96 * 256 + x) * 4
            r, g, b = pixels[offset:offset+3]
            if frames[0]['render_ok'] != '1' or r < 120 or r <= 4 * max(g, b):
                raise ValueError(f'Expected red box at ({x},96), got {(r, g, b)}, see {log}')
            print(backend, count, report['visible_cluster_ids'], (r, g, b))
        if reference:
            reference_maps, reference_pixels = maps, pixels
        elif shadow:
            for i, depth in enumerate(maps):
                if depth != reference_maps[i]:
                    raise ValueError(f'Shadow cascade {i} differs from the single-draw reference in {out}')
            if pixels != reference_pixels:
                raise ValueError(f'Final RGBA pixels differ from the single-draw reference in {out}')
            print(backend, 'All four shadow maps and the final frame match byte-for-byte')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend', choices=('vulkan', 'metal', 'd3d12'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--batched', action='store_true', help='Replay the 100001-cluster world in two runtime draws')
    parser.add_argument('--shadows', action='store_true', help='Compare batched world-GI shadows to a single-draw reference')
    args = parser.parse_args()
    check(args.player.resolve(), args.backend, args.output.resolve(), batched=args.batched, shadows=args.shadows)

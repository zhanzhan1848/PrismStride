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
from summarize_nanite import commands as draw_commands
from check_player_window import rgba
from report import capture, raw_bytes


def tile(group=1, n=369, first=None):
    # Repack the same triangles for a single-draw shadow reference. The
    # one-triangle layout is also used by check_meshlet_identity.py.
    positions, meshlets, triangles = bytearray(), bytearray(), bytearray()
    centers = []
    for i in range(n):
        x, y = (i % 21) * .02, (i // 21) * .02
        positions += pack('<9f', x, y, 0, x+.015, y, 0, x, y+.015, 0)
        centers.append((x+.005, y+.005, 0))
    first = first or group
    starts = [0, *range(first, n, group)]
    for i in starts:
        block = centers[i:i+(group if i else first)]
        count = len(block)
        center = block[count // 2]
        radius = max(math.dist(center, c) for c in block) + .012
        meshlets += pack('<4I11f', 3*i, len(triangles), 3*count, count, *center, 0, 0, 1, 1, *center, radius)
        triangles += bytes(range(3*count))
        triangles += bytes(-len(triangles) % 4)
    indices = pack(f'<{3*n}I', *range(3*n))
    body = (pack('<8If', 0, 0, 0, 0, 0, 3*n, 4, 3*n, 0.) + positions + indices
            + pack('<4sI', b'MSHL', len(starts)) + meshlets + pack('<I', 3*n) + indices
            + pack('<I', len(triangles)) + triangles + b'SDF ' + bytes(48))
    return pack('<IfII', 1, 0., 1, len(body)) + body


def entity(name, position, component):
    return f'entity\nidentity {name}\nname "{name}"\npos {position}\n{component}\nend\n'


def decode_order(directory, batches, scene, *, shadows=False, reference=False):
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
    # The fixture reuses geometry. Resolve each expected logical cluster
    # independently from the authored object order and its meshlet count.
    pairs, bases = [], {}
    for owner, asset in enumerate(re.findall(r'^(builtin box|mesh "[^"]+")', scene, re.M)):
        if asset == 'builtin box':
            size = 1
        else:
            data = (directory.parents[2 + int(shadows)] / asset.split('"')[1]).read_bytes()
            size, = unpack_from('<I', data, data.index(b'MSHL') + 4)
        if asset not in bases:
            bases[asset] = sum(n for _, n in bases.values()), size
        pairs.extend((owner, bases[asset][0] + j) for j in range(size))
    logical = {pair: i for i, pair in enumerate(pairs)}
    commands, ids = [], []
    expected = []
    for index, (capacity, witnesses) in enumerate(batches):
        suffix = f'-{index}' if len(batches) > 1 else ''
        count = len(witnesses)
        expected.extend(witnesses)
        name = 'draw' + suffix
        args = draw_commands(read('Culling.Order', name, entries['Culling.Order', name]['bytes'] // 4))
        if sum(n for _, n, _, _ in args) != count:
            raise ValueError(f'Unexpected main draw{suffix} {args} in {directory}')
        commands.append(args)
        raw = read('Culling.Order', 'ids' + suffix, 2 * capacity)
        ids.extend(logical[unpack_from('<II', raw, 8*i)] for i in range(count))
    if ids != expected:
        raise ValueError(f'Unexpected global IDs {ids} in {directory}')
    report = dict(ordinal=1, engine_frame=0, indirect_args=commands, visible_cluster_ids=ids)
    maps = []
    if shadows:
        if not reference:
            total = sum(capacity for capacity, _ in batches)
            counts = [min(10000, total - i) for i in range(0, total, 10000)]
            for cascade in range(4):
                for batch, count in enumerate(counts):
                    prefix = f'c{cascade}-b{batch}'
                    args = unpack_from('<20I', read('Shadow.Order', prefix + '-draw', 20))
                    block = read('Shadow.Order', prefix + '-ids', 2 * count)
                    start = batch * 10000
                    first = 0
                    for i, vertices in enumerate((24, 48, 96, 192, 384)):
                        n = args[4*i+1]
                        if args[4*i:4*i+4] != (vertices, n, 0, first):
                            raise ValueError(f'Incorrect shadow bucket for {prefix} in {directory}')
                        first += n
                    actual = [unpack_from('<II', block, 8*i) for i in range(count)]
                    if first != count or sorted(actual) != sorted(pairs[start:start+count]):
                        raise ValueError(f'Incorrect shadow draw or cluster union for {prefix} in {directory}')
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


def boundary_scene(root, header, total, instances):
    # Put a single red box at the end of each dispatch. All other clusters
    # sit behind the camera, including the partial tile before each box.
    limit = 10000 if instances else 100000
    scene, batches = [header], []
    for index, start in enumerate(range(0, total, limit)):
        size = min(total - start, limit)
        batches.append((size, [start + size - 1]))
        copies, tail = divmod(size - 1, 1 if instances else 369)
        source = 'builtin box' if instances else 'mesh "tile.mesh"'
        scene.extend(entity(f'grid{index}-{i}', '0 0 -8', source) for i in range(copies))
        if tail:
            (root / f'tail{tail}.mesh').write_bytes(tile(n=tail))
            scene.append(entity(f'tail{index}', '0 0 -8', f'mesh "tail{tail}.mesh"'))
        x = (0, 1.5, -1.5)[index]
        scene.append(entity(f'box{index}', f'{x} 0 0', 'builtin box'))
    return ''.join(scene), batches


def check(player, backend, root, *, batched=False, shadows=False, boundaries=False):
    root.mkdir(parents=True)
    (root / 'tile.mesh').write_bytes(tile())
    # 271 x 369 = 99,999 cluster references behind the camera. Only the
    # final, directly illuminated box should survive in the first world.
    scene = '# primal-runtime-scene v2\n'
    scene += entity('camera', '0 0 -5', 'camera 0 52 0.1 80 1')
    scene += entity('lamp', '0 0 -2.5', 'light 1 1000 1 0 0 8 0 0 1 v2_rad_half 0 1')
    header = scene
    scene += ''.join(entity(f'grid{i}', f'{(i%17-8)*.5} {(i//17-8)*.5} -8', 'mesh "tile.mesh"')
                     for i in range(271))
    scene += entity('last', '0 0 0', 'builtin box')
    both = scene + entity('overflow', '1.5 0 0', 'builtin box')
    worlds = {100000: scene, 100001: both}
    plans = {5151: [(5151, [5149, 5150])], 100001: [(100000, [99999]), (1, [100000])]}
    runs = [('100000', 100000), ('100001', 100001)]
    if batched:
        runs.append(('100001-batched', 100001))
    if shadows:
        # 19 meshlets per tile (18 groups of 20 plus 9 triangles) and two boxes.
        (root / 'grouped.mesh').write_bytes(tile(group=20))
        worlds[5151] = both.replace('"tile.mesh"', '"grouped.mesh"')
        runs.extend([('shadows/reference', 5151), ('shadows/batched', 100001)])
        if boundaries:
            # 369 triangles per tile. Changing the first group from 10 to 19
            # reduces the tile from 37 to 36 clusters without moving a vertex.
            (root / 'large.mesh').write_bytes(tile(group=10))
            (root / 'small.mesh').write_bytes(tile(group=10, first=19))
            for total in (9999, 10000, 10001):
                key = f'cascade-{total}'
                smaller = 271 * 37 + 2 - total
                worlds[key] = both.replace('"tile.mesh"', '"small.mesh"', smaller).replace('"tile.mesh"', '"large.mesh"')
                plans[key] = [(total, [total - 2, total - 1])]
                runs.append((f'shadows/{total}', key))
    if boundaries:
        for kind, counts in [('instances', (9999, 10000, 10001)), ('clusters', (99999, 144449, 194322, 200001))]:
            for count in counts:
                worlds[count], plans[count] = boundary_scene(root, header, count, kind == 'instances')
                runs.append((f'{kind}-{count}', count))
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
        mode1 = name == '100001-batched' or name.startswith(('instances-', 'clusters-'))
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
                    or f'[NaniteDraw] draw_calls={len(plans[count])} ' not in text
                    or 'Validation Error' in text or 'MTLCommandBufferError' in text):
                raise ValueError(f'Expected a clean runtime view, see {log}')
            report, maps = decode_order(out / 'draw/frame-1', plans[count], worlds[count], shadows=shadow, reference=reference)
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
        if not shadow:
            capture.archive(argparse.Namespace(output=out / 'draw', clean=True))
        pixels = rgba(out / 'final/frame_0000.png', (256, 192))
        # At 52 degrees vertical FOV the second center projects 59 pixels right.
        for x in (128, 187, 69)[:len(report['visible_cluster_ids'])]:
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
    if shadows:
        # Group all shadow references so identical maps share one object.
        capture.archive(argparse.Namespace(output=root / 'shadows', clean=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend', choices=('vulkan', 'metal', 'd3d12'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--batched', action='store_true', help='Replay the 100001-cluster world in two runtime draws')
    parser.add_argument('--shadows', action='store_true', help='Compare batched world-GI shadows to a single-draw reference')
    parser.add_argument('--boundaries', action='store_true', help='Exercise instance and cluster limits with one visible box per draw')
    args = parser.parse_args()
    check(args.player.resolve(), args.backend, args.output.resolve(), batched=args.batched,
          shadows=args.shadows, boundaries=args.boundaries)

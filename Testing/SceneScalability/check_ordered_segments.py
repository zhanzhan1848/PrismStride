"""Exercise Vulkan Player ordered 63-slot draws and whole-batch fallback on the GPU."""
import argparse
import json
import os
from pathlib import Path
from struct import unpack_from
import subprocess

from check_dispatch_limit import entity, tile
from check_player_window import rgba
from report import raw_bytes
from summarize_nanite import summarize


def check(player, root):
    root.mkdir(parents=True)
    # 99,997 culled single-triangle rows leave ample room for splitting
    # the next three visible clusters. The final batch has only one slot.
    (root / 'grid.mesh').write_bytes(tile())
    (root / 'tail.mesh').write_bytes(tile(n=367))
    scene = '# primal-runtime-scene v2\n'
    scene += entity('camera', '0 0 -5', 'camera 0 52 0.1 80 1')
    scene += entity('lamp', '0 0 -2.5', 'light 1 1000 1 0 0 8 0 0 1 v2_rad_half 0 1')
    scene += ''.join(entity(f'g{i}', '0 0 -8', 'mesh "grid.mesh"') for i in range(270))
    scene += entity('tail', '0 0 -8', 'mesh "tail.mesh"')
    for i, n in enumerate((21, 22, 43, 22)):
        (root / f'{n}.mesh').write_bytes(tile(group=n, n=n))
        scene += entity(f'w{i}', f'{i - 1.9} 0 0', f'scl 2 8 1\nmesh "{n}.mesh"')
    scene_file = root / 'test.primalrun'
    scene_file.write_text(scene)
    world = root / 'test.primalworld'
    world.write_text('# primal-runtime-world v1\nproject ordered\nentry test\nscene test "test.primalrun"\n')

    reference = None
    ids = [99997, 99998, 99999]
    segments = [cid | (s << 24) for cid, count in zip(ids, (1, 2, 3)) for s in range(count)]
    for name, flags in [('plain', {'PRIMAL_NANITE_ORDERED_63': '0'}), ('ordered', {}),
                        ('buckets', {'PRIMAL_DRAW_BUCKETS': '1', 'PRIMAL_NANITE_ORDERED_63': '1'}),
                        ('visibility', {'PRIMAL_NANITE_FULL_VISIBILITY': '1'})]:
        out = root / name
        out.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith(('PRIMAL_', 'LUMEN_COMPARE'))}
        env.update(PRIMAL_SHADER_ROOT=str(player.parent), PRIMAL_BATCH_VISIBILITY='1', PRIMAL_WORLD_LIGHTS='1',
                   PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0', LUMEN_COMPARE_DIR=str(out / 'draw'),
                   LUMEN_COMPARE_FRAMES='1', LUMEN_COMPARE_PASSES='Culling.Order', **flags)
        log = out / 'player.log'
        with log.open('wb') as stream:
            subprocess.run([player, '--backend', 'vulkan', '--debug', '--world', world, '--mode', '1',
                            '--editor-mode', '0', '--offscreen', '--width', '256', '--height', '192',
                            '--fixed', '--dryrun', '1', '--record', out / 'final', '--record-frames', '1',
                            '--clock-trace', out / 'clock.csv', '--save-dir', out / 'slots'],
                           env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=90)
        frame = out / 'draw/frame-1'
        report = summarize(frame)
        meta = json.loads((frame / 'capture.json').read_text())
        raw = {r['name']: raw_bytes(frame.parent, frame / r['file']) for r in meta['resources']}
        expected = [(63, segments) if name == 'ordered' else (384, ids), (384, [100000])]
        for index, (width, values) in enumerate(expected):
            args = unpack_from('<4I', raw[f'draw-{index}'])
            lookup = {(271, 736): 99997, (272, 737): 99998, (273, 738): 99999, (274, 737): 100000}
            words = []
            for i in range(len(values)):
                owner, encoded = unpack_from('<II', raw[f'ids-{index}'], i * 8)
                words.append(lookup[owner, encoded & 0xffffff] | (encoded & 0xff000000))
            if args != (width, len(values), 0, 0) or list(words) != values:
                raise ValueError(f'{name} batch {index}: {args} {words}, see {log}')
        if 'Validation Error' in log.read_text(errors='replace') or report['visible'] != 4:
            raise ValueError(f'Invalid draw, see {log}')
        pixels = rgba(out / 'final/frame_0000.png', (256, 192))
        if sum(r > 80 for r in pixels[::4]) < 40:
            raise ValueError(f'Insufficient lit geometry in {name}')
        result = report['order_sha256'], pixels
        if reference is None:
            reference = result
        if reference != result:
            raise ValueError(f'{name} changed cluster order or final pixels')
        print(name, report['segments'], report['vertex_slots_per_raster'], report['order_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    check(args.player.resolve(), args.output.resolve())

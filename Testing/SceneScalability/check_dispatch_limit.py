"""One frame at the single-dispatch limit and one explicit refusal just beyond it."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
from struct import pack
import subprocess

from check_draw_capture import decode
from check_player_window import rgba
from report import capture


def tile():
    # A single cooked LOD. Each triangle has its own meshlet, with the
    # triangle byte range aligned to four bytes as in the mesh cooker.
    n = 369
    positions, meshlets = bytearray(), bytearray()
    for i in range(n):
        x, y = (i % 21) * .02, (i // 21) * .02
        positions += pack('<9f', x, y, 0, x+.015, y, 0, x, y+.015, 0)
        center = (x+.005, y+.005, 0)
        meshlets += pack('<4I11f', 3*i, 4*i, 3, 1, *center, 0, 0, 1, 1, *center, .012)
    indices = pack(f'<{3*n}I', *range(3*n))
    body = (pack('<8If', 0, 0, 0, 0, 0, 3*n, 4, 3*n, 0.) + positions + indices
            + pack('<4sI', b'MSHL', n) + meshlets + pack('<I', 3*n) + indices
            + pack('<I', 4*n) + bytes((0, 1, 2, 0))*n + b'SDF ' + bytes(48))
    return pack('<IfII', 1, 0., 1, len(body)) + body


def entity(name, position, component):
    return f'entity\nidentity {name}\nname "{name}"\npos {position}\n{component}\nend\n'


def check(player, backend, root):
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
    for count, extra in [(100000, ''), (100001, entity('overflow', '1.5 0 0', 'builtin box'))]:
        out = root / str(count)
        out.mkdir()
        world = root / f'{count}.primalworld'
        world.write_bytes(f'# primal-runtime-world v1\nproject limit\nentry test\nscene test "{count}.primalrun"\n'.encode())
        (root / f'{count}.primalrun').write_bytes((scene + extra).encode())
        env = dict(os.environ, PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0')
        if not extra:
            env.update(LUMEN_COMPARE_DIR=str(out / 'draw'), LUMEN_COMPARE_FRAMES='1',
                       LUMEN_COMPARE_CULL_STAGES='1', LUMEN_COMPARE_PASSES=(
                           'Culling.Result,Culling.AfterExpansion,Culling.AfterOcclusion,GI.GBuffer'))
        log = out / 'player.log'
        with log.open('wb') as stream:
            result = subprocess.run([player, '--backend', backend, '--debug', '--world', world,
                                     '--world-gi', '--offscreen', '--width', '256', '--height', '192',
                                     '--fixed', '--dryrun', '1', '--record', out / 'final', '--record-frames', '1',
                                     '--clock-trace', out / 'clock.csv', '--save-dir', out / 'slots'],
                                    env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=90)
        text = log.read_text(errors='replace')
        frames = list(csv.DictReader((out / 'clock.csv').read_text().splitlines()))
        if (f'active RHI backend={backend}' not in text or len(frames) != 1
                or '[Vulkan validation] ERROR:' in text or re.search(r'\[D3D12:validation\].*severity=(ERROR|CORRUPTION)', text)):
            raise ValueError(f'Invalid Player run, see {log}')
        if extra:
            refusal = '[GPUCulling] refusing out-of-range dispatch clusters=100001/100000 instances=273/10000'
            if (result.returncode != 4 or refusal not in text or frames[0]['render_ok'] != '0'
                    or any(out.rglob('*.png'))):
                raise ValueError(f'Expected explicit refusal without a picture, see {log}')
            print(backend, refusal)
            continue

        result.check_returncode()
        report = {}
        decode(out / 'draw/frame-1', report)
        slot = report['culling']['slot']
        if f'[DrawCapture] completed_frame=0 slot={slot} command=' not in text:
            raise ValueError(f'Missing render completion, see {log}')
        (out / 'draw/draw.json').write_text(json.dumps(report, indent=2))
        capture.archive(argparse.Namespace(output=out / 'draw', clean=True))
        pixels = rgba(out / 'final/frame_0000.png', (256, 192))
        offset = (96 * 256 + 128) * 4
        r, g, b = pixels[offset:offset+3]
        if (frames[0]['render_ok'] != '1' or report['culling']['cluster_refs'] != count
                or len(report['instances']) != 272 or report['visible_cluster_ids'] != [count-1]
                or not report['instances'][-1]['visible'] or r < 120 or r <= 4 * max(g, b)):
            raise ValueError(f'Expected only final cluster 99999 and red box, got {(r, g, b)}, see {log}')
        print(backend, count, report['visible_cluster_ids'], (r, g, b))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend', choices=('vulkan', 'metal', 'd3d12'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    check(args.player.resolve(), args.backend, args.output.resolve())

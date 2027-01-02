"""Check visibility pixels and the GBuffer draw for meshlets 1 and 257 in two shared instances.

The compacted ID list and draw bindings are read from the GPU. Colour patches
check the rendered locations independently of the packed Stage 2 IDs.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess

from check_dispatch_limit import entity, tile
from check_draw_capture import decode, require
from check_player_window import rgba
from report import capture, raw_bytes


SIZE = (256, 192)
ROWS = (.9, -.9)
COLUMNS = ((1, -1.3, '1 0 0', 0), (257, 1.3, '0 0 1', 2))


def fixture(root):
    # Retain the cooked tile's vertex/index layout and one triangle per meshlet.
    # Move just two triangles clear of the small central grid, including bounds.
    mesh = bytearray(tile())
    table = mesh.index(b'MSHL') + 8
    count, = struct.unpack_from('<I', mesh, table - 4)
    scene = '# primal-runtime-scene v2\n' + entity('camera', '0 0 -5', 'camera 0 52 0.1 80 1')
    for mid, x, colour, _ in COLUMNS:
        struct.pack_into('<9f', mesh, struct.calcsize('<IfII8If') + mid * 36,
                         x - .65, -.5, 0, x + .65, -.5, 0, x, .65, 0)
        struct.pack_into('<11f', mesh, table + mid * struct.calcsize('<4I11f') + 16,
                         x, 0, 0, 0, 0, 1, 1, x, 0, 0, .83)
        scene += entity(f'lamp{mid}', f'{x} 0 -1.2', f'light 1 1000 {colour} 2.3 0 0 1 v2_rad_half 0 1')
    for owner, y in enumerate(ROWS):
        scene += entity(f'row{owner}', f'0 {y} 0', 'mesh "markers.mesh"')
    (root / 'markers.mesh').write_bytes(mesh)
    (root / 'test.primalrun').write_text(scene)
    world = root / 'test.primalworld'
    world.write_text('# primal-runtime-world v1\nproject identity\nentry test\nscene test "test.primalrun"\n')
    return world, count


def verify(root, count, draw):
    # decode() checks every GPU cluster-map entry against the owner, material,
    # input range and compacted list. Check the independent fixture counts here.
    rows = draw['instances']
    require(draw['culling_meshlets'] == draw['culling']['meshlets_before_draw'] == count,
            'Expected one shared meshlet table for culling and drawing')
    require(len(rows) == 2 and rows[0]['entity'] != rows[1]['entity'] and
            rows[0]['geometry'] == rows[1]['geometry'], 'Expected two owners of one mesh')
    require(sorted(draw['visible_cluster_ids']) == list(range(2 * count)),
            'Expected every cluster of both visible tiles exactly once')
    frame = root / 'draw/frame-1'
    resources = json.loads((frame / 'capture.json').read_text())['resources']
    def buffer(stage, name):
        entry, = [r for r in resources if (r['pass'], r['name']) == (stage, name)]
        return raw_bytes(frame.parent, frame / entry['file'])

    # The culling input stores local meshlet IDs, restarting at each owner.
    refs = buffer('Culling.Result', 'input-cluster-refs')
    for cid in range(2 * count):
        local, = struct.unpack_from('<I', refs, 16 * cid + 8)
        require(local == cid % count, f'Wrong local meshlet at cluster {cid}')
    bindings = buffer('GI.GBuffer', 'draw-instances')
    vis, = [r for r in resources if (r['pass'], r['name']) == ('Nanite.Visibility', 'packed')]
    packed = raw_bytes(frame.parent, frame / vis['file'])
    w, h = vis['width'], vis['height']
    require((vis['format'], vis['bpp']) == (20, 4) and len(packed) == w * h * 4,
            'Expected R32_UINT visibility pixels')
    # Both stages draw the same opaque triangles in this fixture.
    depth = memoryview(buffer('GI.GBuffer', 'depth')).cast('f')
    ids = memoryview(packed).cast('I')
    require(len(depth) == len(ids) and all(bool(i) == (z < 1) for i, z in zip(ids, depth)),
            'Visibility and depth disagree on triangle coverage')

    def at(u, v):
        x, y = (2*u + 1) * w // (2*SIZE[0]), (2*v + 1) * h // (2*SIZE[1])
        return struct.unpack_from('<I', packed, (y * w + x) * 4)[0]

    require(at(1, 1) == 0, 'Expected clear background')
    pixels = rgba(root / 'final/frame_0000.png', SIZE)
    # Camera at z=-5, vertical field of view 52 degrees. Sample the interiors
    # in final-image coordinates, independent of the internal render scale.
    scale = SIZE[1] / (2 * 5 * math.tan(math.radians(26)))
    markers = []
    for i, y in enumerate(ROWS):
        row = rows[i]
        ty, = struct.unpack_from('<f', bindings, i * 192 + 13 * 4)
        require(abs(ty - y) < 1e-5 and row['cluster_start'] == i * count and
                row['cluster_count'] == row['visible'] == count and row['meshlet_start'] == 0,
                f'Unexpected owner or meshlet mapping for row {i}')
        for mid, x, _, channel in COLUMNS:
            u, v = round(SIZE[0] / 2 + x * scale), round(SIZE[1] / 2 - y * scale)
            offsets = [4 * (j * SIZE[0] + k) for j in range(v-2, v+3) for k in range(u-2, u+3)]
            rgb = [sum(pixels[o+c] for o in offsets) / len(offsets) for c in range(3)]
            value = at(u, v)
            cluster, primitive = value >> 8, (value & 255) - 1
            require(cluster == i * count + mid and primitive == 0,
                    f'Wrong visibility at {u},{v}: cluster {cluster}, primitive {primitive}')
            require(struct.unpack_from('<3I', bindings, 192 * i + 148)[::2] == (0, i),
                    f'Visibility resolves to the wrong meshlet or owner at {u},{v}')
            markers.append(dict(cluster=cluster, meshlet=mid, owner=i, primitive=primitive, packed=value,
                                entity=row['entity'], pixel=[u, v], rgb=rgb))
            require(rgb[channel] > 100 and rgb[channel] > 3 * max(rgb[1], rgb[2-channel]),
                    f'Missing illuminated marker {markers[-1]}')
    return markers


def render(player, backend, world, root, env, frames_expected=1):
    log = root / 'player.log'
    with log.open('wb') as stream:
        run = subprocess.run([player, '--backend', backend, '--debug', '--world', world,
                              '--world-gi', '--offscreen', '--width', str(SIZE[0]), '--height', str(SIZE[1]),
                              '--fixed', '--dryrun', str(frames_expected), '--record', root / 'final', '--record-frames', str(frames_expected),
                              '--clock-trace', root / 'clock.csv', '--save-dir', root / 'slots'],
                             env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=90)
    text = log.read_text(errors='replace')
    require(run.returncode == 0 and f'active RHI backend={backend}' in text and
            '[Vulkan validation] ERROR:' not in text and
            not re.search(r'\[D3D12:validation\].*severity=(ERROR|CORRUPTION)', text),
            f'Player failure ({run.returncode}), see {log}')
    frames = list(csv.DictReader((root / 'clock.csv').read_text().splitlines()))
    require(len(frames) == frames_expected and all(f['render_ok'] == '1' for f in frames), f'Missing rendered frame, see {log}')
    return text


def check(player, backend, root):
    root.mkdir(parents=True)
    world, count = fixture(root)
    env = dict(os.environ, PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0', PRIMAL_RENDER_SCALE='1')
    text = render(player, backend, world, root, dict(
        env, LUMEN_COMPARE_DIR=str(root / 'draw'), LUMEN_COMPARE_FRAMES='1', LUMEN_COMPARE_CULL_STAGES='1',
        LUMEN_COMPARE_PASSES='Culling.Result,Culling.AfterExpansion,Culling.AfterOcclusion,GI.GBuffer,Nanite.Visibility'))
    draw = {}
    decode(root / 'draw/frame-1', draw)
    slot = draw['culling']['slot']
    require(f'[DrawCapture] completed_frame=0 slot={slot} command=' in text, 'Missing completion for captured draw')
    (root / 'draw/draw.json').write_text(json.dumps(draw, indent=2))
    capture.archive(argparse.Namespace(output=root / 'draw', clean=True))
    markers = verify(root, count, draw)
    # The debug target can be smaller than the ID texture. Check the real
    # displayed colors as well as the raw buffer, including row orientation.
    debug = root / 'cluster'
    debug.mkdir()
    render(player, backend, world, debug, dict(env, PRIMAL_PASS_DEBUG='cluster'))
    pixels = rgba(debug / 'final/frame_0000.png', SIZE)
    for marker, colour in zip(markers, ((235, 2, 253), (19, 17, 159), (122, 244, 221), (221, 218, 239))):
        x, y = marker['pixel']
        offset = (y * SIZE[0] + x) * 4
        marker['cluster_rgb'] = list(pixels[offset:offset+3])
        require(max(abs(a-b) for a, b in zip(marker['cluster_rgb'], colour)) <= 1,
                f'Unexpected cluster debug color at {x},{y}: {marker}')
    result = dict(backend=backend, visible=draw['visible'], gbuffer_markers=markers)
    (root / 'identity.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend', choices=('metal', 'vulkan', 'd3d12'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    check(args.player.resolve(), args.backend, args.output.resolve())

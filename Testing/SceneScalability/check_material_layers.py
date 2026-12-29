"""Exercise real Player material-array limits with a grid of independently textured quads."""
import argparse
import json
import math
from pathlib import Path
from struct import pack, pack_into, unpack_from
import subprocess
import zlib

from check_dispatch_limit import entity, tile
from check_draw_capture import decode, require
from check_player_window import fixture_env, rgba
from report import raw_bytes


SIZE = 512
COUNTS = (15, 16, 17, 31, 32, 33, 203, 257)
NONE = 0xffffffff


def texture(path, rgb, flags=0, alpha=255):
    # One linear RGBA8 TEXR subresource. No image decoder or source files at runtime.
    pixels = zlib.compress(pack('<4I', 16, 16, 64, 1024) + bytes((*rgb, alpha)) * 256)
    path.write_bytes(pack('<4sII7I7I', b'TEXR', 1, 0, 1, 2, 1, 0, 0, 0, 0,
                          16, 16, 1, flags, 1, 28, len(pixels)) + pixels)


def fixture(root, count):
    side = math.ceil(math.sqrt(count))
    pitch = 4.5 / side
    h = .4 * pitch
    # Keep one meshlet, two triangles, one indexed material slot. Replace the
    # normalized LOD header with a cooked scene header so slot 0 is addressable.
    body = bytearray(tile(group=2, n=2)[16:])
    pack_into('<18f', body, 36, -h,-h,0, h,-h,0, h,h,0, -h,-h,0, h,h,0, -h,h,0)
    pack_into('<11f', body, body.index(b'MSHL') + 24, 0,0,0, 0,0,1,1, 0,0,0, math.sqrt(2)*h)
    (root / 'quad.mesh').write_bytes(pack('<3I4s5I', 0, 1, 4, b'tile', 0, 0, 1, 0, 1) + body)
    texture(root / 'flat.texture', (128, 128, 255), 8)
    scene = '# primal-runtime-scene v2\n' + entity('camera', '0 0 -5', 'camera 0 52 0.1 80 1')
    scene += entity('lamp', '0 0 -4', 'light 1 3000 1 1 1 10 0 0 1 v2_rad_half 0 1')
    cells = []
    for i in range(count):
        # Each cell has a distinct RGB8 code and an easily recognisable primary.
        rgb = [0, 0, 0]
        rgb[i % 3], rgb[(i + 1) % 3] = 224 + 4*(i//3 % 8), 2*(i//24)
        texture(root / f'{i}.texture', rgb)
        row, col = divmod(i, side)
        x, y = (col+.5)*pitch - 2.25, 2.25 - (row+.5)*pitch
        binding = f'mesh "quad.mesh"\ntex_material 0 0 "{i}.texture"'
        if i % 2 == 0:
            binding += '\ntex_material 0 1 "flat.texture"'
        scene += entity(f'cell{i}', f'{x} {y} 0', binding)
        cells.append((x, y, bytes(rgb)))
    (root / 'grid.primalrun').write_text(scene)
    world = root / 'grid.primalworld'
    world.write_text('# primal-runtime-world v1\nproject grid\nentry test\nscene test "grid.primalrun"\n')
    return world, cells


def verify(root, cells, paged=False, split=False):
    frame = root / 'draw/frame-1'
    meta = json.loads((frame / 'capture.json').read_text())
    resources = meta['resources']

    def read(name, stage='GI.GBuffer'):
        r, = [r for r in resources if (r['pass'], r['name']) == (stage, name)]
        data = raw_bytes(frame.parent, frame / r['file'])
        require(r['status'] == 'captured' and len(data) == r['bytes'], f'Incomplete {name}')
        return data

    if split:
        # The batched culler exposes the compact list and command of each
        # draw, not the transient scratch storage of a single dispatch.
        require(meta['completion_checked'] and meta['complete'] and meta['engine_frame'] == 0
                and meta['ordinal'] == 1, 'Incomplete paged readback')
        require(sum(r['pass'] == 'Culling.Order' for r in resources) == 4, 'Expected two page draws')
        instances = memoryview(read('draw-instances')).cast('I')
        clusters = memoryview(read('draw-cluster-map')).cast('I')
        require(len(instances) == 48 * len(cells) and len(clusters) == 4 * len(cells), 'Invalid grid map')
        rows = []
        for page, count in enumerate((255, len(cells)-255)):
            draw = unpack_from('<4I', read(f'draw-{page}', 'Culling.Order'))
            ids = memoryview(read(f'ids-{page}', 'Culling.Order')).cast('I')
            require(draw == (384, count, 0, 0) and list(ids) == list(range(len(rows), len(rows)+count)),
                    f'Wrong indirect command or cluster order on page {page}')
            for cid in ids:
                meshlet, owner, mat = clusters[4*cid:4*cid+3]
                require((meshlet, owner) == (0, cid)
                        and list(instances[48*cid+33:48*cid+37]) == [mat, cid, 1, cid],
                        f'Incorrect instance or material on cluster {cid}')
                rows.append(dict(draw_material=mat, page=page))
        textures = {r['name']: r for r in resources if r['pass'] == 'GI.GBuffer'}
    else:
        report = {}
        decode(frame, report)
        rows = report['instances']
        require(len(rows) == len(cells) and all(r['cluster_count'] == r['visible'] == 1 for r in rows),
                'Expected one visible cluster per cell')
        textures = report['gbuffer']
    table = read('draw-material-rows')
    ids = memoryview(read('packed', 'Nanite.Visibility')).cast('I')
    depth = memoryview(read('depth')).cast('f')
    pixels = read('albedo')
    color = textures['albedo']
    width, height = color['width'], color['height']
    visibility, = [r for r in resources if (r['pass'], r['name']) == ('Nanite.Visibility', 'packed')]
    z = textures['depth']
    require(width == height and (width, height) == (z['width'], z['height'])
            == (visibility['width'], visibility['height']) and len(ids) == len(depth) == width * height
            and visibility['format'] == 20 and z['format'] == 78 and color['format'] in (32, 36),
            'Expected matching packed visibility, D32 and 8-bit albedo')
    final = rgba(root / 'final/frame_0000.png', (SIZE, SIZE))
    # Project the known cell centers, independent of draw/compaction order.
    scale = SIZE / (10 * math.tan(math.radians(26)))
    expected, layers = {}, []
    for i, (x, y, rgb) in enumerate(cells):
        u, v = int(SIZE/2 + x*scale), int(SIZE/2 - y*scale)
        # The internal targets can be larger than the final PNG on Retina.
        p = ((2*v+1)*height // (2*SIZE)) * width + (2*u+1)*width // (2*SIZE)
        cid = ids[p] >> 8
        require(ids[p] and cid < len(rows) and cid not in expected, f'Missing or repeated cell {i}')
        material = rows[cid]['draw_material']
        layer, normal, orm = unpack_from('<3I', table, 48 * material)
        require(material and normal == (1 if i % 2 == 0 else NONE) and orm == NONE,
                f'Incorrect binding for cell {i}: {(material, layer, normal, orm)}')
        expected[cid] = rgb[::-1] if color['format'] == 32 else rgb
        offset = 4 * (v * SIZE + u)
        result = list(final[offset:offset+3])
        k = i % 3
        require(result[k] > 80 and result[k] > max(result[:k] + result[k+1:]) + 25,
                f'Unlit or incorrect final cell {i} at {u},{v}: {result}')
        pages = (unpack_from('<I', table, 48 * material + 44)[0] >> 24) & 7
        require(pages == int(paged and i >= 255) and (not split or pages == rows[cid]['page']),
                f'Wrong texture page on cell {i}')
        layers.append(dict(cluster=cid, material=material, page=pages, albedo=layer, normal=normal,
                           rgb=list(rgb), final=result, center=[u, v]))
    require(sorted((r['page'], r['albedo']) for r in layers) ==
            [(i // 255, i % 255 + 1) if paged else (0, i + 1) for i in range(len(cells))],
            'Missing or aliased texture page or layer')
    coverage = [0] * len(cells)
    for p, key in enumerate(ids):
        require(bool(key) == (depth[p] < 1), f'Visibility/depth disagreement at {p}')
        if key:
            cid = key >> 8
            actual = pixels[4*p:4*p+3]
            require((key & 255) in (1, 2) and actual == expected[cid],
                    f'Cluster {cid} at {p%width},{p//width}: got {actual.hex()}, expected {expected[cid].hex()}')
            coverage[cid] += 1
    require(min(coverage) >= 100, 'Insufficient grid coverage')
    (root / 'result.json').write_text(json.dumps(dict(cells=layers, pixels_by_cluster=coverage), indent=2))
    return sum(coverage)


def check(player, backend, root, count):
    root.mkdir(parents=True)
    world, cells = fixture(root, count)
    env = fixture_env(False)
    env.pop('LUMEN_COMPARE_TEXTURE_ROIS', None)
    env.update(PRIMAL_RENDER_SCALE='1', LUMEN_COMPARE_DIR=str(root / 'draw'), LUMEN_COMPARE_FRAMES='1',
               LUMEN_COMPARE_CULL_STAGES='1', LUMEN_COMPARE_PASSES=(
                   'Culling.Result,Culling.AfterExpansion,Culling.AfterOcclusion,GI.GBuffer,Nanite.Visibility'))
    paged = count > 255 and backend in ('metal', 'vulkan')
    split = paged and backend == 'vulkan'
    if split:
        env['LUMEN_COMPARE_PASSES'] = 'Culling.Order,GI.GBuffer,Nanite.Visibility'
    log = root / 'player.log'
    with log.open('wb') as stream:
        run = subprocess.run([player, '--backend', backend, '--debug', '--world', world, '--world-gi',
                              '--offscreen', '--width', str(SIZE), '--height', str(SIZE), '--fixed', '--dryrun', '1',
                              '--record', root / 'final', '--record-frames', '1', '--save-dir', root / 'slots'],
                             cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
    text = log.read_text(errors='replace')
    require(run.returncode == 0 and f'active RHI backend={backend}' in text and '[Vulkan validation] ERROR:' not in text,
            f'Player failure ({run.returncode}), see {log}')
    if paged:
        require('[MaterialArrays] arrays=4 ' in text, 'Second albedo page was not allocated')
    print(backend, count, 'unique albedos, 1 shared normal, covered pixels', verify(root, cells, paged, split), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend', choices=('metal', 'vulkan', 'd3d12'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--counts', nargs='+', type=int, default=COUNTS, choices=COUNTS)
    args = parser.parse_args()
    for count in args.counts:
        check(args.player.resolve(), args.backend, args.output.resolve() / str(count), count)

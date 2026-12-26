"""Check tilted world-space normals across UV and instance reflections on every visible pixel."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from struct import pack, pack_into, unpack_from

from check_dispatch_limit import entity, tile
from check_draw_capture import decode, require
from check_material_layers import texture
from check_meshlet_identity import render, SIZE
from check_player_window import fixture_env, rgba
from report import raw_bytes


TILT = (170, 230, 204)
# Left/right mirror U, top/bottom reflect the instance about X.
CELLS = (('base', 1, 1), ('mirror_u', -1, 1), ('negative_x', 1, -1), ('both', -1, -1))


def quad(u_sign):
    # Face the camera (-Z). In the authored frame dP/dU = +/-X and dP/dV = -Y.
    corners = [(-1, 1), (1, 1), (1, -1), (-1, 1), (1, -1), (-1, -1)]
    body = bytearray(tile(group=2, n=2)[16:])
    pack_into('<II', body, 12, 20, 3)  # static_normal_texture
    elements = bytearray()
    for i, (x, y) in enumerate(corners):
        pack_into('<3f', body, 36 + i*12, .9*x, .9*y, 0)
        # Smooth N=(.6,0,-.8), T=sign(U)*(.8,0,.6). T.z uses bit 2,
        # independent of N.z (bit 1, clear) and handedness (bit 0).
        signs = 4 if u_sign > 0 else 1
        elements += pack('<I4H2f', signs << 24, 52428, 32768,
                         58982 if u_sign > 0 else 6554, 32768, (1 + x*u_sign)/2, (1 - y)/2)
    body[108:108] = elements
    pack_into('<11f', body, body.index(b'MSHL') + 24, 0, 0, 0, 0, 0, -1, 1, 0, 0, 0, 1.28)
    # Two-sided SMAT v2 lets the reflected instance retain its reversed winding.
    header = pack('<3I4s5I', 0, 1, 4, b'tile', 0, 0, 1, 0, 1)
    surface = pack('<2I6f3I4sI', 2, 1, 0, 0, 0, 1, 1, .5, 2, 0, 0, b'SMAT', 52)
    return header + body + surface


def fixture(root):
    texture(root / 'tilt.texture', TILT, 8)
    scene = '# primal-runtime-scene v2\n' + entity('camera', '0 0 -5', 'camera 0 52 0.1 80 1')
    scene += entity('lamp', '0 -4 -4', 'light 1 4000 1 1 1 12 0 0 1 v2_rad_half 0 1')
    for u in (1, -1):
        (root / f'quad{u}.mesh').write_bytes(quad(u))
    for name, u, sx in CELLS:
        scene += entity(name, f'{-1.125*u} {1.125*sx} 0',
                        f'scl {sx} 1 2\nmesh "quad{u}.mesh"\ntex_material 0 1 "tilt.texture"')
    (root / 'grid.primalrun').write_text(scene)
    world = root / 'grid.primalworld'
    world.write_text('# primal-runtime-world v1\nproject grid\nentry test\nscene test "grid.primalrun"\n')
    return world


def unit(rgb):
    v = [2*c - 255 for c in rgb]
    return [c / math.hypot(*v) for c in v]


def measure(histogram, u, sx):
    # For scale (sx,1,2), transform T by the world matrix, N by its
    # inverse transpose. Both reflections preserve the authored B=-Y.
    x, y, z = unit(TILT)
    t = x * u / math.hypot(.8, 1.2)
    n = z / math.hypot(.6, .4)
    reference = (sx*(.8*t + .6*n), -y, 1.2*t - .4*n)
    errors = []
    flips = 0
    for code, count in histogram.items():
        dot = sum(a*b for a, b in zip(reference, unit(code)))
        flips += count if dot <= 0 else 0
        errors.extend([math.degrees(math.acos(max(-1., min(1., dot))))] * count)
    errors.sort()
    n = len(errors)
    median = (errors[(n-1)//2] + errors[n//2]) / 2
    p99 = errors[math.ceil(.99*n)-1]
    return dict(pixels=n, expected=reference, median_deg=median, p99_deg=p99, max_deg=errors[-1],
                flips=flips, passed=median <= .5 and p99 <= 1.5 and errors[-1] <= 3 and flips == 0)


def verify(root):
    frame = root / 'draw/frame-1'
    draw = {}
    decode(frame, draw, require_emission=True)
    rows = draw['instances']
    require(len(rows) == 4 and all(r['visible'] == r['cluster_count'] == 1 and r['surface_flags'] & 4
                                   for r in rows), 'Expected four visible two-sided panels')
    resources = json.loads((frame / 'capture.json').read_text())['resources']

    def read(name, stage='GI.GBuffer'):
        r, = [r for r in resources if (r['pass'], r['name']) == (stage, name)]
        return raw_bytes(frame.parent, frame / r['file'])

    normal = draw['gbuffer']['normal']
    w, h = normal['width'], normal['height']
    ids = memoryview(read('packed', 'Nanite.Visibility')).cast('I')
    depth = memoryview(read('depth')).cast('f')
    values = read('normal')
    require(len(ids) == len(depth) == w*h and normal['format'] in (32, 36)
            and draw['gbuffer']['depth']['format'] == 78, 'Expected matching visibility, D32 and 8-bit normals')
    histograms = [Counter() for _ in rows]
    for p, key in enumerate(ids):
        require(bool(key) == (depth[p] < 1), f'Visibility/depth mismatch at {p}')
        if key:
            rgb = values[p*4:p*4+3]
            histograms[key >> 8][rgb[::-1] if normal['format'] == 32 else rgb] += 1

    instances, table = read('draw-instances'), read('draw-material-rows')
    final = rgba(root / 'final/frame_0000.png', SIZE)
    results = {}
    scale = 1.125 / (10 * math.tan(math.radians(26)))
    for name, u, sx in CELLS:
        x, y = int(w/2 - h*scale*u), int(h/2 - h*scale*sx)
        cid = ids[y*w + x] >> 8
        require(ids[y*w + x] and sum(histograms[cid].values()) >= 100, f'Missing panel {name}')
        world = unpack_from('<16f', instances, cid*192)
        require(abs(world[0] - sx) < 1e-4 and abs(world[10] - 2) < 1e-4 and
                abs(world[12] + 1.125*u) < 1e-4 and
                abs(world[13] - 1.125*sx) < 1e-4, f'Unexpected world transform for {name}')
        material = rows[cid]['draw_material']
        require(unpack_from('<I', table, 48*material + 4)[0] == 1, f'Missing normal layer for {name}')
        offset = 4 * (int(SIZE[1]/2 - SIZE[1]*scale*sx)*SIZE[0] + int(SIZE[0]/2 - SIZE[1]*scale*u))
        results[name] = dict(measure(histograms[cid], u, sx), cluster=cid, final=list(final[offset:offset+3]))
    (root / 'result.json').write_text(json.dumps(results, indent=2))
    for name, r in results.items():
        print(name, r)
    require(all(r['passed'] and max(r['final']) > 0 for r in results.values()), 'T12 normal or lighting failure')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('backend', choices=('metal', 'vulkan', 'd3d12'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True)
    env = fixture_env(False)
    env.pop('LUMEN_COMPARE_TEXTURE_ROIS', None)
    env.update(PRIMAL_RENDER_SCALE='1', LUMEN_COMPARE_DIR=str(root / 'draw'), LUMEN_COMPARE_FRAMES='1',
               LUMEN_COMPARE_CULL_STAGES='1', LUMEN_COMPARE_PASSES=(
                   'Culling.Result,Culling.AfterExpansion,Culling.AfterOcclusion,GI.GBuffer,Nanite.Visibility'))
    render(args.player.resolve(), args.backend, fixture(root), root, env)
    verify(root)

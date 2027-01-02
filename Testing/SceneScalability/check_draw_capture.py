"""Decode one completed Player/Editor frame into a draw-input report.

Set LUMEN_COMPARE_CULL_STAGES=1 and include Culling.AfterExpansion,
Culling.AfterOcclusion, Culling.Result and GI.GBuffer in LUMEN_COMPARE_PASSES.
This checks the GPU inputs to the draw. Pixel coverage and presentation need
their own evidence. The capture's completion check is the readback drain.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Tools' / 'LumenCompare'))
from report import raw_bytes
from summarize_nanite import commands


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_ssr(directory, frame, backend, gallery, orm, resource, data):
    width, height = resource['width'], resource['height']
    require((width, height, resource['format']) == (1920, 1080, 55) and len(data) == width * height * 8,
            'Expected full-resolution RGBA16F SSR')
    # FusionCompositeModule exports the live descriptor list only on Vulkan.
    slot = None
    if backend == 'vulkan':
        inputs = json.loads((directory / 'environment-composite-inputs.json').read_text())
        slot = [b['resource'] for b in inputs['bindings'] if b['binding'] == 3]
        require(inputs['frame'] == frame and slot == [resource['physical']] and slot[0] != inputs['black_resource'],
                'FusionComposite slot 3 does not reference the current SSR output')
    result = dict(sha256=hashlib.sha256(data).hexdigest(), slot3=slot[0] if slot else None)
    if not gallery:
        require(data.count(0) == len(data), 'Unexpected reflection on the fully rough panels')
        return dict(result, all_zero=True)

    # Sample the same 16-pixel grid on all backends, including misses.
    require(len(orm) == width * height * 4, 'Expected full-resolution ORM for SSR')
    hits = samples = 0
    for y in range(8, height, 16):
        for x in range(8, width, 16):
            pixel = struct.unpack_from('<4e', data, (y * width + x) * 8)
            require(all(map(math.isfinite, pixel)) and 0 <= pixel[3] <= 1, f'Invalid SSR at {x},{y}')
            if orm[(y * width + x) * 4 + 1] >= 217:  # roughness >= 0.85
                require(pixel[3] == 0, f'SSR on a rough surface at {x},{y}')
            samples += 1
            hits += pixel[3] > .01 and max(pixel[:3]) > .001
    require(hits, 'No reflected radiance in the gallery')
    return dict(result, samples=samples, hits=hits)


def check_gallery_cards(sc, ordinal, cards, data):
    # Owner 223 in the frozen gallery is lit, but its material arrives after
    # the ring's first three frames. Find it by owner, not by atlas position.
    blocks = sc['radiance_block_count']
    require(sc['assignment_card_count'] == sc['card_count'],
            'Probe assignment does not cover the current gallery card table')
    require(sc['frame'] == ordinal and 0 < blocks * 16 <= len(data) and
            blocks == sc['card_count'] * sc['blocks_per_card'] and
            len(cards) == sc['card_count'] * 64, 'Invalid gallery card range')
    covered = black = late_lit = 0
    for i, (r, g, b, w) in enumerate(struct.iter_unpack('<4f', data[:blocks * 16])):
        require(w in (0, .25, .5, .75, 1) and all(map(math.isfinite, (r, g, b))), 'Invalid card sample')
        if w > 0:
            covered += 1
            black += r == g == b == 0
            owner, = struct.unpack_from('<I', cards, (i // sc['blocks_per_card']) * 64 + 48)
            late_lit += owner == 223 and max(r, g, b) > .01
    require(black, 'Expected covered black blocks in the gallery')
    require(late_lit, 'No lighting on late-captured gallery owner 223')
    return dict(blocks=blocks, covered=covered, black=black, owner223_lit=late_lit)


def check_gallery_gather(camera, normal, pixels, glossy, data):
    # Glossy alpha stores N.V. Reconstruct the view ray at the gather centre,
    # but fetch the normal at the exact source texel, including boundary ties.
    w, h = glossy['width'], glossy['height']
    require((normal['width'], normal['height'], normal['format']) == (1920, 1080, 32)
            and glossy['format'] == 55 and len(data) == w * h * 8, 'Expected BGRA8 normals and RGBA16F glossy')
    view, projection = camera['view'], camera['projection']
    samples = 0
    peak = 0.
    # Avoid striding in phase with the 12-row rounding pattern.
    for y in range(6, h, 13):
        for x in range(6, w, 13):
            alpha, = struct.unpack_from('<e', data, (y * w + x) * 8 + 6)
            if alpha == 0:  # No surface or no probe contribution.
                continue
            sx, sy = (2*x + 1) * 1920 // (2*w), (2*y + 1) * 1080 // (2*h)
            b, g, r = struct.unpack_from('3B', pixels, (sy * 1920 + sx) * 4)
            n = (r - 127.5, g - 127.5, b - 127.5)
            dx, dy = ((2*x + 1)/w - 1) / projection[0], (1 - (2*y + 1)/h) / projection[5]
            v = tuple(-(view[i]*dx + view[i+1]*dy + view[i+2]) for i in (0, 4, 8))
            dot = sum(a*b for a, b in zip(n, v)) / (math.hypot(*n) * math.hypot(*v))
            error = abs(alpha - max(.05, min(1., dot)))
            require(error <= .001, f'Gallery N.V mismatch at {x},{y} from normal {sx},{sy}: {error}')
            peak = max(peak, error)
            samples += 1
    require(samples, 'No valid gallery glossy samples')
    return dict(grid=[w, h], samples=samples, max_error=peak)


def decode(directory, report, require_emission=False, *, ssr_backend=None, gallery=False):
    meta = json.loads((directory / 'capture.json').read_text())
    native = json.loads((directory / 'culling.json').read_text())
    ordinal = meta['ordinal']
    count, refs = native['instances'], native['cluster_refs']
    report.update(ordinal=ordinal, engine_frame=meta['engine_frame'], culling=native)
    require(meta['completion_checked'] and meta['complete'], 'Incomplete GPU readback')
    require(ordinal == native['ordinal'] == meta['engine_frame'] + 1 and directory.name == f'frame-{ordinal}',
            'Capture and culling frame mismatch')

    def read(stage, name):
        matches = [r for r in meta['resources'] if r['pass'] == stage and r['name'] == name]
        require(len(matches) == 1, f'Expected one {stage}/{name}, got {len(matches)}')
        r = matches[0]
        data = raw_bytes(directory.parent, directory / r['file'])
        require(r['status'] == 'captured' and len(data) == r['bytes'] > 0, f'Incomplete {stage}/{name}')
        return r, data

    def words(name, length, stage='Culling.Result', *, capacity=None):
        r, data = read(stage, name)
        # Full culling allocations must hold the worst case, even if only one
        # cluster survives. Decode the written prefix only, never a stale tail.
        if capacity is not None:
            require(len(data) >= capacity * 4, f'Undersized {stage}/{name} for {refs} cluster references')
            if stage == 'Culling.Result':
                report.setdefault('culling_buffer_bytes', {})[name] = len(data)
        require(r['source_offset'] == 0 and len(data) >= length * 4 and
                (stage != 'GI.GBuffer' or len(data) == length * 4), f'Invalid {stage}/{name} range')
        return memoryview(data).cast('I')[:length]

    if gallery:
        sc = json.loads((directory / 'scddgi.json').read_text())
        _, cards = read('SurfaceCache.Policy', 'cards')
        _, data = read('SCDDGI.CardAvgOutput', 'card-radiance')
        report['cards'] = check_gallery_cards(sc, ordinal, cards, data)

    constants = words('constants', 76)
    require(not constants[65] and not any(constants[74:]), 'Nonzero reserved words in culling constants')
    camera = struct.unpack_from('<52f', constants)
    require(all(map(math.isfinite, camera)) and all(any(camera[i:i+16]) for i in (0, 16, 32)),
            'Invalid camera matrices')
    report['camera'] = dict(view=camera[:16], projection=camera[16:32],
                            view_projection=camera[32:48], position=camera[48:52])
    slot, hzb = constants[54:56]
    meshlets = constants[66]
    report['culling_meshlets'] = meshlets
    require(not native['force_pass'] and not constants[63], 'Culling force-pass was enabled')
    require(not hzb or (meshlets and native['hzb_history_valid']), 'Occlusion lacks a valid map or HZB')
    require((slot, hzb, constants[61], constants[62]) ==
            (native['slot'], native['occlusion_enabled'], count, refs), 'Culling constants mismatch')

    expanded = words('cluster-counter', 1)[0]
    visible = words('visible-counter', 1)[0]
    args = commands(words('indirect-args', 20 if constants[68] & 2 else 4).cast('B'))
    report.update(expanded=expanded, visible=visible, indirect_args=args)
    require(visible <= expanded <= refs and sum(n for _, n, _, _ in args) == visible, 'Invalid counters or DrawIndirect')
    require(expanded == words('cluster-counter', 1, 'Culling.AfterExpansion')[0], 'Expansion count changed')
    pairs = words('visible-cluster-list', visible * 2, capacity=refs * 2)
    source = words('input-instances', count * 48)
    instances = words('draw-instances', count * 48, 'GI.GBuffer')
    ref_table = words('input-cluster-refs', refs * 4)
    if meshlets:
        require(meshlets == native['meshlets_before_draw'], 'Culling and draw meshlet counts differ')

    def flatten(owner, meshlet):
        require(owner < count, f'Invalid owner {owner}')
        start, size, _, base = instances[48*owner+34:48*owner+38]
        require(base <= meshlet < base + size, f'Invalid meshlet {meshlet} for owner {owner}')
        return start + meshlet - base

    ids = [flatten(*pairs[i:i+2]) for i in range(0, len(pairs), 2)]
    report['visible_cluster_ids'] = ids
    require(len(set(ids)) == visible and all(i < refs for i in ids), 'Duplicate or out-of-range draw ID')
    iv = words('instance-visibility', count * 4)
    rows = report['instances'] = []
    start = eligible = 0
    for i in range(count):
        j = i * 48
        # RenderSceneSnapshot::InstanceData, excluding padding and SIMD spare lanes.
        geometry, material, offset, size, base = instances[j+32:j+37]
        require(source[j:j+37] == instances[j:j+37] and source[j+38] == instances[j+38],
                f'Culling and draw instance {i} differ')
        require(offset == start and (not size or base == start) and start + size <= refs,
                f'Invalid cluster range at instance {i}')
        passed, index = iv[4*i:4*i+2]
        require(passed in (0, 1) and index == i, f'Invalid visibility at instance {i}')
        first = instances[j+37] if size else None
        require(instances[j+39] == i, f'Bad global owner at {i}')
        bound_material = (0 if material == 0xffffffff else material) if size else None
        rows.append(dict(instance=i, entity=instances[j+38], geometry=geometry, material=material,
                         draw_material=bound_material, cluster_start=start, cluster_count=size,
                         meshlet_start=first, passed_frustum=bool(passed), expanded=0, visible=0))
        for cid in range(start, start + size):
            k = 4 * cid
            require((ref_table[k], ref_table[k+1]) == (geometry, cid)
                    and first + cid - start < (meshlets or refs), f'Bad cluster mapping at {cid}')
        eligible += passed * size
        start += size
    require(start == refs, 'Instance ranges do not cover all cluster references')
    if gallery:
        # The step and portal reuse gallery textures on ordinary built-in boxes.
        # The material row must retain the geometry's tangent convention.
        _, data = read('GI.GBuffer', 'draw-material-rows')
        materials = list(struct.iter_unpack('<12I', data))
        mapped = [materials[r['draw_material']] for r in rows if r['cluster_count']]
        tagged = [m[1] for m in mapped if m[11] & 8]
        legacy = [m[1] for m in mapped if m[1] != 0xffffffff and not (m[11] & 8)]
        require(len(tagged) == 392 and all(0 < layer < 0xffffffff for layer in tagged)
                and len(legacy) == 2 and set(legacy) <= set(tagged),
                'Expected 392 gallery normal maps and two unmarked instances sharing their layers')
        report['tangent_frames'] = dict(qualified=len(tagged), shared_legacy_layers=legacy)

    before, after, final = [words('cluster-visibility', expanded * 12, stage, capacity=refs * 12) for stage in
                            ('Culling.AfterExpansion', 'Culling.AfterOcclusion', 'Culling.Result')]
    seen, kept = set(), set()
    for j in range(0, expanded * 12, 12):
        passed, meshlet, owner = after[j:j+3]
        cid = flatten(owner, meshlet)
        require(before[j] == 1 and before[j+1:j+5] == after[j+1:j+5] and after[j:j+5] == final[j:j+5]
                and after[j+4] == slot and passed in (0, 1) and (passed or hzb), f'Invalid stage row {j//12}')
        require(cid < refs and cid not in seen and rows[owner]['passed_frustum'],
                f'Invalid expanded cluster {cid}')
        seen.add(cid)
        rows[owner]['expanded'] += 1
        rows[owner]['visible'] += passed
        if passed:
            kept.add(cid)
    require(kept == set(ids), 'GPU visibility and compacted draw list differ')
    report['rejected_clusters'] = dict(instance_frustum=refs - eligible, expansion=eligible - expanded,
                                       occlusion=expanded - visible)

    if require_emission:
        table, data = read('GI.GBuffer', 'draw-surface-rows')
        footer, tail = read('GI.GBuffer', 'draw-surface-footer')
        require(len(tail) == 16 and table['physical'] == footer['physical'],
                'SMAT rows and footer must come from one draw binding')
        magic, version, materials, offset = struct.unpack('<4I', tail)
        require((magic, version) == (0x534d4154, 1) and offset == materials * 12
                and table['source_offset'] == offset * 4 == len(data)
                and footer['source_offset'] >= len(data) * 2, 'Invalid SMAT table layout')
        report['surface_table'] = dict(materials=materials, offset=table['source_offset'],
                                       footer=footer['source_offset'])
        for row in rows:
            if not row['visible']:
                continue
            material = row['draw_material']
            require(material < materials, f'Invalid draw material {material} for SMAT')
            flags, *rgb = struct.unpack_from('<I3f', data, material * 48)
            require(all(map(math.isfinite, rgb)), f'Nonfinite emission in SMAT row {material}')
            row.update(surface_flags=flags, surface_emission=rgb)

    if any(r['pass'] == 'DeferredLighting' and r['name'] == 'EnvironmentSpecular' for r in meta['resources']):
        r, data = read('DeferredLighting', 'EnvironmentSpecular')
        require(r['format'] == 55 and len(data) == r['width'] * r['height'] * 8,
                'Expected RGBA16F environment specular')
        # Alpha is a validity mask. A black sample with alpha one still
        # suppresses the probe reflection at composition time.
        report['environment_valid'] = any(data[6::8]) or any(data[7::8])

    textures = report['gbuffer'] = {}
    for name in ('albedo', 'normal', 'orm', 'depth', 'emission'):
        if name == 'emission' and not require_emission and not any(
                r['pass'] == 'GI.GBuffer' and r['name'] == name for r in meta['resources']):
            continue
        r, data = read('GI.GBuffer', name)
        require(r['width'] * r['height'] * r['bpp'] == len(data), f'Invalid {name} texture')
        if gallery and name == 'normal':
            report['gather'] = check_gallery_gather(report['camera'], r, data,
                                                     *read('DDGIGIGather', 'DDGIHalfResGlossy'))
        if ssr_backend and name == 'orm':
            report['ssr'] = check_ssr(directory, meta['engine_frame'], ssr_backend, gallery, data,
                                      *read('SSRPass', 'SSR_Reflection'))
        textures[name] = dict(width=r['width'], height=r['height'], format=r['format'],
                              file=r['file'], sha256=hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frame', type=Path)
    parser.add_argument('--require-emission', action='store_true')
    args = parser.parse_args()
    result = {}
    try:
        decode(args.frame.resolve(), result, args.require_emission)
    except (OSError, KeyError, ValueError, StopIteration) as exc:
        result['error'] = str(exc) or 'Missing archived resource'
    print(json.dumps(result))
    sys.exit(int('error' in result))

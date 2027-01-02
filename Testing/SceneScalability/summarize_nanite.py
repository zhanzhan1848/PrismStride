"""Audit completed main-view GPU draws, one JSON record per frame directory.

Use LUMEN_COMPARE_PASSES=Culling.Order,GI.GBuffer to compare identical views.
PRIMAL_NANITE_FULL_VISIBILITY=1 retains the reference raster. Add Nanite.Visibility
and LUMEN_COMPARE_CULL_STAGES=1 only when inspecting the visibility output itself,
since that requests the extra pass. PRIMAL_NANITE_RASTER_STATS=1 logs how many
times the recorded list was used. Depth coverage cannot measure pixel overdraw.

Each batch publishes one 384-vertex command or five bucket commands.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from struct import iter_unpack, pack, unpack
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Tools' / 'LumenCompare'))
from report import raw_bytes


def commands(data):
    if len(data) not in (16, 80):
        raise ValueError('Invalid indirect argument size')
    args = list(iter_unpack('<4I', data))
    prefix = 0
    for i, (width, count, first, base) in enumerate(args):
        if width != (384 if len(args) == 1 else 24 << i) or first or base != prefix:
            raise ValueError(f'Invalid indirect command {args[i]} at prefix {prefix}')
        prefix += count
    return args


def summarize(frame):
    meta = json.loads((frame / 'capture.json').read_text())
    if not (meta['complete'] and meta['completion_checked']):
        raise ValueError(f'Incomplete capture in {frame}')
    entries = {(r['pass'], r['name']): r for r in meta['resources']}
    if len(entries) != len(meta['resources']):
        raise ValueError(f'Duplicate resource in {frame}')

    def read(stage, name):
        row = entries[stage, name]
        data = raw_bytes(frame.parent, frame / row['file'])
        if row['status'] != 'captured' or row['source_offset'] != 0 or len(data) != row['bytes']:
            raise ValueError(f'Invalid {stage}/{name} in {frame}')
        return data

    stage = 'Culling.Order'
    names = {name for key, name in entries if key == stage}
    suffixes = [''] if 'draw' in names else [f'-{i}' for i in range(len(names) // 2)]
    if not suffixes or names != {prefix + s for prefix in ('draw', 'ids') for s in suffixes}:
        raise ValueError(f'Missing or inconsistent main-view batches in {frame}')

    live = set()
    order = sha256()
    batches = []
    total = refs = vertex_slots = 0
    for suffix in suffixes:
        draws = commands(read(stage, 'draw' + suffix))
        counts = [n for _, n, _, _ in draws]
        count = sum(counts)
        data = read(stage, 'ids' + suffix)
        if len(data) % 8 or count > len(data) // 8:
            raise ValueError(f'Invalid indirect draw{suffix} in {frame}')
        ids = memoryview(data)[:count * 8]
        order.update(ids)
        live.update(iter_unpack('<II', ids))
        batches.append(dict(refs=len(data) // 8, visible=count, counts=counts,
                            widths=[w for w, _, _, _ in draws]))
        refs += len(data) // 8
        total += count
        vertex_slots += sum(w * n for w, n, _, _ in draws)
    out = dict(ordinal=meta['ordinal'], engine_frame=meta['engine_frame'], batches=batches,
               refs=refs, visible=total, unique=len(live), repeated_ids=total - len(live),
               vertex_slots_per_raster=vertex_slots, order_sha256=order.hexdigest())

    # Hash only actual attachments. GPU draw inputs have independent lifetimes.
    textures = {}
    for name in ('depth', 'albedo', 'normal', 'orm', 'emission'):
        row = entries.get(('GI.GBuffer', name))
        if row is None:
            continue
        data = read('GI.GBuffer', name)
        textures[name] = dict(width=row['width'], height=row['height'], format=row['format'],
                              sha256=sha256(data).hexdigest())
        if name == 'depth':
            if row['format'] != 78 or len(data) != 4 * row['width'] * row['height']:
                raise ValueError(f'Invalid D32 attachment in {frame}')
            out['covered_pixels'] = sum(z < 1.0 for z, in iter_unpack('<f', data))
    if textures:
        out['gbuffer'] = textures
    if ('Nanite.Visibility', 'packed') in entries:
        packed = read('Nanite.Visibility', 'packed')
        row = entries['Nanite.Visibility', 'packed']
        if row['format'] != 20 or len(packed) != 4 * row['width'] * row['height']:
            raise ValueError(f'Invalid R32_UInt attachment in {frame}')
        winners = {word >> 8 for word, in iter_unpack('<I', packed) if word}
        out['visibility_winners'] = len(winners)
        out['winners_outside_draw'] = len(winners - live)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', nargs='+', type=Path)
    for directory in parser.parse_args().frames:
        print(json.dumps(summarize(directory)))

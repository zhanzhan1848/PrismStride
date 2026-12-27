"""Compare two same-backend SCDDGI.CardAvgOutput frame directories.

Run moving_geometry.py twice with LUMEN_COMPARE_FRAMES=2,
LUMEN_COMPARE_PASSES=SCDDGI.CardAvgOutput and separate LUMEN_COMPARE_DIRs.
Pass both frame-2 directories here. Unwritten allocation tails are undefined.
"""
import argparse
import json
from pathlib import Path
import struct


def assignment(root):
    capture = json.loads((root / 'capture.json').read_text())
    info = json.loads((root / 'scddgi.json').read_text())
    if not (capture['complete'] and capture['completion_checked'] and
            capture['ordinal'] == info['frame'] and info['inject_enabled']):
        raise ValueError(f'{root}: expected a completed frame with injection enabled')
    buffers = {r['name']: (root / r['file']).read_bytes() for r in capture['resources']
               if r['pass'] == 'SCDDGI.CardAvgOutput' and r['status'] == 'captured'}
    ranges = buffers['contrib-ranges']
    if len(ranges) != 8 * info['probe_count'] or info['assignment_card_count'] != info['card_count']:
        raise ValueError(f'{root}: inconsistent probe or card count')
    end = 0
    for probe, (start, count) in enumerate(struct.iter_unpack('<II', ranges)):
        if start != end or count > 12:
            raise ValueError(f'{root}: invalid compact range at probe {probe}')
        end += count
    blocks = info['radiance_block_count']
    entries = buffers['contrib-list'][:40 * end]
    radiance = buffers['card-radiance'][:16 * blocks]
    if not end or len(entries) != 40 * end or len(radiance) != 16 * blocks:
        raise ValueError(f'{root}: missing active contributions or radiance')
    if any(index >= blocks for index, in struct.iter_unpack('<I36x', entries)):
        raise ValueError(f'{root}: contribution references an inactive block')
    return dict(frame=info['frame'], cards=info['card_count'], ranges=ranges,
                contributions=entries, radiance=radiance)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    old, new = assignment(args.reference), assignment(args.candidate)
    for key in old:
        if old[key] != new[key]:
            raise SystemExit(f'{key} changed')
    print(f"Matched {len(old['ranges']) // 8} probes, {len(old['contributions']) // 40} contributions "
          f"and {old['cards']} cards")

"""Compare two same-backend SCDDGI.CardAvgOutput frame directories.

Run moving_geometry.py twice with LUMEN_COMPARE_FRAMES=2,
LUMEN_COMPARE_PASSES=SCDDGI.CardAvgOutput and separate LUMEN_COMPARE_DIRs.
Pass both frame-2 directories here. Compare active contributions in probe order,
ignoring unwritten allocation tails and unused slots in fixed-stride lists.
"""
import argparse
import json
from pathlib import Path
import struct


def normalize(info, ranges, contributions, radiance):
    """Return the logical assignment from scddgi.json and three raw buffers."""
    stride = info.get('contribution_stride', 0)
    if type(stride) is not int or stride not in (0, 12):
        raise ValueError(f'unsupported contribution_stride {stride!r}')
    probes, cards, blocks = info['probe_count'], info['card_count'], info['radiance_block_count']
    if (not all(type(n) is int and n > 0 for n in (probes, cards, blocks)) or
            len(ranges) != 8 * probes or info['assignment_card_count'] != cards or
            ('blocks_per_card' in info and blocks != cards * info['blocks_per_card'])):
        raise ValueError('inconsistent probe, card or block count')
    if len(radiance) < 16 * blocks:
        raise ValueError('truncated card radiance')

    # Preserve probe boundaries, entry order and all nine SH weights bit for bit.
    compact = bytearray(len(ranges))
    entries = bytearray()
    end = 0
    for probe, (start, count) in enumerate(struct.iter_unpack('<II', ranges)):
        expected = probe * stride if stride else end
        if start != expected or count > 12:
            raise ValueError(f'invalid contribution range at probe {probe}')
        if count and 40 * (start + count) > len(contributions):
            raise ValueError(f'truncated contributions at probe {probe}')
        struct.pack_into('<II', compact, probe * 8, end, count)
        entries.extend(contributions[40 * start:40 * (start + count)])
        end += count
    if not end:
        raise ValueError('missing active contributions')
    if any(index >= blocks for index, in struct.iter_unpack('<I36x', entries)):
        raise ValueError('contribution references an inactive block')
    return dict(frame=info['frame'], cards=cards, ranges=bytes(compact),
                contributions=bytes(entries), radiance=radiance[:16 * blocks])


def assignment(root):
    capture = json.loads((root / 'capture.json').read_text())
    info = json.loads((root / 'scddgi.json').read_text())
    if not (capture['complete'] and capture['completion_checked'] and
            capture['ordinal'] == info['frame'] and info['inject_enabled']):
        raise ValueError(f'{root}: expected a completed frame with injection enabled')

    def read(name):
        rows = [r for r in capture['resources'] if r['pass'] == 'SCDDGI.CardAvgOutput' and r['name'] == name]
        if len(rows) != 1 or rows[0]['status'] != 'captured':
            raise ValueError(f'{root}: expected one captured {name} buffer')
        row = rows[0]
        data = (root / row['file']).read_bytes()
        if len(data) != row.get('bytes', len(data)):
            raise ValueError(f'{root}: incomplete {name} buffer')
        return data

    return normalize(info, read('contrib-ranges'), read('contrib-list'), read('card-radiance'))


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

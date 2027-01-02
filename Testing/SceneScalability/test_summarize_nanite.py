"""Check Culling.Order readback without a GPU."""
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from .summarize_nanite import summarize
else:
    from summarize_nanite import summarize


def capture(*draws):
    with TemporaryDirectory() as tmp:
        frame = Path(tmp)
        resources = []
        for i, (width, count, ids) in enumerate(draws):
            suffix = f'-{i}' if len(draws) > 1 else ''
            for name, data in [('draw' + suffix, pack('<4I', width, count, 0, 0)),
                               ('ids' + suffix, b''.join(pack('<II', 42, v) for v in ids))]:
                (frame / name).write_bytes(data)
                resources.append({'pass': 'Culling.Order', 'name': name, 'file': name,
                                  'status': 'captured', 'source_offset': 0, 'bytes': len(data)})
        (frame / 'capture.json').write_text(json.dumps(dict(
            complete=True, completion_checked=True, resources=resources, ordinal=2, engine_frame=1)))
        return summarize(frame)


class NaniteSummaryTest(unittest.TestCase):
    def test_mixed_width_preserves_original_order_and_counts_slots(self):
        # A full 128-triangle meshlet occupies segments 0..6. The second batch
        # uses the fallback and the third resumes segmentation at a global ID.
        encoded = [0] + [1 | (j << 24) for j in range(7)] + [0xffffffff]
        result = capture((63, 8, encoded), (384, 2, [9, 10]), (63, 2, [11, 11 | (1 << 24)]))
        legacy = capture((384, 5, [0, 1, 9, 10, 11] + [0xffffffff] * 8))
        self.assertEqual(result['order_sha256'], sha256(pack('<10I', 42, 0, 42, 1, 42, 9, 42, 10, 42, 11)).hexdigest())
        for field in ('refs', 'visible', 'unique', 'repeated_ids', 'order_sha256'):
            self.assertEqual(result[field], legacy[field])
        self.assertEqual(result['visible'], 5)
        self.assertEqual(result['segments'], 12)
        self.assertEqual(result['extra_segments'], 7)
        self.assertEqual(result['vertex_slots_per_raster'], 10 * 63 + 2 * 384)
        self.assertEqual(legacy['vertex_slots_per_raster'], 5 * 384)
        self.assertEqual([b['visible'] for b in result['batches']], [2, 2, 1])
        self.assertEqual([b['segments'] for b in result['batches']], [8, 2, 2])

    def test_empty_prefix_and_legacy_repeats(self):
        result = capture((63, 0, [0xffffffff]), (384, 2, [1, 1]))
        self.assertEqual(result['repeated_ids'], 1)
        self.assertEqual(result['segments'], 2)
        self.assertEqual(result['extra_segments'], 0)
        self.assertEqual(result['batches'][1]['vertices_per_cluster'], 384)

    def test_reject_invalid_segment_sequences(self):
        for ids in ([1 << 24], [0, 0], [0, 2 << 24], [0, 1 | (1 << 24)],
                    [j << 24 for j in range(8)]):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, 'Invalid segment'):
                capture((63, len(ids), ids))

    def test_reject_wrong_batch_overflow_and_encoded_fallback(self):
        self.assertEqual(capture((384, 1, [0]), (63, 1, [0]))['repeated_ids'], 1)
        with self.assertRaisesRegex(ValueError, 'Invalid indirect'):
            capture((63, 2, [0]))
        with self.assertRaisesRegex(ValueError, 'Out-of-range'):
            capture((384, 1, [1 << 24]))


if __name__ == '__main__':
    unittest.main()

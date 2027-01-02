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
            for name, data in [('draw' + suffix, width if isinstance(width, bytes) else pack('<4I', width, count, 0, 0)),
                               ('ids' + suffix, b''.join(pack('<II', 42, v) for v in ids))]:
                (frame / name).write_bytes(data)
                resources.append({'pass': 'Culling.Order', 'name': name, 'file': name,
                                  'status': 'captured', 'source_offset': 0, 'bytes': len(data)})
        (frame / 'capture.json').write_text(json.dumps(dict(
            complete=True, completion_checked=True, resources=resources, ordinal=2, engine_frame=1)))
        return summarize(frame)


class NaniteSummaryTest(unittest.TestCase):
    def test_prefix_and_vertex_slots(self):
        counts = (2, 0, 1, 0, 1)
        commands = b''.join(pack('<4I', 24 << i, n, 0, sum(counts[:i])) for i, n in enumerate(counts))
        result = capture((commands, 4, [7, 8, 10, 1 << 24, 99]), (384, 1, [7]))
        self.assertEqual(result['vertex_slots_per_raster'], 2 * 24 + 96 + 2 * 384)
        self.assertEqual(result['visible'], 5)
        self.assertEqual(result['repeated_ids'], 1)
        self.assertEqual(result['batches'][0]['counts'], list(counts))
        self.assertEqual(result['order_sha256'], sha256(pack('<10I', 42, 7, 42, 8, 42, 10, 42, 1 << 24, 42, 7)).hexdigest())
        for bad in (commands[:-16], commands[:-4] + pack('<I', 4), commands[16:] + commands[:16]):
            with self.assertRaisesRegex(ValueError, 'Invalid indirect'):
                capture((bad, 4, [7, 8, 10, 9]))

    def test_reject_overflow(self):
        with self.assertRaisesRegex(ValueError, 'Invalid indirect'):
            capture((384, 2, [0]))


if __name__ == '__main__':
    unittest.main()

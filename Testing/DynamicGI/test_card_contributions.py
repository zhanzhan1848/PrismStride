"""CPU-only coverage of compact and fixed-stride Surface Cache captures."""
import struct
import unittest

if __package__:
    from .check_card_contributions import normalize
else:
    from check_card_contributions import normalize


def ranges(*pairs):
    return b''.join(struct.pack('<II', start, count) for start, count in pairs)


class CardContributionsTest(unittest.TestCase):
    def setUp(self):
        self.info = dict(frame=2, probe_count=3, card_count=1, assignment_card_count=1,
                         blocks_per_card=16, radiance_block_count=16)
        self.fixed = dict(self.info, contribution_stride=12)
        self.compact_ranges = ranges((0, 2), (2, 0), (2, 1))
        self.fixed_ranges = ranges((0, 2), (12, 0), (24, 1))
        self.a, self.b, self.c = [struct.pack('<I9f', i, *([i * 0.125] * 9)) for i in (15, 0, 4)]
        self.compact_entries = self.a + self.b + self.c
        # Inactive slots deliberately contain invalid block indices.
        self.fixed_entries = self.a + self.b + b'\xff' * (22 * 40) + self.c
        self.radiance = bytes(16 * 16)

    def test_compact_historical_and_fixed_match(self):
        expected = normalize(self.info, self.compact_ranges, self.compact_entries, self.radiance)
        self.assertEqual(expected, normalize(dict(self.info, contribution_stride=0), self.compact_ranges,
                                             self.compact_entries + bytes(40), self.radiance))
        self.assertEqual(expected, normalize(self.fixed, self.fixed_ranges,
                                             self.fixed_entries + b'\xff' * 440, self.radiance + bytes(16)))

    def test_full_row_can_be_followed_by_empty_rows(self):
        active = (self.a + self.b + self.c) * 4
        expected = normalize(self.info, ranges((0, 12), (12, 0), (12, 0)), active, self.radiance)
        self.assertEqual(expected, normalize(self.fixed, ranges((0, 12), (12, 0), (24, 0)),
                                             active + b'\xff' * 960, self.radiance))

    def test_comparison_preserves_order_boundaries_weights_and_radiance(self):
        expected = normalize(self.info, self.compact_ranges, self.compact_entries, self.radiance)
        for records, entries, radiance in (
                (self.fixed_ranges, self.b + self.a + self.fixed_entries[80:], self.radiance),
                (ranges((0, 1), (12, 1), (24, 1)), self.a + bytes(440) + self.b + bytes(440) + self.c,
                 self.radiance),
                (self.fixed_ranges, self.fixed_entries[:-1] + b'\xff', self.radiance),
                (self.fixed_ranges, self.fixed_entries, self.radiance[:-1] + b'\xff')):
            self.assertNotEqual(expected, normalize(self.fixed, records, entries, radiance))

    def test_unsupported_layout(self):
        for value in (-1, 1, 11, 13, '12', None, False):
            with self.subTest(stride=value), self.assertRaisesRegex(ValueError, 'stride'):
                normalize(dict(self.info, contribution_stride=value), self.compact_ranges,
                          self.compact_entries, self.radiance)

    def test_bad_ranges(self):
        for info, records in (
                (self.info, self.fixed_ranges),
                (self.fixed, self.compact_ranges),
                (self.info, ranges((0, 2), (2, 0), (1, 1))),
                (self.fixed, ranges((0, 2), (11, 0), (24, 1))),
                (self.fixed, ranges((0, 13), (12, 0), (24, 1))),
                (self.info, ranges((0, 13), (13, 0), (13, 1))),
                (self.fixed, self.fixed_ranges[:-1]),
                (self.fixed, ranges((0, 0), (12, 0), (24, 0)))):
            with self.subTest(records=records), self.assertRaises(ValueError):
                normalize(info, records, self.fixed_entries, self.radiance)

    def test_missing_records_and_inactive_references(self):
        for info, records, entries in ((self.info, self.compact_ranges, self.compact_entries),
                                       (self.fixed, self.fixed_ranges, self.fixed_entries)):
            with self.assertRaisesRegex(ValueError, 'inactive block'):
                normalize(info, records, entries[:-40] + struct.pack('<I36x', 16), self.radiance + bytes(16))
            with self.assertRaisesRegex(ValueError, 'truncated contributions'):
                normalize(info, records, entries[:-1], self.radiance)
            with self.assertRaisesRegex(ValueError, 'truncated card radiance'):
                normalize(info, records, entries, self.radiance[:-1])


if __name__ == '__main__':
    unittest.main()

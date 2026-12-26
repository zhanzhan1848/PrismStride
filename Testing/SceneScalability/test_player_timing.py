"""An encoder can have a long gap between its vertex and fragment work."""
import unittest

if __package__:
    from .check_player_timing import encoder_intervals
else:
    from check_player_timing import encoder_intervals


class EncoderTimingTest(unittest.TestCase):
    def test_intervals_require_a_complete_pair_and_fresh_slot(self):
        audit = dict(frame=120, slot=0, scene_epoch=7)
        graph = dict(graph=1)
        trace = dict(frame=120, slot=0, epoch=7, graph=1, serial=41, valid=True,
                     ranges=[[2, "Tone", 0, "vertex", 1000, 5000],
                             [2, "Tone", 0, "fragment", 8000000, 8165000]])
        previous = {}
        for bad in (dict(slot=1), dict(ranges=trace["ranges"][:1])):
            with self.assertRaises(ValueError):
                encoder_intervals(trace | bad, graph, audit, {"Tone"}, 1, previous)
        self.assertEqual(encoder_intervals(trace, graph, audit, {"Tone"}, 1, previous),
                         {"encoder.2.Tone.0.vertex_ms": 0.004, "encoder.2.Tone.0.fragment_ms": 0.165})
        # A new slot serial alone cannot turn stale nonzero samples into work.
        with self.assertRaises(ValueError):
            encoder_intervals(trace | dict(serial=42), graph, audit, {"Tone"}, 1, previous)

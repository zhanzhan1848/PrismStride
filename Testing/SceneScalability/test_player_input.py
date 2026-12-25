"""Exercise the motion trace without a window or GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from .check_player_input import check
else:
    from check_player_input import check


class PlayerInputTest(unittest.TestCase):
    def test_held_key_requires_new_camera_and_display_frames(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'clock.csv').write_text('render_frame,step_count,last_step,render_ok,blit_ok\n' +
                                            ''.join(f'{n},1,{n},1,1\n' for n in range(1, 5)))
            trace = """[Player.InputEdge] edge=1 pressed=1 event_ns=11 pump_ns=12
[Player.InputPoll] render_frame=2 edge=1 edges=1 poll_ns=13
[Player.InputLogic] render_frame=3 edge=1 boundary_steady_ns=300
[Player.InputEdge] edge=2 pressed=0 event_ns=31 pump_ns=32
[Player.InputPoll] render_frame=4 edge=2 edges=1 poll_ns=33
[Player.InputLogic] render_frame=4 edge=2 boundary_steady_ns=400
"""
            for n, x in enumerate((0, 1, 2, 2), 1):
                trace += (f'[Player.InputFrame] render_frame={n} logic_step={n} camera=1 '
                          f'x={x} y=0 z=0 render_ok=1 blit_ok=1\n'
                          f'[WorldGI.Displayed] id={n} actual_ns={10*n} submit_ns={10*n-1}\n')
            log = root / 'player.log'
            log.write_text(trace)
            self.assertEqual(check(root, 1)['presses'][0]['frame'], 2)
            # Corrupt only the second moving frame. Checking the press alone misses both failures.
            for old, new, reason in [('x=2', 'x=1', 'Camera motion'), ('actual_ns=30', 'actual_ns=0', 'display')]:
                log.write_text(trace.replace(old, new, 1))
                with self.assertRaisesRegex(ValueError, reason):
                    check(root, 1)


if __name__ == '__main__':
    unittest.main()

"""Exercise the motion trace without a window or GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from .check_player_input import check, mac_display_coverage
else:
    from check_player_input import check, mac_display_coverage


class PlayerInputTest(unittest.TestCase):
    def test_substituted_callback_is_not_first_display(self):
        result = mac_display_coverage({1: 42, 2: 20, 3: 30}, {1: 0, 2: 20, 3: 30}, launch_ns=5)
        self.assertEqual(result, dict(matched_reports=2, first_displayed_frame=2,
                                      launch_to_first_display_ms=15 / 1e6))

    def test_first_control_needs_native_display_focus_and_same_world_tick(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'clock.csv').write_text('render_frame,step_count,last_step,render_ok,blit_ok,dropped_steps\n' +
                                            ''.join(f'{n},1,{n},1,1,0\n' for n in range(1, 6)))
            trace = '[Player.NativeTiming] source=CAMetalLayer\n[Player.Stage] kind=startup_ready\n'
            for n, x in enumerate((0, 0, 0, 1, 1), 1):
                trace += (f'[Player.InputFocus] render_frame={n} active=1 key_window={int(n != 2)} '
                          f'input_responder=1 poll_ns={10*n-2}\n'
                          f'[Player.Stage] kind=frame frame={n} step={n} steps=1 scheduled=1 camera=1 '
                          f'gen=1 poll_gen=1 first_tick_gen={int(n != 3)} active=1 pending_materials=0 render_ok=1 blit_ok=1\n'
                          f'[Player.InputFrame] render_frame={n} logic_step={n} camera=1 x={x} y=0 z=0 render_ok=1 blit_ok=1\n'
                          f'[Player.NativeDisplay] id={n} actual_ns={10*n if n > 1 else 0}\n'
                          f'[WorldGI.Displayed] id={n} actual_ns={10*n} queried_id={n+1}\n')
            for edge, n in enumerate((4, 5), 1):
                trace += (f'[Player.InputEdge] edge={edge} pressed={edge%2} event_ns={10*n-4} pump_ns={10*n-3}\n'
                          f'[Player.InputPoll] render_frame={n} edge={edge} edges=1 poll_ns={10*n-2}\n'
                          f'[Player.InputLogic] render_frame={n} edge={edge} boundary_steady_ns={100*n}\n')
            log = root / 'player.log'
            log.write_text(trace)
            result = check(root, 1, launch_ns=5)
            self.assertEqual(result['first_displayed_frame'], 2)
            self.assertEqual(result['first_control_displayed_frame'], 4)
            self.assertEqual(result['launch_to_first_control_display_ms'], 35 / 1e6)
            log.write_text(trace.replace('pending_materials=0', 'pending_materials=1'))
            result = check(root, 1, launch_ns=5)
            self.assertIsNone(result['first_control_displayed_frame'])
            self.assertNotIn('launch_to_first_control_display_ms', result)

    def test_held_key_requires_new_camera_and_display_frames(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = root / 'clock.csv'
            rows = 'render_frame,step_count,last_step,render_ok,blit_ok,dropped_steps\n' + ''.join(
                f'{n},1,{n},1,1,{int(n == 1)}\n' for n in range(1, 5))
            clock.write_text(rows)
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
            sample = check(root, 1)['presses'][0]
            self.assertEqual(sample['frame'], 2)
            self.assertAlmostEqual(sample['event_to_poll_ms'] + sample['poll_to_display_ms'], sample['latency_ms'])
            log.write_text(trace + '[SavePNG] frame_1.png\n')
            with self.assertRaisesRegex(ValueError, 'synchronous capture'):
                check(root, 1)
            log.write_text(trace)
            # The startup drop is outside the press window. A drop on release is not.
            clock.write_text(rows.replace('4,1,4,1,1,0', '4,1,4,1,1,1'))
            with self.assertRaisesRegex(ValueError, 'dropped simulation steps'):
                check(root, 1)
            clock.write_text(rows)
            # Corrupt only the second moving frame. Checking the press alone misses both failures.
            for old, new, reason in [('x=2', 'x=1', 'Camera motion'), ('actual_ns=30', 'actual_ns=0', 'display')]:
                log.write_text(trace.replace(old, new, 1))
                with self.assertRaisesRegex(ValueError, reason):
                    check(root, 1)

            # All driver times remain strictly increasing even when a callback
            # supplies a positive substitute for an undisplayed drawable.
            native = '[Player.NativeTiming] source=CAMetalLayer\n' + ''.join(
                f'[Player.NativeDisplay] id={n} actual_ns={10*n}\n' for n in range(1, 5))
            log.write_text(trace + native)
            self.assertEqual(check(root, 1)['native_zero_reports'], 0)
            log.write_text(trace + native.replace('id=3 actual_ns=30', 'id=3 actual_ns=0'))
            with self.assertRaisesRegex(ValueError, 'native display at frame 3'):
                check(root, 1)

            # The Win32 window-message clock and the Player steady clock have
            # unrelated epochs. Match the first moving frame to physical QPC.
            trace = trace.replace('pump_ns=', 'source=win32_dispatch pump_ns=')
            trace = trace.replace('boundary_steady_ns=300', 'keys=1 boundary_steady_ns=300')
            trace = trace.replace('boundary_steady_ns=400', 'keys=0 boundary_steady_ns=400')
            log.write_text('\n'.join(line for line in trace.splitlines() if 'WorldGI.Displayed' not in line))
            qpc = dict(posted_qpc=[10100, 10300], present_qpc={2: 10120, 4: 10320}, qpc_hz=10000,
                       displayed_qpc={1: 10050, 2: 10150, 3: 10250, 4: 10350})
            self.assertEqual(check(root, 1, win32=qpc)['p95_ms'], 5)
            qpc['present_qpc'][2] = 10099
            with self.assertRaisesRegex(ValueError, 'Unmatched Win32'):
                check(root, 1, win32=qpc)


if __name__ == '__main__':
    unittest.main()

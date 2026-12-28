"""Match isolated movement presses to camera changes and first displayed Player frames.

Use PRIMAL_PLAYER_PRESENT_TIMING=1, plus PRIMAL_VK_PRESENT_TIMING=1 on
MoltenVK, and --clock-trace. The script expects separate press/release
pairs on an otherwise stationary, unobstructed camera. Each interval from
press through release requires real display reports. Startup and drain gaps
are counted separately. Enable PRIMAL_PLAYER_STAGE_TIMING=1 for the first
displayed frame with keyboard focus and a same-world tick on macOS.
Camera telemetry cannot verify image content.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re


def reject_capture(directory, log):
    capture_tags = ('[player] record', '[StrictCapture]', '[SavePNG]', '[NeuralCapture] initialized')
    if (any(tag in log for tag in capture_tags) or
            any(directory.rglob('capture.json')) or any(directory.rglob('*.png'))):
        raise ValueError('synchronous capture in timing run')


def native_display_times(log):
    """Pair a no-drop MoltenVK Player run with its own drawable ordinals."""
    if '[Player.NativeTiming]' not in log:
        if '[PlayerVulkanSurface] vkCreateSwapchainKHR device=Apple' in log:
            raise ValueError('Missing native display audit for MoltenVK')
        return None
    times = {}
    for frame, stamp in re.findall(r'\[Player.NativeDisplay\] id=(\d+) actual_ns=(\d+)', log):
        n = int(frame)
        if n in times:
            raise ValueError(f'Duplicate native display at frame {n}')
        times[n] = int(stamp)
    return times


def verify_drawable(native, n, actual_ns):
    # The driver can substitute callback time when presentedTime is zero.
    if native is not None and (not native.get(n) or native[n] != actual_ns):
        raise ValueError(f'Missing or mismatched native display at frame {n}')


def mac_display_coverage(times, native, launch_ns=None):
    # Keep raw driver counts separate. Metal reports drawable times directly.
    # MoltenVK can report a callback for a skipped drawable, even out of order.
    matched = [n for n, t in times.items() if t > 0 and (native is None or native.get(n) == t)]
    first = min(matched, default=None)
    coverage = dict(matched_reports=len(matched), first_displayed_frame=first)
    if launch_ns is not None and first is not None:
        if not 0 < launch_ns < times[first]:
            raise ValueError('Display time does not follow Player launch')
        coverage['launch_to_first_display_ms'] = (times[first] - launch_ns) / 1e6
    return coverage


def first_control_frame(rows, frames, focus, stages, displayed, native):
    """Match keyboard readiness at poll time, independently of the first key press."""
    for n, row in enumerate(rows, 1):
        poll, stage, report = focus.get(n), stages.get(n), displayed.get(n)
        if not poll or not stage or not report:
            continue
        if not (poll['active'] == poll['key_window'] == poll['input_responder'] == '1'
                and stage['active'] == stage['render_ok'] == stage['blit_ok'] == '1'
                and stage['poll_gen'] == stage['first_tick_gen'] == stage['gen'] != '0'
                and stage['steps'] == stage['scheduled'] == row['step_count'] != '0'
                and stage['step'] == row['last_step'] == frames[n]['logic_step']
                and stage['camera'] == frames[n]['camera']
                and stage.get('pending_materials') == '0'):
            continue
        # AppKit poll and native drawable times share the host clock. Stage
        # timestamps are steady-clock values and are never subtracted here.
        start, end = int(poll['poll_ns']), int(report['actual_ns'])
        if native is None:
            if 0 < start <= int(report.get('submit_ns', 0)) <= end:
                return n
        elif 0 < start < end and native.get(n) == end and int(report.get('queried_id', 0)) >= n:
            return n
    return None


def check(directory, presses, *, win32=None, launch_ns=None):
    log = (directory / 'player.log').read_text(errors='replace')
    reject_capture(directory, log)
    rows = list(csv.DictReader((directory / 'clock.csv').read_text().splitlines()))
    if not rows or any(int(r['render_frame']) != i or r['render_ok'] != '1' or r['blit_ok'] != '1'
                       for i, r in enumerate(rows, 1)):
        raise ValueError('Frame or window submission missing')

    def records(tag, key, kind=None):
        result = {}
        for line in re.findall(re.escape('[' + tag + ']') + r' (.*)', log):
            fields = dict(re.findall(r'(\w+)=([^ ]+)', line))
            if kind is not None and fields.get('kind') != kind:
                continue
            index = int(fields[key])
            if index in result:
                raise ValueError(f'Duplicate {tag} {key}={index}')
            result[index] = fields
        return result

    events = records('Player.InputEdge', 'edge')
    polls = records('Player.InputPoll', 'edge')
    logic = records('Player.InputLogic', 'edge')
    frames = records('Player.InputFrame', 'render_frame')
    # For Win32, PostMessage and PresentMon use raw QPC. The independently
    # checked steady-clock event/poll fields never enter this subtraction.
    displayed = records('WorldGI.Displayed', 'id') if win32 is None else win32['displayed_qpc']
    if (presses < 1 or events.keys() != set(range(1, 2 * presses + 1))
            or events.keys() != polls.keys() or events.keys() != logic.keys()):
        raise ValueError('Missing or coalesced movement edges')
    if frames.keys() != set(range(1, len(rows) + 1)) or not displayed.keys() <= frames.keys():
        raise ValueError('Camera or display report does not match submission trace')

    times = {n: int(d['actual_ns']) for n, d in displayed.items()} if win32 is None else displayed
    native = native_display_times(log) if win32 is None else None
    reversed_ids = sorted(n for n, t in times.items() if 0 < t <= times.get(n - 1, 0))
    edges = {}
    last_frame = 1
    last_event = last_logic_frame = last_boundary = 0
    for edge in range(1, 2 * presses + 1):
        ev, poll = events[edge], polls[edge]
        n = int(poll['render_frame'])
        if int(ev['pressed']) != edge % 2 or poll['edges'] != '1' or not last_frame < n <= len(rows):
            raise ValueError(f'Expected a single press or release at edge {edge}')
        # The camera uses the current poll. Simulation consumes the edge on a
        # fixed-step boundary, possibly later and on a different clock.
        logic_frame = int(logic[edge]['render_frame'])
        boundary = int(logic[edge]['boundary_steady_ns'])
        if not (max(n, last_logic_frame) <= logic_frame <= len(rows) and int(rows[logic_frame - 1]['step_count']) > 0
                and last_boundary < boundary):
            raise ValueError(f'Invalid logic consumption at edge {edge}')
        event_ns = int(ev['event_ns'])
        if not (last_event < event_ns <= int(ev['pump_ns']) <= int(poll['poll_ns'])):
            raise ValueError(f'Invalid input timing at edge {edge}')
        if win32 is not None:
            post = win32['posted_qpc'][edge - 1]
            if (ev.get('source') != 'win32_dispatch' or int(logic[edge]['keys']) != (1, 0, 4, 0, 2, 0, 8, 0)[edge - 1]
                    or not 0 < post <= win32['present_qpc'][n] <= times[n]
                    or (edge > 1 and post <= win32['posted_qpc'][edge - 2])):
                raise ValueError(f'Unmatched Win32 message or Present at edge {edge}')
        edges[n] = edge
        last_frame, last_event = n, event_ns
        last_logic_frame, last_boundary = logic_frame, boundary

    if any(int(row['dropped_steps']) for row in rows[min(edges) - 1:last_frame]):
        raise ValueError('dropped simulation steps during motion')

    samples = []
    held = False
    previous = None
    for n, row in enumerate(rows, 1):
        current = frames[n]
        if (current['camera'] != frames[1]['camera'] or current['logic_step'] != row['last_step']
                or current['render_ok'] != '1' or current['blit_ok'] != '1'):
            raise ValueError(f'Camera receipt mismatch at frame {n}')
        edge = edges.get(n)
        if edge:
            held = bool(edge % 2)
        position = tuple(float(current[k]) for k in 'xyz')
        moved = previous is not None and previous != position
        if not all(map(math.isfinite, position)) or moved != held:
            raise ValueError(f'Camera motion does not match input at frame {n}')
        if win32 is not None and (held or edge):
            if not 0 < times.get(n - 1, 0) < times.get(n, 0):
                raise ValueError(f'Missing or reversed screen time at frame {n}')
            if edge and held:
                ticks = times[n] - win32['posted_qpc'][edge - 1]
                samples.append(dict(edge=edge, frame=n, step=int(current['logic_step']),
                                    logic_input_frame=int(logic[edge]['render_frame']), positions=[previous, position],
                                    latency_ms=ticks * 1000 / win32['qpc_hz']))
        elif held or edge:
            actual_ns = times.get(n, 0)
            verify_drawable(native, n - 1, times.get(n - 1, 0))
            verify_drawable(native, n, actual_ns)
            # Vulkan reports present IDs without a host submission time.
            report = displayed.get(n, {})
            if not (0 < times.get(n - 1, 0) < actual_ns and
                    (not edge or int(polls[edge]['poll_ns']) < actual_ns)):
                raise ValueError(f'Invalid, skipped or nonmonotonic display at frame {n}')
            if 'submit_ns' in report:
                submit_ns = int(report['submit_ns'])
                if not (0 < submit_ns <= actual_ns and (not edge or int(polls[edge]['poll_ns']) <= submit_ns)):
                    raise ValueError(f'Invalid submission at frame {n}')
            elif int(report.get('queried_id', 0)) < n:
                raise ValueError(f'Missing submission or invalid display query at frame {n}')
            if edge and held:
                event_ns = int(events[edge]['event_ns'])
                poll_ns = int(polls[edge]['poll_ns'])
                samples.append(dict(edge=edge, frame=n, step=int(current['logic_step']),
                                    logic_input_frame=int(logic[edge]['render_frame']), positions=[previous, position],
                                    event_to_poll_ms=(poll_ns - event_ns) / 1e6,
                                    poll_to_display_ms=(actual_ns - poll_ns) / 1e6,
                                    event_ns=event_ns, actual_ns=actual_ns, latency_ms=(actual_ns - event_ns) / 1e6))
        previous = position
    ordered = sorted(s['latency_ms'] for s in samples)
    expected = len(rows) if win32 is None else max(edges) - min(edges) + 2
    coverage = mac_display_coverage(times, native, launch_ns) if win32 is None else {}
    if win32 is None:
        first = first_control_frame(rows, frames, records('Player.InputFocus', 'render_frame'),
                                    records('Player.Stage', 'frame', 'frame'), displayed, native)
        coverage['first_control_displayed_frame'] = first
        if first is not None and launch_ns is not None:
            coverage['launch_to_first_control_display_ms'] = (times[first] - launch_ns) / 1e6
    return dict(presses=samples, p95_ms=ordered[math.ceil(.95 * len(ordered)) - 1],
                **coverage,
                submitted=len(rows), displayed_reports=len(displayed),
                skipped_reports=sum(t <= 0 for t in times.values()), missing_reports=expected - len(times),
                nonmonotonic_reports=reversed_ids,
                native_zero_reports=None if native is None else sum(t == 0 for t in native.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--presses', type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.presses), indent=2))

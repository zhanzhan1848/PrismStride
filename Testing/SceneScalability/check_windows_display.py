"""Match a single Player swap chain to PresentMon v1 QPC events. No input or image capture."""
import argparse
import bisect
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

from check_player_timing import WINDOW, distribution
from check_player_window import fixture_env


def match(log, events, pid):
    calls = re.findall(r'\[Player.PresentQPC\] id=(\d+) pid=(\d+) begin=(\d+) end=(\d+) hz=(\d+) ok=(\d+)', log)
    starts, ends = [], []
    for i, fields in enumerate(calls, 1):
        frame, process, begin, end, frequency, ok = map(int, fields)
        if (frame != i or process != pid or not ok or not 0 < begin <= end
                or (ends and begin <= ends[-1]) or frequency <= 0 or frequency != int(calls[0][4])):
            raise ValueError(f'invalid Present bracket at frame {i}')
        starts.append(begin)
        ends.append(end)
    if len(calls) != 724:
        raise ValueError(f'only {len(calls)} Present brackets')

    # QPCTime is the start of Present in v1. CPUStartQPC from v2 is a
    # different event. Never infer the source frame from CSV row order.
    chains, shown = set(), {}
    unmatched = dropped = 0
    for row in events:
        tick = int(row['QPCTime'])
        if not starts[WINDOW.start - 2] <= tick <= ends[WINDOW.stop - 2]:
            continue
        chains.add(row['SwapChainAddress'])
        frame = bisect.bisect_right(starts, tick)
        if tick > ends[frame - 1]:
            unmatched += 1
            continue
        if frame in shown:
            raise ValueError(f'multiple Present events for frame {frame}')
        if row['Dropped'] != '0' or row['msUntilDisplayed'] in ('NA', ''):
            dropped += 1
            shown[frame] = None
            continue
        delay = float(row['msUntilDisplayed'])
        if not math.isfinite(delay) or delay <= 0:
            raise ValueError(f'invalid display delay at frame {frame}')
        shown[frame] = tick + round(delay * frequency / 1000)
    if len(chains) != 1 or not int(next(iter(chains)), 16) or unmatched or dropped or len(shown) != len(WINDOW) + 1:
        raise ValueError(f'chains={len(chains)} matched={len(shown)} unmatched={unmatched} dropped_or_unknown={dropped}')
    intervals = [(shown[i] - shown[i - 1]) * 1000 / frequency for i in WINDOW]
    if min(intervals) <= 0:
        raise ValueError('repeated or reversed screen time')
    return dict(pid=pid, chain=next(iter(chains)), interval_ms=distribution(intervals),
                displayed_qpc=shown, qpc_hz=frequency)


def capture(args, folder, scratch):
    folder.mkdir(parents=True)
    env = fixture_env(False)
    for key in ('PRIMAL_PLAYER_PRESENT_TIMING', 'PRIMAL_PRESENT_CAPTURE_PNG', 'PRIMAL_PRESENT_CAPTURE_FRAME',
                'LUMEN_COMPARE_DIR'):
        env.pop(key, None)
    env['PRIMAL_PLAYER_PRESENT_QPC'] = '1'
    cmd = [args.player, '--backend', args.backend, '--world-gi', '--world', args.rooms / 'panel-world/project.primalworld',
           '--fixed', '--width', '1920', '--height', '1080', '--dryrun', '724', '--clock-trace', folder / 'clock.csv']
    log, trace = folder / 'player.log', scratch / (folder.name + '.csv')
    with log.open('wb') as output, subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT, env=env) as player:
        monitor = [args.presentmon, '--process_id', str(player.pid), '--session_name', f'Primal-{scratch.name}-{player.pid}',
                   '--output_file', trace, '--no_track_input', '--no_track_gpu', '--no_console_stats',
                   '--v1_metrics', '--qpc_time', '--terminate_on_proc_exit', '--timed', '180', '--terminate_after_timed']
        try:
            subprocess.run(monitor, check=True, timeout=200, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if player.wait(timeout=15):
                raise RuntimeError('Player failed')
        finally:
            if player.poll() is None:
                player.terminate()
    text = log.read_text(errors='replace')
    if f'active RHI backend={args.backend}' not in text:
        raise ValueError('wrong backend')
    with (folder / 'clock.csv').open() as stream:
        frames = list(csv.DictReader(stream))
    if len(frames) != 724 or any(int(r['render_frame']) != i or r['render_ok'] != '1' or r['blit_ok'] != '1'
                                 for i, r in enumerate(frames, 1)):
        raise ValueError('failed or incomplete Player submission')
    with trace.open(encoding='utf-8-sig', newline='') as stream:
        events = list(csv.DictReader(stream))
    if not events or any(int(row['ProcessID']) != player.pid for row in events):
        raise ValueError('missing or unrelated Player events')
    # Keep only timing fields from the verified PID, even on a failed match.
    with (folder / 'present.csv').open('w', newline='') as stream:
        columns = ['ProcessID', 'SwapChainAddress', 'PresentMode', 'QPCTime', 'Dropped', 'msUntilDisplayed']
        writer = csv.DictWriter(stream, columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(events)
    result = match(text, events, player.pid)
    (folder / 'display.json').write_text(json.dumps(result, indent=2))
    print(args.backend, folder.name, result['interval_ms'])
    return result['interval_ms']['p95']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('player', 'rooms', 'presentmon', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('backend', choices=['d3d12', 'vulkan'])
    args = parser.parse_args()
    report = dict(measurement='fixed_step_display_intervals', backend=args.backend)
    try:
        with tempfile.TemporaryDirectory() as scratch:
            p95 = [capture(args, args.output / name, Path(scratch)) for name in ('a1', 'a2')]
    except subprocess.CalledProcessError as error:
        # PresentMon also warns about restricted process queries. Only a trace
        # session denial establishes that ETW access blocked measurement.
        denied = re.search(rb'failed to start trace session:\s*(?:access (?:is )?denied|ERROR_ACCESS_DENIED)\b',
                           error.output, re.IGNORECASE)
        report.update(status='failed', reason='etw_access_denied' if denied else 'presentmon_failed',
                      exit_code=error.returncode)
    except subprocess.TimeoutExpired:
        report.update(status='failed', reason='capture_timeout')
    else:
        report.update(p95_ms=p95, p95_absolute_noise_ms=abs(p95[0] - p95[1]))
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2))
    if 'reason' in report:
        print(args.backend, report['reason'])
        raise SystemExit(1)

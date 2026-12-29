"""Export and measure a fixed-camera Player world with one scripted sliding door."""
import argparse
import csv
import hashlib
import json
import re
import struct
import subprocess
from pathlib import Path

from player_bounce_room import capture_environment, prepare, save
from response import samples
from two_room import BOXES, reference


CLOSE, REOPEN, END = 40, 80, 115
DIRECT = 'DeferredLighting/DeferredOutput'
INDIRECT = 'FusionIndirect/FusionIndirect'
DOOR_SCRIPT = f'''local Door = {{steps=0}}
function Door:update()
    self.steps = self.steps + 1
    local step = self.steps
    if step == {CLOSE} then entity.set_position(0, 1.2, 1) end
    if step == {REOPEN} then entity.set_position(0, 4.2, 1) end
    if step == 1 or step == {CLOSE} or step == {REOPEN} then
        local x, y, z = entity.position()
        print(string.format("ROOM_DOOR step=%d xyz=%.5f,%.5f,%.5f", step, x, y, z))
    end
end
return Door
'''


def read_events(log):
    events = [(int(step), tuple(map(float, xyz.split(',')))) for step, xyz in
              re.findall(r'ROOM_DOOR step=(\d+) xyz=([-\d.,]+)', log)]
    expected = [(1, (0, 4.2, 1)), (CLOSE, (0, 1.2, 1)), (REOPEN, (0, 4.2, 1))]
    if events != expected:
        raise ValueError(f'Door transforms read from the running scene differed: {events}')
    return events


def capture(player, root, output, backend='vulkan', *, witness=False):
    output.mkdir(parents=True)
    world = root/'offscreen-world'
    save(output/'package-sha256.json', {path.relative_to(world).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                                       for path in sorted(world.rglob('*')) if path.is_file()})
    passes = 'DeferredLighting,FusionIndirect' + (',WorldBounce.Work' if witness else '')
    env = capture_environment(output, 256, 64, ','.join(map(str, range(1, END+1))),
                              passes, [r+'@956,536,8,8' for r in (DIRECT, INDIRECT)])
    record = ['--record', output/'final', '--record-every', '10'] if witness else []
    with (output/'player.log').open('w') as log:
        subprocess.run([player, '--world', world/'project.primalworld', '--backend', backend,
                        '--world-gi', '--offscreen', '--debug', '--width', '1920', '--height', '1080',
                        '--dryrun', str(END), '--clock-trace', output/'clock.csv', *record],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=360)


def read_response(output, backend):
    log = (output/'player.log').read_text(errors='replace')
    if backend == 'vulkan':
        if ('Initialized with validation layers enabled.' not in log or '[Vulkan validation] ERROR:' in log
                or 'Validation Error' in log or '[player] active RHI backend=vulkan' not in log
                or '[WorldBounceReference] grid=30x17 cosine_samples=256 ' not in log
                or f'[player] dryrun complete: {END} frames' not in log):
            raise ValueError(f'Missing Vulkan execution evidence or validation failed in {output}')
    else:
        if (f'[player] active RHI backend={backend}' not in log
                or '[WorldBounceReference] grid=30x17 cosine_samples=256 ' not in log
                or f'[player] dryrun complete: {END} frames' not in log):
            raise ValueError(f'Missing {backend} execution evidence in {output}')
    events = read_events(log)
    with (output/'clock.csv').open(newline='') as clock:
        ticks = list(csv.DictReader(clock))
    if len(ticks) != END:
        raise ValueError(f'Only {len(ticks)} presentation clock rows')
    frames = range(1, END+1)
    step_frames = {}
    for frame, tick in zip(frames, ticks):
        if (list(map(int, (tick['render_frame'], tick['first_step'], tick['step_count'], tick['last_step'],
                          tick['render_ok'], tick['dropped_steps']))) != [frame,frame,1,frame,1,0]):
            raise ValueError(f'Expected one committed logic step per render at {tick}')
        step_frames[int(tick['last_step'])] = frame
    direct, indirect = samples(output, DIRECT), samples(output, INDIRECT)
    if sorted(direct) != list(frames) or sorted(indirect) != list(frames):
        raise ValueError('Missing direct or indirect capture in the door response')
    peaks = {}
    for f in frames:
        folder = output/f'frame-{f}'
        meta = json.loads((folder/'capture.json').read_text())
        if not meta['completion_checked'] or meta['ordinal'] != f or meta['engine_frame'] != f-1:
            raise ValueError(f'GPU readback does not match the rendered frame {f}')
        peaks[f] = {}
        for key in (DIRECT, INDIRECT):
            matches = [r for r in meta['resources'] if r['pass']+'/'+r['name'] == key]
            if not matches or any(r != matches[0] for r in matches):
                raise ValueError(f'Missing or ambiguous receiver {key} at frame {f}')
            item = matches[0]
            if (item['source_x'],item['source_y'],item['width'],item['height'],item['bytes']) != (956,536,8,8,512):
                raise ValueError(f'Incorrect receiver footprint {item}')
            texels = struct.iter_unpack('<4e', (folder/item['file']).read_bytes())
            peaks[f][key] = max(abs(channel) for texel in texels for channel in texel[:3])
    return events, step_frames, direct, indirect, peaks


def analyze(output, backend='vulkan'):
    events, step_frames, direct, indirect, peaks = read_response(output, backend)
    frames = range(1, END+1)
    open_boxes = [b for b in BOXES if b[0] != 'door']
    opened = reference(open_boxes, 96, True)['corner']
    closed = reference(BOXES, 96, True)['corner']
    if opened[0] <= 0 or any(closed):
        raise ValueError('Independent integral did not bracket a red reflection and a sealed receiver')
    def open_match(f):
        return all(abs(a-b) <= max(.1*b, .01*opened[0]) for a,b in zip(indirect[f][0], opened))
    closed_frame = step_frames[events[1][0]]
    restored_frame = step_frames[events[2][0]]
    # Only pre-event warm-up may be unconverged. A transition must enter and
    # remain within the physical target with at least three measured frames.
    # Warm-up can take several frames. Once the open room is lit, its
    # reflection must not disappear while the door is stationary.
    first_open = next((f for f in range(1, closed_frame) if open_match(f)), closed_frame)
    checks = {'open_before_close': all(open_match(f) for f in range(closed_frame-8, closed_frame)),
              'open_without_blackout': all(indirect[f][0][0] > 0 for f in range(first_open, closed_frame)),
              'direct_zero_every_frame': all(peaks[f][DIRECT] <= 1e-4 for f in frames)}
    transitions = {}
    for name,start,end,match in [('close',closed_frame,restored_frame-1,lambda f: peaks[f][INDIRECT] == 0),
                                 ('reopen',restored_frame,END,open_match)]:
        settled = next((f for f in range(start, end-1) if all(match(t) for t in range(f, end+1))), None)
        delay = settled-start if settled is not None else None
        transitions[name] = dict(event_frame=start, f0_direct=direct[start][0], f0_indirect=indirect[start][0],
                                 first_frame_in_target=match(start), settled_frames=delay,
                                 settled_ms=1000*(indirect[settled][1]-indirect[start][1]) if settled else None)
        checks[name+'_settled_within_32'] = delay is not None and delay <= 32
    report = dict(events=[dict(logic_step=s, render_frame=step_frames[s], position=xyz) for s,xyz in events],
                  open_reference=opened, closed_reference=closed, validation_errors=0, samples=256, spacing=64,
                  transitions=transitions, checks=checks,
                  frames=[dict(frame=f, elapsed_seconds=indirect[f][1], direct=direct[f][0],
                               indirect=indirect[f][0], max_abs_indirect=peaks[f][INDIRECT]) for f in frames])
    save(output/'door-response.json', report)
    if not all(checks.values()):
        raise ValueError(f'Door response failed {checks}; see {output/"door-response.json"}')
    return transitions


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path, help='fixture directory for the single exported door world')
    p.add_argument('--exporter', type=Path)
    p.add_argument('--player', type=Path)
    p.add_argument('--run-name', default='native-door')
    p.add_argument('--backend', choices=('vulkan', 'metal', 'd3d12'), default='vulkan')
    args = p.parse_args()
    if not args.exporter and not args.player:
        p.error('provide --exporter and/or --player')
    root = args.directory.resolve()
    if args.exporter:
        prepare(args.exporter.resolve(), root, DOOR_SCRIPT)
    if args.player:
        output = root/args.run_name
        capture(args.player.resolve(), root, output, args.backend)
        print(json.dumps(analyze(output, args.backend), indent=2))

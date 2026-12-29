"""Extend the exported two-room door test with a moving actor and a sealed receiver."""
import argparse
from pathlib import Path
import re
import shutil

from check_receivers import Frame
from player_bounce_room import guid, save
from player_door_response import CLOSE, REOPEN, END, capture, analyze, read_response


# A black, non-emissive figure behind the spotlight. Neither pose crosses the
# source-to-panel or panel-to-corner segments of the original one-bounce integral.
PARTS = [
    ('head', 0, 1.55, '.23 .26 .23'), ('torso', 0, 1.05, '.32 .74 .19'),
    ('left_arm', -.22, 1.05, '.11 .68 .15'), ('right_arm', .22, 1.05, '.11 .68 .15'),
    ('left_leg', -.09, .34, '.15 .68 .17'), ('right_leg', .09, .34, '.15 .68 .17'),
]
ACTOR = f'''local Walker = {{steps=0}}
function Walker:update()
    self.steps = self.steps + 1
    local step = self.steps
    if step == 1 or step == {CLOSE} or step == {REOPEN} then
        local x,y,z = entity.position()
        if step == {CLOSE} then entity.set_position(x + 0.24,y,z) end
        if step == {REOPEN} then entity.set_position(x - 0.24,y,z) end
        x,y,z = entity.position()
        print(string.format("ROOM_WALKER step=%d xyz=%.3f,%.3f,%.3f",step,x,y,z))
    end
end
return Walker
'''


def prepare(source, root, view):
    package = root/'offscreen-world'
    shutil.copytree(source/'offscreen-world', package)
    scene, = package.rglob('*.primalrun')
    text = scene.read_text()
    if view == 'remote':
        camera = 'name "camera"\npos 1 1 -0.251\n'
        if text.count(camera) != 1:
            raise ValueError('Expected the original corner camera')
        text = text.replace(camera, 'name "camera"\npos 5 1 -0.001\n')
    (scene.parent/'_assets'/'walker.lua').write_text(ACTOR)
    for name, dx, y, scale in PARTS:
        text += (f'entity\nidentity {guid(name)}\nname "{name}"\npos {-2.56+dx:.3f} {y} -1.4\n'
                 f'scl {scale}\nbuiltin box\ntex 0 "_assets/black.texture"\nscript "_assets/walker.lua"\nend\n')
    # The 0.95 m light reaches the grey control floor, but no wall or other room.
    text += (f'entity\nidentity {guid("control_light")}\nname "control_light"\npos 5 .65 0\n'
             'light 1 12 .55 .8 1 .95 0 0 1 v2_rad_half 0 1\nend\n')
    scene.write_text(text)


def check_actor(output):
    log = (output/'player.log').read_text(errors='replace')
    events = sorted((int(step), tuple(map(float, xyz.split(',')))) for step, xyz in
                    re.findall(r'ROOM_WALKER step=(\d+) xyz=([-\d.,]+)', log))
    expected = sorted((step, (round(x+dx, 3), y, -1.4))
                      for step, x in [(1, -2.56), (CLOSE, -2.32), (REOPEN, -2.56)]
                      for _, dx, y, _ in PARTS)
    if events != expected:
        raise ValueError(f'Actor did not move with the door: {events}')


def check_remote(output, backend):
    events, _, direct, indirect, _ = read_response(output, backend)
    rows = []
    # Columns 14 and 15 straddle the centre of the 30 x 17 receiver grid.
    # Compare equal jitter phases through both events and the remainder of the run.
    for f in range(CLOSE-1, END+1):
        states = Frame(output, f).read('WorldBounce.Work', 'receivers', '<510I')
        centre = states[8*30+14:8*30+16]
        same = all(channel[f][0] == channel[f-16][0] for channel in (direct, indirect))
        rows.append(dict(frame=f, centre=centre, reused=states.count(2), traced=states.count(1),
                         direct=direct[f][0], indirect=indirect[f][0], same_phase_rgb=same))
    checks = dict(history_kept=all(r['centre'] == (2, 2) for r in rows),
                  lit=all(max(r['direct']) > 0 for r in rows),
                  colour_kept=all(r['same_phase_rgb'] for r in rows))
    save(output/'remote-response.json', dict(events=events, checks=checks, frames=rows))
    if not all(checks.values()):
        raise ValueError(f'Remote receiver failed {checks} in {output}')
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Original exported door fixture directory')
    parser.add_argument('output', type=Path, help='Fresh output directory for the extended scenes')
    parser.add_argument('--player', type=Path, required=True)
    parser.add_argument('--backend', choices=('metal', 'vulkan'), required=True)
    parser.add_argument('--view', choices=('corner', 'remote'))
    args = parser.parse_args()
    for view in ([args.view] if args.view else ['corner', 'remote']):
        root = args.output.resolve()/args.backend/view
        output = root/'run'
        prepare(args.source.resolve(), root, view)
        capture(args.player.resolve(), root, output, args.backend, witness=True)
        check_actor(output)
        report = analyze(output, args.backend) if view == 'corner' else check_remote(output, args.backend)
        print(args.backend, view, report, flush=True)

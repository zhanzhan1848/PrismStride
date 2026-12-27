"""Check world GI lighting or the forward Player’s punctual-light units and attenuation."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import shutil
import subprocess
import sys
import tempfile
import zlib


def rgba(path, expected_size=(128, 96)):
    png = path.read_bytes()
    assert png.startswith(b'\x89PNG\r\n\x1a\n')
    data = bytearray()
    offset = 8
    while offset < len(png):
        length, kind = struct.unpack_from('>I4s', png, offset)
        payload = png[offset + 8:offset + 8 + length]
        if kind == b'IHDR':
            width, height, bits, color = struct.unpack_from('>IIBB', payload)
            assert (width, height) == expected_size and (bits, color) == (8, 6)
        if kind == b'IDAT':
            data.extend(payload)
        offset += length + 12
    raw = zlib.decompress(data)
    stride = 1 + width * 4
    assert len(raw) == stride * height
    # The Player's PNG encoder emits unfiltered RGBA8 scanlines.
    assert all(raw[row * stride] == 0 for row in range(height))
    pixels = b''.join(raw[y * stride + 1:(y + 1) * stride] for y in range(height))
    assert all(a == 255 for a in pixels[3::4])
    return pixels


def capture(exe, dest, name, rgb, yaw, *, rectangle=None, rotation=0., forward_backend=None,
            light_z=-2.5, energy=1000, spot=None, photometric=True, legacy_fill=False):
    scene = dest / (name + '.primalrun')
    camera_x, camera_z = -5 * math.sin(yaw), -5 * math.cos(yaw)
    cone = f'{spot[0]} {spot[1]}' if spot else '0 0'
    lamp = f'light {2 if spot else 1} {energy} {rgb} 8 {cone} 1 v2_rad_half 1 {int(photometric)}'
    mode = ['--world-gi']
    env = dict(os.environ, PRIMAL_TONE_ADAPT="0", PRIMAL_TONE_EV="0")
    if forward_backend:
        mode = ['--backend', forward_backend, '--mode', '0', '--editor-mode', '1']
        env.update(PRIMAL_WORLD_LIGHTS="1", PRIMAL_TEST_PLAYER_GRAPH_ENTRY="scene-camera")
        yaw += math.pi  # Scene cameras look along -Z, unlike the default Player camera.
    if legacy_fill:
        lamp += """
end
entity
name "legacy blue"
pos 0 0 -2.5
light 1 1 0 0 1 8 0 0 1 v2_rad_half 0 0"""
    if rectangle is not None:
        lamp = f'light 3 200 {rgb} 8 0 0 1 v3_rect 1 1.5 0.5 {int(rectangle)} 1'
    scene.write_text(f'''# primal-runtime-scene v2
entity
name "camera"
pos {camera_x} 0 {camera_z}
rot 0 {yaw} 0
camera 0 52 0.1 80 1
end
entity
name "untextured receiver"
builtin box
end
entity
name "point"
pos 0 0 {light_z}
rot 0 {rotation} 0
{lamp}
end
''')
    log_path = dest / (name + '.log')
    with log_path.open('w+b') as log:
        try:
            subprocess.run([exe, *mode, '--offscreen', '--scene', scene, '--width', '128',
                            '--height', '96', '--fixed', '--record', dest / name, '--record-frames', '2',
                            '--record-every', '4'], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120,
                           env=env)
            image = rgba(dest / name / 'frame_0001.png')
        except Exception:
            # CTest records this stream before TemporaryDirectory removes the case.
            print(f"Player capture failed for {name}", file=sys.stderr, flush=True)
            log.seek(0)
            shutil.copyfileobj(log, sys.stderr.buffer)
            sys.stderr.buffer.flush()
            raise
    cx = 4 * (48 * 128 + 64)
    return list(image[cx:cx + 4])


def check(exe, dest, forward_backend=None):
    if forward_backend:
        # The unit box's front face is at z=-0.5. The red light points along +Z.
        # Compare equal irradiance in the final image, without assuming linear PNG values.
        cd = 27
        cone = (.3, .6)
        point_lm = cd * 4 * math.pi
        spot_lm = cd * math.pi * (2 - math.cos(cone[0]) - math.cos(cone[1]))
        samples = {}
        for name, flux, options in (
            ('dark', 0, {}),
            ('point', point_lm, {}),
            ('spot', spot_lm, dict(spot=cone)),
            ('outside', spot_lm, dict(spot=cone, rotation=math.pi)),
            ('far', point_lm, dict(light_z=-4.5)),
            ('far4x', 4 * point_lm, dict(light_z=-4.5)),
            # Legacy attenuation is (1-d/r)^2, with exposure 1.2 instead of .10.
            # At 2m, 1.2 * (1-2/8)^2 == .10 * 27/2^2. At 4m the old
            # intensity needs 2.25x compensation, not the inverse-square 4x.
            ('legacy', 1, dict(photometric=False)),
            ('legacyFar', 2.25, dict(photometric=False, light_z=-4.5)),
            ('mixed', point_lm, dict(legacy_fill=True)),
        ):
            samples[name] = capture(exe, dest, name, '1 0 0', 0, energy=flux,
                                    forward_backend=forward_backend, **options)
        print(json.dumps(dict(backend=forward_backend, centerRGBA=samples)), flush=True)
        point = samples['point']
        assert point[0] > max(point[1:3]) + 20 and point[0] < 250, samples
        assert samples['dark'][0] + 10 < samples['far'][0] < point[0] - 10, samples
        assert abs(samples['outside'][0] - samples['dark'][0]) <= 2, samples
        # Both systems light the same surface. Red is physical, blue is relative.
        mixed = samples['mixed']
        assert abs(mixed[2] - point[0]) <= 4 and mixed[1] <= 2, samples
        for name in ('spot', 'far4x', 'legacy', 'legacyFar', 'mixed'):
            assert abs(samples[name][0] - point[0]) <= 4, (name, samples)
        return
    for name, yaw in (('front', 0), ('turn', math.radians(30))):
        dark = capture(exe, dest, name + '-empty', '0 0 0', yaw)
        red = capture(exe, dest, name + '-red', '1 0 0', yaw)
        blue = capture(exe, dest, name + '-blue', '0 0 1', yaw)
        print(json.dumps(dict(camera=name, dark=dark, red=red, blue=blue)), flush=True)
        assert max(dark[:3]) == 0, (name, dark)
        assert red[0] > dark[0] + 20 and red[0] > red[2] + 20
        assert blue[2] > dark[2] + 20 and blue[2] > blue[0] + 20
    front = capture(exe, dest, 'rectangle-front', '1 0 0', 0, rectangle=False)
    back = capture(exe, dest, 'rectangle-back', '1 0 0', 0, rectangle=False, rotation=math.pi)
    two = capture(exe, dest, 'rectangle-both', '1 0 0', 0, rectangle=True, rotation=math.pi)
    print(json.dumps(dict(rectangle_front=front, back=back, both=two)), flush=True)
    assert min(front[0], two[0]) > back[0] + 15
    # Quantitative fixed-nit equality is checked before tone mapping in the
    # photometry GPU test. A red emitter adds red relative to both neutral channels.
    assert min(front[0] - max(front[1:3]), two[0] - max(two[1:3])) > 20
    assert back[0] - min(back[1:3]) < 15
    assert abs(front[0] - two[0]) <= 8


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('player', type=Path)
    parser.add_argument('--evidence', type=Path)
    parser.add_argument('--forward-backend', choices=('metal', 'vulkan', 'd3d12'),
                        help='Exercise the scene-camera forward path instead of the world GI fixture')
    args = parser.parse_args()
    if args.evidence:
        args.evidence.mkdir(parents=True, exist_ok=True)
        check(args.player.resolve(), args.evidence.resolve(), args.forward_backend)
    else:
        with tempfile.TemporaryDirectory() as directory:
            check(args.player.resolve(), Path(directory), args.forward_backend)

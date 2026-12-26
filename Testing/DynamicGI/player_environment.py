"""Check two packaged HDR sources in the Player with a photographed opaque receiver."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from player_world_lights import rgba


def write_hdr(path, dome, cap=None, cap_rows=0, width=128, height=64):
    """Radiance RGBE. Rows start at the north pole of the lat-long map."""
    def row(rgb):
        peak = max(rgb)
        exponent = math.frexp(peak)[1] if peak else 0
        channels = [int(math.ldexp(c, 8-exponent)) for c in rgb] + [exponent + 128 if peak else 0]
        encoded = bytearray((2,2,width >> 8,width & 255))
        for c in channels:
            for x in range(0,width,127):
                encoded.extend((128+min(width-x,127),c))
        return encoded
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n'.encode() +
                     b''.join(row(cap if y < cap_rows else dome) for y in range(height)))


def check(exe, root, forward_backend=None, diagnostic_backend=None):
    mode = ['--world-gi']
    settings = dict(os.environ, PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0')
    rotation = ''
    if diagnostic_backend:
        mode.extend(['--backend', diagnostic_backend])
        settings.pop('PRIMAL_LIGHTING_DEBUG', None)
    if forward_backend:
        mode = ['--backend', forward_backend, '--mode', '0', '--editor-mode', '1']
        settings.update(PRIMAL_TEST_PLAYER_GRAPH_ENTRY='scene-camera', PRIMAL_WORLD_LIGHTS='1')
        rotation = 'rot 0 3.14159265 0\n'

    colors = {'red': (2,.015625,.015625), 'blue': (.015625,.015625,2)}
    for name, rgb in colors.items():
        write_hdr(root/'assets'/f'{name}.hdr',rgb)
    results = {}
    cases = [('visible','red','blue',True)]
    if diagnostic_backend:
        cases.extend((view, 'red', 'blue', True) for view in ('normal', 'albedo'))
    else:
        cases.extend([('hidden','red','blue',False),('same','red','red',True),('blue','blue','blue',True)])
    for name, display, diffuse, shown in cases:
        if diagnostic_backend and name != 'visible':
            settings['PRIMAL_LIGHTING_DEBUG'] = name
        scene = root/f'{name}.primalrun'
        env = [0.]*24
        env[14], env[16] = int(shown), 1
        scene.write_text('# primal-runtime-scene v2\nenv '+' '.join(map(str,env))+'\n'+
                         f'env_display "assets/{display}.hdr"\n' +
                         (f'env_diffuse "assets/{diffuse}.hdr"\n' if display != diffuse else '')+
                         f'entity\nname "Camera"\npos 0 0 -5\n{rotation}camera 0 52 0.1 80 1\nend\n'+
                         'entity\nname "receiver"\nbuiltin box\nend\n')
        logfile = root/f'{name}.log'
        with logfile.open('w') as log:
            subprocess.run([exe,*mode,'--offscreen','--debug','--scene',scene,'--width','128','--height','96',
                            '--fixed','--record',root/name,'--record-frames','2','--record-every','4'],
                           stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120,
                           env=settings)
        logs = logfile.read_text(errors='replace')
        if ('[EnvironmentMaps] display=' not in logs or '[Vulkan validation] ERROR:' in logs
                or 'severity=ERROR:' in logs or 'severity=CORRUPTION:' in logs):
            raise ValueError(f'{name}: failed real environment import or GPU validation; see {logfile}')
        pixels = rgba(root/name/'frame_0001.png')
        def rgb(x,y):
            i = 4*(x+128*y)
            return list(pixels[i:i+3])
        results[name] = {'background':rgb(3,3),'receiver':rgb(64,48)}
        print(json.dumps({name:results[name]}),flush=True)
    baseline = results['visible']
    assert baseline['background'][0] > baseline['background'][2]+30
    if diagnostic_backend:
        # The red display HDR must not fill empty pixels in geometry diagnostics.
        for view in ('normal', 'albedo'):
            assert max(results[view]['background']) <= 2, results[view]
        # Flat -Z normal encoded into [0,1], white material. ACES would darken both.
        for view, expected in [('normal', (128,128,0)), ('albedo', (255,255,255))]:
            actual = results[view]['receiver']
            assert max(abs(a-b) for a,b in zip(actual,expected)) <= 2, results[view]
        return
    assert max(results['hidden']['background']) <= 2
    assert max(abs(a-b) for a,b in zip(baseline['receiver'],results['hidden']['receiver'])) <= 2
    assert baseline['receiver'][2] > results['same']['receiver'][2] + 20
    assert results['same']['receiver'][0] > baseline['receiver'][0]+20
    assert results['blue']['background'][2] > results['blue']['background'][0]+30
    (root/'measurements.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('player',type=Path)
    p.add_argument('--evidence',type=Path)
    backend = p.add_mutually_exclusive_group()
    backend.add_argument('--forward-backend', choices=('metal', 'vulkan', 'd3d12'))
    backend.add_argument('--diagnostic-backend', choices=('metal', 'vulkan', 'd3d12'))
    args = p.parse_args()
    if args.evidence:
        args.evidence.mkdir(parents=True,exist_ok=True)
        check(args.player.resolve(),args.evidence.resolve(),args.forward_backend,args.diagnostic_backend)
    else:
        with tempfile.TemporaryDirectory() as d:
            check(args.player.resolve(),Path(d),args.forward_backend,args.diagnostic_backend)

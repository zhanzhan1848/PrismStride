"""Check two packaged HDR sources in the Player with a photographed opaque receiver."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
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


def check_sky_bands(exe, root, scene, settings):
    """Compare both full-resolution attachments and the final offscreen image on frame four."""
    settings.setdefault('PRIMAL_SHADER_ROOT', str(Path(__file__).resolve().parents[2]))
    settings.pop('PRIMAL_LIGHTING_DEBUG', None)
    settings.pop('LUMEN_COMPARE_TEXTURE_ROIS', None)
    results = {}
    for case, rows in [('ordinary', 0), ('bands', 19)]:
        out = root/case
        out.mkdir()
        flags = dict(settings, PRIMAL_METAL_WORLD_SKY_ROWS=str(rows), PRIMAL_VK_WORLD_SKY_SAMPLES='32',
                     LUMEN_COMPARE_DIR=str(out/'draw'), LUMEN_COMPARE_FRAMES='4',
                     LUMEN_COMPARE_PASSES='DeferredLighting,SurfaceCache.WorldLights,WorldSkyBand.')
        with (out/'player.log').open('w') as log:
            subprocess.run([exe, '--backend', 'metal', '--world-gi', '--offscreen', '--debug', '--scene', scene,
                            '--width', '128', '--height', '96', '--fixed', '--dryrun', '4',
                            '--record', out/'final', '--record-frames', '4'],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120, env=flags, cwd=out)
        frame = out/'draw'/'frame-4'
        trace = json.loads((frame/'capture.json').read_text())
        assert trace['ordinal'] == 4 and trace['complete'] and trace['completion_checked']
        resources = {(a['pass'], a['name']): a for a in trace['resources']}

        def raw(stage, name):
            entry = resources[stage, name]
            assert entry['status'] == 'captured', entry
            return (frame/entry['file']).read_bytes()

        assert struct.unpack_from('<I', raw('SurfaceCache.WorldLights', 'table'))[0] >> 16 == 32
        target = resources['DeferredLighting', 'DeferredOutput']
        width, height = target['width'], target['height']
        if rows:
            assert height > rows and height % rows, height
        else:
            assert not any(stage.startswith('WorldSkyBand.') for stage, _ in resources)
        images = {}
        for name in ('DeferredOutput', 'EnvironmentSpecular'):
            image = raw('DeferredLighting', name)
            assert len(image) == width * height * 8
            if rows:
                # Every earlier encoder must preserve all rows written up to that point.
                for y in range(0, height - rows, rows):
                    end = (y + rows) * width * 8
                    assert raw(f'WorldSkyBand.{y}', name)[:end] == image[:end], (name, y)
            images[name] = image
        pixels = images['final'] = rgba(out/'final'/'frame_0003.png')
        background, receiver = (4*(x+128*y) for x, y in ((3, 3), (64, 48)))
        assert pixels[background] > pixels[background+2] + 30
        assert pixels[receiver+2] > pixels[receiver] + 30
        results[case] = images
        print(json.dumps(dict(case=case, rows=rows, width=width, height=height, samples=32)), flush=True)
    for name, image in results['ordinary'].items():
        assert results['bands'][name] == image, name


def check(exe, root, forward_backend=None, diagnostic_backend=None, metal_sky_bands=False):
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
    ambient = {'neutral': (.05, .05, .05, 1.), 'dim_red': (.05, 0., 0., .1)}
    if diagnostic_backend:
        cases.extend((name, None, None, False) for name in ambient)
        cases.extend((view, 'red', 'blue', True) for view in ('normal', 'albedo'))
    else:
        cases.extend([('hidden','red','blue',False),('same','red','red',True),('blue','blue','blue',True)])
    for name, display, diffuse, shown in cases:
        if name in ('normal', 'albedo'):
            settings['PRIMAL_LIGHTING_DEBUG'] = name
        scene = root/f'{name}.primalrun'
        env = [0.]*24
        if name in ambient:
            env[:4] = ambient[name]
        env[14], env[16] = int(shown), 1
        scene.write_text('# primal-runtime-scene v2\nenv '+' '.join(map(str,env))+'\n'+
                         (f'env_display "assets/{display}.hdr"\n' if display else '') +
                         (f'env_diffuse "assets/{diffuse}.hdr"\n' if display != diffuse else '')+
                         f'entity\nname "Camera"\npos 0 0 -5\n{rotation}camera 0 52 0.1 80 1\nend\n'+
                         'entity\nname "receiver"\nbuiltin box\nend\n')
        if metal_sky_bands:
            return check_sky_bands(exe, root, scene, settings)
        logfile = root/f'{name}.log'
        with logfile.open('w') as log:
            subprocess.run([exe,*mode,'--offscreen','--debug','--scene',scene,'--width','128','--height','96',
                            '--fixed','--record',root/name,'--record-frames','2','--record-every','4'],
                           stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120,
                           env=settings)
        logs = logfile.read_text(errors='replace')
        if ((display and '[EnvironmentMaps] display=' not in logs) or '[Vulkan validation] ERROR:' in logs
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
        # Without HDR, authored ambient changes both the intensity and tint
        # of the indirect light on the white receiver.
        neutral = results['neutral']['receiver']
        red = results['dim_red']['receiver']
        assert 0 < red[0] < min(neutral) and max(red[1:]) <= 2, results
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
    backend.add_argument('--metal-sky-bands', action='store_true',
                         help='Compare a full Metal draw with 19-row sky bands at 32 samples per pixel')
    args = p.parse_args()
    if args.evidence:
        args.evidence.mkdir(parents=True,exist_ok=True)
        check(args.player.resolve(),args.evidence.resolve(),args.forward_backend,args.diagnostic_backend,args.metal_sky_bands)
    else:
        with tempfile.TemporaryDirectory() as d:
            check(args.player.resolve(),Path(d),args.forward_backend,args.diagnostic_backend,args.metal_sky_bands)

"""Exercise strict pass capture on a disposable editor session.

The standalone Sponza fixture has no world surface materials. The panel window
test shares this matrix and checks the positive emissive source separately.
"""
import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
import subprocess


def require(ok, message):
    if not ok:
        raise ValueError(message)


def invoke(cli, socket, output, verb, expected_message=None, *, env=None, **params):
    path = Path(params['path']) if expected_message else None
    previous = path.read_bytes() if path and path.is_file() else None
    result = subprocess.run([cli, '--socket', socket, '--timeout', '180000', verb, json.dumps(params)],
                            env=env, capture_output=True, timeout=190)
    # The client emits UTF-8 even when the Windows runner uses a different code page.
    response = json.loads(result.stdout.decode('utf-8-sig'))
    with (output / 'commands.jsonl').open('a', encoding='utf-8') as log:
        print(json.dumps(dict(verb=verb, params=params, response=response, rc=result.returncode)), file=log)
    if expected_message:
        require(result.returncode == 4 and not response['ok'] and
                response['error']['code'] == 'ENGINE_ERROR' and
                response['error']['message'] == expected_message, response)
        if previous is None:
            require(not path.exists(), 'Failure produced a purported capture')
        else:
            require(path.read_bytes() == previous, 'Failed capture replaced the previous image')
        return
    require(result.returncode == 0 and response['ok'], response)
    return response['data']


def run_matrix(call, output, scenes=None, *, panel=False, interrupt=None):
    source = None
    last_frame = -1
    captures = {}

    def capture(label, expected_view, active, preset, *, view=None, restore=True):
        nonlocal source, last_frame
        path = output / (label + '.png')
        args = {} if view is None else dict(view=view)
        data = call('editor.pass-capture', path=str(path), strict=True, restore=restore, **args)
        require(data['strict'] and data['requestedView'] == data['capturedView'] == expected_view
                and data['view'] == active and data['preset'] == preset, data)
        require(data['forward'] == (preset == 0 and expected_view == 'off'), data)
        camera = data['camera']
        for matrix in (camera['viewColumnMajor'], camera['projectionColumnMajor']):
            require(len(matrix) == 16 and all(map(math.isfinite, matrix)) and any(matrix), camera)
        identity = data['sceneGuid'], data['sceneGeneration'], data['nativeWorldGeneration']
        require(all(identity) and source in (None, identity) and data['sourceFrame'] > last_frame, data)
        require(path.stat().st_size == data['bytes'] > 0, data)
        source, last_frame = identity, data['sourceFrame']
        captures[label] = data
        return data

    for index, preset in enumerate((3, 0, 1, 2, 3)):
        call('editor.pass-view', view='albedo')
        state = call('editor.pass-view', view='albedo', renderPreset=preset)
        require(state['applied'] and state['preset'] == preset and not state['forward'], state)
        state = call('editor.pass-view', view='off')
        require(state['applied'] and state['forward'] == (preset == 0), state)
        require(state['shadow'] == state['ssao'] == (preset >= 2) and state['ddgi'] == (preset == 3), state)
        # For presets with no GI, observe Off after the failure without selecting it again.
        views = ('off', 'albedo', 'gi_indirect') if preset == 3 else ('albedo', 'gi_indirect', 'off')
        for view in (*views, 'sc_emissive'):
            label = view if panel and index == 0 else f'{index}-p{preset}-{view}'
            if (view == 'sc_emissive' and not panel) or (view == 'gi_indirect' and preset != 3):
                call('editor.pass-capture', f'截图失败，视图 {view}', view=view, strict=True,
                     path=str(output / (label + '.png')))
                continue
            capture(label, view, 'off', preset, view=None if view == 'off' else view)
            if panel and index == 0:
                if view == 'off':
                    capture('deferred', 'deferred', 'off', preset, view='deferred')
                if view == 'sc_emissive':
                    capture('sc_emissive-second', view, 'off', preset, view=view)

    invalid = output / 'not-a-directory'
    invalid.touch()
    bad_path = str(invalid / 'bad.png')
    call('editor.pass-capture', f'无法写入截图 {bad_path}', view='normal', strict=True, path=bad_path)
    capture('after-error', 'off', 'off', 3)
    try:
        capture('persistent', 'albedo', 'albedo', 3, view='albedo', restore=False)
        if os.name == 'posix':
            # A real write denial occurs after the view switch, unlike an invalid parent path.
            locked = output / 'read-only'
            locked.mkdir(mode=0o555)
            try:
                require(not os.access(locked, os.W_OK), 'Run the permission check as an unprivileged user')
                call('editor.pass-capture', '截图失败，视图 normal', view='normal', strict=True,
                     restore=False, path=str(locked / 'denied.png'))
                require(not any(locked.iterdir()), 'Partial file left after write denial')
            finally:
                locked.chmod(0o755)
        else:
            # Windows ignores the directory mode. Deny the final overwrite instead.
            locked = output / 'persistent.png'
            locked.chmod(0o444)
            try:
                call('editor.pass-capture', f'无法写入截图 {locked}', view='normal', strict=True,
                     restore=False, path=str(locked))
                require(not any(output.glob('.primal-*.tmp')), 'Temporary PNG left after write denial')
            finally:
                locked.chmod(0o644)
        previous = capture('after-denial', 'albedo', 'albedo', 3)
        if interrupt:
            for name in ('disconnect', 'timeout'):
                previous = interrupt(name, previous, capture)
        capture('temporary', 'off', 'albedo', 3, view='off')
        capture('restored', 'albedo', 'albedo', 3)
    finally:
        call('editor.pass-view', view='off')

    if scenes:
        first, other = scenes
        original = source[0]
        for name, path in [('away', other), ('back', first)]:
            old = source
            loaded = call('scene.load', path=str(path.resolve()))['scene']
            require(loaded['isActive'] and loaded['sceneGuid'] != old[0], loaded)
            source = None
            result = capture(name, 'off', 'off', 3)
            require(result['sceneGuid'] == loaded['sceneGuid'] and source[1] > old[1] and source[2] > old[2], result)
        require(source[0] == original, source)
        if panel:
            # The window check uses the same colored mesh in two different positions.
            return captures
        from PIL import Image, ImageChops, ImageStat
        capture('back-albedo', 'albedo', 'off', 3, view='albedo')
        # Same camera and material, allow a pixel of raster jitter. A different
        # native generation alone cannot establish that texture bindings survived.
        with Image.open(output / 'restored.png') as a, Image.open(output / 'back-albedo.png') as b:
            a, b = a.convert('RGB'), b.convert('RGB')
            require(a.size == b.size and a.getcolors(256) is None, 'Expected textured Sponza wall')
            require(b.getcolors(256) is None, 'Texture missing after return to Sponza')
            delta = ImageStat.Stat(ImageChops.difference(a, b)).mean
            require(max(delta) < 10, f'Wall changed after returning to the same camera: {delta}')

    return captures


def check(cli, socket, output, scenes=None):
    output.mkdir(parents=True)
    return run_matrix(partial(invoke, cli, socket, output), output, scenes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli', type=Path, required=True)
    parser.add_argument('--socket', required=True)
    parser.add_argument('output', type=Path)
    parser.add_argument('--round-trip', type=Path, nargs=2, metavar=('ORIGINAL', 'OTHER'),
                        help='Load the other scene, then return and check both native world changes.')
    args = parser.parse_args()
    check(args.cli.resolve(), args.socket, args.output.resolve(), args.round_trip)

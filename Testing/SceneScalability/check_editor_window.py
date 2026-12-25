"""Run a private editor on the two-panel project. Strict targets and window submissions are separate evidence."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Testing/DynamicGI'))
from player_world_lights import rgba
from player_world_surface import cook_panel_pair, write_panel_project, write_panel_geometry


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(args, work):
    runtime = work / 'app'
    tools = args.tools or args.engine.parent
    if os.name == 'nt':
        # A Windows runner need not have permission to create symbolic links.
        shutil.copytree(args.editor.parent, runtime, ignore=shutil.ignore_patterns('*.pdb', 'Content', '*.log'))
        exe = runtime / args.editor.name
        shutil.copy2(args.engine, runtime / 'PrimalEngine.dll')
    else:
        sys.path.insert(0, str(ROOT / 'Testing/RuntimeClockS0'))
        from editor_fixture import private_editor
        runtime.mkdir()
        exe = private_editor(args.editor, runtime)
        shutil.copy2(args.engine, runtime / 'libEngineDLL.dylib')
        if not (runtime / 'libPrimalEngine.dylib').exists():
            (runtime / 'libPrimalEngine.dylib').symlink_to('libEngineDLL.dylib')
        for name in ('libContentTools.dylib', 'libpmp.2.0.1.dylib'):
            if (tools / name).is_file() and not (runtime / name).is_symlink():
                shutil.copy2(tools / name, runtime / name)
        if not (runtime / 'shaders').exists():
            (runtime / 'shaders').symlink_to(args.engine.parent / 'shaders')
    if args.cooker:
        project = cook_panel_pair(args.cooker, work / 'project', args.output / 'cook.log')
    else:
        # Use the same cooked SMAT bytes on every runner. ContentToolsCLI is not built on Windows.
        project = work / 'project/Panel.primal'
        assets = project.parent / 'Content/Panel'
        write_panel_geometry(assets)
        (assets / 'panel.mesh').write_bytes(gzip.decompress(args.mesh.read_bytes()))
        write_panel_project(project.parent)
    prefs = work / 'prefs'
    for folder in ('config', 'data', 'cache', 'Library/Application Support', 'Library/Preferences'):
        (prefs / folder).mkdir(parents=True)
    env = dict(os.environ, PRIMAL_OPEN_PROJECT=str(project), PRIMAL_REPO_ROOT=str(ROOT),
               PRIMAL_SHADER_ROOT=str(args.shader_root or args.engine.parent), PRIMAL_EDITOR_RHI=args.backend,
               PRIMAL_PRESENT_DIAG='1', PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0',
               XDG_CONFIG_HOME=str(prefs / 'config'), XDG_DATA_HOME=str(prefs / 'data'),
               XDG_CACHE_HOME=str(prefs / 'cache'), CFFIXED_USER_HOME=str(prefs), DOTNET_CLI_HOME=str(prefs),
               PATH=os.pathsep.join([str(runtime), str(args.engine.parent), str(tools), os.environ['PATH']]))
    if os.name == 'nt':
        env.update(APPDATA=str(prefs / 'data'), LOCALAPPDATA=str(prefs / 'cache'))
    return exe, project, env


def measure(path, width, height, atlas):
    pixels = rgba(path, (width, height))

    def rgb(x, y):
        offset = 4 * (y * width + x)
        return tuple(pixels[offset:offset+3])

    # The 3D panels straddle screen centre. The atlas can allocate their cards anywhere.
    lo, hi = (0, height) if atlas else (height * 2 // 5, height * 3 // 5)
    red = blue = 0
    for y in range(lo, hi, 2):
        for x in range(0, width, 2):
            r, g, b = rgb(x, y)
            if (atlas or x < width // 2) and r > 120 and r > max(g, b) + 20:
                red += 1
            if (atlas or x > width // 2) and b > 120 and b > max(r, g) + 20:
                blue += 1
    if min(red, blue) < 8 or max(rgb(width // 2, height // 2)) > 10:
        raise ValueError(f'Expected red and blue on black in {path}: {red}, {blue} samples')
    return dict(red_samples=red, blue_samples=blue, sha256=digest(path),
                centre_row=[rgb(width // 2 + int(height * dx), height // 2) for dx in (-.052, 0, .052)])


def check(args, work):
    out = args.output
    out.mkdir(parents=True)
    exe, project, env = stage(args, work)
    scene = json.loads(project.read_text(encoding='utf-8'))['DefaultScene']
    log_path = out / 'editor.log'
    captures = {}
    with log_path.open('wb') as log, (out / 'commands.jsonl').open('w', encoding='utf-8') as ledger:
        proc = subprocess.Popen([exe], cwd=exe.parent, env=env, stdout=log, stderr=subprocess.STDOUT)
        paths = [p / '.primal' / f'editor-{proc.pid}.sock' for p in (Path.home(), work / 'prefs')]

        def invoke(verb, **params):
            result = subprocess.run([args.cli, '--socket', socket, '--timeout', '120000', verb, json.dumps(params)],
                                    env=env, capture_output=True, timeout=130)
            response = json.loads(result.stdout)
            print(json.dumps(dict(verb=verb, params=params, response=response, rc=result.returncode)),
                  file=ledger, flush=True)
            if result.returncode or not response['ok']:
                raise RuntimeError(f'{verb}: {response}')
            return response['data']

        try:
            deadline = time.monotonic() + 150
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f'Editor exited with {proc.returncode}. See {log_path}')
                socket = next((s for s in paths if s.exists()), None)
                if socket and b'[EditorViewport] backend=' in log_path.read_bytes():
                    ping = invoke('editor.ping')
                    if ping['pid'] == proc.pid and ping['engineInitialized'] and ping['scene']:
                        break
                time.sleep(.5)
            else:
                raise TimeoutError(f'Editor did not present or open the command socket. See {log_path}')
            invoke('editor.pass-view', view='off', renderPreset=3)
            for label in ('off', 'deferred', 'sc_emissive', 'sc_emissive-second'):
                view = label.split('-')[0]
                path = out / (label + '.png')
                data = invoke('editor.pass-capture', view=view, strict=True, path=str(path))
                if not (data['strict'] and data['requestedView'] == data['capturedView'] == view
                        and data['preset'] == 3 and data['sceneGuid'] == scene and data['nativeWorldGeneration']
                        and data['bytes'] == path.stat().st_size > 0):
                    raise ValueError(data)
                captures[label] = data
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=30)

    text = log_path.read_text(encoding='utf-8', errors='replace')
    submissions = re.findall(r'\[EditorViewport\] backend=(\w+) submitted=(\d+) failed=(\d+) size=(\d+)x(\d+)', text)
    if not submissions or any(api.lower() != args.backend or int(failed) for api, _, failed, *_ in submissions):
        raise ValueError(f'Backend or window failure in {log_path}')
    _, count, _, width, height = submissions[-1]
    if (not int(count) or '[Vulkan validation] ERROR:' in text or 'footprint exceeds destination buffer' in text
            or '[D3D12_RTPASS] color attachment SKIPPED' in text
            or re.search(r'\[D3D12:validation\].*severity=(ERROR|CORRUPTION)', text)):
        raise ValueError(f'Window submission or validation failure in {log_path}')
    summary = dict(backend=args.backend, submitted=int(count), failed=0, engine_sha256=digest(args.engine),
                   mesh_sha256=digest(project.parent / 'Content/Panel/panel.mesh'), targets={})
    world = captures['off']['nativeWorldGeneration']
    previous = -1
    for label, data in captures.items():
        frame = data['sourceFrame']
        if (frame <= previous or data['nativeWorldGeneration'] != world or
                (data['width'], data['height']) != (int(width), int(height))):
            raise ValueError(data)
        previous = frame
        atlas = label.startswith('sc_emissive')
        stats = measure(out / (label + '.png'), int(width), int(height), atlas)
        if atlas:
            receipt = re.search(rf'\[StrictCapture\] sc_emissive frame={frame} world={world} source=(card_draw|immutable_cards)\b', text)
            if not receipt:
                raise ValueError(f'Missing material writer for {label} in {log_path}')
            stats['source'] = receipt.group(1)
        summary['targets'][label] = dict(stats, frame=frame, world=world)
    (out / 'submission.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('editor', 'cli', 'engine', 'output', 'shader-root', 'tools'):
        parser.add_argument('--' + arg, type=Path, required=arg not in ('shader-root', 'tools'))
    parser.add_argument('--backend', choices=['metal', 'd3d12', 'vulkan'], required=True)
    fixture = parser.add_mutually_exclusive_group()
    fixture.add_argument('--mesh', type=Path, default=Path(__file__).parent / 'fixtures/panel.mesh.gz')
    fixture.add_argument('--cooker', type=Path)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    with tempfile.TemporaryDirectory(prefix='panel-editor-') as tmp:
        check(args, Path(tmp))

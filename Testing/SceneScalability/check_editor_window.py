"""Run a private editor on the two-panel project. Strict targets and window submissions are separate evidence."""
import argparse
from functools import partial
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
import uuid

if __package__:
    from .check_editor_capture import invoke, run_matrix
else:
    from check_editor_capture import invoke, run_matrix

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
        for name in ('libContentTools.dylib', 'libpmp.2.0.1.dylib', 'libfbxsdk.dylib'):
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
               PRIMAL_CAPTURE_RECOVERY_DIR=str(args.output),
               PRIMAL_PRESENT_DIAG='1', PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0',
               XDG_CONFIG_HOME=str(prefs / 'config'), XDG_DATA_HOME=str(prefs / 'data'),
               XDG_CACHE_HOME=str(prefs / 'cache'), CFFIXED_USER_HOME=str(prefs), DOTNET_CLI_HOME=str(prefs),
               PATH=os.pathsep.join([str(runtime), str(args.engine.parent), str(tools), os.environ['PATH']]))
    if os.name == 'nt':
        env.update(APPDATA=str(prefs / 'data'), LOCALAPPDATA=str(prefs / 'cache'))
    elif sys.platform == 'darwin':
        # Relocated dylibs can still contain the build host's absolute rpaths.
        env['DYLD_LIBRARY_PATH'] = str(runtime)
    return exe, project, env


def panel_scenes(project):
    manifest = json.loads(project.read_text(encoding='utf-8'))
    first = project.parent / 'Scenes' / (manifest['DefaultScene'] + '.scene')
    shifted = json.loads(first.read_text(encoding='utf-8'))
    shifted['$id'] = str(uuid.uuid5(uuid.UUID(manifest['DefaultScene']), 'shifted'))
    shifted['Name'] = 'Shifted'
    panel = next(e for e in shifted['Entities'] if e['Name'] == 'panel')
    transform = next(c for c in panel['Components'] if c['$type'] == 'transform')
    transform['Data']['PositionX'] = 2.25
    other = first.with_name(shifted['$id'] + '.scene')
    other.write_text(json.dumps(shifted), encoding='utf-8')
    manifest['Scenes'].append(shifted['$id'])
    project.write_text(json.dumps(manifest), encoding='utf-8')
    return first, other


def measure(path, width, height, view, preset, shifted=False, *, preview_reference=None):
    pixels = rgba(path, (width, height))

    def rgb(x, y):
        offset = 4 * (y * width + x)
        return tuple(pixels[offset:offset+3])

    # At the default editor camera (distance 12, vertical FOV 60 degrees)
    # a translation of 2.25 moves both panel centres by 0.162 viewport heights.
    center = width // 2 + (round(.162 * height) if shifted else 0)
    row = [rgb(center + int(height * dx), height // 2) for dx in (-.052, 0, .052)]
    stats = dict(sha256=digest(path), rgba_sha256=hashlib.sha256(pixels).hexdigest(), centre_x=center, centre_row=row)
    left, gap, right = row
    gap_samples = [gap]
    if preview_reference is not None:
        # A normal Forward tick draws the editor grid. The subsequent strict
        # capture clears it. Vulkan and D3D12 Forward/Line.frag emit solid green.
        clean = rgba(preview_reference, (width, height))
        green = (51, 255, 102)
        line = int.from_bytes(bytes((*green, 255)), sys.byteorder)
        changed = 0
        for actual, expected in zip(memoryview(pixels).cast('I'), memoryview(clean).cast('I')):
            if actual != expected:
                if actual != line:
                    raise ValueError(f'Forward recovery differs outside the editor grid in {path}')
                changed += 1
        stats['grid_pixels'] = changed
        if gap == green:
            # The axes cross at the origin. Require the black gap on both sides.
            gap_samples = [rgb(center + x, height // 2 + y) for x in (-2, 2) for y in (-2, 2)]
    if any(max(p) > 10 for p in gap_samples):
        raise ValueError(f'Expected black between panels in {path}: {row}')
    # The fixture has white albedo and pure red/blue emission at strength 8.
    # Sample the interiors, away from raster jitter and the camera helper.
    white = (255, 255, 255)
    if view == 'albedo':
        if left != white or right != white:
            raise ValueError(f'Expected white albedo on both panels in {path}: {row}')
        return stats
    emitted = left[0] > max(left[1:]) + 20 and right[2] > max(right[:2]) + 20
    if view == 'gi_indirect' or (view == 'off' and preset == 0):
        # Indirect illumination varies with history but must be distinguishable
        # from the white material and the directly visible emissive pair.
        if emitted or any(max(p) <= 10 or p == white or
                          (view == 'off' and max(p) - min(p) > 20) for p in (left, right)):
            raise ValueError(f'Expected both {view} panels without direct emission in {path}: {row}')
        return stats

    if view == 'deferred' and (left != (255, 0, 0) or right != (0, 0, 255)):
        raise ValueError(f'Expected saturated deferred emission in {path}: {row}')

    # The 3D panels straddle screen centre. The atlas can allocate their cards anywhere.
    atlas = view == 'sc_emissive'
    if atlas == emitted:
        raise ValueError(f'Unexpected red/blue panel positions for {view} in {path}: {row}')
    lo, hi = (0, height) if atlas else (height * 2 // 5, height * 3 // 5)
    red = blue = 0
    for y in range(lo, hi, 2):
        for x in range(0, width, 2):
            r, g, b = rgb(x, y)
            if (atlas or x < center) and r > 120 and r > max(g, b) + 20:
                red += 1
            if (atlas or x > center) and b > 120 and b > max(r, g) + 20:
                blue += 1
    if min(red, blue) < 8:
        raise ValueError(f'Expected red and blue on black in {path}: {red}, {blue} samples')
    return dict(stats, red_samples=red, blue_samples=blue)


def verify_panel_controls(captures, targets):
    # The second scene translates the mesh only. The camera stays fixed through
    # preset changes, failed writes, interrupted captures and both scene loads.
    camera = captures['off']['camera']
    for label, data in captures.items():
        if data['camera'] != camera:
            raise ValueError(f'Editor camera changed during {label}: {data["camera"]}')
    # Use other views as negative controls. Repeated frames of one view are fine.
    observed = {}
    for label, data in targets.items():
        view = 'forward' if data['view'] == 'off' and data['preset'] == 0 else data['view']
        previous = observed.setdefault(data['rgba_sha256'], view)
        if previous != view:
            raise ValueError(f'{label} duplicates the {previous} image')
    return camera


def verify_recoveries(out, text, initial, submitted):
    # Missing GI in presets 0..2, invalid directory, write denial, disconnect,
    # timeout. An ordinary viewport tick may precede the next CLI capture.
    expected = [('off', p) for p in range(4)] + [('albedo', 3)] * 3
    records = re.findall(r'\[CaptureRecovery\] id=(\d+) submitted=(\d+) view=(\w+) preset=(\d+) '
                         r'world=(\d+) camera=(\d+) saved=(\w+)', text)
    if len(records) != len(expected):
        raise ValueError(f'Expected {len(expected)} first presents after failure, got {records}')
    results = {}
    previous = 0
    for i, (record, (view, preset)) in enumerate(zip(records, expected), 1):
        number, count, actual, mode, world, camera, saved = record
        if (int(number) != i or not previous < int(count) <= submitted or saved != 'True'
                or (actual, int(mode)) != (view, preset) or int(camera) != initial['camera']['id']
                or int(world) != initial['nativeWorldGeneration']):
            raise ValueError(f'Unexpected recovery {i} for {view} preset {preset}: {record}')
        previous = int(count)
        label = f'recovery-{i}'
        stats = measure(out / (label + '.png'), initial['width'], initial['height'], view, preset,
                        preview_reference=(out / '1-p0-off.png') if preset == 0 else None)
        results[label] = dict(stats, submitted=previous, view=view, preset=preset,
                              world=int(world), camera=int(camera))
    return results


def interrupt_capture(cli, socket, env, out, name, previous, capture):
    """Interrupt a live capture while a persistent albedo view is active."""
    target = out / 'persistent.png'
    before = digest(target)
    params = dict(view='sc_emissive', path=str(target), strict=True, restore=False)
    # Allow time for UI dispatch. Only the deadline case holds a rendered
    # temporary PNG until the client's real deadline, before the final rename.
    timeout = 1500 if name == 'timeout' else 10000
    cmd = [cli, '--socket', socket, '--timeout', str(timeout), 'editor.pass-capture', json.dumps(params)]
    with (out / 'editor.log').open('rb') as log:
        start = log.seek(0, os.SEEK_END)
        if name == 'disconnect':
            # Terminate only our disposable CLI once the editor has switched
            # views. Never terminate the editor or inject desktop events.
            with subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL) as client:
                end = time.monotonic() + 10
                seen = b''
                while client.poll() is None and time.monotonic() < end:
                    seen += log.read()
                    if re.search(rb'PassDebugView[^\r\n]*sc_emissive', seen):
                        break
                    time.sleep(.001)
                else:
                    raise ValueError('Missed the live capture before disconnect')
                client.terminate()
                client.wait(timeout=10)
            if not client.returncode:
                raise ValueError('CLI completed before disconnect')
            result = dict(rc=client.returncode)
        else:
            hold = out / '.hold-publication'
            hold.touch(exist_ok=False)
            try:
                client = subprocess.run(cmd, env=env, capture_output=True, timeout=10)
            finally:
                hold.unlink()
            response = json.loads(client.stdout.decode('utf-8-sig'))
            if (client.returncode != 4 or response['ok'] or response['error']['code'] != 'ENGINE_ERROR'
                    or '超时' not in response['error']['message']):
                raise ValueError(response)
            result = dict(timeout_ms=timeout, rc=client.returncode, response=response)

        # Do not select the view again. Its pixels are checked alongside the
        # rest of the panel matrix. This request also drains the prior command.
        restored = capture(name + '-restored', 'albedo', 'albedo', 3)
        log.seek(start)
        receipts = set(re.findall(rb'\[StrictCapture\] sc_emissive frame=(\d+) world=(\d+) source=(card_draw|immutable_cards)\b', log.read()))
    if len(receipts) != 1:
        raise ValueError(f'{name}: expected a single interrupted native capture, got {receipts}')
    frame, world, source = receipts.pop()
    if (not previous['sourceFrame'] < int(frame) < restored['sourceFrame']
            or int(world) != restored['nativeWorldGeneration'] or digest(target) != before
            or any(out.glob('.primal-*.tmp'))):
        raise ValueError(f'{name}: stale frame, world mismatch or late file publication')
    result.update(frame=int(frame), world=int(world), source=source.decode(), restored=restored['sourceFrame'],
                  preserved_sha256=before)
    (out / (name + '.json')).write_text(json.dumps(result, indent=2))
    return restored


def check(args, work):
    out = args.output
    out.mkdir(parents=True)
    exe, project, env = stage(args, work)
    scenes = panel_scenes(project)
    log_path = out / 'editor.log'
    with log_path.open('wb') as log:
        proc = subprocess.Popen([exe], cwd=exe.parent, env=env, stdout=log, stderr=subprocess.STDOUT)
        paths = [p / '.primal' / f'editor-{proc.pid}.sock' for p in (Path.home(), work / 'prefs')]

        try:
            deadline = time.monotonic() + 150
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    timer = re.search(rb'RenderTimer\. Native error code is: (-?\d+)', log_path.read_bytes())
                    if timer:
                        raise RuntimeError(f'Avalonia RenderTimer startup failed ({int(timer[1])})')
                    raise RuntimeError(f'Editor exited with {proc.returncode}. See {log_path}')
                socket = next((s for s in paths if s.exists()), None)
                if socket and b'[EditorViewport] backend=' in log_path.read_bytes():
                    call = partial(invoke, args.cli, socket, out, env=env)
                    ping = call('editor.ping')
                    if ping['pid'] == proc.pid and ping['engineInitialized'] and ping['scene']:
                        break
                time.sleep(.5)
            else:
                raise TimeoutError(f'Editor did not present or open the command socket. See {log_path}')
            captures = run_matrix(call, out, scenes, panel=True,
                                  interrupt=partial(interrupt_capture, args.cli, socket, env, out))
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=30)

    text = log_path.read_text(encoding='utf-8', errors='replace')
    if '[LineBatchRenderer] Initialized successfully.' not in text:
        raise ValueError(f'Editor line shader initialization failed in {log_path}')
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
    for label, data in captures.items():
        frame, world = data['sourceFrame'], data['nativeWorldGeneration']
        shifted = label == 'away'
        scene = scenes[1 if shifted else 0].stem
        if data['sceneGuid'] != scene or (data['width'], data['height']) != (int(width), int(height)):
            raise ValueError(data)
        view, preset = data['capturedView'], data['preset']
        path = out / (label + '.png')
        stats = measure(path, int(width), int(height), view, preset, shifted)
        if view == 'sc_emissive':
            receipt = re.search(rf'\[StrictCapture\] sc_emissive frame={frame} world={world} source=(card_draw|immutable_cards)\b', text)
            if not receipt:
                raise ValueError(f'Missing material writer for {label} in {log_path}')
            stats['source'] = receipt.group(1)
        summary['targets'][label] = dict(stats, frame=frame, world=world, preset=preset, view=view)
    summary['recoveries'] = verify_recoveries(out, text, captures['off'], summary['submitted'])
    summary['camera'] = verify_panel_controls(captures, {**summary['targets'], **summary['recoveries']})
    # Allow temporal lighting to settle differently. Both endpoints must retain both panels.
    first, last = (summary['targets'][name]['centre_row'] for name in ('off', '4-p3-off'))
    summary['return_rgb_delta'] = [[b - a for a, b in zip(x, y)] for x, y in zip(first, last)]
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

"""Export a lit two-part mesh and check every covered albedo pixel after relocation."""
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

from check_draw_capture import decode, require
from check_player_window import fixture_env, rgba
from check_texture_import import dds
from player_world_surface import write_panel_project
from report import raw_bytes


def package(exporter, root):
    project = root / 'authoring'
    assets = project / 'Content/Panel'
    assets.mkdir(parents=True)
    write_panel_project(project)
    scene_path, = (project / 'Scenes').glob('*.scene')
    source = json.loads(scene_path.read_text())
    source['Entities'].append(dict(EntityGuid='77a0402a-ae2a-48c6-b7ff-06acc0cb4f43', Name='Lamp',
                                   IsEnabled=True, Components=[
        {'$type': 'transform', 'Data': dict(IsEnabled=True, PositionZ=-2.5)},
        {'$type': 'light', 'Data': dict(IsEnabled=True, LightType=1, Intensity=1000, Range=8,
                                      ColorR=1, ColorG=1, ColorB=1, CastShadow=False, Photometric=True)}]))
    scene_path.write_text(json.dumps(source))
    # Keep the original hashed material keys and all LODs. Remove the
    # emissive SMAT trailer so only the texture can supply panel color.
    mesh = gzip.decompress((Path(__file__).with_name('fixtures') / 'panel.mesh.gz').read_bytes())
    magic, size = struct.unpack_from('<4sI', mesh, len(mesh) - 8)
    require(magic == b'SMAT', 'Panel mesh changed')
    body = mesh[:-size]
    rows = []
    # Include a midtone (RGB565 component 8/31) to distinguish a single
    # sRGB conversion from raw bytes or double decoding.
    for name, code in [('red', 0x401f), ('grey', 0x07e0), ('black', 0xf808)]:
        # Names and colors intentionally disagree. Slot one is unused.
        uri = name + '/color.dds'
        record = name + '.png'
        old = struct.pack('<I', len(record)) + record.encode()
        require(body.count(old) == 1, f'Expected one reference to {record}')
        body = body.replace(old, struct.pack('<I', len(uri)) + uri.encode())
        rows.append(dict(name=name, diffuse=uri))
        (assets / name).mkdir()
        (assets / uri).write_bytes(dds(b'DXT5', struct.pack('<BB6xHHI', 255, 0, code, 0, 0)))
    (assets / 'panel.model.json').write_text(json.dumps(dict(source='panel.gltf', materials=rows)))
    (assets / 'panel.mesh').write_bytes(body)
    with (root / 'export.log').open('wb') as stream:
        subprocess.run([exporter, project / 'Panel.primal', '--export-world', root / 'portable'],
                       env=dict(os.environ, PRIMAL_MODEL_MATERIALS='1'), stdout=stream,
                       stderr=subprocess.STDOUT, check=True, timeout=60)
    project.rename(root / 'unavailable')
    bundle = root / 'relocated'
    (root / 'portable').rename(bundle)
    scene, = bundle.glob('data/*/*.primalrun')
    text = scene.read_text()
    require(text.count('tex_material ') == 3 and 'tex ' not in text and str(project) not in text,
            'Expected three portable material slots')
    copied, = scene.parent.glob('_assets/*.mesh')
    require(copied.read_bytes() == body, 'Geometry changed during export')
    return bundle / 'project.primalworld'


def panel_colors(path, swapped=False, check_camera=False, ecs=False):
    final = rgba(path, (256, 256))
    centers = [list(final[i:i+3]) for i in ((128*256 + x)*4 for x in (97, 159))]
    for rgb, channel in zip(centers, (0, 2) if swapped != ecs else (2, 0)):
        require(rgb[channel] > 100 and rgb[channel] > 2 * max(rgb[:channel] + rgb[channel+1:]),
                f'Unlit or incorrect final panel in {path}: {rgb}')
    if check_camera:
        # B shifts right in world space. Sample a B-only and an A-only point
        # in each projection. ECS looks down local -Z with the opposite X axis.
        points = (185, 84) if ecs else (60, 180)
        edges = [max(final[i:i+3]) for i in ((128*256 + x)*4 for x in points)]
        lit, empty = edges if swapped else edges[::-1]
        require(lit > 100 and empty <= 1,
                f'Unexpected camera or stale panel in {path}: {edges}')
    return centers


def switch_trace(log, sequence):
    events = [dict(re.findall(r'(\w+)=(\S+)', line)) for line in log.splitlines() if '[Player.Stage]' in line]
    frames = [e for e in events if e['kind'] == 'frame']
    activations = [e for e in events if e['kind'] == 'world_active']
    require(len(frames) == len(sequence) and len(activations) == len(sequence)//2 - 1,
            'Incomplete world replay')
    require(any(e['kind'] == 'prepare_end' and e['scene'] == 'Broken' and e['ok'] == '0'
                for e in events), 'Broken did not fail during preparation')
    local = {'A': 0, 'B': 0}
    previous, generation = 'A', 1
    switches = []
    for n, (key, row) in enumerate(zip(sequence, frames), 1):
        local[previous] += 1
        require(int(row['first_tick_gen']) == generation and row['steps'] == row['scheduled'] == '1',
                f'Unexpected simulation owner at frame {n}')
        if key != previous:
            active = activations[len(switches)]
            generation += 1
            require(active['scene'] == key and int(active['gen']) == generation and
                    int(row['start_ns']) <= int(active['ns']) <= int(row['ns']),
                    f'Incorrect activation at frame {n}')
            switches.append(dict(frame=n, scene=key, logic_ms=int(row['logic_ns'])/1e6))
        require(int(row['frame']) == int(row['step']) == n and row['scene'] == key and
                int(row['gen']) == generation and int(row['local_step']) == local[key] and
                row['render_ok'] == '1' and row['pending_materials'] == '0',
                f'Incomplete or incorrect world at frame {n}')
        previous = key
    return switches


def check_switch(player, backend, root, world, rounds, ecs=False):
    root.mkdir()
    scene, = world.parent.glob('data/*/*.primalrun')
    shutil.copytree(scene.parent / '_assets', root / '_assets', copy_function=os.link)
    # Keep the exported bundle intact. Both scenes use the same mesh and TEXRs.
    a = scene.read_text().replace('scene "Panel"', 'scene "A"')
    if ecs:
        a = a.replace('rot 0 0 0\n', 'rot 0 3.14159265 0\n', 1)
    b = re.sub(r'^tex_material ([02]) 0 ', lambda m: f'tex_material {2-int(m[1])} 0 ', a, flags=re.M)
    b = b.replace('scene "A"', 'scene "B"').replace('\nidentity ', '\nidentity B-')
    b = b.replace('pos 0 0 -5\n', 'pos 0.35 0 -5\n')
    broken = re.sub(r'^tex_material 0 0 ".*"$', 'tex_material 0 0 "_assets/missing.texture"', b, flags=re.M)
    (root / 'broken.primalrun').write_text(broken.replace('scene "B"', 'scene "Broken"'))
    manifest = '# primal-runtime-world v1\nproject slots\nentry A\nscene Broken "broken.primalrun"\n'
    for key, text, action in [
        ('A', a, """if s.n == 2 then assert(world.switch('Broken')) end
    if s.n == 3 then assert(world.error() ~= '') end
    if s.n >= 3 and s.n % 2 == 1 then assert(world.switch('B')) end"""),
        ('B', b, "if s.n % 2 == 0 then assert(world.switch('A')) end"),
    ]:
        manifest += f'scene {key} "{key}.primalrun"\n'
        (root / f'{key}.primalrun').write_text(
            text + f'entity\nidentity {key}-control\nname "Control"\nscript "{key}.lua"\nend\n')
        (root / f'{key}.lua').write_text(f"""local M = {{}}
function M:update()
    local s = state.entities[entity_id]
    s.n = (s.n or 0) + 1
    {action}
end
return M
""")
    path = root / 'project.primalworld'
    path.write_text(manifest)
    env = fixture_env(False)
    env.pop('LUMEN_COMPARE_DIR', None)
    env.update(PRIMAL_RENDER_SCALE='1', PRIMAL_PLAYER_STAGE_TIMING='1')
    if ecs:
        env['PRIMAL_TEST_PLAYER_GRAPH_ENTRY'] = 'scene-camera'
    sequence = 'AA' + 'BBAA' * rounds
    log = root / 'player.log'
    base = [player, '--backend', backend, '--debug', '--world-gi',
               '--offscreen', '--width', '256', '--height', '256', '--fixed', '--save-dir', root / 'slots']
    command = base + ['--world', path]
    with log.open('wb') as stream:
        subprocess.run(command + ['--dryrun', str(len(sequence)), '--record', root / 'final',
                                  '--record-frames', str(len(sequence))],
                       cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=90 + 6*rounds, check=True)
    text = log.read_text(errors='replace')
    require(f'active RHI backend={backend}' in text and '[Vulkan validation] ERROR:' not in text and
            'assertion failed' not in text and 'missing or invalid tex_material dependency:' in text,
            f'Expected a rejected texture dependency and successful switches: {log}')
    # Dryrun commits one step before each render. Failed preparation must leave A visible.
    switches = switch_trace(text, sequence)
    colors = [panel_colors(root / f'final/frame_{i:04}.png', key == 'B', check_camera=True, ecs=ecs)
              for i, key in enumerate(sequence)]
    (root / 'result.json').write_text(json.dumps(dict(panel_rgb=colors, switches=switches), indent=2))
    print(backend, 'rejected texture, switches', len(switches), 'frames', len(colors))
    require(not list((root / 'slots').glob('*.sav')), 'Successful activation should not write a recovery slot')
    if not ecs:
        # Change only the old camera. Compare B at the same frame and jitter phase.
        shifted = root / 'shifted.primalworld'
        shifted.write_text(manifest.replace('"A.primalrun"', '"shifted.primalrun"'))
        (root / 'shifted.primalrun').write_text((root / 'A.primalrun').read_text().replace(
            'pos 0 0 -5\n', 'pos -1.3 0 -5\n', 1))
        with (root / 'shifted.log').open('wb') as stream:
            subprocess.run(base + ['--world', shifted, '--dryrun', '3', '--record', root / 'shifted',
                                   '--record-frames', '3'], cwd=root, env=env, timeout=90, check=True,
                           stdout=stream, stderr=subprocess.STDOUT)
        def peak_difference(frame):
            before, after = (rgba(root / folder / f'frame_{frame:04}.png', (256, 256))
                             for folder in ('final', 'shifted'))
            return max(abs(x-y) for x,y in zip(before, after))
        require(peak_difference(1) > 100 and peak_difference(2) <= 5,
                'Changing the previous camera should affect A and leave the first frame of B unchanged')
        check_first_frame_recovery(command, root, env)


def check_first_frame_recovery(command, root, env):
    # Make the capture metadata unwritable only on B's first frame. The GPU
    # can finish that frame even though the render entry reports failure.
    probe = root / 'fault'
    (probe / 'frame-3/capture.json').mkdir(parents=True)
    fault = dict(env, LUMEN_COMPARE_DIR=str(probe), LUMEN_COMPARE_FRAMES='3', LUMEN_COMPARE_PASSES='NoSuchPass')
    with (probe / 'failed.log').open('wb') as stream:
        failed = subprocess.run(command + ['--dryrun', '3'], cwd=root, env=fault, timeout=90,
                                stdout=stream, stderr=subprocess.STDOUT)
    log = (probe / 'failed.log').read_text(errors='replace')
    slot, = (root / 'slots').glob('recovery-*.sav')
    require(failed.returncode == 4 and f'--load-slot {slot.stem}' in log and
            re.search(r'kind=frame .*scene=B frame=3 .*render_ok=0', log), 'Missing first-frame failure or recovery')
    saved = slot.read_bytes()
    with (probe / 'resume.log').open('wb') as stream:
        subprocess.run(command + ['--dryrun', '5', '--load-slot', slot.stem, '--record', probe / 'final',
                                  '--record-frames', '5'], cwd=root, env=env, timeout=90, check=True,
                       stdout=stream, stderr=subprocess.STDOUT)
    log = (probe / 'resume.log').read_text(errors='replace')
    steps = re.findall(r'kind=frame .*scene=(\w+) .*local_step=(\d+)', log)
    require(steps == [('A','4'), ('B','0'), ('B','1'), ('A','5'), ('A','6')] and slot.read_bytes() == saved,
            'Expected to continue the previous world after step 3 and switch again')
    for i, (scene, _) in enumerate(steps):
        panel_colors(probe / f'final/frame_{i:04}.png', scene == 'B', check_camera=True)


def check(player, backend, root, world):
    root.mkdir()
    env = fixture_env(False)
    env.pop('LUMEN_COMPARE_TEXTURE_ROIS', None)
    env.update(PRIMAL_RENDER_SCALE='1', LUMEN_COMPARE_DIR=str(root / 'draw'), LUMEN_COMPARE_FRAMES='5',
               LUMEN_COMPARE_CULL_STAGES='1', LUMEN_COMPARE_PASSES=(
                   'Culling.AfterExpansion,Culling.AfterOcclusion,Culling.Result,GI.GBuffer'))
    log = root / 'player.log'
    with log.open('wb') as stream:
        subprocess.run([player, '--backend', backend, '--debug', '--world', world, '--world-gi',
                        '--offscreen', '--width', '256', '--height', '256', '--fixed', '--dryrun', '5',
                        '--record', root / 'final', '--record-frames', '2', '--record-every', '4',
                        '--save-dir', root / 'slots'], cwd=root,
                       env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=90, check=True)
    text = log.read_text(errors='replace')
    require(f'active RHI backend={backend}' in text and '[Vulkan validation] ERROR:' not in text,
            f'Invalid run: {log}')
    frame = root / 'draw/frame-5'
    result = {}
    decode(frame, result)
    rows = result['instances']
    require(len(rows) == 2 and all(r['draw_material'] and r['visible'] for r in rows)
            and rows[0]['draw_material'] != rows[1]['draw_material'], 'Expected two distinct textured draws')
    info = result['gbuffer']
    color, depth = info['albedo'], info['depth']
    w, h = color['width'], color['height']
    require(depth['format'] == 78 and color['format'] in (32, 36) and
            (depth['width'], depth['height']) == (w, h), 'Expected D32 and 8-bit albedo')
    pixels = raw_bytes(frame.parent, frame / color['file'])
    z = raw_bytes(frame.parent, frame / depth['file'])
    counts = [0, 0]
    for i, (value,) in enumerate(struct.iter_unpack('<f', z)):
        if value >= 1:
            continue
        side = int(i % w >= w // 2)
        counts[side] += 1
        rgb = pixels[i*4:i*4+3]
        if color['format'] == 32:
            rgb = rgb[::-1]
        mid, green, primary = rgb[::-1] if side else rgb
        require(primary == 255 and green == 0 and abs(mid - 14) <= 1,
                f'Wrong slot or sRGB conversion at {i%w},{i//w}: {rgb.hex()}')
    require(min(counts) > 1000, 'Missing panel')
    result['covered'] = counts
    result['panel_rgb'] = panel_colors(root / 'final/frame_0001.png')
    print(backend, counts, result['panel_rgb'])
    (root / 'result.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('exporter', type=Path)
    parser.add_argument('backend')
    parser.add_argument('output', type=Path)
    parser.add_argument('--switch', action='store_true', help='Also replay a rejected texture and A → B → A')
    parser.add_argument('--round-trips', type=int, default=1, help='A → B → A cycles with --switch (50 for T18)')
    args = parser.parse_args()
    if args.round_trips < 1:
        parser.error('--round-trips must be positive')
    root = args.output.resolve()
    world = package(args.exporter.resolve(), root)
    check(args.player.resolve(), args.backend, root / args.backend, world)
    if args.switch:
        check_switch(args.player.resolve(), args.backend, root / args.backend / 'switch', world, args.round_trips)
        check_switch(args.player.resolve(), args.backend, root / args.backend / 'scene-camera', world, 1, ecs=True)

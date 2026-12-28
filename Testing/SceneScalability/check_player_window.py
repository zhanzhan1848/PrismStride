"""Check Player window submission and the same frame's render target, separately from display timing."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'DynamicGI'))
from player_world_lights import rgba


def check(player, rooms, backend, output, draw_capture=False, gallery=False):
    world = (rooms if gallery else rooms / 'panel-world') / 'project.primalworld'
    draw_capture = draw_capture or gallery
    result, bare = replay(player, world, backend, output, draw_capture=draw_capture, gallery=gallery)
    if draw_capture:
        # Keep identical instrumentation in the two runs. A diagnostic copy
        # can change state transitions even when the underlying draw is unchanged.
        hud, overlay = replay(player, world, backend, output / 'hud', hud=True, draw_capture=True, gallery=gallery)
        if hud['draw']['visible_ids_sha256'] != result['draw']['visible_ids_sha256']:
            raise ValueError('HUD changed the visible cluster IDs or their draw order')
        if result['draw']['ssr'] and hud['draw']['ssr']['sha256'] != result['draw']['ssr']['sha256']:
            raise ValueError('HUD changed the reflection texture before composition')
        hud['first_hud'] = verify_hud(bare[0], overlay[0])
        hud.update(verify_hud(bare[1], overlay[1]))
        result['hud'] = hud
    # Keep both HUD runs at native defaults. Metal already gathers at 960x540.
    # Only the other backends need a second bare target for a like-for-like view.
    if gallery and result['gather_grid'] != [960, 540]:
        matched, _ = replay(player, world, backend, output / 'matched', draw_capture=True,
                            gallery=True, full_gather=True)
        if matched['draw']['visible_ids_sha256'] != result['draw']['visible_ids_sha256']:
            raise ValueError('Changing the gather grid changed the visible cluster IDs or their draw order')
        result['matched'] = matched
    # Check the ordinary cold frame as well as the diagnostic draw. Capture
    # can introduce buffer transitions that hide missing draw dependencies.
    (output / 'submission.json').write_text(json.dumps(result, indent=2))
    if not gallery:
        check_panel(output, result)
        if draw_capture:
            check_panel(output / 'hud', result['hud'])
    print(result)


def check_panel(directory, receipt):
    for index, key in enumerate(('first_rgb', 'target_rgb')):
        red, green, blue = receipt[key]
        if red < 120 or red <= 4 * max(green, blue):
            image = directory / f'final/frame_{index:04}.png'
            raise ValueError(f'Expected illuminated red panel at center of {image}, got {receipt[key]}')


def fixture_env(gallery):
    env = dict(os.environ, PRIMAL_PRESENT_DIAG='1', PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0',
               PRIMAL_RENDER_SCALE='.5')
    if gallery:
        # Exercise the cooked mesh flags, including the two unmarked boxes.
        env.pop('PRIMAL_VK_TANGENT_FRAME', None)
        for key in ('PRIMAL_DDGI_GATHER_BASE', 'PRIMAL_DDGI_GATHER_BASE_DIV',
                    'PRIMAL_DDGI_FULL_RES_GATHER', 'PRIMAL_METAL_GATHER_GEOMETRY'):
            env.pop(key, None)
    else:
        env.update(PRIMAL_GI_VIS_DIVISOR='4', PRIMAL_SC_RADIOSITY_STRIDE='4',
                   PRIMAL_VK_WORLD_BOUNCE_REUSE='1', PRIMAL_VK_WORLD_BOUNCE_SAMPLES='256',
                   PRIMAL_VK_WORLD_BOUNCE_SPACING='64', PRIMAL_VK_WORLD_SKY_SAMPLES='0')
    return env


def clear_capture_env(env):
    for key in ('LUMEN_COMPARE_DIR', 'PRIMAL_NEURAL_CAPTURE', 'PRIMAL_PRESENT_CAPTURE_PNG',
                'PRIMAL_PRESENT_CAPTURE_FRAME'):
        env.pop(key, None)


def profile_submissions(player, rooms, backend, output, *, offscreen=False):
    """Compare two independent fixed-step runs, keeping offscreen and surface timings separate."""
    world = rooms / 'panel-world/project.primalworld'
    env = fixture_env(False)
    clear_capture_env(env)
    env.update(PRIMAL_FRAME_TIMING='1', PRIMAL_PLAYER_STAGE_TIMING='1', PRIMAL_CPU_STALL_AUDIT='1')
    if offscreen:
        for key in ('PRIMAL_PLAYER_PRESENT_TIMING', 'PRIMAL_VK_PRESENT_TIMING', 'PRIMAL_PRESENT_DIAG'):
            env.pop(key, None)
        if backend == 'metal':
            env['PRIMAL_METAL_ENCODER_TIMING'] = '1'
    else:
        env.update(PRIMAL_PLAYER_PRESENT_TIMING='1', PRIMAL_VK_PRESENT_TIMING='1')
    library = 'libEngineDLL.dylib' if sys.platform == 'darwin' else 'EngineDLL.dll'
    output.mkdir(parents=True)
    (output / 'inputs.sha').write_text(''.join(
        f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n'
        for p in (player, player.with_name(library), world)))
    # Allow the three outstanding timestamp slots to resolve after frame 720.
    for directory in (output / 'a1', output / 'a2'):
        directory.mkdir()
        with (directory / 'player.log').open('wb') as log:
            subprocess.run([player, '--backend', backend, '--world-gi', '--world', world, '--fixed',
                            *(['--offscreen'] if offscreen else []),
                            '--width', '1920', '--height', '1080', '--dryrun', '724',
                            '--clock-trace', directory / 'clock.csv'], env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=240)
    with (output / 'summary.json').open('wb') as report:
        subprocess.run([sys.executable, '-B', Path(__file__).with_name('check_player_timing.py'),
                        output / 'a1', output / 'a2', '--backend', backend, '--logic-steps', '724',
                        '--offscreen' if offscreen else '--fixed-submissions'], stdout=report, check=True)


def replay(player, world, backend, output, *, draw_capture=False, hud=False, gallery=False, full_gather=False):
    last = 21 if gallery else 40
    output.mkdir(parents=True)
    env = fixture_env(gallery)
    if full_gather:
        env['PRIMAL_DDGI_FULL_RES_GATHER'] = '1'
    if draw_capture:
        # These receipts attribute work to submitted frames. The synchronous
        # draw readback makes this replay unsuitable for performance samples.
        if os.name == 'nt':
            env.update(PRIMAL_PLAYER_PRESENT_TIMING='1', PRIMAL_VK_PRESENT_TIMING='1', PRIMAL_FRAME_TIMING='1')
        env.update(PRIMAL_PLAYER_STAGE_TIMING='1', PRIMAL_CPU_STALL_AUDIT='1',
                   LUMEN_COMPARE_DIR=str(output / 'draw'), LUMEN_COMPARE_FRAMES=str(last),
                   LUMEN_COMPARE_CULL_STAGES='1', LUMEN_COMPARE_PASSES=(
                       'Culling.Result,Culling.AfterExpansion,Culling.AfterOcclusion,GI.GBuffer,'
                       'DeferredLighting,FusionIndirect,SurfaceCache.WorldLights'))
        check_ssr = not any(env.get(key, '').startswith('0') for key in ('PRIMAL_REFL', 'PRIMAL_SSR'))
        if check_ssr:
            env['LUMEN_COMPARE_PASSES'] += ',SSRPass,FusionComposite.Inputs'
        if gallery:
            env['LUMEN_COMPARE_PASSES'] += ',SurfaceCache.Policy,SCDDGI.CardAvgOutput,DDGIGIGather'
        env.pop('LUMEN_COMPARE_TEXTURE_ROIS', None)
    backbuffer = output / 'backbuffer.png'
    if backend == 'd3d12':
        env.update(PRIMAL_PRESENT_CAPTURE_FRAME=str(last), PRIMAL_PRESENT_CAPTURE_PNG=str(backbuffer.resolve()))
    trace = output / 'clock.csv'
    log = output / 'player.log'
    # Read the first and last targets of each fixture. Readback is excluded from timing runs.
    args = [player, '--backend', backend, '--world', world, '--world-gi', '--debug', '--fixed',
            '--width', '1920', '--height', '1080', '--dryrun', str(last), '--clock-trace', trace,
            '--record', output / 'final', '--record-frames', '2', '--record-every', str(last - 1)]
    if hud:
        args.extend(['--ui-doc', Path(__file__).resolve().parents[1] / 'RuntimeUI/fixtures/hud_s1.pui.json'])
    with log.open('wb') as stream:
        subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True, timeout=160)
    text = log.read_text(errors='replace')
    if (f'[player] active RHI backend={backend}' not in text or '[Vulkan validation] ERROR:' in text
            or 'footprint exceeds destination buffer' in text or '[D3D12_RTPASS] color attachment SKIPPED' in text
            or re.search(r'\[D3D12:validation\].*severity=(ERROR|CORRUPTION)', text)):
        raise ValueError(f'Backend or validation failure in {log}')
    rows = list(csv.DictReader(trace.read_text().splitlines()))
    if len(rows) != last or any(int(r['render_frame']) != i or r['render_ok'] != '1' or r['blit_ok'] != '1'
                              for i, r in enumerate(rows, 1)):
        raise ValueError(f'Incomplete window replay in {trace}')
    if backend == 'metal':
        submitted = text.count('[blit_surface_and_present] presentDrawable + commit done')
    else:
        signal = ('[PlayerVulkanSurface] vkQueuePresentKHR' if backend == 'vulkan'
                  else '[PlayerD3D12Surface] DXGI Present')
        counts = re.findall(re.escape(signal) + r' successful=(\d+)', text)
        submitted = int(counts[-1]) if counts else 0
    if submitted != len(rows):
        raise ValueError(f'Expected {len(rows)} submissions, got {submitted} in {log}')

    first = output / 'final/frame_0000.png'
    initial = rgba(first, (1920, 1080))
    image = output / 'final/frame_0001.png'
    pixels = rgba(image, (1920, 1080))
    center = 4 * (540 * 1920 + 960)
    red, green, blue = pixels[center:center + 3]
    if gallery:
        check_gallery(initial, text)
        check_gallery(pixels, text)
    result = dict(backend=backend, submitted=submitted, target_rgb=[red, green, blue],
                  first_rgb=list(initial[center:center + 3]), first_sha256=hashlib.sha256(first.read_bytes()).hexdigest(),
                  target_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                  world_sha256=hashlib.sha256(world.read_bytes()).hexdigest())
    if backend == 'd3d12':
        displayed = rgba(backbuffer, (1920, 1080))
        # FP16 to UNORM rounding can differ by one code. Check every RGB channel and the orientation.
        error = max(abs(a - b) for i, (a, b) in enumerate(zip(displayed, pixels)) if i % 4 != 3)
        if error > 1:
            raise ValueError(f'DXGI backbuffer differs from the render target by up to {error} levels')
        result.update(backbuffer_max_rgb_error=error, backbuffer_sha256=hashlib.sha256(backbuffer.read_bytes()).hexdigest())
    if draw_capture:
        result['draw'] = verify_draw(output / 'draw', text, int(rows[-1]['last_step']), gallery,
                                     ssr_backend=backend if check_ssr else None)
        if gallery:
            grid = result['gather_grid'] = result['draw']['gather']['grid']
            expected = [960, 540] if backend == 'metal' or full_gather else [480, 270]
            if grid != expected:
                raise ValueError(f'Unexpected gallery gather grid for {backend}: {grid}')
        frames = re.findall(r'\[Player.Stage\] kind=frame .*? frame=(\d+) step=(\d+) ', text)
        if frames != [(r['render_frame'], r['last_step']) for r in rows]:
            raise ValueError(f'Player stage trace and submitted frames disagree in {log}')
    return result, (initial, pixels)


def verify_hud(bare, overlay):
    # rgba() checks opaque alpha, so equal byte ranges also mean equal RGB8.
    for y in range(48, 1080):
        spans = ((0, 860), (1060, 1920)) if 984 <= y < 1032 else ((0, 1920),)
        for left, right in spans:
            span = slice(4 * (y * 1920 + left), 4 * (y * 1920 + right))
            if bare[span] != overlay[span]:
                raise ValueError(f'HUD changed the scene outside its controls at row {y}')

    def pixels(x0, y0, width, height):
        for y in range(y0, y0 + height):
            start = 4 * (y * 1920 + x0)
            for i in range(start, start + 4 * width, 4):
                yield overlay[i:i + 3]

    # The 160 px progress bar is 75% filled. Allow for text over the blue button.
    green = sum(g > max(r, b) + 60 for r, g, b in pixels(380, 18, 120, 12))
    blue = sum(b > max(r, g) + 60 for r, g, b in pixels(860, 984, 200, 48))
    if green < 120 * 12 * .9 or blue < 200 * 48 * .75:
        raise ValueError(f'Expected green progress and blue button, got {green} and {blue} pixels')
    return dict(green_pixels=green, blue_pixels=blue, outside_unchanged=True)


def check_gallery(pixels, text):
    # Check the authored directional light, separately from image visibility.
    entry = re.search(r'\[SunContract\] (.+)', text)
    if not entry:
        raise ValueError('Missing gallery lighting inputs')
    contract = json.loads(entry[1])
    world = contract.get('world_lights', {})
    sun = world.get('sun', {})
    if not (world.get('table_uploaded') and world.get('directional_count') == 1 and
            sun.get('photometric') and sun.get('intensity') == 8 and sun.get('casts_shadow')):
        raise ValueError(f'Unexpected gallery lighting inputs: {world}')
    paths = re.findall(r"\[player\] bound world texture '([^']+)'", text)
    if len(set(paths)) != 72:
        raise ValueError('Incomplete Sponza texture bindings')
    # Sample fabric patches on both sides, away from HUD and screen edges.
    for left, channel in ((410, 0), (1290, 1)):
        colored = 0
        for y in range(500, 820, 4):
            for x in range(left, left + 220, 4):
                i = 4 * (y * 1920 + x)
                r, g, b = pixels[i:i+3]
                foreground, other = (r, g) if channel == 0 else (g, r)
                if foreground > max(other, b) + 40:
                    colored += 1
        if colored < 400:
            raise ValueError(f'Missing gallery fabric around x={left}, colored samples={colored}')


def verify_draw(directory, text, step, gallery=False, *, ssr_backend=None):
    from check_draw_capture import decode
    from report import capture

    report = {}
    decode(directory / f'frame-{step}', report, ssr_backend=ssr_backend, gallery=gallery)
    receipt = re.findall(r'\[DrawCapture\] completed_frame=(\d+) slot=(\d+) command=(\d+) fence=(\d+)', text)
    if len(receipt) != 1:
        raise ValueError(f'Expected one completed draw, got {receipt}')
    frame, slot, command, fence = map(int, receipt[0])
    if (frame != report['engine_frame'] or slot != report['culling']['slot']
            or len(report['instances']) != (395 if gallery else 15) or not report['visible']):
        raise ValueError(f'Incomplete draw at frame {frame}, slot {slot}')
    if gallery:
        eye = report['camera']['position']
        if (report['culling']['cluster_refs'] != 3317 or
                any(abs(a - b) > .001 for a, b in zip(eye, (8., 1.7, 0.)))):
            raise ValueError('Gallery mesh or camera mismatch')
    report.update(command=command, fence=None if fence == 2**64 - 1 else fence,
                  completion="command_wait", logic_step=step)
    (directory / 'draw.json').write_text(json.dumps(report, indent=2))
    capture.archive(argparse.Namespace(output=directory, clean=True))
    if report.get('environment_valid') is not False:
        raise ValueError('Neither fixture supplies a specular environment. Expected a zero IBL validity mask.')
    ids = json.dumps(report['visible_cluster_ids']).encode()
    return dict(frame=frame, slot=slot, command=command, logic_step=step, visible=report['visible'],
                ssr=report.get('ssr'), gather=report.get('gather'), cards=report.get('cards'),
                visible_ids_sha256=hashlib.sha256(ids).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('rooms', type=Path)
    parser.add_argument('backend', choices=('vulkan', 'metal', 'd3d12'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--draw-capture', action='store_true', help='Record frame 40 draw inputs and compare a HUD replay')
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument('--profile-submissions', action='store_true', help='Fixed-step window submissions without a display verdict')
    profile.add_argument('--profile-offscreen', action='store_true', help='Fixed-step CPU and GPU profiling without a window or presentation')
    parser.add_argument('--gallery', action='store_true', help='Use a cooked gallery world directory and check frame 21 with and without HUD')
    args = parser.parse_args()
    if args.profile_submissions or args.profile_offscreen:
        if args.draw_capture or args.gallery:
            parser.error('Submission profiling uses the unrecorded panel fixture')
        profile_submissions(args.player.resolve(), args.rooms.resolve(), args.backend, args.output.resolve(),
                            offscreen=args.profile_offscreen)
    else:
        check(args.player.resolve(), args.rooms.resolve(), args.backend, args.output.resolve(), args.draw_capture, args.gallery)

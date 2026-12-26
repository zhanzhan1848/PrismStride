"""Render the default Metal Fusion path, retaining only the review image and measurements."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/win-ci'))
from parity_report import read_p6, write_png


def check(exe, output):
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ('PRIMAL_TONE_', 'PRIMAL_METAL_EYE_', 'SPONZA_', 'LUMEN_COMPARE_'))}
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        frame = Path(folder) / 'frame.ppm'
        env.setdefault('PRIMAL_TEST_ASSET_DIR', str(ROOT / 'EngineTest/assets'))
        env.update(PRIMAL_SHADER_ROOT=str(ROOT), PRIMAL_TEST_MODEL='Sponza.model',
                   PRIMAL_RENDER_SCALE='1', SPONZA_CAPTURE=str(frame),
                   SPONZA_CAPTURE_FRAME='350', SPONZA_MAX_FRAMES='351')
        run = subprocess.run([exe], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=180, check=True)
        log = run.stdout.decode(errors='replace')
        # A compiler banner says nothing about which passes actually ran.
        if '[SunContract] ' not in log:
            for marker in ('Failed to create window', 'Failed to create Metal device',
                           'Failed to initialize RenderSystem', 'Shader compilation error',
                           'Failed to compile', 'Missing shader', 'Failed to initialize StandardRenderPipeline',
                           'Failed to load Sponza'):
                if marker in log:
                    raise ValueError(f'Metal initialization failed: {marker}')
            raise ValueError('Metal exited before reporting a rendered frame')
        contract = json.loads(log.rsplit('[SunContract] ', 1)[1].splitlines()[0])
        checks = dict(fusion='[FUSION_COMPOSITE] exec ' in log,
                      complete='[MetalSponza] clean exit at frame 351' in log,
                      render=contract['passes']['render'], captured=frame.is_file())
        print(json.dumps(checks), flush=True)
        w, h, rgb = read_p6(frame)
    write_png(output / 'art2_mac_metal_f350.png', w, h, rgb)
    if not checks['complete'] or not checks['fusion'] or checks['render'] != [1280, 720]:
        raise ValueError(f'Metal frame provenance failed: {checks}')
    if (w, h) != (1280, 720):
        raise ValueError(f'Unexpected Metal target {w}x{h}')
    exposure = contract['exposure']

    def median(x0, y0, x1, y1):
        return statistics.median(rgb[i + 1] for y in range(y0, y1)
                                 for i in range(3 * (w * y + x0), 3 * (w * y + x1), 3))

    # Neutral stone in the shaded arcade and on the sunlit column. The legacy
    # clamp crushes the former and clips most of the latter at fixed EV0.
    shadow = median(50, 140, 450, 500)
    column = median(1065, 96, 1110, 264)
    white = sum(r == g == b == 255 for r, g, b in zip(rgb[::3], rgb[1::3], rgb[2::3]))
    result = dict(checks=checks, exposure=exposure, shadow_median_g=shadow, column_median_g=column,
                  white_pixels=white, frame=350)
    (output / 'metal-tone.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    if (exposure['base'] != .1 or exposure['ev'] != 0 or exposure['adapt_enabled']
            or exposure['force_aces'] or exposure['force_passthrough']):
        raise ValueError('Expected default fixed EV0 ACES on Metal')
    if not (4 <= shadow < column and 100 < column < 250 and white < w * h * .01):
        raise ValueError('Metal Sponza lost shadow or highlight detail')


if __name__ == '__main__':
    check(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())

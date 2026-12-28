"""Check sky extinction and relighting in a shader-ready build. Use a new output directory."""
import argparse
import json
import math
import os
from pathlib import Path
import struct

from check_sdf_motion import MOTION
from moving_geometry import render
from player_world_lights import rgba


# Switch off after the default 90-frame warmup so the world radiance cache
# has contributed, then sample both the first and fortieth dark frames.
FRAMES = (4, 104, 105, 144, 145)
RECEIVER = (217, 208, 32, 12)


def check(out, *, stratified=False):
    for n in FRAMES:
        root = out / 'draw' / f'frame-{n}'
        meta = json.loads((root / 'capture.json').read_text())
        assert meta['complete'] and meta['completion_checked'] and meta['ordinal'] == n and meta['engine_frame'] == n - 1, n
        item, = (r for r in meta['resources'] if (r['pass'], r['name']) == ('FusionComposite', 'FusionOutput'))
        assert item['status'] == 'captured' and item['format'] == 55, item
        assert (item['source_x'], item['source_y'], item['width'], item['height']) == RECEIVER, item
        raw = (root / item['file']).read_bytes()
        assert len(raw) == RECEIVER[2] * RECEIVER[3] * 8
        rgb = [v for pixel in struct.iter_unpack('<4e', raw) for v in pixel[:3]]
        assert all(map(math.isfinite, rgb)), n
        pixels = rgba(out / f'{n - 1}.png', (240, 144))
        peak = max(max(pixels[c::4]) for c in range(3))
        linear = max(map(abs, rgb))
        print(f'frame={n} receiver_peak={linear:g} rgb8_peak={peak}')
        if stratified and n == 104:
            # Interior of the uniform floor, away from the wall and silhouette.
            # Vulkan mode 3 reference: mean red 209, mean row range 4 codes.
            # Check brightness too so a blank or darkened floor cannot pass.
            rows = [pixels[4*(y*240+56):4*(y*240+184):4] for y in range(76, 116)]
            mean = sum(map(sum, rows)) / (128 * len(rows))
            spread = sum(max(row) - min(row) for row in rows) / len(rows)
            print(f'floor_red={mean:.2f} mean_row_range={spread:.2f}')
            assert abs(mean - 209) <= 0.05 * 209 and spread <= 8, 'Uneven or mislit floor'
        if n in (104, 145):
            assert min(rgb) > 1e-4 and peak > 0, f'Unlit sky control at frame {n}'
        else:
            assert linear <= 1e-4 and peak == 0, f'Residual sky lighting at frame {n}'


def check_tile_sky(args):
    from check_receivers import Frame
    # Refresh every card and use the same unfiltered, unit-weight tile estimate
    # on both APIs. LightEval reads the same slot three frames later.
    os.environ.update(SC_INDIRECT='1', PRIMAL_SC_WARMUP_FRAMES='0', PRIMAL_SC_BUDGET='0',
                      PRIMAL_SC_RADIOSITY_STRIDE='1', PRIMAL_SC_RADIOSITY_TILE='32',
                      PRIMAL_SC_RADIOSITY_W='1', PRIMAL_SC_TILE_RECON='0',
                      PRIMAL_GI_SKY_INTENSITY='2', LUMEN_COMPARE_FRAMES='6',
                      LUMEN_COMPARE_PASSES='SurfaceCache.LightEval',
                      LUMEN_COMPARE_TEXTURE_ROIS='SurfaceCache.LightEval/lighting@48,16,97,1')
    args.frames = 6
    render(args, (MOTION[0],) * args.frames, sky_steps={1: 1}, capture_frames=(6,))
    frame = Frame(args.out / 'draw', 6)
    # Tile 1 sees the sky on 16 of 32 rays. Tile 4 sees only the lower
    # hemisphere, so the expected RGB is twice the horizon color.
    partial, clear = [frame.read('SurfaceCache.LightEval', 'lighting', '<4e', (x, 16)) for x in (48, 144)]
    print(f'partially_occluded={partial} clear={clear}')
    assert all(abs(a - b) < .02 for a, b in zip(clear, (8.8, 8.4, 7.6, 1))), clear
    assert partial[3] == 1 and 4 < partial[0] < partial[2] < 6.1, partial


def check_zero_radiance(args):
    # Leave the scene's ambient multiplier enabled. A disabled environment would
    # also suppress the legacy floor and hide artificial in-volume irradiance.
    from check_receivers import Frame
    rect = (54, 52, 8, 3) if args.backend == 'metal' else (27, 26, 4, 2)
    os.environ.update(PRIMAL_GI_SKY_INTENSITY='0', LUMEN_COMPARE_FRAMES='4',
                      LUMEN_COMPARE_PASSES='DDGIGIGather',
                      LUMEN_COMPARE_TEXTURE_ROIS='DDGIGIGather/DDGIHalfResGI@' + ','.join(map(str, rect)))
    args.frames = 4
    render(args, (MOTION[0],) * args.frames, sky_steps={1: 1}, capture_frames=(4,))
    frame = Frame(args.out / 'draw', 4)
    x, y, width, height = rect
    for row in range(y, y + height):
        for col in range(x, x + width):
            sample = frame.read('DDGIGIGather', 'DDGIHalfResGI', '<4e', (col, row))
            assert sample == (0, 0, 0, 1), (col, row, sample)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--backend', choices=['metal', 'vulkan'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--stratified', action='store_true', help='Check fixed latitude DDGI and floor uniformity')
    mode.add_argument('--zero-radiance', action='store_true', help='Check unlit in-volume diffuse irradiance')
    mode.add_argument('--tile-sky', action='store_true', help='Check sky radiance and SDF occlusion in two cache tiles')
    args = parser.parse_args()
    if args.stratified:
        os.environ['DDGI_RAY_SAMPLE'] = '3'
    args.static, args.moving, args.frames, args.resize = 31, 0, FRAMES[-1], False
    os.environ.update(PRIMAL_BATCH_VISIBILITY='1', PRIMAL_PRESENT_DIAG='1',
                      PRIMAL_SC_PATCH_TRANSFORMS='1', PRIMAL_SDF_VOXEL_TILES='1',
                      LUMEN_COMPARE_DIR=str(args.out.resolve() / 'draw'),
                      LUMEN_COMPARE_FRAMES=','.join(map(str, FRAMES)), LUMEN_COMPARE_PASSES='FusionComposite',
                      LUMEN_COMPARE_TEXTURE_ROIS='FusionComposite/FusionOutput@' + ','.join(map(str, RECEIVER)))
    if args.tile_sky:
        check_tile_sky(args)
    elif args.zero_radiance:
        check_zero_radiance(args)
    else:
        render(args, (MOTION[0],) * args.frames, sky_steps={1: 0, 5: 1, 105: 0, 145: 1}, capture_frames=FRAMES)
        check(args.out, stratified=args.stratified)

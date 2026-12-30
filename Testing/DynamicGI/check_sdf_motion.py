"""Compare full and incremental GlobalSDF updates with no scene package.

Run from a shader-ready build environment. The output directory must be new.
The two initially coincident boxes straddle a 32-bit motion mask word boundary.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from moving_geometry import render


# First one box moves, then the other, then both return. Cross only the
# near cascade's boundary and move one box again after the grid rebuild.
MOTION = ((39.75, 2, 2), (39.75, -2, 2), (39.75, -2, 0), (39.75, 2, 2),
          (40.25, -2, 2), (40.25, 2, 2), (39.75, 2, 0), (39.75, 2, 2))


def capture(args):
    args.out /= args.run
    args.static, args.moving, args.frames, args.resize = 31, 2, len(MOTION), False
    os.environ.update(PRIMAL_BATCH_VISIBILITY='1', PRIMAL_PRESENT_DIAG='1',
                      PRIMAL_SC_PATCH_TRANSFORMS='1' if args.run == 'patch' else '0',
                      PRIMAL_SDF_VOXEL_TILES='1', LUMEN_COMPARE_PASSES='GlobalSDF.Volume',
                      LUMEN_COMPARE_DIR=str(args.out.resolve() / 'draw'),
                      LUMEN_COMPARE_FRAMES=','.join(str(i + 1) for i in range(args.frames)))
    render(args, MOTION)


def volume(directory, frame):
    root = directory / 'draw' / f'frame-{frame}'
    info = json.loads((root / 'capture.json').read_text())
    assert info['complete'] and info['completion_checked'] and info['ordinal'] == frame
    resources = {r['name']: (root / r['file']).read_bytes() for r in info['resources']
                 if r['pass'] == 'GlobalSDF.Volume' and r['status'] == 'captured'}
    assert resources.keys() == {f'c{c}-m{level}' for c in range(3) for level in range(5)}
    return resources


def compare(out):
    out.mkdir(parents=True)
    for run in ('full', 'patch'):
        with (out / f'{run}.log').open('wb') as log:
            subprocess.run([sys.executable, __file__, *sys.argv[1:], '--run', run],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    full, patch = out / 'full', out / 'patch'
    log = (out / 'patch.log').read_text(errors='replace')
    # Two grid crossings rebuild only cascade 0. Each resets that cascade
    # to single-mover reuse, while cascades 1 and 2 retain both movers.
    groups = [row for row in log.splitlines() if 'motion_groups=' in row]
    if os.getenv('PRIMAL_SDF_PARALLEL_MOTION') == '1':
        assert log.count('parallel_voxels=') == len(groups)
    for level, expected in enumerate(('SMMSS', 'SMMMMMM', 'SMMMMMM')):
        modes = ''.join('M' if 'multi=true' in row else 'S' if 'reuse=true' in row else '?'
                        for row in groups if f'cascade={level} ' in row)
        assert modes == expected, (level, modes)
    assert 'motion_groups=' not in (out / 'full.log').read_text(errors='replace')
    initial = volume(full, 1)
    for frame in range(1, len(MOTION) + 1):
        current = volume(patch, frame)
        assert current == volume(full, frame), frame
        if frame in (4, 8):
            assert current == initial, frame
        if frame == 3:
            assert current['c0-m0'] != initial['c0-m0']
        image = f'{frame - 1}.png'
        assert (full / image).read_bytes() == (patch / image).read_bytes(), image
    print('GlobalSDF matched full updates for all cascades, mips and images.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['metal', 'vulkan'], required=True)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--run', choices=['full', 'patch'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run:
        capture(args)
    else:
        compare(args.out)

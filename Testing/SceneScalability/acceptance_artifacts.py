"""Publish final views and aggregate checks from the current CI run, never a capture tree."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/win-ci'))
from parity_report import read_p6, write_png


def select(data, fields):
    return {key: data[key] for key in fields.split() if key in data}


def cloth_summary(path):
    text = path.read_text(encoding='utf-8-sig', errors='replace')
    result = {}
    rows = sorted((source, int(layer), int(mip), int(digest))
                  for source, layer, mip, digest in re.findall(
                      r'\[F350Cloth\] source=(\S+) layer=(\d+) mip=(\d+) fnv64=(\d+)', text))
    if rows:
        result['mip_count'] = len(rows)
        layers = {(source, layer) for source, layer, _, _ in rows}
        # Only fingerprint a complete set of four fabrics, each with levels 0..10.
        if len(rows) == 44 and len(layers) == 4 and all(
                {m for s, l, m, _ in rows if (s, l) == key} == set(range(11)) for key in layers):
            payload = json.dumps(rows, separators=(',', ':')).encode()
            result['mips_sha256'] = hashlib.sha256(payload).hexdigest()
    sampler = re.search(r'\[SponzaSampler\] material max_anisotropy=(\d+) assigned=(true|false)\b', text)
    if sampler:
        result.update(max_anisotropy=int(sampler[1]), assigned=sampler[2] == 'true')
    return result


def collect(source, output):
    run = f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    output.mkdir()
    results = {}

    def read(path):
        return json.loads(path.read_text(encoding='utf-8-sig'))

    def images(folder, pattern):
        for path in folder.glob(pattern):
            dst = output / path.relative_to(source)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == '.ppm':
                write_png(dst.with_suffix('.png'), *read_p6(path))
            else:
                shutil.copyfile(path, dst)

    def summary(path, fields=None):
        if path.is_file():
            data = read(path)
            results[path.relative_to(source).as_posix()] = select(data, fields) if fields else data

    for api in ('metal', 'vulkan', 'd3d12'):
        for action in ('save', 'resume1', 'resume2'):
            images(source, f'world-{api}-{action}.png')
        for base in (source, source / 'gallery' / run):
            images(base / f'hud-{api}', 'preset-*.png')
            summary(base / f'hud-{api}/summary.json')

        editor = source / 'editor-window' / run / api
        # The editor fixture only writes render targets at the top level.
        summary(editor / 'submission.json')
        images(editor, '*.png')
        player = source / 'player-window' / run / api
        for scene in (player, source / 'gallery' / run / api, source / 'gallery' / api):
            summary(scene / 'submission.json')
            for variant in (scene, scene / 'hud', scene / 'matched'):
                images(variant, 'final/frame_*.png')
        images(player, 'limit/100000/final/frame_*.png')
        summary(player / 'large/summary.json', 'backend status runs reason player_sha256 hud_sha256')
        summary(player / 'display/summary.json',
                'backend measurement status reason exit_code p95_ms p95_absolute_noise_ms')

        # Keep distributions, not timestamps, process IDs or local directory names.
        for folder in (player / 'submissions', source / 'player-timing' / run / api):
            path = folder / 'summary.json'
            if path.is_file():
                data = read(path)
                timing = select(data, 'valid measurement physical_display_verified p95_absolute_noise_ms')
                timing['rounds'] = [select(row, 'valid backend metrics') for row in data.get('rounds', [])]
                results[path.relative_to(source).as_posix()] = timing
        motion = source / 'player-input' / run / api
        summary(motion / 'timing/motion.json', 'p95_ms')
        for folder in (player / 'motion', motion / 'visual'):
            images(folder, 'frames/frame_*.png')
            summary(folder / 'motion.json', 'backend display_verified stops')

    rooms = source / 'dynamic-gi/rooms'
    for name in ('native', 'metal', 'd3d12'):
        for scene in ('panel', 'sealed', 'onscreen', 'offscreen'):
            images(rooms / f'{scene}-{name}', 'final/frame_*.png')
        summary(rooms / f'{name}-measurements.json', 'measured reference')
        summary(rooms / f'door/{name}-door/door-response.json', 'checks transitions validation_errors')
    dx = source / 'dynamic-gi-d3d12'
    for scene in ('panel', 'sealed', 'onscreen', 'offscreen'):
        images(dx, scene + '.png')
    summary(dx / 'door-response.json', 'checks transitions validation_errors')
    summary(dx / 'd3d12-measurements.json', 'measured reference')

    for group in ('f350', 'cloth-trilinear', 'cloth-lod0'):
        folder = source / group
        images(folder, 'art2_win_*_f350.ppm')
        images(folder, 'art2_mac_*_f350.png')
        images(folder, 'triptych_*.png')
        for api in ('vulkan', 'd3d12'):
            log = folder / f'{api}-gion-mode0.stderr.log'
            if log.is_file() and (cloth := cloth_summary(log)):
                results.setdefault(f'{group}/cloth.json', {})[api] = cloth
    summary(source / 'f350/metal-tone.json')
    summary(source / 'f350/compare_mode7_interior.json', 'point_xy point_y mean_y mean_abs frac_gt8 pass budget_match')
    summary(source / 'f350/f350_report.json', 'all_ok rows')
    for path in (source / 'f350').glob('compare_*.json'):
        if path.name != 'compare_mode7_interior.json':
            summary(path, 'pairs')
    report = dict(commit=os.environ['GITHUB_SHA'], run=run, checks=results)
    (output / 'acceptance.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f"Prepared {len(results)} summaries and {len(list(output.rglob('*.png')))} final images")


if __name__ == '__main__':
    collect(Path(sys.argv[1]), Path(sys.argv[2]))

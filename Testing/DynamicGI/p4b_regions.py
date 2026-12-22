"""Measure 4B spatial, temporal or experimental neighbor on the held snapshots from p4b_baseline.py or the ABBA runs.

python3 -B Testing/DynamicGI/p4b_regions.py ROOM TIMING OUT --binary VK_SPONZA
A matching p4b_rgb.py run can supply the first four seeds via --prior.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

if __package__:
    from . import p4b_rgb as rgb
else:
    import p4b_rgb as rgb

SEEDS = (*rgb.SEEDS, 10009, 21929, 43261, 65537)
CHANNELS = "RGBY"


def luminance(c):
    return .2126*c[0] + .7152*c[1] + .0722*c[2]


def means(pixels):
    color = tuple(statistics.fmean(c) for c in zip(*pixels))
    return (*color, luminance(color))


def region(reference, draws, mask, denominator=None):
    def average(image):
        return means([image[i] for i in mask])

    target = average(reference)
    rows = [average(image) for image in draws]
    result = dict(pixels=len(mask), exact=target, by_seed=rows, channels={})
    for c, values in enumerate(zip(*rows)):
        delta = statistics.fmean(values) - target[c]
        scale = (denominator or target)[c]
        # One paired region mean per independent process, Student t(7).
        radius = 2.364624 * statistics.stdev(values) / math.sqrt(len(values))
        limit = .01 if denominator else .05
        result["channels"][CHANNELS[c]] = dict(
            scale=scale, delta=delta, relative_to_region=delta/target[c] if target[c] else None,
            error_pct=100*abs(delta)/scale, ci95_pct=[100*(delta+s*radius)/scale for s in (-1, 1)],
            within_limit=abs(delta) <= limit*scale)
    return result


def regions(reference, draws):
    # The two tolerances coincide at 20% of the fully lit open image mean.
    # Both masks depend only on the exhaustive image, never on estimated light.
    opened = means(reference)
    bright, dark = [], []
    for i, c in enumerate(reference):
        (bright if luminance(c) >= .2*opened[3] else dark).append(i)
    return dict(open_mean=opened, threshold_Y=.2*opened[3],
                bright=region(reference, draws, bright), dark=region(reference, draws, dark, opened),
                variance=rgb.statistics(reference, draws))


def image_hash(folder):
    frame = rgb.Frame(folder, 6)
    size = frame.resources[rgb.OUTPUT]["bytes"]
    return hashlib.sha256(frame.read(*rgb.OUTPUT, f"{size}s")[0]).hexdigest()


def check_capture(folder, snapshot_sha, seed, pages, binary_sha, sampling):
    run = json.loads((folder / "run.json").read_text())
    receipt = rgb.check_receipt(folder, sampling, seed)
    env = run["environment"]
    if (run["binary_sha256"] != binary_sha or receipt["lights_sha256"] != snapshot_sha
            or receipt["frame"] != 6
            or env["PRIMAL_LIGHT_SHADOW_PAGES"] != str(pages)):
        raise ValueError(f"mismatched capture at {folder}")
    # Ignore output paths, the copied light file (checked by hash) and the treatment.
    variable = {"LUMEN_COMPARE_DIR", "PRIMAL_TEST_LIGHT_FILE", "PRIMAL_VK_LIGHT_GRID",
                "PRIMAL_VK_LIGHT_SAMPLING", "PRIMAL_VK_LIGHT_SEED"}
    return run["model_sha256"], {k: v for k, v in env.items() if k not in variable}


def measure(args, name, binary_sha):
    src, dest = args.timing / name, args.out / name
    dest.mkdir(parents=True, exist_ok=True)
    spec = json.loads((src / "input.json").read_text())
    key = spec["record_fnv64"][419]
    lights = src / (key + ".txt")
    snapshot_sha = hashlib.sha256(lights.read_bytes()).hexdigest()
    if snapshot_sha != spec["fixtures"][key]:
        raise ValueError(f"changed baseline snapshot {lights}")
    positions = list(rgb.offsets())
    pages = rgb.BUDGETS[name]

    def acquire(label, seed=None, full=False):
        folder = dest / label
        if args.prior and (args.prior / name / label).is_dir():
            folder = args.prior / name / label
        elif not (folder / "fixture-capture.json").exists():
            rgb.capture(args, name, lights, label, seed, full)
        identity = check_capture(folder, snapshot_sha, seed, pages, binary_sha, args.sampling)
        return folder, identity

    exact, control = acquire("exact")
    # p4b_rgb's single-shadow fallback is already a grid-off full traversal.
    full, identity = acquire("fallback" if name == "single" else "full", full=True)
    env = json.loads((full / "run.json").read_text())["environment"]
    if env["PRIMAL_VK_LIGHT_GRID"] != "0" or identity != control or image_hash(exact) != image_hash(full):
        raise ValueError(f"check exhaustive reference against WLG1 in {name}")
    reference = rgb.pixels(full, positions)
    samples, paths = [], {}
    for seed in SEEDS:
        folder, identity = acquire(f"seed-{seed}", seed)
        if identity != control:
            raise ValueError(f"changed scene or settings at {folder}")
        samples.append(rgb.pixels(folder, positions))
        paths[seed] = str(folder)
    return dict(snapshot=key, sha256=snapshot_sha, shadow_pages=pages, reference=str(full),
                exact=str(exact), matched_sha256=image_hash(full), captures=paths,
                **regions(reference, samples))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("timing", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--prior", type=Path)
    p.add_argument("--sampling", choices=("spatial", "temporal", "neighbor"), default="temporal")
    args = p.parse_args()
    binary_sha = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    report = dict(proposal=args.sampling, binary_sha256=binary_sha, seeds=SEEDS,
                  channels=CHANNELS, source_frame=419, cases={})
    for name in rgb.BUDGETS:
        report["cases"][name] = measure(args, name, binary_sha)
        (args.out / "regions.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

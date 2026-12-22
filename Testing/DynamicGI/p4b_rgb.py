"""Measure Vulkan 4B noise before TAA on the held p4b_baseline snapshots.

python3 -B Testing/DynamicGI/p4b_rgb.py ROOM TIMING OUT --binary VK_SPONZA [--sampling temporal]
Each seed starts a fresh process. Read linear DeferredOutput before TAA.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if __package__:
    sys.path.insert(0, str(HERE))
from check_receivers import Frame
from p4b_baseline import BUDGETS, CAMERA

SEEDS = (17, 211, 1229, 5743)
WIDTH, HEIGHT = 1920, 1080
OUTPUT = ("DeferredLighting", "DeferredOutput")


def capture_env(pages, sampling, seed, full):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PRIMAL_", "LUMEN_COMPARE_", "SPGI_", "SPONZA_", "DDGI_", "GI_", "SC_"))}
    env.update(RHI_TEST_PLATFORM="vulkan", PRIMAL_SHADER_ROOT=str(HERE.parents[1]),
               PRIMAL_GI_FIXED_SCALE="1", PRIMAL_VK_WORLD_SKY_SAMPLES="0",
               PRIMAL_VK_LIGHT_GRID="0" if full else "1", PRIMAL_VK_LIGHT_CELL_CAPACITY="32",
               PRIMAL_LIGHT_SHADOW_PAGES=str(pages))
    if seed is not None:
        env.update(PRIMAL_VK_LIGHT_SAMPLING=sampling,
                   PRIMAL_VK_LIGHT_SEED=str(seed))
    return env


def check_receipt(folder, sampling, seed):
    receipt = json.loads((folder / "fixture-capture.json").read_text())
    if receipt["validation_errors"]:
        raise ValueError(f"Vulkan validation errors in {folder}")
    env = json.loads((folder / "run.json").read_text())["environment"]
    exact = env.get("PRIMAL_VK_LIGHT_GRID") == "0" or env.get("PRIMAL_P4_WLG2") == "1"
    if seed is not None or exact:
        log = next(folder.glob("final/*/render.log")).read_text(errors="replace")
        if exact:
            if "[WorldLightSampling] deferred samples=" in log:
                raise ValueError(f"unexpected sampling shader for exact traversal in {folder}")
        elif f"[WorldLightSampling] deferred samples=8 seed={seed} proposal={sampling}" not in log:
            raise ValueError(f"missing {sampling} sampling shader receipt")
    return receipt


def history_stats(alpha, proposal):
    # M and old winners occupy two nibbles (max 0x88). Each neighbor
    # winner adds 0x90, keeping the entire counter exact in FP16.
    from statistics import fmean
    values = list(map(int, alpha))
    stats = dict(confidence=fmean((v % 144) >> 4 for v in values),
                 old_winners=fmean(v & 15 for v in values))
    if proposal == "neighbor":
        stats["neighbor_winners"] = fmean(v // 144 for v in values)
    return stats


def capture(args, name, lights, label, seed=None, full=False):
    folder = args.out / name
    env = capture_env(BUDGETS[name], args.sampling, seed, full)
    cmd = [sys.executable, "-B", str(HERE / "run_room.py"), str(args.scene), str(folder / label),
           "--binary", str(args.binary), "--lights", str(lights), "--camera=" + CAMERA.replace(" ", ","),
           "--native-1080", "--frame", "6", "--bounce-samples", "256", "--spacing", "64",
           "--passes", OUTPUT[0], "--texture-roi", "/".join(OUTPUT) + f"@0,0,{WIDTH},{HEIGHT}"]
    print(name, label, flush=True)
    with (folder / (label + ".log")).open("x") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    check_receipt(folder / label, args.sampling, seed)


def offsets():
    # Same one hashed pixel per 8x8 tile for every seed and the exact reference.
    for tile in range((WIDTH // 8) * (HEIGHT // 8)):
        y, x = divmod(tile, WIDTH // 8)
        h = hashlib.blake2s(tile.to_bytes(4, "little"), digest_size=1).digest()[0]
        yield 8 * ((8 * y + (h >> 3 & 7)) * WIDTH + 8 * x + (h & 7))


def pixels(folder, positions):
    frame = Frame(folder, 6)
    desc = frame.resources[OUTPUT]
    if (desc["width"], desc["height"], desc["format"]) != (WIDTH, HEIGHT, 55):
        raise ValueError(f"Expected full-size RGBA16F in {folder}")
    raw = frame.read(*OUTPUT, f"{desc['bytes']}s")[0]
    return [struct.unpack_from("<3e", raw, offset) for offset in positions]


def statistics(reference, samples):
    # Estimate variance at each pixel before averaging, so spatial cancellation
    # cannot hide noise. Relative RMS uses the reference's total squared norm.
    n = len(samples)
    energy, estimate, square, variance = ([0.] * 3 for _ in range(4))
    for ref, *draws in zip(reference, *samples, strict=True):
        for c, values in enumerate(zip(*draws)):
            mean = sum(values) / n
            energy[c] += ref[c]
            estimate[c] += mean
            square[c] += ref[c] ** 2
            variance[c] += sum((v - mean) ** 2 for v in values) / (n - 1)
    result = {}
    for c, label in enumerate(("R", "G", "B", "RGB")):
        a, b, e, v = (s[c] if c < 3 else sum(s) for s in (energy, estimate, square, variance))
        count = len(reference) * (3 if c == 3 else 1)
        result[label] = dict(exact_mean=a/count, sampled_mean=b/count, mean_variance=v/count,
                             relative_rms_noise=math.sqrt(v/e) if e else None,
                             relative_mean_shift=(b-a)/a if a else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("timing", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--sampling", choices=("spatial", "temporal", "neighbor"), default="temporal")
    args = parser.parse_args()
    positions = list(offsets())
    report = dict(proposal=args.sampling, ordinal=6, source_frame=419, seeds=SEEDS, pixels=len(positions),
                  output="/".join(OUTPUT), cases={})
    for name, pages in BUDGETS.items():
        src, dest = args.timing / name, args.out / name
        dest.mkdir(parents=True, exist_ok=True)
        spec = json.loads((src / "input.json").read_text())
        key = spec["record_fnv64"][419]
        lights = src / (key + ".txt")
        if hashlib.sha256(lights.read_bytes()).hexdigest() != spec["fixtures"][key]:
            raise ValueError(f"Changed baseline snapshot {lights}")
        capture(args, name, lights, "exact")
        reference = pixels(dest / "exact", positions)
        samples = []
        for seed in SEEDS:
            label = f"seed-{seed}"
            capture(args, name, lights, label, seed)
            samples.append(pixels(dest / label, positions))
        case = report["cases"][name] = dict(snapshot=key, shadow_pages=pages,
                                            channels=statistics(reference, samples))
        if name == "single":
            capture(args, name, lights, "fallback", SEEDS[0], full=True)
            fallback = pixels(dest / "fallback", positions)
            case["grid_off_max_abs"] = max(abs(a-b) for x, y in zip(reference, fallback)
                                           for a, b in zip(x, y))
        (args.out / "rgb.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(name, case["channels"]["RGB"], flush=True)


if __name__ == "__main__":
    main()

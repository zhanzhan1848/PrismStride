"""Check one full 4B moving-light cycle before TAA, after reservoir warmup.

python3 -B Testing/DynamicGI/p4b_motion.py ROOM TIMING OUT --binary VK_SPONZA
TIMING contains the original 728-frame p4b_baseline inputs. The green lights
move, the blue lights are stationary. Positive lag compares to an older oracle.
"""
import argparse
import json
from pathlib import Path
from statistics import fmean
import struct
import subprocess
import sys

if __package__:
    from . import p4_baseline, p4b_rgb as rgb
else:
    import p4_baseline
    import p4b_rgb as rgb

SOURCES = range(12, 25)
# Grey floor in the open room. Use separate 64x64 patches to limit cancellation.
ROI = (704, 952, 512, 128)
PATCH = 64


def capture(args, name, case, proposal):
    out = args.out / name / proposal
    full = proposal == "full"
    if not (out / "fixture-capture.json").exists():
        env = rgb.capture_env(rgb.BUDGETS[name], proposal, None if full else 17, full)
        env.update(PRIMAL_FRAME_TIMING="1", PRIMAL_P4_LIGHT_TIMING="1")
        if proposal in ("temporal", "neighbor"):
            env["PRIMAL_VK_DI_AUDIT"] = "1"
        cmd = [sys.executable, "-B", str(rgb.HERE / "run_room.py"), str(args.scene), str(out),
               "--binary", str(args.binary), "--native-1080", "--bounce-samples", "256", "--spacing", "64",
               "--camera=" + rgb.CAMERA.replace(" ", ","), "--lights", case["lights"],
               "--light-trajectory", case["trajectory"], "--frame", str(SOURCES[-1]+1),
               "--sample-frames", *(str(i+1) for i in SOURCES[:-1]),
               "--texture-roi", "/".join(rgb.OUTPUT) + "@" + ",".join(map(str, ROI))]
        print(name, proposal, flush=True)
        with out.with_suffix(".log").open("x") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    receipt = rgb.check_receipt(out, proposal, None if full else 17)
    if receipt["trajectory_sha256"] != case["trajectory_sha256"]:
        raise ValueError(f"changed trajectory in {out}")
    log = next(out.glob("final/*/render.log")).read_text(errors="replace")
    rows = [p4_baseline.receipt(line) for line in log.splitlines() if "[FRAME_TIMING] frame=" in line]
    p4_baseline.validate([r for r in rows if r["frame"] in SOURCES], case, "full" if full else "wlg1",
                         rgb.BUDGETS[name], 32, SOURCES.start, SOURCES.stop)
    return out


def read_frame(folder, source):
    frame = rgb.Frame(folder, source+1)
    desc = frame.resources[rgb.OUTPUT]
    meta = json.loads((frame.directory / "capture.json").read_text())
    if (meta["engine_frame"] != source or desc["format"] != 55 or
            tuple(desc[k] for k in ("source_x", "source_y", "width", "height")) != ROI):
        raise ValueError(f"mismatched frame or ROI at {frame.directory}")
    raw = frame.read(*rgb.OUTPUT, f"{desc['bytes']}s")[0]
    pixels = list(struct.iter_unpack("<4e", raw))
    w, h = ROI[2:]
    result = dict(source=source, G=[], B=[])
    for y in range(0, h, PATCH):
        for x in range(0, w, PATCH):
            patch = [p for row in range(y, y+PATCH) for p in pixels[row*w+x:row*w+x+PATCH]]
            for c, channel in enumerate(("G", "B"), 1):
                result[channel].append(fmean(p[c] for p in patch))
    if folder.name in ("temporal", "neighbor"):
        result.update(rgb.history_stats((p[3] for p in pixels), folder.name))
    return result


def compare(reference, trace):
    # Same interior samples at all three lags. Do not divide blue by its
    # near-zero step. Report deviations relative to mean full lighting.
    result = {}
    for channel in ("G", "B"):
        scale = fmean(fmean(t[channel]) for t in reference)
        def error(i, lag):
            return 100 * fmean(abs(a-b) for a, b in zip(trace[i][channel],
                                                        reference[i-lag][channel])) / scale
        errors = [error(i, 0) for i in range(len(trace))]
        item = dict(full_mean=scale, aligned_mae_pct=fmean(errors), per_frame_pct=errors)
        if channel == "G":
            item["lag_mae_pct"] = {lag: fmean(error(i, lag) for i in range(1, len(trace)-1))
                                   for lag in (-1, 0, 1)}
        result[channel] = item
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("timing", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--sampling", choices=("temporal", "neighbor"), default="temporal",
                        help="compare temporal with spatial or experimental neighbor with temporal")
    args = parser.parse_args()
    report = dict(roi=ROI, patch=PATCH, seed=17, cases={})
    for name in rgb.BUDGETS:
        (args.out / name).mkdir(parents=True, exist_ok=True)
        case = json.loads((args.timing / name / "input.json").read_text())
        traces = {}
        baseline = "temporal" if args.sampling == "neighbor" else "spatial"
        for proposal in ("full", baseline, args.sampling):
            folder = capture(args, name, case, proposal)
            traces[proposal] = [read_frame(folder, source) for source in SOURCES]
        stats = {key: compare(traces["full"], traces[key]) for key in (baseline, args.sampling)}
        report["cases"][name] = dict(trace=traces, errors=stats)
        print(name, args.sampling, "G", stats[args.sampling]["G"]["lag_mae_pct"], flush=True)
        (args.out / "motion.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

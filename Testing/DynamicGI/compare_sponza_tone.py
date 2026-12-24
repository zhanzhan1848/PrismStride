"""Compare sponza_tone.py runs, with NumPy. Reads raw and SHA-archived captures.

Pass the three quality roots (fixed auto detail), then optionally
--timing FIXED DETAIL for two separate runs without image readback.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import bench_bounce as bench
from check_receivers import Frame
from compare_sponza_bounce import load
from sponza_bounce import END, FRAMES, PHASES
from sponza_p8b import rows
from sponza_tone import SAMPLES, VIEWS, checked_window

PROFILES = ("fixed", "auto", "detail")
INPUTS = ("WorldBounce.Work/receivers", "WorldBounce.Work/rays", "FusionIndirect/FusionIndirect",
          "FusionComposite/FusionOutput", "TAAPass/TAA_Output")
TONE = "ToneMappingPass/ToneMapping_Output"


def verify(root, profile, reference, timing=False):
    manifest = load(root / "manifest.json")
    for key in ("binary", "model_sha256", "trajectory_sha256", "lights_sha256", "sdf_sha256", "tone_sha256"):
        if key == "tone_sha256" and profile == "detail" and not timing:
            continue
        if manifest[key] != reference[key]:
            raise ValueError(f"{root} mismatched {key}")
    run = load(root / "one/run.json")
    env = run["environment"]
    if (manifest["profile"] != profile or env["PRIMAL_TONE_EV"] != "0" or
            env["PRIMAL_TONE_ADAPT"] != str(int(profile == "auto")) or
            ("LUMEN_COMPARE_FRAMES" in env) == timing):
        raise ValueError(f"wrong run for {profile}: {root}")
    log = (root / "one/render.log").read_text()
    window = checked_window(root, run, log, rows(log, "[FRAME_TIMING] frame="))
    if not timing and ("synchronization validation enabled" not in log or "SYNC-HAZARD" in log):
        raise ValueError(f"invalid validation log for {root}")
    keys = ("camera_pose", "wl_records", "wl_sun_only", "wl_near_updates", "wl_far_updates")
    return log, [tuple(r[k] for k in keys) for r in window]


def sample(root, f):
    frame = Frame(root / "one", f+1)
    receipt = load(frame.directory / "capture.json")
    if not receipt["completion_checked"] or receipt["engine_frame"] != f:
        raise ValueError(f"unconfirmed frame {frame.directory}")
    data = {}
    for layer in (*INPUTS, TONE):
        key = tuple(layer.split("/"))
        item = frame.resources[key]
        if layer in (*INPUTS[2:], TONE):
            shape = tuple(item[k] for k in ("source_x", "source_y", "width", "height", "format"))
            if shape != (800, 450, 320, 180, 36 if layer == TONE else 55):
                raise ValueError(f"wrong ROI or format for {layer}")
        data[layer], = frame.read(*key, f"{item['bytes']}s")
    return data


def screen(root, f):
    header, pixels = (root / "one" / f"reference_{f}.ppm").read_bytes().split(b"\n255\n", 1)
    if header.split() != [b"P6", b"1920", b"1080"]:
        raise ValueError("expected native 1080p PPM")
    return np.frombuffer(pixels, "u1").reshape(1080, 1920, 3)


def luma(x):
    return .2126*x[..., 0] + .7152*x[..., 1] + .0722*x[..., 2]


def predict(taa, profile):
    # The center lies inside the constant part of the vignette. The auto
    # control tests the hypothesis that adapted log luminance is at its floor.
    x = taa * (2.88 if profile == "auto" else .1)
    y = np.clip(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14), 0, 1)**(1/2.2)
    y = 1.15*y - .15*luma(y)[..., None]
    if profile == "detail":
        peak = y.max(-1, keepdims=True)
        y *= 1 + .12*np.maximum(1-4*peak, 0)**2/(peak+.004)
    return np.rint(255*np.clip(y, 0, 1))


def changes(delta):
    peak = np.abs(delta).max(-1)
    return dict(mean=float(peak.mean()), p99=float(np.percentile(peak, 99)), max=int(peak.max()))


def summarize(taa, outputs):
    positive = taa.max(-1) > 0
    result = dict(taa_zero_pct=float(100*(~positive).mean()), taa_y=float(luma(taa).mean()))
    both = positive[..., 4:] & positive[..., :-4]
    for profile, rgb in outputs.items():
        peak = rgb.max(-1)
        y = luma(rgb.astype("f"))
        # A second statistic excludes edges against missing signal.
        contrast = np.abs(y[..., 4:]-y[..., :-4])
        delta = np.diff(rgb, axis=0)
        result[profile] = dict(
            black_pct=float(100*(peak == 0).mean()),
            lost_pct=float(100*((peak == 0) & positive).mean()),
            lifted_zero=int(np.count_nonzero((peak > 0) & ~positive)),
            positive_peak_median=float(np.median(peak[positive])),
            mean_y=float(y.mean()), contrast4=float(contrast.mean()),
            contrast4_both_positive=float(contrast[both].mean()),
            mean_temporal_sigma_y=float(y.std(0).mean()), adjacent=changes(delta),
            adjacent_gain=changes(np.diff(rgb-outputs["fixed"], axis=0)))
    return result


def quality(roots):
    linear, taa, highlights = [], [], {}
    outputs = {key: [] for key in PROFILES}
    primary = 0
    for f in SAMPLES:
        data = {k: sample(p, f) for k, p in roots.items()}
        base = data["fixed"]
        for layer in INPUTS:
            if any(d[layer] != base[layer] for d in data.values()):
                raise ValueError(f"unpaired {layer} at F{f}")
        rays = np.frombuffer(base[INPUTS[1]], "<u4").reshape(-1, 2)
        if rays[:, 1].any():
            raise ValueError(f"secondary rays at F{f}")
        primary += int(rays[:, 0].sum())
        gi, composite, color = [np.frombuffer(base[key], "<f2").reshape(180, 320, 4)[..., :3]
                                for key in INPUTS[2:]]
        taa.append(color)
        if 176 <= f < 192:
            linear.append([((a == 0).all(-1).mean()*100, luma(a.astype("f")).mean()) for a in (gi, composite)])
        for k in PROFILES:
            outputs[k].append(np.frombuffer(data[k][TONE], "u1").reshape(180, 320, 4)[..., :3])
        if f in VIEWS:
            screens = {k: screen(p, f) for k, p in roots.items()}
            reference = screens["fixed"]
            peak = reference.max(-1)
            bright = peak >= 65
            view = highlights[f] = dict(protected=int(bright.sum()))
            for k, image in screens.items():
                if not np.array_equal(image[450:630, 800:1120], outputs[k][-1]):
                    raise ValueError(f"tone and final RGB differ at F{f} in {k}")
                m = image.max(-1)
                view[k] = dict(changed=int(np.count_nonzero(np.any(image[bright] != reference[bright], -1))),
                               new_255=int(np.count_nonzero((m == 255) & (peak < 255))),
                               black_pct=float(100*(m == 0).mean()), peak=int(m.max()))
    taa = np.stack(taa).astype("f")
    rgb = {k: np.stack(v).astype("i2") for k, v in outputs.items()}
    phases = {}
    for name, (a, b) in PHASES.items():
        indices = [i for i, f in enumerate(SAMPLES) if a <= f < b]
        # Revisit is sparse. Do not treat its non-adjacent frames as neighbors.
        if name != "revisit":
            phases[name] = summarize(taa[indices], {k: v[indices] for k, v in rgb.items()})
    transitions = {}
    for a, b in ((159, 160), (191, 192), (135, 215)):
        i, j = SAMPLES.index(a), SAMPLES.index(b)
        transitions[f"{a}-{b}"] = {k: changes(v[j]-v[i]) for k, v in rgb.items()}
    settled = dict(zip(("indirect", "composite"), np.mean(linear, axis=0).tolist()))
    return dict(paired_frames=len(SAMPLES), paired_inputs_per_frame=len(INPUTS), primary=primary,
                settled_linear_zero_pct_and_y=settled, views=highlights, phases=phases, transitions=transitions,
                all_samples=summarize_sparse(taa, rgb))


def summarize_sparse(taa, rgb):
    # Include only consecutive source frames when checking temporal invariance.
    same = np.all(taa[1:] == taa[:-1], axis=-1) & (np.diff(SAMPLES) == 1)[:, None, None]
    out = dict(equal_input_pairs=int(same.sum()), equal_positive_pairs=int((same & (taa[1:].max(-1) > 0)).sum()))
    for k, v in rgb.items():
        error = max(int(np.abs(predict(x, k)-y).max()) for x, y in zip(taa, v))
        out[k] = dict(model_max_error=error, changed_equal_inputs=int(np.any(v[1:][same] != v[:-1][same], -1).sum()),
                      lifted_zero=int(((v.max(-1) > 0) & (taa.max(-1) == 0)).sum()))
    return out


def timing(log):
    passes = ["ToneMappingPass", "TAAPass", "WorldBounceReference", "FrameCommandBuffer"]
    metrics = bench.read_measurements(log.splitlines(), FRAMES, passes, 120, END, strict=True)
    display, intervals = bench.displayed_intervals(log, range(120, END))
    if not metrics["valid_frame_window"] or not display["valid"]:
        raise ValueError("incomplete timestamps")
    a, b = PHASES["motion"]
    motion = [intervals[f] for f in range(a, b)]
    return dict(motion_display_ms=bench.distribution(motion),
                gpu_ms={p: metrics["gpu_ms"][p] for p in passes}, cpu_ms=metrics["host_ms"]["render_cpu_ms"],
                display_ms=display["interval_ms"], display_mean_ms=float(np.mean(list(intervals.values()))))


def analyze(args):
    roots = {k: getattr(args, k) for k in PROFILES}
    reference = load(args.fixed / "manifest.json")
    work = None
    for k, root in roots.items():
        _, current = verify(root, k, reference)
        if work and work != current:
            raise ValueError(f"unpaired workload: {k}")
        work = current
    if load(args.detail / "manifest.json")["tone_sha256"] == reference["tone_sha256"]:
        raise ValueError("detail uses the original tone shader")
    result = quality(roots)
    if args.timing:
        result["timing"] = {}
        for k, root in zip(("fixed", "detail"), args.timing):
            log, current = verify(root, k, load(roots[k] / "manifest.json"), timing=True)
            if current != work:
                raise ValueError(f"unpaired timing workload: {k}")
            result["timing"][k] = timing(log)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in PROFILES:
        parser.add_argument(name, type=Path)
    parser.add_argument("--timing", nargs=2, type=Path, metavar=("FIXED", "DETAIL"))
    print(json.dumps(analyze(parser.parse_args()), indent=2, allow_nan=False))

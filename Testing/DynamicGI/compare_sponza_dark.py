"""P8E visibility check. Pass the output of sponza_bounce.py --readback
--dark-roi --cases one explicit. Uses NumPy and the original or archived ROIs.
The unit is a display code value, not a threshold for human perception.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from check_receivers import Frame
from compare_sponza_bounce import luminance, load
from sponza_bounce import DARK_FRAMES, END, FRAMES, PHASES
from sponza_p8b import rows

INDIRECT = "FusionIndirect/FusionIndirect"
COMPOSITE = "FusionComposite/FusionOutput"


def sample(folder, f):
    data = Frame(folder, f + 1)
    layer = ("ToneMappingPass", "ToneMapping_Output")
    item = data.resources[layer]
    if tuple(item[k] for k in ("source_x", "source_y", "width", "height", "format", "bpp")) != (800, 450, 320, 180, 36, 4):
        raise ValueError(f"unexpected display capture at {data.directory}")
    packed, = data.read(*layer, f"{320*180*4}s")
    rgb = np.frombuffer(packed, "u1").reshape(-1, 4)[:, :3].astype("i2")
    return rgb, *(luminance(folder, data.archive, f, name) for name in (INDIRECT, COMPOSITE))


def ppm(folder):
    header, pixels = (folder / "frame.ppm").read_bytes().split(b"\n255\n", 1)
    if header.split() != [b"P6", b"1920", b"1080"]:
        raise ValueError("expected native 1080p PPM")
    return np.frombuffer(pixels, "u1").reshape(1080, 1920, 3).astype("i2")


def display(delta):
    absolute = np.abs(delta).max(axis=-1)
    return dict(pixels=int(absolute.size), mean_abs_max=float(absolute.mean()),
                p95=float(np.percentile(absolute, 95)), p99=float(np.percentile(absolute, 99)),
                peak=int(absolute.max()), signed_rgb=delta.reshape(-1, 3).mean(axis=0).tolist(),
                at_least_pct={str(i): float(100*(absolute >= i).mean()) for i in (1, 2, 4)})


def linear(one, two):
    a, b = float(one.mean(dtype="d")), float(two.mean(dtype="d"))
    return dict(one=a, explicit=b, added=b-a, gain_pct=100*(b-a)/a if a else None)


def summarize(a, b):
    rgb, indirect, composite = a
    ref, ref_indirect, ref_composite = b
    return dict(display=display(ref-rgb), indirect=linear(indirect, ref_indirect),
                composite=linear(composite, ref_composite))


def analyze(root):
    manifest = load(root / "manifest.json")
    if manifest["dark_frames"] != DARK_FRAMES or set(manifest["cases"]) != {"one", "explicit"}:
        raise ValueError("expected a paired dark view capture")
    # This is a view-specific diagnostic. Report any failed whole-window
    # visibility check separately and never bridge missing target frames.
    sequence = []
    hidden = {}
    for name in ("one", "explicit"):
        folder = root / name
        run = load(folder / "run.json")
        env = run["environment"]
        log = (folder / "render.log").read_text(errors="replace")
        markers = ("synchronization validation enabled", "[SponzaBounce] synchronous_frame=1",
                   f"clean exit at frame {FRAMES}", f"order={'one' if name == 'one' else 'one+two'} cache_capacity=0 ")
        if (run["returncode"] or run["hardware_window"]["overlapping_engine_processes"]
                or not all(m in log for m in markers) or "SYNC-HAZARD" in log or "[Vulkan validation] ERROR" in log
                or env["SPONZA_CAPTURE_FRAME"] != "191" or env["PRIMAL_TONE_EV"] != "0" or env["PRIMAL_TONE_ADAPT"] != "0"):
            raise ValueError(f"unexpected run or exposure in {name}")
        work = load(folder / "work.json")
        if bool(sum(w["secondary"] for w in work if 160 <= w["frame"] < 176)) != (name == "explicit"):
            raise ValueError(f"unexpected bounce work in {name}")
        frames = rows(log, "[FRAME_TIMING] frame=")
        if [int(row["frame"]) for row in frames] != list(range(FRAMES)):
            raise ValueError("incomplete trajectory")
        hidden[name] = [i for i, row in enumerate(frames) if row["window_visible"] != "1"]
        sequence.append([(x["camera_pose"], x["wl_records"], x["wl_near_updates"], x["wl_far_updates"]) for x in frames])
    if sequence[0] != sequence[1]:
        raise ValueError("different views, lights or probe work")
    excluded = set(hidden["one"] + hidden["explicit"])
    if excluded.intersection(range(159, 193)):
        raise ValueError("dark view or transition was occluded")
    visible = [f for f in DARK_FRAMES if f not in excluded]
    outputs = [[sample(root / name, f) for f in visible] for name in ("one", "explicit")]
    one, two = outputs
    result = dict(hidden=hidden, full_window_visible=not any(120 <= f < END for f in excluded),
                  excluded_samples=sorted(set(DARK_FRAMES) - set(visible)),
                  frames={f: summarize(a, b) for f, a, b in zip(visible, one, two)})
    for phase in ("cut", "settled"):
        indices = [visible.index(f) for f in range(*PHASES[phase])]
        a, b = [tuple(np.stack(x) for x in zip(*(case[i] for i in indices))) for case in outputs]
        group = result[phase] = summarize(a, b)
        delta = b[0]-a[0]
        group["adjacent_residual"] = display(np.diff(delta, axis=0))
        count = np.any(delta != 0, axis=2).sum(axis=0)
        group["changed_in_at_least_n_frames_pct"] = {str(n): float(100*(count >= n).mean()) for n in (1, 8, 16)}
        group["mean_pixel_sigma_rgb8"] = [float(x[0].std(axis=0).mean()) for x in (a, b)]
    # Verify the RGB8 samples against the final blit and report single-frame context.
    full = [ppm(root / name) for name in ("one", "explicit")]
    for pixels, case in zip(full, outputs):
        if not np.array_equal(pixels[450:630, 800:1120].reshape(-1, 3), case[visible.index(191)][0]):
            raise ValueError("display ROI differs from the final frame")
    peak = full[0].max(axis=2)
    diff = full[1]-full[0]
    result["frame191"] = {"full": display(diff)}
    for lo, hi in ((0, 0), (1, 8), (9, 32), (33, 255)):
        area = (lo <= peak) & (peak <= hi)
        if area.any():
            result["frame191"][f"{lo}-{hi}"] = display(diff[area])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(analyze(parser.parse_args().root), indent=2, allow_nan=False))

"""Compare P8D replay against locked exact lighting. Frames are zero-based.

python3 -B Testing/DynamicGI/compare_p8d.py OUT  (requires NumPy)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from check_receivers import Frame
from compare_p8b import ROI, read, tails
from sponza_p8b import rows as log_rows


def indirect(run, f):
    frame = Frame(run, f + 1)
    layer = ("FusionIndirect", "FusionIndirect")
    r = frame.resources[layer]
    rect = tuple(r[k] for k in ("source_x", "source_y", "width", "height"))
    if rect != ROI or r["format"] != 55 or r["bpp"] != 8:
        raise ValueError(f"unexpected FusionIndirect at {frame.directory}")
    data, = frame.read(*layer, f"{ROI[2]*ROI[3]*8}s")
    rgb = np.frombuffer(data, "<f2").reshape(-1, 4)[:, :3].astype("d")
    if not np.isfinite(rgb).all():
        raise ValueError(f"nonfinite FusionIndirect at {frame.directory}")
    return rgb[:, 0]*.2126 + rgb[:, 1]*.7152 + rgb[:, 2]*.0722


def error(ref, test):
    mean = float(ref.mean())
    mae = float(np.abs(test-ref).mean())
    return dict(locked_mean=mean, auto_mean=float(test.mean()), mae=mae,
                nmae_pct=100*mae/mean if mean > 0 else None)


def summarize(rows):
    def peak(group, field):
        pairs = [(r["frame"], r[group][field]) for r in rows if group in r and r[group][field] is not None]
        if pairs:
            frame, value = max(pairs, key=lambda p: p[1])
            return dict(frame=frame, value=value)

    peaks = {g: {k: peak(g, k) for k in ("p99", "max", "over32_pct")}
             for g in ("rgb8", "residual_change")}
    peaks.update({g: {k: peak(g, k) for k in ("mae", "nmae_pct")} for g in ("deferred", "indirect")})
    # Equal-size ROIs. Weight errors by reference energy across the whole window.
    energy = sum(r["indirect"]["locked_mean"] for r in rows)
    mae = sum(r["indirect"]["mae"] for r in rows)
    return dict(paired=len(rows), consecutive_pairs=sum("residual_change" in r for r in rows),
                indirect_nmae_pct=100*mae/energy if energy > 0 else None, peaks=peaks)


def compare(root, reference=None):
    locked = (reference or root) / "quality/locked"
    auto = root / "quality/auto"
    audit = json.loads((auto/"environment.json").read_text()).get("PRIMAL_VK_DI_AUDIT") == "1"
    captures = [{int(p.parent.name[6:])-1 for p in run.glob("frame-*/capture.json")} for run in (locked, auto)]
    if not captures[0] or captures[0] != captures[1]:
        raise ValueError("unpaired P8D captures")
    logs = [(run / "render.log").read_text(errors="replace") for run in (locked, auto)]
    poses = [[(int(r["frame"]), r["camera_pose"], r["wl_records"]) for r in log_rows(s, "[FRAME_TIMING] frame=")]
             for s in logs]
    if poses[0] != poses[1] or not captures[0].issubset(f for f, _, _ in poses[0]):
        raise ValueError("missing or mismatched camera and light data")
    modes = {int(r["frame"]): r for r in log_rows(logs[1], "[P8B] frame=")}
    rows = []
    previous = None
    for f in sorted(captures[0]):
        ref, _, rgb = read(locked, f)
        y, alpha, shown = read(auto, f)
        residual = shown - rgb
        row = dict(frame=f, temporal=modes[f]["temporal"] == "1", valid=modes[f]["valid"] == "1",
                   deferred=error(ref, y), indirect=error(indirect(locked, f), indirect(auto, f)),
                   rgb8=tails(residual))
        if audit and row["temporal"]:
            # A temporal frame may keep some receivers exact (zero tag).
            row["sampled_pct"] = float((alpha >= 16).mean()*100)
            row["history_winner_pct"] = float(((alpha >= 32) & ((alpha.astype(int) & 15) != 0)).mean()*100)
        # At a transition, assign the pair to the mode of its later frame.
        if rows and rows[-1]["frame"] + 1 == f:
            row["residual_change"] = tails(residual - previous)
        previous = residual
        rows.append(row)
    total = summarize(rows)
    peaks = total["peaks"]
    gi = total["indirect_nmae_pct"]
    gates = dict(rgb8_p99=peaks["rgb8"]["p99"]["value"] <= 4, rgb8_max=peaks["rgb8"]["max"]["value"] <= 32,
                 residual_p99=bool(total["consecutive_pairs"]) and peaks["residual_change"]["p99"]["value"] <= 4,
                 indirect_nmae=gi is not None and gi <= 5)
    return dict(roi=ROI, passed=all(gates.values()), gates=gates, all=total, frames=rows,
                exact=summarize([r for r in rows if not r["temporal"]]),
                temporal=summarize([r for r in rows if r["temporal"]]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="use locked frames from a previous P8D output")
    args = parser.parse_args()
    out = args.output
    result = compare(out, args.reference)
    (out / "quality.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("passed", "gates", "all")}, indent=2))

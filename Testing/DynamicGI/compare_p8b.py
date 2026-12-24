"""Compare the same Sponza motion frames in exact and P8B replay captures.

python3 -B Testing/DynamicGI/compare_p8b.py OUT  (requires NumPy)
Frame numbers in quality.json are zero-based. RGB8 errors take the largest
absolute RGB component per pixel. Residual changes use consecutive pairs only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from check_receivers import Frame
from sponza_p8b import rows as log_rows

ROI = (800, 450, 320, 180)


def read(run, f):
    frame = Frame(run, f + 1)
    meta = json.loads((frame.directory / "capture.json").read_text())
    if not meta["completion_checked"] or meta["engine_frame"] != f:
        raise ValueError(f"unconfirmed source frame {frame.directory}")

    def rgba(group, name, fmt, dtype):
        r = frame.resources[group, name]
        rect = tuple(r[k] for k in ("source_x", "source_y", "width", "height"))
        size = np.dtype(dtype).itemsize * 4
        if rect != ROI or r["format"] != fmt or r["bpp"] != size:
            raise ValueError(f"unexpected {group}/{name} at {frame.directory}")
        data, = frame.read(group, name, f"{ROI[2]*ROI[3]*size}s")
        return np.frombuffer(data, dtype=dtype).reshape(-1, 4)

    direct = rgba("DeferredLighting", "DeferredOutput", 55, "<f2").astype("f")
    if not np.isfinite(direct).all():
        raise ValueError(f"nonfinite direct light or history at {frame.directory}")
    rgb = rgba("ToneMappingPass", "ToneMapping_Output", 36, "u1")[:, :3].astype("i2")
    y = direct[:, 0]*.2126 + direct[:, 1]*.7152 + direct[:, 2]*.0722
    return y.astype("d"), direct[:, 3], rgb


def tails(delta):
    pixels = np.abs(delta).max(axis=1)
    return dict(p95=float(np.percentile(pixels, 95)), p99=float(np.percentile(pixels, 99)),
                max=int(pixels.max()), over32_pct=float((pixels > 32).mean()*100))


def compare(root):
    exact, auto = (root / "quality" / k for k in ("exact", "auto"))
    captures = [{int(p.parent.name[6:])-1 for p in run.glob("frame-*/capture.json")}
                for run in (exact, auto)]
    if not captures[0] or captures[0] != captures[1]:
        raise ValueError("unpaired frame captures")
    def log(run):
        return (run / "render.log").read_text(errors="replace")

    log_auto = log(auto)
    workload = ("wl_records", "camera_pose", "wl_near_updates", "wl_far_updates")
    def source(text):
        return [(f["frame"], *(f[key] for key in workload)) for f in log_rows(text, "[FRAME_TIMING] frame=")]
    if source(log_auto) != source(log(exact)):
        raise ValueError("replays differ in pose, lights or probe updates")
    modes = {int(r["frame"]): r for r in log_rows(log_auto, "[P8B] frame=")}
    rows, cold, reused = [], [], []
    previous = None
    for f in sorted(captures[0]):
        mode = modes[f]
        temporal, valid, cut = (mode[k] in ("1", "true") for k in ("temporal", "valid", "cut"))
        y, _, rgb = read(exact, f)
        test, alpha, shown = read(auto, f)
        residual = shown - rgb
        ref, bias, mae = float(y.mean()), float((test-y).mean()), float(np.abs(test-y).mean())
        row = dict(frame=f, temporal=temporal, valid=valid, cut=cut, exact_mean=ref, bias=bias, mae=mae,
                   bias_pct=100*bias/ref if ref else None, nmae_pct=100*mae/ref if ref else None,
                   rgb8=tails(residual))
        if rows and rows[-1]["frame"] + 1 == f:
            row["residual_change"] = tails(residual - previous)
        previous = residual
        if not temporal and mae:
            raise ValueError(f"exact DeferredOutput luminance not restored at F{f}")
        if temporal:
            tags = alpha[alpha >= 16].astype("i2")  # Skip unsampled pixels, including sky.
            confidence, kept = tags >> 4, tags & 15
            row["history"] = dict(sampled=int(tags.size), reused=int((kept > 0).sum()),
                                  confidence_mean=float(confidence.mean()) if tags.size else None,
                                  old_winners_mean=float(kept.mean()) if tags.size else None)
            if cut and valid or (not valid and ((confidence > 1).any() or kept.any())):
                raise ValueError(f"history survived invalidation at F{f}")
            if not valid and tags.size:
                cold.append(f)
            if kept.any():
                reused.append(f)
        rows.append(row)

    cold_entries = [f for f in modes if f and modes[f]["temporal"] == "1" and modes[f-1]["temporal"] == "0"]
    if not cold_entries or not set(cold_entries).issubset(cold) or not reused:
        raise ValueError("missing cold entry or history reuse evidence")

    def peak(key, field=None):
        values = [(r["frame"], r[key][field] if field else r[key]) for r in rows if key in r]
        pairs = [(f, v) for f, v in values if v is not None]
        if pairs:
            frame, value = max(pairs, key=lambda x: abs(x[1]))
            return dict(frame=frame, value=value)

    peaks = {k: peak(k) for k in ("bias_pct", "nmae_pct", "mae")}
    for key in ("rgb8", "residual_change"):
        peaks[key] = {field: peak(key, field) for field in ("p95", "p99", "max", "over32_pct")}
    return dict(roi=ROI, paired=len(rows), consecutive_pairs=sum("residual_change" in r for r in rows),
                cold_sampled=cold, history_reused=reused, absolute_peaks=peaks, frames=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    result = compare(out)
    (out / "quality.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "frames"}, indent=2))

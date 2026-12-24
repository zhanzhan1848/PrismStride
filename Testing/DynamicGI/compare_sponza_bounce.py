"""Offline comparison of paired sponza_bounce.py --readback runs (NumPy).

Pass each case directory, including --stock only if the small-table control
was recorded. Reads either the original GPU data or the SHA archive.
"""
import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np

from sponza_bounce import LAYERS, PHASES


def load(path):
    return json.loads(path.read_text())


def ratio(a, b):
    return float(a / b) if b else None


def luminance(folder, objects, frame, layer):
    directory = folder / f"frame-{frame+1}"
    report = load(directory / "capture.json")
    if not report["complete"] or not report["completion_checked"] or report["engine_frame"] != frame:
        raise ValueError(f"unconfirmed frame {directory}")
    entry, = (r for r in report["resources"] if r["pass"]+"/"+r["name"] == layer)
    rect = tuple(entry[k] for k in ("source_x", "source_y", "width", "height"))
    if rect != tuple(map(int, LAYERS[layer].split(","))) or entry["bpp"] != 8 or entry["status"] != "captured":
        raise ValueError(f"unexpected capture {layer} in {directory}")
    path = directory / entry["file"]
    data = path.read_bytes() if path.exists() else gzip.decompress(
        (folder / objects[str(path.relative_to(folder))]).read_bytes())
    rgb = np.frombuffer(data, dtype="<f2").reshape(rect[3]*rect[2], 4)[:, :3].astype("f")
    if not np.isfinite(rgb).all():
        raise ValueError(f"non-finite color in {path}")
    return rgb[:, 0]*.2126 + rgb[:, 1]*.7152 + rgb[:, 2]*.0722


def compare(values):
    one, ref = values["one"], values["explicit"]
    tail = ref - one
    result = {}
    for name, y in values.items():
        means = y.mean(axis=1, dtype="d")
        result[name] = dict(mean=float(means.mean()), frame_mean_cv=ratio(means.std(), means.mean()),
                            pixel_sigma_over_mean=ratio(y.std(axis=0, dtype="d").mean(), means.mean()),
                            mae_over_explicit=ratio(np.abs(y-ref).sum(dtype="d"), ref.sum(dtype="d")),
                            delta_vs_one=float((y-one).mean(dtype="d")))
        if name not in ("one", "explicit"):
            result[name].update(
                added_energy_ratio=ratio((y-one).sum(dtype="d"), tail.sum(dtype="d")),
                added_energy_nmae=ratio(np.abs(y-ref).sum(dtype="d"), np.abs(tail).sum(dtype="d")))
    return result


def analyze(cases):
    fields = ("model_sha256", "sdf_sha256", "lights_sha256", "trajectory_sha256")
    metadata = {k: load(v.parent / "manifest.json") for k, v in cases.items()}
    if (len({tuple(m[f] for f in fields) for m in metadata.values()}) != 1 or
            len({m["binary_sha256"] for k, m in metadata.items() if k != "stock"}) != 1):
        raise ValueError("unpaired assets, trajectory or main build")
    objects = {}
    for k, folder in cases.items():
        manifest = folder / "raw-manifest.json"
        objects[k] = {f["path"]: f["object"] for f in load(manifest)["files"]} if manifest.exists() else {}
    hidden = {}
    for k, folder in cases.items():
        log = (folder / "render.log").read_text(errors="replace")
        hidden[k] = [int(x) for x in re.findall(r"\[FRAME_TIMING\] frame=(\d+) .*window_visible=0", log)]
    excluded = set().union(*hidden.values())
    result = {"hidden": hidden}
    for layer in LAYERS:
        phases = result[layer] = {}
        for phase, (a, b) in PHASES.items():
            frames = [i for i in range(a, b) if i not in excluded]
            values = {k: np.stack([luminance(v, objects[k], i, layer) for i in frames])
                      for k, v in cases.items()}
            phases[phase] = compare(values)
            phases[phase]["frames"] = frames
            if phase == "still":
                base = values
                base_indices = {f % 16: i for i, f in enumerate(frames)}
            elif phase == "revisit":
                # Compare the same raster jitter, even when the route length
                # is not a multiple of the sixteen receiver-history phases.
                pairs = [(i, base_indices[f % 16]) for i, f in enumerate(frames) if f % 16 in base_indices]
                for k, y in values.items():
                    dest = y[[i for i, _ in pairs]]
                    origin = base[k][[j for _, j in pairs]]
                    phases[phase][k]["revisit_nmae"] = ratio(
                        np.abs(dest-origin).sum(dtype="d"), origin.sum(dtype="d"))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for case in ("one", "explicit", "cache", "stock"):
        p.add_argument("--"+case, type=Path, required=case != "stock")
    cases = {k: v for k, v in vars(p.parse_args()).items() if v}
    print(json.dumps(analyze(cases), indent=2, allow_nan=False))

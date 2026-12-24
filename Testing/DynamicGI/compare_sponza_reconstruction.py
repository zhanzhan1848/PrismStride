"""Offline numerical comparison of V5 one-bounce reconstruction runs (NumPy).

Pass the control, dense reference and candidate quality directories. Input can
be raw or archived. The comparison uses simultaneous RGB in linear and display
space. Geometry masks mark both sides of an edge, not a visibility oracle.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import bench_bounce as bench
from check_receivers import Frame
from compare_sponza_bounce import load
from compare_sponza_tone import luma, screen, verify
from sponza_bounce import END, FRAMES
from sponza_reconstruction import CHECKS, FUSION, HIT_ROI, RECON, ROIS, SURFACE, TRACE
from sponza_tone import SAMPLES, VIEWS

PEAK = ('isolated', 'protected')
WALL = np.s_[2:170, 152:257]  # [350,455) x [60,228) in the reconstruction
GI = "FusionIndirect/FusionIndirect"
DISPLAY = "ToneMappingPass/ToneMapping_Output"


def read(frame, key):
    pair = tuple(key.split("/"))
    item = frame.resources[pair]
    return frame.read(*pair, f"{item['bytes']}s")[0]


def sample(root, f):
    m = Frame(root / "one", f+1)
    info = load(m.directory / "capture.json")
    if not info["completion_checked"] or info["engine_frame"] != f:
        raise ValueError(f"wrong source frame {m.directory}")

    def texture(key, dtype, fmt):
        item = m.resources[tuple(key.split("/"))]
        rect = tuple(int(v) for v in ROIS.get(key, "800,450,320,180").split(","))
        if (tuple(item[k] for k in ("source_x", "source_y", "width", "height")) != rect
                or item["format"] != fmt):
            raise ValueError(f"wrong format or ROI for {key}")
        return np.frombuffer(read(m, key), dtype).reshape(rect[3], rect[2], -1)

    wall = texture("WorldBounceReconstruct/WorldBounceReconstructed", "<f2", 55)[WALL]
    rays = np.frombuffer(read(m, "WorldBounce.Work/rays"), "<u4").reshape(-1, 2)
    if rays[:, 1].any():
        raise ValueError("secondary rays in a one-bounce capture")
    return dict(wall=wall[..., :3].astype("f"), gi=texture(GI, "<f2", 55)[..., :3].astype("f"),
                rgb=texture(DISPLAY, "u1", 36)[..., :3].astype("f"),
                depth=texture("GI.GBuffer/depth", "<f4", 78)[..., 0],
                normal=texture("GI.GBuffer/normal", "u1", 32)[..., :3],
                work=read(m, "WorldBounce.Work/receivers"), rays=rays[:, 0])


def boundaries(depth, normal):
    # Dot products are invariant to the native BGR channel permutation.
    n = normal.astype("f")/127.5 - 1
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), .001)
    discontinuity = np.zeros(depth.shape, bool)
    crease = discontinuity.copy()
    for u, v in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        a = np.abs(depth[u]-depth[v]) > .001
        b = np.sum(n[u]*n[v], axis=-1) < .8
        for side in (u, v):
            discontinuity[side] |= a
            crease[side] |= b
    return discontinuity, crease


def rmse(x):
    return float(np.sqrt(np.mean(x.astype("d")**2)))


def metrics(m, ref):
    out = {}
    for key in ("wall", "gi", "rgb"):
        rgb = m[key]
        delta = rgb-ref[key]
        out[key] = dict(mean=float(rgb.mean()), zero_pct=float(100*(rgb.max(-1) == 0).mean()),
                        rmse=rmse(delta), mae=float(np.abs(delta).mean()))
    dx = np.abs(np.diff(m["wall"], axis=1)).max(-1)
    even, odd = float(dx[:, ::2].mean()), float(dx[:, 1::2].mean())
    out["wall"].update(even=even, odd=odd, parity_gap=abs(even-odd))
    depth, normal = boundaries(m["depth"], m["normal"])
    expected = luma(ref["gi"])
    error = np.abs(luma(m["gi"])-expected)
    code = np.abs(m["rgb"]-ref["rgb"]).max(-1)
    for k, mask in (("depth", depth), ("normal", normal), ("dark_side", depth & (expected <= 1e-5))):
        out[k] = dict(pixels=int(mask.sum()), sum_error=float(error[mask].sum(dtype="d")),
                      worst=float(error[mask].max(initial=0)), code_max=int(code[mask].max(initial=0)),
                      code_error=float(code[mask].sum()), positive=int((m["gi"][mask].max(-1) > 0).sum()))
    return out


def timing(log, fusion=False):
    passes = ["WorldBounceReference", "WorldBounceReconstruct", "FrameCommandBuffer"]
    if fusion:
        passes.append("FusionIndirect")
    results = {}
    for name, a, b in (("all", 120, END), ("motion", 136, 160), ("establish", 160, 176),
                       ("settled", 176, 192), ("return", 192, 208)):
        parsed = bench.read_measurements(log.splitlines(), FRAMES, passes, a, b, strict=True)
        display, intervals = bench.displayed_intervals(log, range(a, b))
        if not parsed["valid_frame_window"] or not display["valid"]:
            raise ValueError(f"invalid timing {name}")
        results[name] = dict(gpu_ms={p: parsed["gpu_ms"][p] for p in passes},
                             cpu_ms=parsed["host_ms"]["render_cpu_ms"], display_ms=display["interval_ms"],
                             display_mean_ms=float(np.mean(list(intervals.values()))),
                             over_48ms=sum(t > 48 for t in intervals.values()))
    return results


def stability(control, candidate):
    """Paired consecutive samples and a same-jitter return, with no gaps bridged."""
    values = []
    for f in SAMPLES:
        a, b = [Frame(p / "one", f+1) for p in (control, candidate)]
        for key in ("WorldBounce.Work/receivers", "WorldBounce.Work/rays"):
            if read(a, key) != read(b, key):
                raise ValueError(f"work changed at F{f}")
        values.append([np.frombuffer(read(m, DISPLAY), "u1").reshape(-1, 4)[:, :3] for m in (a, b)])
    pair = np.asarray(values, dtype="i2")
    result = {}
    ranges = {"motion": (136, 159), "cut": (159, 160), "build": (160, 175), "settled": (176, 191),
              "back": (191, 192), "recovery": (192, 207), "revisit": (135, 215)}
    for phase, (a, b) in ranges.items():
        i, j = SAMPLES.index(a), SAMPLES.index(b)
        delta = pair[j:j+1]-pair[i:i+1] if phase == "revisit" else np.diff(pair[i:j+1], axis=0)
        row = {}
        for tag, v in (("control", delta[:, 0]), ("candidate", delta[:, 1]),
                       ("residual", delta[:, 1]-delta[:, 0])):
            peak = np.abs(v).max(-1)
            row[tag] = dict(mean=float(peak.mean()), p99=float(np.percentile(peak, 99)), worst=int(peak.max()))
        result[phase] = row
    return result


def compare(control, reference, candidate, times=None, history=None, surface_host=None):
    roots = [control, reference, candidate]
    meta = [load(d / "manifest.json") for d in roots]
    base_profile, dense_profile, profile = [m["profile"] for m in meta]
    incoming = profile in ("sun", "rank", "lit", "local-lit", "sun-grid", "grid-focus", "solar-card", "solar-patch", *SURFACE)
    peak = profile in PEAK
    baselines = ("solar-patch",) if peak else ("edge",) if incoming else ("control", "probe")
    if (base_profile not in baselines or dense_profile != "reference" or
            (not (incoming or peak) and profile not in ("sample", "filter", "both", "edge"))):
        raise ValueError("expected paired baseline, dense reference and experimental candidate")
    expected = [meta[0]] * 3
    if incoming and meta[2]["modules"][RECON] != meta[0]["modules"][RECON]:
        raise ValueError("the reconstruction kernel must match edge")
    if peak:
        if meta[2]["modules"][TRACE] != meta[0]["modules"][TRACE]:
            raise ValueError("expected the same solar-patch trace")
        for f in SAMPLES:
            a, b = [Frame(p / "one", f+1) for p in (control, candidate)]
            # The reconstruction image may change. Source geometry, hit and
            # work counters must not. stability() checks both work records.
            for key in ("GI.GBuffer/depth", "GI.GBuffer/normal", *HIT_ROI):
                if read(a, key) != read(b, key):
                    raise ValueError(f"unpaired source {key} at F{f}")
    if profile in SURFACE:
        if meta[2]["modules"][TRACE] != meta[0]["modules"][TRACE] or FUSION not in meta[2]["modules"]:
            raise ValueError("expected the edge trace and a geometry-aware FusionIndirect")
        host_hash = bench.digest(surface_host) if surface_host else None
        if not host_hash or host_hash == meta[0]["binary"]:
            raise ValueError("provide the independent geometry executable via --surface-host")
        expected[2] = dict(meta[0], binary=host_hash)
        for f in SAMPLES:
            a, b = [Frame(p / "one", f+1) for p in (control, candidate)]
            for key in ROIS:
                if read(a, key) != read(b, key):
                    raise ValueError(f"geometry host changed {key} at F{f}")
    work = [verify(p, m["profile"], ref)[1] for p, m, ref in zip(roots, meta, expected)]
    if not work[0] == work[1] == work[2]:
        raise ValueError("mismatched camera, light or update workload")
    result = dict(frames={}, views={})
    previous = None
    for f in CHECKS:
        base, dense, test = [sample(p, f) for p in roots]
        for key in ("work", "depth", "normal"):
            if not all(np.array_equal(base[key], v[key]) for v in (dense, test)):
                raise ValueError(f"mismatched {key} at F{f}")
        if (not np.array_equal(base["rays"], test["rays"]) or
                not np.array_equal(16*base["rays"], dense["rays"])):
            raise ValueError(f"unexpected ray budget at F{f}")
        values = {"control": base, "reference": dense, "candidate": test}
        info = {k: metrics(m, dense) for k, m in values.items()}
        if f == 165:
            result["wall_164_165_rmse"] = {k: rmse(m["wall"]-previous[k]["wall"]) for k, m in values.items()}
        previous = values
        result["frames"][f] = info
        if f in VIEWS:
            a, b, c = [screen(d, f).astype("i2") for d in roots]
            for img, sample_data in zip((a, b, c), values.values()):
                if not np.array_equal(img[450:630, 800:1120], sample_data["rgb"]):
                    raise ValueError(f"final image mismatch at F{f}")
            delta = np.abs(a-c).max(-1)
            bright = a.max(-1) >= 65
            result["views"][f] = dict(control_mae=float(np.abs(a-b).mean()), candidate_mae=float(np.abs(c-b).mean()),
                                      changed_pct=float((delta > 0).mean()*100), max_code=int(delta.max()),
                                      at_least_two_pct=float(100*(delta >= 2).mean()), bright=int(bright.sum()),
                                      changed_bright=int((delta[bright] > 0).sum()),
                                      new_255=int(((c.max(-1) == 255) & (a.max(-1) < 255)).sum()))
    if history is not None:
        if verify(history, "fixed", meta[0])[1] != work[0]:
            raise ValueError("unpaired archived trajectory")
        for f in CHECKS:
            if read(Frame(history / "one", f+1), DISPLAY) != read(Frame(control / "one", f+1), DISPLAY):
                raise ValueError(f"archived display differs at F{f}")
    if meta[2]["profile"] != "sample" and (history or peak or base_profile in ("control", "edge")):
        result["stability"] = stability(history or control, candidate)
    if times:
        result["timing"] = {}
        for key, p, m in zip(("control", "candidate"), times, (meta[0], meta[2])):
            timed_profile = "control" if m["profile"] == "probe" else m["profile"]
            log, window = verify(p, timed_profile, m, timing=True)
            shaders = load(p / "manifest.json")["modules"]
            if (window != work[0] or shaders.get(FUSION) != m["modules"].get(FUSION) or
                    shaders[TRACE] != m["modules"][TRACE] or
                    (m["profile"] != "probe" and shaders[RECON] != m["modules"][RECON])):
                raise ValueError(f"mismatched timing workload at {p}")
            result["timing"][key] = timing(log, fusion=incoming or peak)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "reference", "candidate"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--timing", nargs=2, metavar=("CONTROL", "CANDIDATE"), type=Path)
    ap.add_argument("--history", type=Path, help="existing fixed V5 capture for the diagnostic probe")
    ap.add_argument("--surface-host", type=Path, help="private geometry executable used for capture")
    args = ap.parse_args()
    print(json.dumps(compare(args.control, args.reference, args.candidate, args.timing, args.history, args.surface_host),
                     indent=2, allow_nan=False))

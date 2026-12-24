"""Track the first sixteen Sponza frames after the cut on fixed control masks.

Pass edge, its existing lit-audit run, the 64-direction reference and candidate.
Use sponza_lit_hits.py first to check paired work and populated hit counters.
The tile test and the co-located pixel test have different spatial support.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_sponza_reconstruction import Frame, luma, read, sample
from sponza_lit_hits import AREAS, HITS


def energy(image):
    return image.max(axis=-1) > 0


def rgb(frame, name, shape):
    return np.frombuffer(read(frame, name), "<f2").reshape(*shape, 4)[..., :3].astype("f")


def taps(frame):
    # At a 4x ratio all four bilinear coefficients are strictly positive.
    # E is nonnegative. A nonzero footprint needs at least one nonzero tap.
    e = energy(rgb(frame, "WorldBounceReconstruct/WorldBounceReconstructed", (172, 260)))
    x = np.floor((np.arange(800, 1120) + 0.5) / 4 - 0.5).astype(int) - 198
    y = np.floor((np.arange(450, 630) + 0.5) / 4 - 0.5).astype(int) - 58
    return np.logical_or.reduce([e[np.ix_(y + dy, x + dx)] for dy in (0, 1) for dx in (0, 1)])


def after_cut(edge, audit, reference, candidate):
    seen = np.zeros((17, 30), dtype=bool)
    seen_test = seen.copy()
    rows = {}
    for f in range(160, 176):
        a, b, c = [Frame(p / "one", f+1) for p in (edge, audit, candidate)]
        old, new = [np.frombuffer(read(frame, HITS), "<f2").reshape(17, 30, 4)[..., 0] > 0
                    for frame in (b, c)]
        rays = np.frombuffer(read(a, "WorldBounce.Work/rays"), "<u4").reshape(17, 30, 2)
        if not (rays[..., 0] == 256).all() or not np.array_equal(rays, np.frombuffer(
                read(c, "WorldBounce.Work/rays"), "<u4").reshape(rays.shape)):
            raise ValueError(f"expected a complete paired update at F{f}")
        seen |= old
        first = ~seen & new & ~seen_test
        seen_test |= new
        neighbors = np.lib.stride_tricks.sliding_window_view(np.pad(old, 1), (3, 3)).any((-2, -1))
        nearby_seen = np.lib.stride_tricks.sliding_window_view(np.pad(seen, 1), (3, 3)).any((-2, -1))
        row = rows[f] = {}
        for name, roi in AREAS.items():
            row[name] = {key: int(v[roi].sum()) for key, v in {
                "empty": ~old, "filled": ~old & new, "lost": old & ~new, "cold": ~seen,
                "first": first, "first_isolated": first & ~nearby_seen,
                "cold_hit": ~seen & new, "isolated": ~seen & ~neighbors,
                "isolated_hit": ~seen & ~neighbors & new, "still_empty": ~seen_test,
                "cold_ever_filled": ~seen & seen_test}.items()}

        base, ref, test = [sample(p, f) for p in (edge, reference, candidate)]
        black = ~energy(base["rgb"])
        supported = luma(ref["gi"]) > 1e-5
        missing = ~energy(base["gi"]) & supported
        target = missing & black & energy(ref["rgb"])
        bright = energy(test["rgb"])
        e = taps(c)
        gi = energy(test["gi"])
        taa = energy(rgb(c, "TAAPass/TAA_Output", (180, 320)))
        # Old TAA can already be positive even where current GI and RGB8
        # are black. Count same-pixel co-occurrence and all-new stages apart.
        recovered = target & e & gi & taa & bright
        comp_key = "FusionComposite/FusionOutput"
        comp = energy(rgb(c, comp_key, (180, 320)))
        strict = (target & ~taps(a) & ~energy(rgb(a, comp_key, (180, 320)))
                  & ~energy(rgb(a, "TAAPass/TAA_Output", (180, 320))))
        chain = strict & e & gi & comp & taa
        # Nominal tile position only. Spatial and temporal support can cross it.
        cold = ~seen[np.ix_(np.arange(450, 630) * 17 // 1080, np.arange(800, 1120) * 30 // 1920)]
        row["strict"] = {key: int(v.sum()) for key, v in {
            "target": strict, "tap": strict & e, "fusion": strict & e & gi,
            "composite": strict & e & gi & comp, "taa": chain, "rgb": chain & bright,
            "cold_target": strict & cold, "cold_rgb": chain & bright & cold,
            "strong_target": strict & (ref["rgb"].max(-1) >= 2),
            "strong": chain & (ref["rgb"].max(-1) >= 2) & (test["rgb"].max(-1) >= 2)}.items()}
        old_error = np.abs(base["rgb"] - ref["rgb"]).sum(-1)
        new_error = np.abs(test["rgb"] - ref["rgb"]).sum(-1)
        row["strict"]["closer"] = int((chain & bright & (new_error < old_error)).sum())
        row["strict"]["worse"] = int((chain & bright & (new_error > old_error)).sum())
        row["pixels"] = {key: int(v.sum()) for key, v in {
            "missing": missing, "target": target, "displayed": target & bright,
            "cold_target": target & cold, "cold_displayed": target & bright & cold, "tap": target & e, "fusion": target & e & gi,
            "taa": target & e & gi & taa, "rgb": recovered,
            "closer": recovered & (new_error < old_error),
            "strong_target": target & (ref["rgb"].max(-1) >= 2),
            "strong": recovered & (ref["rgb"].max(-1) >= 2) & (test["rgb"].max(-1) >= 2),
            "low_new": ~supported & black & ~energy(ref["rgb"]) & bright,
            "extra": black & ~energy(ref["rgb"]) & bright,
            "lost": ~black & energy(ref["rgb"]) & ~bright,
            "old_error": old_error[target], "new_error": new_error[target]}.items()}
    return dict(frames=rows, totals={name: {key: sum(row[name][key] for row in rows.values())
                                          for key in group} for name, group in rows[160].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("edge", "audit", "reference", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(after_cut(args.edge, args.audit, args.reference, args.candidate), indent=2))

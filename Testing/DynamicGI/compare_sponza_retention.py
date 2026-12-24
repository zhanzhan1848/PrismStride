"""Measure changes to the solar-patch reconstruction at fixed V5 exposure.

First use compare_sponza_reconstruction.py to validate the trace, workload and
image pairing. The dense reference is noisy. Count preserved brightness and
lost positives separately, without treating reduced excess as lost signal.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_sponza_discovery import Frame, energy, luma, rgb, sample, taps


def compare(edge, control, reference, candidate):
    result = {}
    for phase, frames in (("build", range(160, 176)), ("steady", (176, 183, 191))):
        rows = []
        for f in frames:
            old, base, ref, test = [sample(path, f) for path in (edge, control, reference, candidate)]
            a, b, c = [Frame(path / "one", f+1) for path in (edge, control, candidate)]
            B, R, C = [luma(m["gi"]).astype("d") for m in (base, ref, test)]
            valid = (B > 1e-5) & (R > 1e-5)
            light = np.minimum(B, R)[valid]
            row = dict(valid=int(valid.sum()), supported=float(light.sum()),
                       retained=float(np.minimum(C[valid], light).sum()),
                       lost=int((C[valid] <= 1e-5).sum()),
                       excess_removed=float(np.maximum(B - np.maximum(C, R), 0).sum()),
                       excess_added=float(np.maximum(C - np.maximum(B, R), 0).sum()))
            # Fixed masks from the previous discovery study. A new image
            # cannot change which pixels count as a previous improvement.
            def stages(frame):
                return (taps(frame), energy(rgb(frame, "FusionComposite/FusionOutput", (180, 320))),
                        energy(rgb(frame, "TAAPass/TAA_Output", (180, 320))))

            def better(image):
                return (np.abs(image["rgb"] - ref["rgb"]).sum(-1)
                        < np.abs(old["rgb"] - ref["rgb"]).sum(-1))

            empty = ~(energy(old["gi"]) | energy(old["rgb"]) | np.logical_or.reduce(stages(a)))
            strict = empty & (R > 1e-5) & energy(ref["rgb"])
            recovered = strict & np.logical_and.reduce(stages(b)) & energy(base["gi"]) & better(base)
            preserved = recovered & better(test)
            chain = np.logical_and.reduce(stages(c)) & energy(test["gi"])
            row.update(previous_gain=int(recovered.sum()), kept_gain=int(preserved.sum()),
                       kept_chain=int((preserved & chain).sum()),
                       to_black=int((recovered & ~energy(test["rgb"])).sum()),
                       positive_ref_to_black=int((energy(base["rgb"]) & energy(ref["rgb"]) & ~energy(test["rgb"])).sum()),
                       black_ref_to_black=int((energy(base["rgb"]) & ~energy(ref["rgb"]) & ~energy(test["rgb"])).sum()))
            rows.append(row)
        sums = {key: sum(row[key] for row in rows) for key in rows[0]}
        sums["retained_pct"] = 100 * sums["retained"] / sums["supported"]
        result[phase] = sums
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("edge", "control", "reference", "candidate"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.edge, args.control, args.reference, args.candidate), indent=2))

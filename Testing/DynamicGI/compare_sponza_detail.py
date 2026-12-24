"""Local display contrast at one reconstruction texel, using archived V5 frames.

Run after compare_sponza_reconstruction.py has checked the paired captures.
The control fixes the geometry mask. Include flat reference pairs to penalize
false detail. A pair can be on one plane without seeing the same light.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_sponza_reconstruction import boundaries, luma, sample


def contrast(control, reference, candidate, frame):
    base, ref, test = [sample(p, frame) for p in (control, reference, candidate)]
    depth, crease = boundaries(base["depth"], base["normal"])
    # Use signed differences before taking the error, including their polarity.
    def differences(axis):
        valid = ~np.lib.stride_tricks.sliding_window_view(depth | crease, 5, axis=axis).any(-1)
        for image in (base, ref, test):
            y = np.moveaxis(luma(image["rgb"]), axis, -1)
            yield (y[..., 4:] - y[..., :-4])[np.moveaxis(valid, axis, -1)]

    a, b, c = np.concatenate([list(differences(axis)) for axis in (0, 1)], axis=1)
    return np.stack((np.abs(a - b), np.abs(c - b), np.abs(b)))


def report(control, reference, candidate):
    def summary(values):
        a, c, b = values
        signal = b >= 1.0
        def band(mask):
            return dict(pairs=int(mask.sum()), control=float(a[mask].mean(dtype="d")),
                        candidate=float(c[mask].mean(dtype="d")))
        return dict(flat=band(b == 0), weak=band((b > 0) & ~signal), pairs=len(b), control=float(a.mean(dtype="d")), candidate=float(c.mean(dtype="d")),
                    signal=int(signal.sum()), control_signal=float(a[signal].mean(dtype="d")),
                    candidate_signal=float(c[signal].mean(dtype="d")))

    result = {}
    for name, frames in (("build", range(160, 176)), ("steady", (176, 183, 191))):
        pairs = {f: contrast(control, reference, candidate, f) for f in frames}
        rows = {f: summary(v) for f, v in pairs.items()}
        result[name] = dict(**summary(np.concatenate(list(pairs.values()), axis=1)),
                            improved=sum(row["candidate"] < row["control"] for row in rows.values()),
                            frames=rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "reference", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.control, args.reference, args.candidate), indent=2, allow_nan=False))

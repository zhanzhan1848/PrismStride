"""Compare positive diffuse hits on fresh V5 one-bounce rays.

Inputs are the archived edge control, its lit-audit capture and the proposed
direction capture. The fine field never samples the coarse image's colour.
The four exact FP16 counters per tile are consumed only in readback runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_sponza_reconstruction import DISPLAY, GI, RECON, Frame, load, read, screen, verify
from sponza_tone import SAMPLES, VIEWS

HITS = "WorldBounceReference/WorldBounceIrradiance"
# Include coarse tiles whose centres are inside the established pixel ROIs.
AREAS = {"full": np.s_[:, :], "centre": np.s_[7:10, 12:17], "wall": np.s_[4:14, 22:28]}
GROUPS = {"all": SAMPLES, "motion": range(136, 160), "cut": [160], "build": range(160, 176),
          "settled": range(176, 192), "back": [192], "return": range(192, 208)}
FIELDS = ("rays", "lit", "receivers_lit", "aimed", "aimed_lit")


def counts(frame, rays):
    raw = np.frombuffer(read(frame, HITS), "<f2").reshape(17, 30, 4)
    v = raw.astype("i4")
    lit, covered, aimed, useful = np.moveaxis(v, 2, 0)
    n = rays // 4
    if (not np.array_equal(raw, v) or (v < 0).any() or (rays % 4).any() or
            (covered > n).any() or (covered > lit).any() or (lit > 4 * covered).any() or
            (aimed > n).any() or (useful > aimed).any() or (useful > covered).any() or
            (lit - useful > rays - aimed).any()):
        raise ValueError(f"inconsistent V5 hit counters in {frame.directory}")
    return np.dstack((rays, v))


def rates(totals):
    rays, lit, covered, aimed, useful = map(int, totals)
    return dict(zip(FIELDS, map(int, totals)), hit_pct=100 * lit / rays if rays else None,
                receiver_pct=400 * covered / rays if rays else None,
                use_pct=400 * aimed / rays if rays else None,
                aimed_hit_pct=100 * useful / aimed if aimed else None)


def measure(edge, audit, candidate):
    meta = load(edge / "manifest.json")
    if meta["profile"] != "edge":
        raise ValueError("expected edge as the original control")
    window = verify(edge, "edge", meta)[1]
    proposed = load(candidate / "manifest.json")["profile"]
    if proposed not in ("lit", "local-lit", "sun-grid", "grid-focus", "solar-card", "solar-patch"):
        raise ValueError("expected a guided capture")
    for path, profile in ((audit, "lit-audit"), (candidate, proposed)):
        if (verify(path, profile, meta)[1] != window or
                load(path / "manifest.json")["modules"][RECON] != meta["modules"][RECON]):
            raise ValueError(f"unpaired capture in {path}")

    # The single-substitution profiles keep three original directions. Infer
    # what the displaced ray would have contributed from the paired control.
    pairing = {}
    totals = {}
    display = {}
    for f in SAMPLES:
        a, b, c = [Frame(path / "one", f+1) for path in (edge, audit, candidate)]
        for key in ("WorldBounce.Work/receivers", "WorldBounce.Work/rays", "GI.GBuffer/depth", "GI.GBuffer/normal"):
            if not read(a, key) == read(b, key) == read(c, key):
                raise ValueError(f"unpaired {key} at F{f}")
        for key in ("WorldBounceReconstruct/WorldBounceReconstructed", GI, "TAAPass/TAA_Output", DISPLAY):
            if read(a, key) != read(b, key):
                raise ValueError(f"audit changed {key} at F{f}")
        if f in VIEWS:
            delta = np.abs(screen(edge, f).astype("i2") - screen(audit, f)).max(-1)
            display[f] = dict(changed=int((delta > 0).sum()), peak=int(delta.max()))
        raw = np.frombuffer(read(a, "WorldBounce.Work/rays"), "<u4").reshape(17, 30, 2)
        if raw[..., 1].any():
            raise ValueError(f"secondary rays at F{f}")
        values = np.stack([counts(m, raw[..., 0].astype("i4")) for m in (b, c)])
        if values[0, ..., 3:].any():
            raise ValueError(f"unexpected proposal in control at F{f}")
        if proposed != "lit":
            old, new = values
            aimed, useful = new[..., 3], new[..., 4]
            displaced = old[..., 1] + useful - new[..., 1]
            gain = new[..., 2] - old[..., 2]
            if ((displaced < 0).any() or (displaced > aimed).any() or
                    (gain < -displaced).any() or (gain > useful).any()):
                raise ValueError(f"expected at most one substitution per receiver at F{f}")
            pairing[f] = dict(displaced_lit=int(displaced.sum()), newly_lit_net=int(gain.sum()))
        totals[f] = {name: np.stack([grid[roi].sum(axis=(0, 1)) for grid in values])
                     for name, roi in AREAS.items()}

    def group(frames):
        result = {}
        for area in AREAS:
            values = np.sum([totals[f][area] for f in frames], axis=0)
            result[area] = dict(zip(("control", "candidate"), map(rates, values)))
        return result

    return dict(groups={name: group(frames) for name, frames in GROUPS.items()},
                frames={f: group([f]) for f in SAMPLES}, audit_views=display, substitutions=pairing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("edge", "audit", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.edge, args.audit, args.candidate), indent=2, allow_nan=False))

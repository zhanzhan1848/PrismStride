"""Audit P7 injected pressure against the P0 curves and one shared GPU reference."""
import csv
from pathlib import Path

if __package__:
    from .p0_pressure import COUNT, CURVES, HIGH, RECOVER, budget_at, require
else:
    from p0_pressure import COUNT, CURVES, HIGH, RECOVER, budget_at, require


# Zero-based decisions for the frozen workload. A cliff bypasses the high dwell.
DROP = {"gradual": 309, "sudden": 60, "recovery": 60, "unsatisfiable": 60}
RESTORE = 240 + RECOVER - 1


def _summarize(rows, reference, block):
    mode, curve = rows[0]["mode"], rows[0]["curve"]
    label = f"{mode}/{curve}"
    active = mode == "active"
    drop = DROP.get(curve)
    floor = 1 if curve == "unsatisfiable" else 2
    initial = previous = 8 * block
    actions, releases, gap, residual, excess = [], [], [], [], []
    prior_limit = 4
    for i, (r, a) in enumerate(zip(rows, reference)):
        budget = budget_at(curve, i, initial)
        proposed = floor if drop is not None and i >= drop else 4
        if curve == "recovery" and i >= RESTORE:
            proposed = 4
        limit = proposed if active else 4
        where = f"{label} frame {i}"
        require(r["budget"] == (budget or 0) and r["proposal"] == proposed and r["limit"] == limit,
                f"{where}: budget or tier schedule")
        require(r["pose"] == a["pose"] and r["requests"] == a["requests"] > 0 and
                0 <= r["fallback"] <= r["requests"] and r["uploads"] <= 8, f"{where}: workload")
        if not active or drop is None or i < drop:
            require(r["checksum"] == a["checksum"] and r["fallback"] == a["fallback"],
                    f"{where}: unmodified output differs")
        require(r["block_bytes"] == block and r["usage"] == previous and
                r["post"] == (4 + r["blocks"]) * block and 1 <= r["blocks"] <= 4 and
                r["expected"] == max(0, previous - (4 + proposed) * block) and
                r["returned"] == max(0, previous - r["post"]), f"{where}: block accounting")
        previous = r["post"]
        if limit != prior_limit:
            actions.append(dict(frame=i, before=prior_limit, after=limit, expected_bytes=r["expected"]))
            prior_limit = limit
        if r["returned"]:
            require(active and r["returned"] <= r["expected"] and
                    0 < r["last_read"] <= r["completed"] <= r["ticket"], f"{where}: unsafe release")
            releases.append({k: r[k] for k in ("frame", "returned", "last_read", "completed")})
        if budget is not None:
            gap.append(max(0, r["usage"] - budget))
            residual.append(max(0, r["post"] - budget))
            excess.append(max(0, r["post"] - budget * HIGH // 100))

    times = [r["us"] for r in rows]
    total = sum(r["returned"] for r in releases)
    first = releases[0]["frame"] if releases else None
    reversals = sum(a["after"] < a["before"] and b["after"] > b["before"] and
                    b["frame"] - a["frame"] < RECOVER for a, b in zip(actions, actions[1:]))
    require(not reversals, f"{label}: recovery during cooldown")
    result = dict(frames=len(rows), actions=actions, releases=releases, cooldown_reversals=reversals,
                  peak_expected_bytes=max(r["expected"] for r in rows), returned_bytes=total,
                  first_release_frame=first, first_release_delay_frames=first-drop if releases else None,
                  peak_bytes=max(initial, max(r["post"] for r in rows)), final_bytes=previous,
                  max_gap_bytes=max(gap, default=None), over_budget_frames=sum(map(bool, gap)) if gap else None,
                  post_over_budget_frames=sum(map(bool, residual)) if residual else None,
                  last_gap_bytes=residual[-1] if residual else None,
                  max_post_excess_bytes=max(excess, default=None), last_excess_bytes=excess[-1] if excess else None,
                  unresolved=bool(residual[-1]) if residual else None,
                  over_budget_us=sum(t for t, g in zip(times, residual) if g) if residual else None,
                  total_us=sum(times), long_frames=sum(t > 33330 for t in times),
                  p99_us=sorted(times)[COUNT * 99 // 100 - 1], max_us=max(times),
                  fallback_frames=sum(bool(r["fallback"]) for r in rows))
    for key in ("requests", "fallback", "uploads", "reloads", "migrations"):
        result[key] = sum(r[key] for r in rows)
    if active and drop is not None:
        require(total == (4 - floor) * block and first - drop <= 120, f"{label}: late or missing return")
        if curve == "unsatisfiable":
            require(residual[-1] == block, f"{label}: incorrect residual deficit")
        else:
            safe = 1 + max((i for i in range(drop, COUNT) if excess[i]), default=drop - 1)
            require(safe < (240 if curve == "recovery" else COUNT), f"{label}: deficit not cleared")
            result.update(safe_frame=safe, safe_us=sum(times[drop:safe+1]))
    if active and curve == "recovery":
        # Find sustained coverage, then the full reference match including non-demand pages.
        t90 = COUNT
        while t90 > RESTORE and 10 * rows[t90-1]["fallback"] <= rows[t90-1]["requests"]:
            t90 -= 1
        matched = [r["checksum"] == a["checksum"] and r["fallback"] == a["fallback"]
                   for r, a in zip(rows, reference)]
        stable = next((i for i in range(t90, COUNT) if matched[i]), COUNT)
        require(stable < COUNT and all(matched[stable:]) and previous == initial,
                f"{label}: quality did not recover or diverged again")
        result.update(restore_frame=RESTORE, t90_frame=t90, t90_frames=t90-RESTORE+1,
                      t90_us=sum(times[RESTORE:t90+1]), exact_frame=stable,
                      exact_us=sum(times[RESTORE:stable+1]), exact_frames=COUNT-stable)
    return result


def analyze(csv_path: Path) -> dict:
    groups = {(mode, curve): [] for mode in ("shadow", "active") for curve in CURVES}
    live = []
    with csv_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            rows = live if row["mode"] == "live" else groups[row["mode"], row["curve"]]
            rows.append({
                k: v if k in ("mode", "curve", "source") else int(v) for k, v in row.items()})
    for key, rows in groups.items():
        require([r["frame"] for r in rows] == list(range(COUNT)), f"{key}: incomplete frame window")
    reference = groups["shadow", CURVES[0]]
    block = reference[0]["block_bytes"]
    require(block > 0, "missing physical block size")
    result = dict(block_bytes=block, fixed_usage_bytes=8*block, shadow={}, active={})
    for (mode, curve), rows in groups.items():
        result[mode][curve] = _summarize(rows, reference, block)

    # Six shadow decisions share one physical run. OS samples are observations,
    # independent of the injected budget and backend return ledger.
    require([r["frame"] for r in live] == list(range(120)), "missing device budget window")
    result["live"] = dict(frames=len(live), source=live[0]["source"], returned=sum(r["returned"] for r in live))
    samples = live + reference + [r for c in CURVES for r in groups["active", c]]
    result["os"] = []
    for source, heap in sorted({(r["source"], r["heap"]) for r in samples}):
        rows = [r for r in samples if (r["source"], r["heap"]) == (source, heap)]
        entry = dict(source=source, heap=heap, samples=len(rows))
        for key in ("os_used", "os_budget", "nonlocal_used", "nonlocal_budget"):
            values = [r[key] for r in rows if r[key.replace("used", "budget")]]
            entry[key] = [min(values), max(values)] if values else None
        result["os"].append(entry)
    return result

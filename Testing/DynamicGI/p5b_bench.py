"""Serial P5B timing screen. Use separate validation captures for quality and actual ray counts.

A = explicit P5A, B = 128 updates, C = same first-leg ceiling (506 * 8192 + 32640).
For an adoption run request independent AA and two ABBA rounds per route.
The Player is synchronously submitted offscreen, so physical presentation is unavailable.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics

from p5a_native import Preview, capture, save


def distribution(values):
    ordered = sorted(values)
    return {f"p{n}": ordered[math.ceil(n * len(ordered) / 100) - 1] for n in (50, 95, 99)}


def measure(path, backend, budget, pose):
    run = json.loads((path / "run.json").read_text())
    cmd = run["command"]
    if (run["returncode"] or Path(cmd[cmd.index("--world") + 1]).parent.name != pose + "-world"
            or "PRIMAL_WORLD_BOUNCE_TIMING" not in run["settings"]):
        raise ValueError(f"wrong playback in {path}")
    text = (path / "player.log").read_text(errors="replace")
    if (f"active RHI backend={backend}" not in text or "dryrun complete: 723 frames" not in text or
            f"order=one+two cache_capacity={8192 if budget else 0} cache_updates={budget} " not in text):
        raise ValueError(f"missing timing variant receipt at {path}")
    if any(marker in text for marker in ("Metal API Validation Enabled", "validation layers enabled",
                                         "synchronization validation enabled", "VK_ERROR_DEVICE_LOST")):
        raise ValueError(f"invalid timing process at {path}")
    records = re.findall(r"\[WorldBounceTiming\] source=(\d+) bounce_ms=([\d.e+-]+) graph_ms=([\d.e+-]+) read_ok=(\d)", text)
    rows = [(int(i), float(b), float(g), int(ok)) for i, b, g, ok in records if 121 <= int(i) <= 720]
    with (path / "clock.csv").open() as stream:
        ticks = list(csv.DictReader(stream))
    if len(ticks) != 723 or any(int(row["step_count"]) != 1 or int(row["render_ok"]) != 1 for row in ticks):
        raise ValueError("a fixed update or render is missing")
    result = dict(cpu_loop_ms=distribution([int(t["elapsed_ns"]) / 1e6 for t in ticks[121:721]]),
                  physical_present_ms=None, fresh_rows=len(rows), read_ok=sum(r[3] for r in rows))
    # The engine rejects invalid and overlapping timestamp pairs before reporting a fresh result.
    if ([r[0] for r in rows] == list(range(121,721)) and
            all(0 < b <= g < math.inf for _, b, g, _ in rows)):
        result["graph_ms"] = distribution([r[2] for r in rows])
        # A Metal graph marker can sample two independent blits before the compute
        # finishes. Only compute encoder attachments can certify this pass there.
        if backend == "vulkan":
            result["pass_ms"] = distribution([r[1] for r in rows])
            result["diagnostic_only"] = result["read_ok"] != len(rows)
        elif backend == "metal":
            result["blit_marker_ms"] = distribution([r[1] for r in rows])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("player", "shader-root", "out", "rooms"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--backend", required=True, choices=("vulkan", "metal", "d3d12"))
    parser.add_argument("--preview")
    parser.add_argument("--pose", required=True, choices=("target", "motion"))
    parser.add_argument("--series", default="AABC")
    args = parser.parse_args()
    if args.pose == "target":
        args.rooms = args.base or args.rooms / "control"
    view = Preview(args.preview)
    report = {}
    try:
        for index, mode in enumerate(args.series):
            budget = {"A": 0, "B": 128, "C": 506}[mode]
            extra = dict(PRIMAL_WORLD_BOUNCE_CACHE="1", PRIMAL_WORLD_BOUNCE_UPDATES=str(budget)) if budget else {}
            path = args.out / (str(index) + mode)
            if not (path / "run.json").exists():
                capture(args, view, path, "2", args.pose, frames=723, extra=extra, timing=True)
            row = measure(path, args.backend, budget, args.pose)
            print(path.name, row, flush=True)
            report[path.name] = row
            save(args.out / "timings.json", report)
    finally:
        view.close()
    if all("pass_ms" in row for row in report.values()) and "A" in args.series:
        values = {m: [r["pass_ms"]["p95"] for n, r in report.items() if n.endswith(m)] for m in set(args.series)}
        for m, times in values.items():
            if m != "A":
                print(m, "screening P95 improvement", 1 - statistics.median(times)/statistics.median(values["A"]))


if __name__ == "__main__":
    main()

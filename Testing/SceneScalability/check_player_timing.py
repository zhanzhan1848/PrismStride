"""Offline static Player A/A gate. Supply two independent run directories."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DynamicGI"))
from bench_bounce import displayed_intervals, distribution

WINDOW = range(121, 721)


def payload(line, tag):
    return json.JSONDecoder().raw_decode(line.split(tag, 1)[1].lstrip())[0]


def command_ms(command, backend, graph, previous_end):
    start, end, period = command["start"], command["end"], command["period_ns"]
    if not (0 < start < end and previous_end <= start):
        raise ValueError(f"invalid or overlapping GPU command at frame {command['frame']}")
    if backend == "metal":
        # Metal's command clock is in seconds, separate from the counter sampler.
        if period != 1e9:
            raise ValueError("invalid Metal command clock")
    elif (not start <= graph["read_min"] < graph["read_max"] <= end
          or period != graph["timestamp_period_ns"]):
        raise ValueError(f"main command and graph disagree at frame {command['frame']}")
    duration = (end - start) * period / 1e6
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"invalid command duration at frame {command['frame']}")
    return duration


def check(directory, logic_steps=1560):
    log = (directory / "player.log").read_text(errors="replace")
    backend = re.search(r"\[player\] active RHI backend=(\w+)", log)
    if not backend:
        raise ValueError("missing backend")
    if "activity=suspended" in log:
        raise ValueError("Player suspended during A/A")
    capture_tags = ("[player] record", "[StrictCapture]", "[SavePNG]", "[NeuralCapture] initialized")
    if (any(tag in log for tag in capture_tags) or
            any(directory.rglob("capture.json")) or any(directory.rglob("*.png"))):
        raise ValueError("synchronous capture in timing run")

    stages, audits, graphs, commands = {}, {}, {}, {}
    pending_a, pending_g = [], []
    identity = None
    for line in log.splitlines():
        if "[GPU_COMMAND]" in line:
            command = payload(line, "[GPU_COMMAND]")
            # This fixed-camera panel fixture has no animated meshes.
            frame = int(command["frame"]) + 1
            if frame != len(stages) + 1 or command["kind"] != "main" or frame in commands:
                raise ValueError(f"unexpected GPU command at frame {frame}")
            commands[frame] = command
        if "[CPU_STALL_AUDIT]" in line:
            pending_a.append(payload(line, "[CPU_STALL_AUDIT]"))
        if "[CPU_STALL_RG]" in line:
            pending_g.append(payload(line, "[CPU_STALL_RG]"))
        if "[Player.Stage]" not in line:
            continue
        row = dict(re.findall(r"(\w+)=([^\s]+)", line.split("[Player.Stage]", 1)[1]))
        if row.get("kind") != "frame":
            if row.get("req") != "0" or row.get("kind") in ("replace", "release"):
                raise ValueError("scene request or switch in static run")
            continue
        n = int(row["frame"])
        current = (row["gen"], row["scene"])
        if identity is None:
            identity = current
        if current != identity or n in stages or len(pending_a) != 1 or len(pending_g) != 1:
            raise ValueError(f"scene change, duplicate or missing audit at {n}")
        a, g = pending_a[0], pending_g[0]
        if int(a["frame"]) != n - 1 or int(g["frame"]) != n - 1:
            raise ValueError(f"native frame mismatch at {n}")
        stages[n], audits[n], graphs[n] = row, a, g
        pending_a, pending_g = [], []

    with (directory / "clock.csv").open(newline="") as f:
        clock = list(csv.DictReader(f))
    if len(clock) != len(stages) or len(stages) < 720:
        raise ValueError("incomplete clock or Player frames")
    step = start = 0
    for n, c in enumerate(clock, 1):
        if n not in stages:
            raise ValueError(f"missing frame {n}")
        row = stages[n]
        count = int(c["step_count"])
        t = int(row["start_ns"])
        if (int(c["render_frame"]) != n or count < 0 or int(c["last_step"]) != step + count
                or int(c["first_step"]) != (step + 1 if count else 0)
                or int(row["step"]) != step + count or t <= start or int(row["ns"]) < t
                or c["render_ok"] != row["render_ok"] or c["blit_ok"] != row["blit_ok"]):
            raise ValueError(f"invalid clock at {n}")
        step, start = step + count, t
        if n in WINDOW and int(c["dropped_steps"]):
            raise ValueError(f"dropped simulation steps at {n}")
    if step != logic_steps:
        raise ValueError(f"expected {logic_steps} steps, got {step}")

    # Sequence IDs are graph-local. Resolve them to their original recording
    # frame, including results returned after the measured window.
    slots, spans, main_spans = {}, {}, {}
    recorded = resolved = last_lo = last_hi = previous_end = 0
    for n, g in graphs.items():
        seq = int(g["recording_sequence"])
        if seq <= recorded:
            raise ValueError(f"invalid or duplicate recording sequence at {n}")
        recorded = seq
        slot = audits[n]["slot"]
        previous = slots.get(slot)
        slots[slot] = (seq, n)
        if not g["fresh"] or not g["query_read_ok"]:
            continue
        seq = int(g["resolved_sequence"])
        if not previous or previous[0] != seq or seq <= resolved:
            raise ValueError(f"wrong slot or repeated resolved sequence at {n}")
        period = float(g["timestamp_period_ns"])
        lo, hi, bound = (int(g[k]) for k in ("read_min", "read_max", "previous_bound"))
        if not math.isfinite(period) or period <= 0 or not (0 <= bound < lo < hi):
            raise ValueError(f"invalid GPU range at {n}")
        if lo <= last_lo or hi <= last_hi:
            raise ValueError(f"repeated or reversed GPU timestamps at {n}")
        resolved, last_lo, last_hi = seq, lo, hi
        spans[previous[1]] = (hi - lo) * period / 1e6
        if previous[1] in WINDOW:
            command = commands[previous[1]]
            main_spans[previous[1]] = command_ms(command, backend.group(1), g, previous_end)
            previous_end = command["end"]

    if "[WorldGI.Displayed]" not in log:
        raise ValueError("physical display unmeasured")
    cameras = re.findall(r"\[Player.InputFrame\] render_frame=(\d+) logic_step=\d+ (camera=\S+ x=\S+ y=\S+ z=\S+)", log)
    if ([int(n) for n, _ in cameras] != list(range(1, len(clock) + 1))
            or len({pose for _, pose in cameras}) != 1 or "[Player.InputEdge]" in log):
        raise ValueError("missing or moving camera in static run")
    reports = []
    for line in re.findall(r"\[WorldGI.Displayed\] .*", log):
        d = dict(re.findall(r"(\w+)=(\d+)", line))
        n = int(d["id"])
        if not WINDOW.start - 1 <= n < WINDOW.stop:
            continue
        if backend.group(1) == "metal":
            if not 0 < int(d["submit_ns"]) <= int(d["actual_ns"]):
                raise ValueError(f"display before submission at {n}")
        elif not n <= int(d["queried_id"]) <= len(clock):
            raise ValueError(f"invalid display query at {n}")
        reports.append(line)
    reports.extend(line for line in log.splitlines() if "[WorldGI.DisplayTiming]" in line)
    display, _ = displayed_intervals("\n".join(reports), range(WINDOW.start - 1, WINDOW.stop - 1))
    if not display["valid"]:
        raise ValueError("missing, duplicate or nonmonotonic physical display intervals")
    display["source"] = ("Metal drawable.presentedTime" if backend.group(1) == "metal"
                         else "VK_GOOGLE_display_timing.actualPresentTime")

    values = {k: [] for k in ("logic_ms", "pre_render_ms", "render_call_ms",
                              "render_cpu_ms", "wait_ms", "present_call_ms", "rg_span_ms", "main_command_gpu_ms")}
    for n in WINDOW:
        row, audit = stages[n], audits[n]
        if (row["render_ok"] != "1" or row["blit_ok"] != "1" or not audit["frame_complete"]
                or not audit["submit_called"] or not audit["submit_ok"] or audit["overflow"] or n not in spans):
            raise ValueError(f"incomplete frame or RG result at {n}")
        waits = [float(r["ms"]) for r in audit["records"] if r["name"] == "render.wait_completion"]
        if not waits:
            raise ValueError(f"missing completion wait at {n}")
        sample = {k + "_ms": int(row[k + "_ns"]) / 1e6
                  for k in ("logic", "pre_render", "render_call", "present_call")}
        sample.update(render_cpu_ms=float(audit["run_ms"]), wait_ms=sum(waits),
                      rg_span_ms=spans[n], main_command_gpu_ms=main_spans[n])
        if any(not math.isfinite(v) or v < 0 for v in sample.values()) or any(v < 0 for v in waits):
            raise ValueError(f"invalid duration at {n}")
        for k, v in sample.items():
            values[k].append(v)
    return dict(valid=True, directory=str(directory), backend=backend.group(1), scene=identity[1], camera=cameras[0][1],
                metrics={k: distribution(v) for k, v in values.items()},
                physical_display=display, whole_frame_gpu_ms=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rounds", type=Path, nargs=2)
    parser.add_argument("--logic-steps", type=int, default=1560)
    args = parser.parse_args()
    results = []
    for directory in args.rounds:
        try:
            results.append(check(directory, args.logic_steps))
        except (ValueError, KeyError, OSError, TypeError, OverflowError) as e:
            results.append(dict(directory=str(directory), valid=False, error=str(e)))
    valid = (all(r["valid"] for r in results) and args.rounds[0].resolve() != args.rounds[1].resolve()
             and all(results[0][key] == results[1][key] for key in ("backend", "scene", "camera")))
    noise = {}
    if valid:
        a, b = results
        noise = {k: abs(v["p95"] - b["metrics"][k]["p95"]) for k, v in a["metrics"].items()}
        noise["physical_display_ms"] = abs(a["physical_display"]["interval_ms"]["p95"] -
                                            b["physical_display"]["interval_ms"]["p95"])
    print(json.dumps(dict(valid=valid, rounds=results, p95_absolute_noise_ms=noise,
                          scope="Main GPU command excludes surface blit. RG overlaps it. Render CPU includes wait."),
                     indent=2, allow_nan=False))
    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main())

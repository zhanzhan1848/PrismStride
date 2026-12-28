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
if __package__:
    from .check_player_input import native_display_times, reject_capture, verify_drawable
else:
    from check_player_input import native_display_times, reject_capture, verify_drawable

WINDOW = range(121, 721)
OFFSCREEN_FRAMES = 724  # 120 warm-up, 600 measured, four frames for the timestamp ring.
FRAME_STAGES = ("logic", "pre_render", "render_call", "present_call")
DISPLAY_BUDGET_MS = 33.34
PANEL_PASSES = {"NaniteCulling", "NaniteSceneRender", "DeferredLighting", "ShadowFilter",
                "LumenDDGI", "LumenSurfaceCache", "FusionComposite", "FinalBlit"}
CONDITIONAL_PASSES = {"GlobalSDF_Voxelization", "SurfaceCachePrepare"}
CPU_STAGES = {"render.scene_change", "render.update_per_frame", "graph.clear", "graph.build",
              "graph.compile", "graph.execute", "render.end_submit", "render.wait_completion",
              "render.finish_submission"}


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


def surface_intervals(log, commands, frames, backend):
    # Surface callbacks and reacquisitions arrive out of order. Use the
    # successful present ID, which matches render_frame on this no-drop run.
    samples = {}
    for match in re.finditer(r"\[Player.SurfaceGPU\] id=(\d+) start=(\d+) end=(\d+) period_ns=(\S+)", log):
        n, start, end = map(int, match.groups()[:3])
        if n not in frames:
            continue
        period = float(match[4])
        main = commands[n]
        if (n in samples or period != (1 if backend == "metal" else main["period_ns"])
                or not 0 < start < end
                or start * period + 1 < main["end"] * main["period_ns"]):
            raise ValueError(f"invalid surface GPU interval at {n}")
        samples[n] = (start, end, period)
    if samples.keys() != set(frames):
        raise ValueError("incomplete surface GPU timing")
    previous = 0
    for n in frames:
        start, end, period = samples[n]
        if start < previous:
            raise ValueError(f"overlapping surface GPU interval at {n}")
        if backend != "metal" and n + 1 in commands and end > commands[n + 1]["start"]:
            raise ValueError(f"surface interval falls outside its queue submission at {n}")
        previous = end
        # Elapsed time includes the CPU gap before submitting the copy.
        main = commands[n]
        samples[n] = ((end - start) * period / 1e6,
                      (end * period - main["start"] * main["period_ns"]) / 1e6)
    return samples


def physical_display(log, backend, frame_count):
    if "[WorldGI.Displayed]" not in log:
        raise ValueError("physical display unmeasured")
    native = native_display_times(log) if backend == "vulkan" else None
    reports = []
    for line in re.findall(r"\[WorldGI.Displayed\] .*", log):
        d = dict(re.findall(r"(\w+)=(\d+)", line))
        n = int(d["id"])
        if not WINDOW.start - 1 <= n < WINDOW.stop:
            continue
        if backend == "metal":
            if not 0 < int(d["submit_ns"]) <= int(d["actual_ns"]):
                raise ValueError(f"display before submission at {n}")
        elif not n <= int(d["queried_id"]) <= frame_count:
            raise ValueError(f"invalid display query at {n}")
        verify_drawable(native, n, int(d["actual_ns"]))
        reports.append(line)
    reports.extend(line for line in log.splitlines() if "[WorldGI.DisplayTiming]" in line)
    display, intervals = displayed_intervals("\n".join(reports), range(WINDOW.start - 1, WINDOW.stop - 1))
    if not display["valid"]:
        raise ValueError("missing, duplicate or nonmonotonic physical display intervals")
    display["source"] = ("Metal drawable.presentedTime" if backend == "metal"
                         else "VK_GOOGLE_display_timing.actualPresentTime")
    if native is not None:
        display["source"] += " verified against drawable.presentedTime"

    count = streak = longest = 0
    for ms in intervals.values():
        streak = streak + 1 if ms > DISPLAY_BUDGET_MS else 0
        longest = max(longest, streak)
        count += ms > DISPLAY_BUDGET_MS
    display["long_frames"] = dict(threshold_ms=DISPLAY_BUDGET_MS, count=count,
                                  fraction=count / len(intervals), longest_run=longest)

    return display


def encoder_intervals(trace, graph, audit, passes, period, previous):
    # The terminal markers and encoder ranges are read back several frames
    # later. Match the graph that recorded them, not the one doing the read.
    slot = audit["slot"]
    serial, bound = previous.get(slot, (0, 0))
    if (not trace["valid"] or trace["frame"] != audit["frame"] or trace["graph"] != graph["graph"]
            or trace["epoch"] != audit["scene_epoch"] or trace["slot"] != slot or trace["serial"] <= serial):
        raise ValueError(f"invalid GPU encoder source at {audit['frame']}")
    windows, covered, stages, latest = {}, set(), {}, bound
    card_ranges = {}
    for index, name, encoder, stage, start, end in trace["ranges"]:
        recorded = stages.setdefault((index, name, encoder), set())
        if stage in recorded or not bound < start < end or stage not in ("vertex", "fragment", "compute", "blit"):
            raise ValueError(f"invalid GPU encoder range at {audit['frame']}")
        recorded.add(stage)
        if name == "SurfaceCacheCardCapture":
            # The number of card draws changes when the initial atlas fill
            # finishes. Measure busy time per stage, excluding gaps and overlap.
            card_ranges.setdefault(f"encoder.{index}.{name}.busy.{stage}_ms", []).append((start, end))
        else:
            windows[f"encoder.{index}.{name}.{encoder}.{stage}_ms"] = (end - start) * period / 1e6
        latest = max(latest, end)
        covered.add(name)
    if any(name == "SurfaceCacheCardCapture" and encoder and (index, name, encoder - 1) not in stages
           for index, name, encoder in stages):
        raise ValueError(f"missing card encoder at {audit['frame']}")
    if covered != set(passes) or any(s not in ({"vertex", "fragment"}, {"blit"}, {"compute"})
                                    for s in stages.values()):
        raise ValueError(f"incomplete GPU encoder coverage at {audit['frame']}")
    for key, ranges in card_ranges.items():
        ticks = last = 0
        for start, end in sorted(ranges):
            ticks += max(0, end - max(start, last))
            last = max(last, end)
        windows[key] = ticks * period / 1e6
    previous[slot] = (trace["serial"], latest)
    return windows


def check(directory, logic_steps=None, expected_backend=None, *, fixed_submissions=False, offscreen=False):
    if logic_steps is None:
        logic_steps = OFFSCREEN_FRAMES if offscreen else 1560
    log = (directory / "player.log").read_text(errors="replace")
    backend = re.search(r"\[player\] active RHI backend=(\w+)", log)
    if not backend:
        raise ValueError("missing backend")
    if expected_backend and backend.group(1) != expected_backend:
        raise ValueError(f"expected {expected_backend}, got {backend.group(1)}")
    if "activity=suspended" in log:
        raise ValueError("Player suspended during A/A")
    reject_capture(directory, log)
    if offscreen:
        if fixed_submissions or not expected_backend or logic_steps != OFFSCREEN_FRAMES:
            raise ValueError("offscreen requires an explicit backend and 724 fixed steps")
        if f"[player] dryrun complete: {OFFSCREEN_FRAMES} frames" not in log:
            raise ValueError("missing offscreen dryrun completion")
        window_tags = ("[Player.Window]", "[Player.InputFocus]", "[Player.InputPoll]", "[Player.InputLogic]",
                       "[Player.SurfaceGPU]", "[Player.PresentQPC]", "[Player.NativeTiming]", "[Player.NativeDisplay]",
                       "[PlayerVulkanSurface]", "[PlayerD3D12Surface]", "[BlitRenderTargetToSurface]", "[WorldGI.Display")
        if any(tag in log for tag in window_tags):
            raise ValueError("window, input or presentation in offscreen run")

    stages, audits, graphs, commands = {}, {}, {}, {}
    encoders, encoder_slots, encoder_ms = {}, {}, {}
    pending_a, pending_g = [], []
    identity = None
    startup = {}
    for line in log.splitlines():
        if "[RG_ENCODERS]" in line:
            trace = payload(line, "[RG_ENCODERS]")
            seq = trace["sequence"]
            if seq in encoders or backend.group(1) != "metal":
                raise ValueError(f"unexpected GPU encoder trace {seq}")
            encoders[seq] = trace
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
            if row["kind"].startswith("startup_"):
                startup[row["kind"]] = int(row["ns"])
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
        # Upload bursts can fill the CPU trace before the steady-state window.
        if a["overflow"]:
            raise ValueError(f"CPU timing records overflow at frame {n}")
        stages[n], audits[n], graphs[n] = row, a, g
        pending_a, pending_g = [], []

    with (directory / "clock.csv").open(newline="") as f:
        clock = list(csv.DictReader(f))
    if len(clock) != len(stages) or len(stages) < 720:
        raise ValueError("incomplete clock or Player frames")
    # Older logs record position only. New CI jobs request an explicit
    # backend and require orientation on every frame as well.
    blit = "-1" if offscreen else "1"
    cameras = re.findall(r"\[Player.InputFrame\] render_frame=(\d+) logic_step=(\d+) "
                         rf"(camera=\d+ x=\S+ y=\S+ z=\S+) render_ok=1 blit_ok={blit}"
                         r"(?: (rx=\S+ ry=\S+ rz=\S+))?\s*$", log, re.MULTILINE)
    if len(cameras) != len(clock) or log.count("[Player.InputFrame]") != len(clock) or "[Player.InputEdge]" in log:
        raise ValueError("incomplete camera trace or input in static run")
    position, rotation = cameras[0][2:]
    if expected_backend and not rotation:
        raise ValueError("missing camera rotation")
    pose = (position + " " + rotation).strip()
    if not all(math.isfinite(float(v.split("=")[1])) for v in pose.split()[1:]):
        raise ValueError("invalid camera pose")
    step = start = cpu_end = 0
    for n, c in enumerate(clock, 1):
        if n not in stages:
            raise ValueError(f"missing frame {n}")
        row = stages[n]
        frame, committed, eye, angles = cameras[n - 1]
        if (frame != c["render_frame"] or committed != c["last_step"]
                or eye != position or angles != rotation):
            raise ValueError(f"camera moved or clock mismatch at {n}")
        count = int(c["step_count"])
        if offscreen and (row["steps"] != "1" or row["scheduled"] != "1" or row["poll_gen"] != "0"
                          or row["first_tick_gen"] != row["gen"] or eye.split()[0] != "camera=" + row["camera"]
                          or row["render_ok"] != "1" or row["blit_ok"] != blit or int(row["present_call_ns"])):
            raise ValueError(f"invalid offscreen simulation, camera or render at {n}")
        t = int(row["start_ns"])
        end = int(row["ns"])
        # Player.Stage splits one steady-clock interval at three boundaries.
        # clock.csv measures start to start, including time outside those stages.
        durations = [int(row[k + "_ns"]) for k in FRAME_STAGES]
        if (min(durations) < 0 or sum(durations) != end - t or end <= t
                or t < cpu_end or (n > 1 and int(c["elapsed_ns"]) != t - start)):
            raise ValueError(f"inconsistent CPU intervals at frame {n}")
        if (int(c["render_frame"]) != n or count < 0 or int(c["last_step"]) != step + count
                or int(c["first_step"]) != (step + 1 if count else 0)
                or int(row["step"]) != step + count
                or c["render_ok"] != row["render_ok"] or c["blit_ok"] != row["blit_ok"]):
            raise ValueError(f"invalid clock at {n}")
        step, start, cpu_end = step + count, t, end
        if (offscreen or n in WINDOW) and int(c["dropped_steps"]):
            raise ValueError(f"dropped simulation steps at {n}")
    if step != logic_steps:
        raise ValueError(f"expected {logic_steps} steps, got {step}")
    load, prepare, ready = (startup["startup_" + k] for k in ("load", "prepare", "ready"))
    if not 0 < load <= prepare <= ready <= int(stages[1]["start_ns"]):
        raise ValueError("invalid startup timing")

    # Sequence IDs are graph-local. Resolve them to their original recording
    # frame, including results returned after the measured window.
    slots, spans, main_spans, passes = {}, {}, {}, {}
    no_dispatch = None
    recorded = resolved = last_lo = last_hi = previous_end = 0
    for n, g in graphs.items():
        seq = int(g["recording_sequence"])
        if seq <= recorded:
            raise ValueError(f"invalid or duplicate recording sequence at {n}")
        recorded = seq
        slot = audits[n]["slot"]
        if offscreen and slot != (n - 1) % 3:
            raise ValueError(f"unexpected offscreen timestamp slot at {n}")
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
        source = previous[1]
        spans[source] = (hi - lo) * period / 1e6
        if source in WINDOW:
            if source not in commands:
                raise ValueError(f"missing main GPU command at {source}")
            passes[source] = g["pass_ms"]
            # This fixture is stationary after warm-up. An idle compute pass
            # has no duration sample and must remain idle across the window.
            idle = sorted(g.get("no_dispatch", []))
            if (not PANEL_PASSES.issubset(passes[source]) or
                    not CONDITIONAL_PASSES.issubset(set(passes[source]).union(idle))):
                raise ValueError(f"missing panel GPU stage at {source}")
            if set(idle).intersection(passes[source]) or (no_dispatch is not None and idle != no_dispatch):
                raise ValueError(f"inconsistent static dispatch at {source}")
            no_dispatch = idle
            if encoders:
                if seq not in encoders:
                    raise ValueError(f"missing GPU encoder trace at {source}")
                encoder_ms[source] = encoder_intervals(encoders[seq], graphs[source], audits[source],
                                                       passes[source], period, encoder_slots)
            command = commands[source]
            main_spans[source] = command_ms(command, backend.group(1), g, previous_end)
            previous_end = command["end"]

    if fixed_submissions or offscreen:
        if any(int(row["step_count"]) != 1 for row in clock) or "[player] dryrun complete:" not in log:
            raise ValueError("expected a deterministic fixed-step replay")
        display = None
    else:
        display = physical_display(log, backend.group(1), len(clock))

    surfaces = {}
    if not offscreen and (expected_backend or "[Player.SurfaceGPU]" in log):
        surfaces = surface_intervals(log, commands, WINDOW, backend.group(1))
    values = {}
    for n in WINDOW:
        row, audit = stages[n], audits[n]
        if (row["render_ok"] != "1" or row["blit_ok"] != blit or not audit["frame_complete"]
                or not audit["submit_called"] or not audit["submit_ok"] or n not in spans):
            raise ValueError(f"incomplete frame or RG result at {n}")
        # Each outer CPU stage occurs once in this static fixture. The two
        # DDGI volumes have repeated nested records that must not be added.
        cpu = [r for r in audit["records"] if r["name"] in CPU_STAGES]
        if len(cpu) != len(CPU_STAGES) or {r["name"] for r in cpu} != CPU_STAGES:
            raise ValueError(f"missing or repeated CPU stage at {n}")
        cpu.extend(r for r in audit["records"] if r["name"] in (
            "render.report_graph_timing", "render.record_depth_history", "render.record_color_history"))
        gpu = passes[n]
        if not gpu or any(ms <= 0 for ms in gpu.values()):
            raise ValueError(f"missing or invalid GPU pass at {n}")
        sample = {k + "_ms": int(row[k + "_ns"]) / 1e6 for k in FRAME_STAGES}
        if offscreen:
            del sample["present_call_ms"]
        sample.update(render_cpu_ms=float(audit["run_ms"]), rg_span_ms=spans[n], main_command_gpu_ms=main_spans[n])
        if surfaces:
            sample["surface_gpu_ms"], sample["main_to_surface_elapsed_ms"] = surfaces[n]
        for r in cpu:
            key = "wait_ms" if r["name"] == "render.wait_completion" else f"cpu.{r['name']}_ms"
            sample[key] = float(r["ms"])
        sample.update({f"gpu.{name}_ms": ms for name, ms in gpu.items()})
        if encoders:
            sample.update(encoder_ms[n])
        if any(not math.isfinite(v) or v < 0 for v in sample.values()):
            raise ValueError(f"invalid duration at {n}")
        if values and values.keys() != sample.keys():
            raise ValueError(f"incomplete static pass coverage at {n}")
        for k, v in sample.items():
            values.setdefault(k, []).append(v)
    # Metal mixes render-encoder boundaries with stand-alone blit markers.
    # A pair of blit starts can fall entirely outside the intervening draw.
    # Keep validating the raw samples, but never grade these as pass costs.
    metal = backend.group(1) == "metal"
    metrics, windows = {}, {}
    for key, samples in values.items():
        target = windows if metal and key.startswith("gpu.") else metrics
        target[key] = distribution(samples)
    return dict(valid=True, directory=str(directory), backend=backend.group(1), scene=identity[1],
                first_frame_ns=int(stages[1]["start_ns"]), last_frame_end_ns=cpu_end,
                startup=dict(dropped_steps=sum(int(c["dropped_steps"]) for c in clock[:WINDOW.start-1]),
                             load_to_prepare_ms=(prepare-load)/1e6, prepare_to_ready_ms=(ready-prepare)/1e6),
                camera=pose, camera_rotation_recorded=bool(rotation),
                no_dispatch=no_dispatch,
                metrics=metrics, diagnostic_pass_windows_ms=windows,
                pass_timing_source="mixed_metal_markers" if metal else "command_timestamps",
                encoder_stages_measured=bool(encoders),
                physical_display=display, whole_frame_gpu_ms=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rounds", type=Path, nargs=2)
    parser.add_argument("--logic-steps", type=int)
    parser.add_argument("--backend", choices=("metal", "vulkan", "d3d12"), help="Require the actual backend and full pose")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fixed-submissions", action="store_true",
                       help="Profile deterministic windowed --dryrun CPU/GPU submissions only. No display claim.")
    modes.add_argument("--offscreen", action="store_true",
                       help="Require --offscreen --fixed --dryrun 724. No surface or display measurements.")
    args = parser.parse_args()
    real_time = not (args.fixed_submissions or args.offscreen)
    if not real_time and not args.backend:
        parser.error("--fixed-submissions and --offscreen require --backend")
    if args.offscreen and args.logic_steps not in (None, OFFSCREEN_FRAMES):
        parser.error("--offscreen requires 724 steps")
    results = []
    for directory in args.rounds:
        try:
            results.append(check(directory, args.logic_steps, args.backend,
                                 fixed_submissions=args.fixed_submissions, offscreen=args.offscreen))
        except (ValueError, KeyError, OSError, TypeError, OverflowError) as e:
            results.append(dict(directory=str(directory), valid=False, error=str(e)))
    # The host runs the two processes serially. Copying a run to a second
    # directory must not qualify as an independent zero-noise measurement.
    overlap = (all(r["valid"] for r in results) and
               max(r["first_frame_ns"] for r in results) < min(r["last_frame_end_ns"] for r in results))
    valid = (all(r["valid"] for r in results) and not overlap
             and all(results[0][key] == results[1][key] for key in ("backend", "scene", "camera", "no_dispatch"))
             and results[0]["metrics"].keys() == results[1]["metrics"].keys()
             and results[0]["diagnostic_pass_windows_ms"].keys() == results[1]["diagnostic_pass_windows_ms"].keys())
    noise = {}
    if valid:
        a, b = results
        noise = {k: abs(v["p95"] - b["metrics"][k]["p95"]) for k, v in a["metrics"].items()}
        if real_time:
            noise["physical_display_ms"] = abs(a["physical_display"]["interval_ms"]["p95"] -
                                                b["physical_display"]["interval_ms"]["p95"])
    print(json.dumps(dict(valid=valid, rounds=results, p95_absolute_noise_ms=noise,
                          pass_p95_eligible=valid and results[0]["pass_timing_source"] == "command_timestamps",
                          encoder_p95_eligible=valid and results[0]["encoder_stages_measured"],
                          error="overlapping A/A recording intervals" if overlap else None,
                          measurement=("offscreen_fixed_steps" if args.offscreen else
                                       "fixed_step_submissions" if args.fixed_submissions else "real_time_display"),
                          physical_display_verified=valid and real_time,
                          scope=("No surface, presentation or whole-frame GPU timing. " if args.offscreen else
                                 "Main GPU command excludes surface blit. Main-to-surface elapsed includes gaps. ") +
                                "GPU passes can overlap. "
                                "Metal marker windows are diagnostic only and cannot establish a pass P95 baseline. "
                                "Compare encoder stages separately. Vertex-to-fragment spans include unrelated work. "
                                "CPU stages nest, including wait in finish_submission. Do not sum durations."),
                     indent=2, allow_nan=False))
    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main())

"""P8A optional single-window Vulkan Sponza probe. No render policy changes.

python3 -B Testing/DynamicGI/sponza_shadow.py OUT --binary VK_SPONZA --assets ASSETS
Recheck the same log with OUT --verify-only. Optionally add --p7-csv CSV --unit UNIT.
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from sponza_routes import bench, dense_lights, native, primary_local_heap, settings

START, DENSE, RETURN, END = 120, 144, 240, 280
PASSES = {"FrameCommandBuffer": "gpu_ms", "DeferredLighting": "direct_ms",
          "WorldBounceReference": "bounce_ms"}


def capture(a):
    a.binary = a.binary.resolve(strict=True)
    a.shader_root = a.binary.parent
    a.assets = a.assets.resolve(strict=True)
    root = a.output
    root.mkdir(parents=True, exist_ok=False)
    lamps = root / "courtyard.txt"
    lamps.write_text(dense_lights())
    manifest = dict(base=native.git("rev-parse", "HEAD"), model_sha256=bench.digest(a.assets/"Sponza.model"),
                    courtyard_sha256=bench.digest(lamps))
    opts = SimpleNamespace(output=root/"timing", p1_case=True, p1_sun_legacy=False, p1_timeout=180,
                           frames=END+3, mode="256", profile="passes", present_timing=True,
                           moving_camera=True, memory_budget=True, workload_audit=True,
                           shadow_motion_lights=None, shadow_motion_door=None)
    with tempfile.TemporaryDirectory(dir=root, prefix="sdf-") as tmp:
        cache = Path(tmp) / "sponza.sdf.cache"
        native.prepare_v5_assets(a.assets, cache, manifest)
        config = settings(a, "sun", cache, lamps)
        config.update(PRIMAL_P8_SHADOW="1", PRIMAL_VK_SUN_SCREEN_CACHE="0",
                      PRIMAL_TEST_STEP_LIGHT_FILE=str(lamps), PRIMAL_TEST_STEP_FRAME=str(DENSE+1),
                      PRIMAL_TEST_STEP_RETURN_FRAME=str(RETURN+1), SPONZA_MAX_FRAMES=str(END+3))
        manifest["prelaunch_gpu_pct"] = bench.wait_for_idle_window(120, 35, consecutive=3)
        native.write_json(root/"manifest.json", manifest)
        bench.capture_window(opts, config, a.assets, a.shader_root, a.binary, list(PASSES))


def verify(root):
    run = json.loads((root/"run.json").read_text())
    log = (root/"render.log").read_text(errors="replace")
    scene = native.scene_observation(log, "vulkan")
    if (run["returncode"] or run["hardware_window"]["overlapping_engine_processes"] or
            scene["meshes"] != 393 or scene["proxies"] != 393 or "[WorldLightAudit] hardware=1" not in log or
            "order=one cache_capacity=0" not in log or "[WorldLightSampling] deferred" in log or
            "[OfflineSDFMerger] Loaded cache:" not in log or "IBL wired to pipeline" not in log):
        raise ValueError("workload, hardware, isolation or policy changed")
    lines = log.splitlines()
    metrics = bench.read_measurements(lines, END+3, list(PASSES), strict=True)
    if not metrics["valid_frame_window"] or f"clean exit at frame {END+3}" not in log:
        raise ValueError("incomplete frame, query or submission window")

    def receipts(tag):
        return [dict(re.findall(r"(\w+)=([^ ]+)", line)) for line in lines if tag in line]

    frames, rows = receipts("[FRAME_TIMING]"), receipts("[P8Shadow]")
    for group in (frames, rows):
        if [int(r["frame"]) for r in group] != list(range(END+3)):
            raise ValueError("missing or duplicate host frame")
    timings = {(int(r["source_frame"]), r["pass"]): r for r in receipts("[VK_PASS_TIMESTAMP_AUDIT]")
               if r.get("pass") in PASSES and r.get("occurrence") == "0" and r.get("status") == "accepted"}
    budgets = {(int(f)-1, h): (float(u), float(b)) for h, u, b, f in re.findall(
        r"periodic membudget heap=(\d+) used=([\d.]+)MB budget=([\d.]+)MB \(device-local\) frame=(\d+)", log)}
    primary = primary_local_heap(log, (h for _, h in budgets))
    window = collections.deque(maxlen=16)
    candidate = False
    changes = []
    heavy = []
    for f in range(START, END+3):
        frame, row = frames[f], rows[f]
        dense = DENSE <= f < RETURN
        if ((sys.platform == "darwin" and frame.get("window_visible") != "1") or
                frame["submitted"] != "1" or frame["wl_packed"] != ("129" if dense else "1") or
                frame["wl_path"] != ("wlg1" if dense else "small") or
                (dense and (int(frame["wl_overflow"]) < 256 or frame["wl_capacity"] != "32" or
                            frame["wl_projected"] != "0" or row["compatible"] != "true")) or
                frame["wl_near_updates"] != "220" or frame["wl_far_updates"] != "0" or
                row["points"] != ("128" if dense else "0") or row["history"] != "false" or
                row["sampled"] != "false" or row["bounce"] != "keep" or row["gi_owner"] != "fixed" or
                float(row["scale"]) != .25):
            raise ValueError(f"unexpected effective workload or visibility at F{f}")
        age = int(row["age"])
        sample = budgets.get((f-age, primary))
        if (age >= 30 or not sample or row.get("heap", primary) != primary or
                any(abs(int(row[k])/2**20 - mb) > .051 for k, mb in zip(("used", "budget"), sample))):
            raise ValueError(f"unmatched local heap sample at F{f}")
        source = f-3
        if source >= START:
            for name, field in PASSES.items():
                receipt = timings[source, name]
                if (int(row["source"]) != source or int(receipt["read_frame"]) != f or
                        not math.isclose(float(row[field]), float(receipt["elapsed_ns"])/1e6, rel_tol=6e-6)):
                    raise ValueError(f"unmatched {name} at F{f}")
        previous = candidate
        if dense and source >= DENSE:
            gpu = float(timings[source, "FrameCommandBuffer"]["elapsed_ns"])/1e6
            direct = float(timings[source, "DeferredLighting"]["elapsed_ns"])/1e6
            if float(frames[source]["render_cpu_ms"]) >= gpu:
                window.clear()
                candidate = False
            else:
                window.append(gpu > 33.4 and direct >= 16.7)
                heavy.append(window[-1])
                if len(window) == 16:
                    candidate = sum(window) > 4 if candidate else sum(window) >= 12
        else:
            window.clear()
            candidate = False
        if candidate != previous:
            changes.append([f, candidate])
        if (row["advice"] != ("evaluate_temporal" if candidate else "hold") or
                int(row["votes"]) != sum(window) or int(row["samples"]) != len(window)):
            raise ValueError(f"disagreement at F{f}")
    observed = rows[START+3:END+3]
    cost = {k: bench.distribution([int(r[k]) for r in observed]) for k in ("decision_ns", "total_ns")}
    if not changes or cost["total_ns"]["p95"] > 50000:
        raise ValueError(f"missing positive signal or excessive decision cost: {changes} {cost}")
    phases = {}
    for name, first, stop in (("sun", START, DENSE), ("dense", DENSE, RETURN), ("return", RETURN, END)):
        phases[name] = {field: bench.distribution([float(timings[f, key]["elapsed_ns"])/1e6
                                                   for f in range(first, stop)])
                        for key, field in PASSES.items()}
    return dict(scene=scene, samples=len(observed), advice_changes=changes, expensive_votes=sum(heavy),
                source_phases=phases,
                dense_pairs=len(heavy), costs=cost, reasons=collections.Counter(r["reason"] for r in observed),
                peak_heap_mib=max(int(r["used"]) for r in observed)/2**20,
                budget_mib=min(int(r["budget"]) for r in observed)/2**20)


def pool_replay(path, unit):
    """Hold device headroom constant. Only the P7 limit is from the original run."""
    curves = collections.defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["mode"] == "shadow":
                limits = curves[row["curve"]]
                if int(row["frame"]) != len(limits):
                    raise ValueError("unordered pool limits")
                limits.append(int(row["proposal"]))
    if len(curves) != 6 or any(len(v) != 600 for v in curves.values()):
        raise ValueError("incomplete P7 shadow receipt")
    report = {}
    for name, limits in curves.items():
        lines = subprocess.check_output([str(unit), "--pool-limits"], text=True,
                                        input="\n".join(map(str, limits))).splitlines()
        changes = []
        active = False
        for f, (limit, line) in enumerate(zip(limits, lines, strict=True)):
            flag, reason = line.split()
            expected = f >= 18 and min(limits[f-18:f+1]) == 4
            if bool(int(flag)) != expected or (limit < 4 and reason != "pool_restricted"):
                raise ValueError(f"pool conflict on {name} F{f}")
            if expected != active:
                changes.append([f, expected])
                active = expected
        report[name] = dict(restricted=sum(v < 4 for v in limits), advice_changes=changes)
    return dict(csv_sha256=bench.digest(path), unit_sha256=bench.digest(unit), curves=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--assets", type=Path, default=bench.ROOT/"EngineTest/assets")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--unit", type=Path)
    parser.add_argument("--p7-csv", type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.verify_only:
        if not args.binary:
            parser.error("--binary required for capture")
        capture(args)
    result = verify(args.output/"timing")
    if args.p7_csv:
        if not args.unit:
            parser.error("--unit required for pool replay")
        result["pool"] = pool_replay(args.p7_csv, args.unit.resolve())
    native.write_json(args.output/"shadow.json", result)
    print(json.dumps(result, indent=2))

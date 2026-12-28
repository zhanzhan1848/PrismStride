#!/usr/bin/env python3
"""Cross-platform (Linux / macOS / Windows) headless C++ CPU & peak-RSS performance tracker.

Runs core headless engine benchmarks / stress unit tests, records median wall time (ms)
and peak working set / RSS (MB), writes JSON + GitHub Step Summary Markdown table, and
optionally enforces a regression threshold against a baseline JSON.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import statistics
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_BASELINE = os.path.join(ROOT, "scripts", "baselines", "cpp_perf_baseline.json")

DEFAULT_TARGETS = [
    "HashBenchmark",
    "UnitWorldLightGrid",
    "TestNaniteStreamingManager",
    "TestParticles",
    "UnitTestAnimationRuntime",
    "UnitTestUiRuntime",
    "UnitVTStreamingQueue",
    "StandaloneRHI_MultiThreadedCommandGenerator_Test",
    "StandaloneRHI_Allocator_Test",
]


def find_binary(build_dir: str, name: str) -> str | None:
    is_win = platform.system() == "Windows"
    exe_name = f"{name}.exe" if is_win else name
    candidates = [
        os.path.join(build_dir, "Tests", "UnitTests", exe_name),
        os.path.join(build_dir, "Tests", "UnitTests", "Release", exe_name),
        os.path.join(build_dir, "Tests", "UnitTests", "RelWithDebInfo", exe_name),
        os.path.join(build_dir, "bin", "Release", exe_name),
        os.path.join(build_dir, "bin", "RelWithDebInfo", exe_name),
        os.path.join(build_dir, "bin", "Debug", exe_name),
        os.path.join(build_dir, "artifacts", "Release", exe_name),
        os.path.join(build_dir, "artifacts", "RelWithDebInfo", exe_name),
        os.path.join(build_dir, "artifacts", "Debug", exe_name),
        os.path.join(build_dir, "EngineTest", "UnitTests", exe_name),
        os.path.join(build_dir, "EngineTest", "UnitTests", "Release", exe_name),
        os.path.join(build_dir, "EngineTest", "UnitTests", "RelWithDebInfo", exe_name),
    ]
    for c in candidates:
        if os.path.isfile(c) and (is_win or os.access(c, os.X_OK)):
            return os.path.abspath(c)
    # Fallback recursive search inside build_dir (skips CMakeFiles)
    for dirpath, dirnames, filenames in os.walk(build_dir):
        dirnames[:] = [d for d in dirnames if d != "CMakeFiles"]
        if exe_name in filenames:
            full = os.path.join(dirpath, exe_name)
            if is_win or os.access(full, os.X_OK):
                return os.path.abspath(full)
    return None


def _win_peak_rss_mb(proc_handle: int) -> float:
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
        if psapi.GetProcessMemoryInfo(ctypes.c_void_p(proc_handle), ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def run_once(exe: str, timeout: int) -> tuple[int, float, float]:
    """Returns (returncode, wall_ms, peak_rss_mb)."""
    sys_name = platform.system()
    t0 = time.perf_counter()

    if sys_name == "Windows":
        p = subprocess.Popen([exe], cwd=os.path.dirname(exe), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            return -999, (time.perf_counter() - t0) * 1000.0, 0.0
        wall_ms = (time.perf_counter() - t0) * 1000.0
        peak_mb = _win_peak_rss_mb(int(p._handle))  # type: ignore[attr-defined]
        return p.returncode, wall_ms, peak_mb

    if sys_name == "Darwin":
        cmd = ["/usr/bin/time", "-l", exe]
    elif os.path.isfile("/usr/bin/time"):
        cmd = ["/usr/bin/time", "-v", exe]
    else:
        cmd = [exe]
    p = subprocess.run(cmd, cwd=os.path.dirname(exe), capture_output=True, text=True, timeout=timeout)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    peak_mb = 0.0
    for line in p.stderr.splitlines():
        if "maximum resident set size" in line.lower():
            nums = [tok for tok in line.replace(":", " ").split() if tok.isdigit()]
            if nums:
                val = int(nums[0])
                peak_mb = val / (1024.0 * 1024.0) if sys_name == "Darwin" else val / 1024.0
                break
    return p.returncode, wall_ms, peak_mb


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-platform headless C++ CPU & memory performance tracker")
    ap.add_argument("--build-dir", required=True, help="CMake build directory (Release or RelWithDebInfo)")
    ap.add_argument("--runs", type=int, default=3, help="Iterations per target (takes median)")
    ap.add_argument("--timeout", type=int, default=60, help="Per-run timeout in seconds")
    ap.add_argument("--out-json", default=None, help="Write JSON results to this path")
    ap.add_argument("--baseline", default=DEFAULT_BASELINE, help="Optional baseline JSON for delta comparison")
    ap.add_argument("--warn-pct", type=float, default=20.0, help="Warn if slower than baseline by this percent")
    ap.add_argument("--fail-pct", type=float, default=50.0, help="Fail (with --enforce) if slower by this percent")
    ap.add_argument("--enforce", action="store_true", help="Exit non-zero if any target exceeds --fail-pct")
    ap.add_argument("--update-baseline", action="store_true", help="Write measured results into baseline JSON")
    ap.add_argument("--label", default=None, help="Optional platform/runner label for Step Summary heading")
    ap.add_argument("targets", nargs="*", help="Override target list")
    args = ap.parse_args()

    targets = args.targets or DEFAULT_TARGETS
    cur_platform = f"{platform.system()}-{platform.machine()}"
    baseline_map: dict[str, dict] = {}
    baseline_platform = None
    if os.path.isfile(args.baseline):
        with open(args.baseline, encoding="utf-8") as fh:
            bdata = json.load(fh)
        baseline_platform = bdata.get("platform")
        # Only compute percentage deltas when baseline matches the same OS/arch
        if baseline_platform == cur_platform:
            for item in bdata.get("targets", []):
                baseline_map[item["name"]] = item

    rows = []
    any_crash = False
    any_fail_regression = False

    for name in targets:
        exe = find_binary(args.build_dir, name)
        if not exe:
            print(f"[perf] SKIP {name}: binary not found under {args.build_dir}")
            continue
        times = []
        rss_vals = []
        rc = 0
        for _ in range(max(1, args.runs)):
            rc, wms, rmb = run_once(exe, args.timeout)
            if rc != 0:
                any_crash = True
                break
            times.append(wms)
            rss_vals.append(rmb)
        if rc != 0:
            print(f"[perf] FAIL {name}: exit code {rc}")
            rows.append({"name": name, "status": f"CRASH({rc})", "median_ms": -1.0, "peak_rss_mb": -1.0})
            continue
        med_ms = round(statistics.median(times), 2)
        max_rss = round(max(rss_vals), 2) if rss_vals else 0.0
        status = "OK"
        delta_pct = None
        if name in baseline_map and baseline_map[name].get("median_ms", 0) > 5.0:
            base_ms = baseline_map[name]["median_ms"]
            delta_pct = round(((med_ms - base_ms) / base_ms) * 100.0, 1)
            if delta_pct >= args.fail_pct:
                status = f"REGRESS(+{delta_pct}%)"
                any_fail_regression = True
            elif delta_pct >= args.warn_pct:
                status = f"WARN(+{delta_pct}%)"
        print(f"[perf] {status:16s} {name:46s} median={med_ms:8.2f} ms  peak_rss={max_rss:6.2f} MB")
        rows.append({
            "name": name,
            "status": status,
            "median_ms": med_ms,
            "peak_rss_mb": max_rss,
            "delta_pct": delta_pct,
            "runs": args.runs,
        })

    payload = {
        "schema_version": 1,
        "platform": cur_platform,
        "build_dir": args.build_dir,
        "targets": rows,
    }

    if args.update_baseline and not any_crash:
        os.makedirs(os.path.dirname(args.baseline), exist_ok=True)
        with open(args.baseline, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        print(f"[perf] Updated baseline: {args.baseline}")

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        heading = f"## C++ Headless Performance & Peak RSS ({args.label or cur_platform})"
        md = [
            heading,
            "",
            f"- Platform: `{cur_platform}` | Runs/target: `{args.runs}`",
            "",
            "| Target | Median Wall (ms) | Peak RSS (MB) | Delta vs Baseline | Status |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
        for r in rows:
            dp = "n/a" if r.get("delta_pct") is None else f"{r['delta_pct']:+.1f}%"
            md.append(f"| `{r['name']}` | {r['median_ms']:.2f} | {r['peak_rss_mb']:.2f} | {dp} | {r['status']} |")
        md.append("")
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("\n".join(md) + "\n")

    if any_crash:
        return 1
    if args.enforce and any_fail_regression:
        print("[perf] ERROR: One or more targets exceeded --fail-pct regression threshold.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Opt-in moving-camera comparisons in the real V5 Vulkan Sponza host.

Each case launches a fresh process. These are integration observations, not
the two-round static/moving adoption test. See bench_bounce for timing fields.

Example from the integration checkout (macOS, Vulkan Release, one visible window):
  python3 -B Testing/DynamicGI/sponza_routes.py OUT --binary VK_SPONZA \
      --assets ASSET_DIR --shader-root SHADER_ROOT --cases sun both exact temporal
Use a new output path and --readback-only for separate linear ROI and RGB8 captures.
"""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import bench_bounce as bench

sys.path.insert(0, str(bench.ROOT))
from Tools.RenderBaseline import run_p1_native as native

# Keep the dense load separate. WLG1 carries the proposal data, and sampling
# cannot run through the single-sun screen-cache shader or WLG2.
CASES = {
    "sun": {},
    "sc": {"PRIMAL_P1_SC": "1"},
    "nanite": {"PRIMAL_P1_NANITE": "1"},
    "both": {"PRIMAL_P1_SC": "1", "PRIMAL_P1_NANITE": "1"},
    "ubo": {"PRIMAL_P2_DYNAMIC_UBO": "1"},
    "two": {"PRIMAL_WORLD_BOUNCE_DEPTH": "2"},
    "batch": {"PRIMAL_P2_GEOMETRY_BATCH": "1"},
    "exact": {},
    "temporal": {"PRIMAL_VK_LIGHT_SAMPLING": "temporal"},
}


def dense_lights():
    """Add 128 overlapping fixed point lights along the courtyard in metres."""
    rows = [native.V5_SUN.read_text().rstrip()]
    for i in range(128):
        x = -12 + 1.6 * (i % 16)
        y = 2.5 + 1.5 * ((i // 16) % 2)
        z = -4.2 + 1.2 * (i // 16)
        rgb = ("1 0.72 0.48", "0.46 0.68 1")[i % 2]
        rows.append(f"{8000+i} 1 {x:.2f} {y:.2f} {z:.2f} 0 0 1 {rgb} 2 18 1 0 0")
    return "\n".join(rows) + "\n"


def settings(a, case, cache, lamps):
    dense = case in ("exact", "temporal")
    config = dict(native.V5_VULKAN, RHI_TEST_PLATFORM="vulkan", PRIMAL_P1_TIMING="1",
                  PRIMAL_P4_LIGHT_TIMING="1", PRIMAL_P4_KEEP_VISIBLE="1",
                  PRIMAL_TEST_ASSET_DIR=str(a.assets), PRIMAL_TEST_MODEL="Sponza.model",
                  PRIMAL_SHADER_ROOT=str(a.shader_root), PRIMAL_SDF_CACHE_PATH=str(cache),
                  PRIMAL_TEST_LIGHT_FILE=str(lamps if dense else native.V5_SUN),
                  PRIMAL_FIXED_DT="0.016", SPGI_CAM_LOCK="1", SPONZA_CAM_SCRIPT="1",
                  SPONZA_MAX_FRAMES="723", PRIMAL_P1_SC="0", PRIMAL_P1_NANITE="0")
    if dense:
        config.update(PRIMAL_VK_SUN_SCREEN_CACHE="0", PRIMAL_VK_LIGHT_GRID="1",
                      PRIMAL_VK_LIGHT_CELL_CAPACITY="32", PRIMAL_VK_LIGHT_SEED="17")
    config.update(CASES[case])
    return config


def capture(a, case, out, config):
    # Use the existing strict timing decoder, process isolation and timeout.
    opts = SimpleNamespace(output=out, p1_case=True, p1_sun_legacy=False, p1_timeout=1200 if case == "two" else 300,
                           frames=723, mode="256", profile="passes", present_timing=True,
                           moving_camera=True, memory_budget=True, workload_audit=True,
                           shadow_motion_lights=None, shadow_motion_door=None)
    load = bench.wait_for_idle_window(120, a.idle_max, consecutive=3)
    print(case, "pre-launch GPU %", load, flush=True)
    return bench.capture_window(opts, config, a.assets, a.shader_root, a.binary,
                                ["FrameCommandBuffer", "WorldBounceReference"])


def primary_local_heap(log, indices):
    """Old single-heap captures predate the explicit physical heap ID."""
    match = re.search(r"init primary_local_heap=(\d+)", log)
    if match:
        return match[1]
    unique = {str(i) for i in indices}
    return next(iter(unique)) if len(unique) == 1 else None


def peak_local_mib(log, metrics):
    samples = metrics["device_local_heap_observations"]
    if not isinstance(samples, dict):
        return None
    heaps = {str(i): v for i, v in samples.items()}
    selected = heaps.get(primary_local_heap(log, heaps))
    return selected["max_used"]["used_mib"] if selected else None


def summarize(case, run, m, log):
    """Use observed submits, not the requested flags, to qualify a window."""
    scene = native.scene_observation(log, "vulkan")
    env = run["environment"]
    if (scene["meshes"] != 393 or scene["proxies"] != 393 or
            "[WorldLightAudit] hardware=1" not in log or "[P1] validation=0 timing=1" not in log or
            "IBL wired to pipeline" not in log or
            f"[OfflineSDFMerger] Loaded cache: {env['PRIMAL_SDF_CACHE_PATH']}" not in log):
        raise ValueError(f"{case}: missing native Sponza workload")
    if (run["returncode"] != 0 or run["hardware_window"]["overlapping_engine_processes"] or not m["valid_frame_window"]
            or m["expected"] != 600 or m["near_far_updates"] != {"(220, 0)": 600}):
        raise ValueError(f"{case}: incomplete or interfered timing window")
    sc, nanite = env["PRIMAL_P1_SC"], env["PRIMAL_P1_NANITE"]
    receipts = re.findall(r"\[P1\] sc_requested=(\d) sc_effective=(\d) nanite_requested=(\d) nanite_effective=(\d)", log)
    if receipts != [(sc, sc, nanite, nanite)] * 2:
        raise ValueError(f"{case}: P1 policy did not take effect")
    for name, marker in (("batch", "[P2GeometryBatch] status=published reason=batch meshes=393 batched=393 fallback=0 submits=1 "),
                         ("ubo", "[P2DynamicUbo] status=adopted reason=stage3 "),
                         ("two", "order=one+two cache_capacity=0"),
                         ("temporal", "[WorldLightSampling] deferred samples=8 seed=17 proposal=temporal")):
        if (case == name) != (marker in log):
            raise ValueError(f"{case}: unexpected {name} activation")
    dense = case in ("exact", "temporal")
    frames = [dict(re.findall(r"(\w+)=([^ ]+)", line)) for line in log.splitlines() if "[FRAME_TIMING]" in line]
    measured = [f for f in frames if 120 <= int(f["frame"]) < 720]
    if len(measured) != 600 or any(
            f["wl_packed"] != ("129" if dense else "1") or f["submitted"] != "1"
            or (dense and f["wl_path"] != "wlg1") for f in measured):
        raise ValueError(f"{case}: missing lights or submission")
    if sys.platform == "darwin" and any(f.get("window_visible") != "1" for f in measured):
        raise ValueError(f"{case}: window occluded")
    display = m["physical_display"]
    return dict(case=case, scene=scene, cpu_p95_ms=m["host_ms"]["render_cpu_ms"]["p95"],
                gpu_p95_ms=m["gpu_ms"]["FrameCommandBuffer"]["p95"],
                direct_p95_ms=m["gpu_ms"]["DeferredLighting"]["p95"],
                bounce_p95_ms=m["gpu_ms"]["WorldBounceReference"]["p95"],
                displayed_p95_ms=display["interval_ms"]["p95"] if display["valid"] else None,
                peak_sample_mib=peak_local_mib(log, m))


def readback(a, out, config):
    """One early frame for visual inspection, deliberately outside timing."""
    out.mkdir()
    for key in ("PRIMAL_P1_TIMING", "SPONZA_TIMING_ONLY", "PRIMAL_VK_MEM_BUDGET_DIAG",
                "PRIMAL_VK_BOUNCE_TIMESTAMPS", "PRIMAL_VK_PASS_TIMESTAMP_AUDIT", "PRIMAL_VK_PRESENT_TIMING"):
        config.pop(key)
    layers = ["DeferredLighting/DeferredOutput", "FusionIndirect/FusionIndirect", "FusionComposite/FusionOutput"]
    config.update(SPONZA_MAX_FRAMES="20", PRIMAL_VULKAN_SYNC_VALIDATION="1",
                  SPONZA_CAPTURE=str(out/"frame.ppm"), SPONZA_CAPTURE_FRAME="17", SPONZA_CAPTURE_DIR=str(out),
                  LUMEN_COMPARE_RAW_STARTUP="1", LUMEN_COMPARE_FRAMES="18", LUMEN_COMPARE_DIR=str(out),
                  LUMEN_COMPARE_PASSES=",".join(k.split("/")[0] for k in layers),
                  LUMEN_COMPARE_TEXTURE_ROIS=";".join(k+"@800,450,320,180" for k in layers))
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("PRIMAL_", "SPONZA_", "SC_", "LUMEN_COMPARE_", "SPGI_", "DDGI_", "GI_", "RHI_TEST_"))}
    native.write_json(out/"environment.json", config)
    bench.wait_for_idle_window(120, a.idle_max, consecutive=3)
    with (out/"render.log").open("x") as log:
        subprocess.run([str(a.binary)], cwd=a.shader_root, env=env | config, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=180)
    text = (out/"render.log").read_text(errors="replace")
    native.scene_observation(text, "vulkan")
    if "synchronization validation enabled" not in text or "clean exit at frame 20" not in text:
        raise ValueError(f"missing validated readback at {out}")
    frame = json.loads((out/"frame-18/capture.json").read_text())
    captured = {r["pass"]+"/"+r["name"] for r in frame["resources"] if r["status"] == "captured"}
    if (not frame["complete"] or not frame["completion_checked"] or frame["engine_frame"] != 17 or
            not set(layers) <= captured or not (out/"frame.ppm").is_file() or "SYNC-HAZARD" in text):
        raise ValueError(f"invalid Sponza readback at {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--shader-root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=bench.ROOT / "EngineTest/assets")
    parser.add_argument("--idle-max", type=int, default=35)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["sun", "both", "exact", "temporal"],
                        help="Independent windows. 'two' requests costly, uncached explicit two-bounce GI.")
    parser.add_argument("--readback-only", action="store_true", help="Collect a validation snapshot instead of timing")
    a = parser.parse_args()
    a.binary, a.shader_root, a.assets = (p.resolve(strict=True) for p in (a.binary, a.shader_root, a.assets))
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    lamps = root / "courtyard.txt"
    lamps.write_text(dense_lights())
    manifest = dict(sha=native.git("rev-parse", "HEAD"), model_sha256=bench.digest(a.assets / "Sponza.model"),
                    binary_sha256=bench.digest(a.binary), courtyard_sha256=bench.digest(lamps), cases=a.cases,
                    scope="single-frame readback" if a.readback_only else "single-window diagnostics, no adoption verdict")
    results = []
    # The SDF loader may rebuild an invalid input. Isolate its writable copy.
    with tempfile.TemporaryDirectory(dir=root, prefix="sdf-") as tmp:
        cache = Path(tmp) / "sponza.sdf.cache"
        native.prepare_v5_assets(a.assets, cache, manifest)
        native.write_json(root / "manifest.json", manifest)
        for i, case in enumerate(a.cases):
            out = root / f"{i:02d}-{case}"
            config = settings(a, case, cache, lamps)
            if a.readback_only:
                readback(a, out, config)
            else:
                row = summarize(case, *capture(a, case, out, config))
                results.append(row)
                native.write_json(root / "summary.json", results)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

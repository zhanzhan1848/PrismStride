"""Opt-in Vulkan Sponza P5B comparison. Use a new output directory per invocation.

Run once with --readback for the radiance field and cache counters, separately
without it for GPU queries, heap samples and display intervals. Stock uses
the Player limit (8192), cache uses the 65536-slot Vulkan test configuration.
Both allow 128 updates per frame. Use --readback --dark-roi --cases one explicit
for the P8E display comparison, then compare_sponza_dark.py on the same output.
The explicit reference can take several minutes. All cases wait on the same
swapchain submit fence, including one bounce. No production defaults change.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import bench_bounce as bench
from check_receivers import Frame
from p5b_native import COUNTERS, cache_metrics

sys.path.insert(0, str(bench.ROOT))
from Tools.RenderBaseline import run_p1_native as native

PHASES = {"still": (120, 136), "motion": (136, 160),
          "cut": (160, 176), "settled": (176, 192),
          "return": (192, 208), "revisit": (208, 224)}
END = PHASES["revisit"][1]
FRAMES = END + 3
CAPACITY = {"stock": 8192, "cache": 65536}
SAMPLES = [1, 16, 52, 80, 104, *range(120, END)]
LAYERS = {
    "WorldBounceReference/WorldBounceIrradiance": "0,0,30,17",
    "WorldBounceReconstruct/WorldBounceReconstructed": "0,0,480,270",
    "DeferredLighting/DeferredOutput": "800,450,320,180",
    "FusionIndirect/FusionIndirect": "800,450,320,180",
    "FusionComposite/FusionOutput": "800,450,320,180",
}

# Use the same central region through the cut and all sixteen settled phases.
DARK_FRAMES = [135, *range(159, 193), 207, 208, 223]
DARK_LAYERS = {k: v for k, v in LAYERS.items() if k.startswith("Fusion")}
DARK_LAYERS["ToneMappingPass/ToneMapping_Output"] = "800,450,320,180"


def trajectory(root):
    sun = root / "1.txt"
    sun.write_bytes(native.V5_SUN.read_bytes())
    rows = ["world-light-trajectory-v1"]
    for f in range(FRAMES):
        pose = (-12.5, 1.7, -0.7, 14, 2)
        if 136 <= f < 160:
            t = (f - 135) / 24
            pose = (-12.5 + 1.5*t, 1.7, -0.7, 14, 2 + 12*t)
        elif 160 <= f < 192:
            pose = (10, 2.5, -6, 10, 178)
        rows.append(f"{f} 1 " + " ".join(map(str, pose)))
    path = root / "camera.txt"
    path.write_text("\n".join(rows) + "\n")
    return sun, path


def settings(args, key, cache, sun, path):
    config = dict(native.V5_VULKAN, SPONZA_SYNC_BOUNCE="1", PRIMAL_P4_KEEP_VISIBLE="1",
                  PRIMAL_P4_LIGHT_TIMING="1", PRIMAL_P1_SC="0", PRIMAL_P1_NANITE="0",
                  RHI_TEST_PLATFORM="vulkan", PRIMAL_TEST_ASSET_DIR=str(args.assets),
                  PRIMAL_SHADER_ROOT=str(args.shader_root), PRIMAL_TEST_MODEL="Sponza.model",
                  PRIMAL_TEST_LIGHT_FILE=str(sun), PRIMAL_TEST_LIGHT_TRAJECTORY=str(path),
                  PRIMAL_SDF_CACHE_PATH=str(cache), PRIMAL_FIXED_DT="0.016",
                  SPGI_CAM_LOCK="1", SPONZA_MAX_FRAMES=str(FRAMES))
    if key != "one":
        config["PRIMAL_WORLD_BOUNCE_DEPTH"] = "2"
    if key in CAPACITY:
        config["PRIMAL_WORLD_BOUNCE_CACHE"] = "1"
        if key == "cache":
            config["PRIMAL_WORLD_BOUNCE_CAPACITY"] = str(CAPACITY[key])
    if args.readback:
        for k in ("SPONZA_TIMING_ONLY", "PRIMAL_VK_PASS_TIMESTAMP_AUDIT", "PRIMAL_VK_BOUNCE_TIMESTAMPS",
                  "PRIMAL_VK_PRESENT_TIMING", "PRIMAL_VK_MEM_BUDGET_DIAG"):
            config.pop(k)
        out = args.output / key
        layers = DARK_LAYERS if args.dark_roi else LAYERS
        samples = DARK_FRAMES if args.dark_roi else SAMPLES
        config.update(PRIMAL_VULKAN_SYNC_VALIDATION="1", PRIMAL_WORLD_BOUNCE_AUDIT="1",
                      SPONZA_CAPTURE=str(out / "frame.ppm"), SPONZA_CAPTURE_FRAME="191" if args.dark_roi else "135",
                      LUMEN_COMPARE_RAW_STARTUP="1", LUMEN_COMPARE_DIR=str(out),
                      LUMEN_COMPARE_FRAMES=",".join(str(i+1) for i in samples),
                      LUMEN_COMPARE_PASSES="WorldBounce.Work," + ",".join(k.split("/")[0] for k in layers),
                      LUMEN_COMPARE_TEXTURE_ROIS=";".join(k+"@"+v for k, v in layers.items()))
    else:
        config["PRIMAL_P1_TIMING"] = "1"
    return config


def audit(path, key, dark_roi, samples):
    rows = []
    for f in samples:
        frame = Frame(path, f+1)
        receipt = json.loads((frame.directory / "capture.json").read_text())
        if not receipt["completion_checked"] or receipt["engine_frame"] != f:
            raise ValueError(f"wrong source frame {f}")
        for layer in (DARK_LAYERS if dark_roi else LAYERS):
            if tuple(layer.split("/")) not in frame.resources:
                raise ValueError(f"missing {layer} at {f}")
        rays = frame.read("WorldBounce.Work", "rays", "<1020I")
        mask = frame.read("WorldBounce.Work", "receivers", "<510I")
        row = dict(frame=f, primary=sum(rays[::2]), secondary=sum(rays[1::2]),
                   traced=mask.count(1), reused=mask.count(2))
        if ("WorldBounce.Work", "cache") in frame.resources:
            row["cache"] = dict(zip(COUNTERS, frame.read("WorldBounce.Work", "cache", "<16I")))
        rows.append(row)
    native.write_json(path / "work.json", rows)
    measured = [r for r in rows if r["frame"] >= 120]
    summary = dict(samples=len(measured), primary=sum(r["primary"] for r in measured),
                   secondary=sum(r["secondary"] for r in measured))
    if not summary["primary"] or bool(summary["secondary"]) != (key == "explicit"):
        raise ValueError(f"unexpected ray segments for {key}")
    if key in CAPACITY:
        # The shared decoder expects one-based consecutive ordinals.
        gates = {}
        cases = [dict(r, frame=i+1) for i, r in enumerate(measured)]
        if not all("cache" in r for r in cases):
            raise ValueError(f"missing active cache counters for {key}")
        stats = cache_metrics(cases, CAPACITY[key], 128, gates)
        if not all(gates.values()):
            raise ValueError(f"invalid cache counters for {key}: {gates}")
        totals = stats["totals"]
        summary["full_frames"] = [measured[n-1]["frame"] for n in stats["full_frames"]]
        summary["accepted_per_request"] = totals["accepted"] / totals["requests"]
        summary["hit_rate"] = stats["hit_rate"]
        summary["solved_and_reused"] = all(totals[k] for k in ("hits", "published", "accepted", "solve_secondary"))
        summary.update({k: totals[k] for k in ("owner_rays", "solve_primary", "solve_secondary")})
    summary["rays"] = sum(summary.get(k, 0) for k in
                          ("primary", "secondary", "owner_rays", "solve_primary", "solve_secondary"))
    return summary


def capture_images(args, key, config):
    out = args.output / key
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("PRIMAL_", "SPONZA_", "SC_", "LUMEN_COMPARE_", "SPGI_", "DDGI_", "GI_", "RHI_TEST_",
         "SDF_", "OFFLINE_SDF_", "FROXEL", "SSR", "VK_INSTANCE_LAYERS", "VK_LOADER_LAYERS_ENABLE"))}
    overlap = set()
    with (out / "render.log").open("x") as log:
        with subprocess.Popen([str(args.binary)], cwd=args.shader_root, env=env | config,
                              stdout=log, stderr=subprocess.STDOUT) as proc:
            while proc.poll() is None:
                overlap.update(bench.other_engine_processes(proc.pid))
                time.sleep(.75)
    run = dict(environment=config, returncode=proc.returncode,
               hardware_window=dict(overlapping_engine_processes=sorted(overlap)))
    native.write_json(out / "run.json", run)
    log = (out / "render.log").read_text(errors="replace")
    if proc.returncode or "synchronization validation enabled" not in log or "SYNC-HAZARD" in log:
        raise ValueError(f"invalid readback, see {out}")
    # Capture ordinals are one-based. Audit the frames actually requested,
    # including trajectory extensions such as the tone-mapping comparison.
    samples = [int(v)-1 for v in config["LUMEN_COMPARE_FRAMES"].split(",")]
    return run, audit(out, key, args.dark_roi, samples), log


def capture_timing(args, key, config):
    opts = SimpleNamespace(output=args.output / key, p1_case=True, p1_sun_legacy=False, p1_timeout=1200,
                           frames=FRAMES, mode="256", profile="passes", present_timing=True,
                           moving_camera=False, memory_budget=True, workload_audit=True,
                           shadow_motion_lights=None, shadow_motion_door=None)
    required = ["FrameCommandBuffer", "WorldBounceReference"]
    run, m, log = bench.capture_window(opts, config, args.assets, args.shader_root, args.binary, required)
    if not m["valid_frame_window"] or m["expected"] != END-120:
        raise ValueError(f"incomplete timing for {key}")
    summary = {}
    for name, (start, stop) in dict(all=(120, END), **PHASES).items():
        part = bench.read_measurements(log.splitlines(), FRAMES, required, start, stop, strict=True)
        display, _ = bench.displayed_intervals(log, range(start, stop))
        summary[name] = dict(frame=part["gpu_ms"][required[0]], bounce=part["gpu_ms"][required[1]],
                             host=part["host_ms"]["interval_ms"], display=display["interval_ms"])
    summary["heap"] = m["device_local_heap_observations"]
    return run, summary, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--shader-root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=bench.ROOT / "EngineTest/assets")
    parser.add_argument("--cases", nargs="+", choices=("one", "explicit", "stock", "cache"), default=["one", "explicit", "cache"])
    parser.add_argument("--readback", action="store_true")
    parser.add_argument("--dark-roi", action="store_true", help="read the central display and linear layers around the dark view")
    a = parser.parse_args()
    if a.dark_roi and (not a.readback or not set(a.cases) <= {"one", "explicit"}):
        parser.error("--dark-roi requires --readback --cases one explicit (or one of these cases)")
    a.binary, a.assets, a.shader_root = (p.resolve(strict=True) for p in (a.binary, a.assets, a.shader_root))
    a.output = a.output.resolve()
    a.output.mkdir(parents=True)
    sun, path = trajectory(a.output)
    manifest = dict(base=native.git("rev-parse", "HEAD"), binary_sha256=bench.digest(a.binary),
                    model_sha256=bench.digest(a.assets / "Sponza.model"), trajectory_sha256=bench.digest(path),
                    phases=PHASES, readback=a.readback, cases=a.cases)
    if a.dark_roi:
        manifest["dark_frames"] = DARK_FRAMES
    with tempfile.TemporaryDirectory(prefix="sdf-", dir=a.output) as tmp:
        cache = Path(tmp) / "sponza.sdf.cache"
        native.prepare_v5_assets(a.assets, cache, manifest)
        native.write_json(a.output / "manifest.json", manifest)
        for key in a.cases:
            config = settings(a, key, cache, sun, path)
            load = bench.wait_for_idle_window(150, 35, consecutive=3)
            print(key, "pre-launch GPU %", load, flush=True)
            run, summary, log = (capture_images if a.readback else capture_timing)(a, key, config)
            scene = native.scene_observation(log, "vulkan")
            expected = "one" if key == "one" else "one+two"
            capacity = CAPACITY.get(key, 0)
            markers = ["[SponzaBounce] synchronous_frame=1", "[WorldLightAudit] hardware=1",
                       f"order={expected} cache_capacity={capacity} ", f"clean exit at frame {FRAMES}",
                       f"trajectory frames={FRAMES} snapshots=1", "[WorldBounceReference] grid=30x17 cosine_samples=256"]
            if (scene["meshes"] != 393 or scene["proxies"] != 393 or any(s not in log for s in markers)
                    or run["hardware_window"]["overlapping_engine_processes"] or "[Vulkan validation] ERROR:" in log):
                raise ValueError(f"unexpected workload or submit, see {key}/render.log")
            visible = re.findall(r"\[FRAME_TIMING\] .*?window_visible=(\d)", log)
            if sys.platform == "darwin":
                # Keep warmup visibility separate from the comparison, as in bench_bounce.
                hidden = [i for i, value in enumerate(visible) if value == "0"]
                summary["hidden_frames"] = hidden
                if len(visible) != FRAMES or any(120 <= i < END for i in hidden):
                    raise ValueError(f"window visibility not confirmed for {key}: {hidden}")
            native.write_json(a.output / key / "summary.json", dict(prelaunch_gpu=load, scene=scene, **summary))
            print(key, summary.get("all", summary), flush=True)


if __name__ == "__main__":
    main()

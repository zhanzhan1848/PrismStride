"""Profile native Vulkan frame or pass queries independently from GPU image readback."""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
CAMERA = "1,1,-0.251,-89.9427,90"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distribution(data):
    ordered = sorted(data)
    return {"samples": len(data), "median": statistics.median(data),
            "p50": ordered[math.ceil(.50*len(ordered))-1],
            "p95": ordered[math.ceil(.95*len(ordered))-1], "p99": ordered[math.ceil(.99*len(ordered))-1],
            "worst": ordered[-1]}


def displayed_intervals(log, frames):
    events = {}
    duplicates = set()
    for present_id, timestamp in re.findall(r"\[WorldGI.Displayed\] id=(\d+) actual_ns=(\d+)", log):
        frame = int(present_id) - 1
        if frame in events:
            duplicates.add(frame)
        events[frame] = int(timestamp)
    intervals = {}
    missing = []
    invalid = []
    for frame in frames:
        if frame not in events or frame - 1 not in events:
            missing.append(frame)
            continue
        previous, current = events[frame - 1], events[frame]
        if previous <= 0 or current <= previous:
            invalid.append({"frame": frame, "previous_ns": previous, "actual_ns": current})
            continue
        intervals[frame] = (current - previous) / 1e6
    valid = bool(intervals) and not (missing or invalid or duplicates)
    report = {"valid": valid, "missing_frames": missing, "duplicate_frames": sorted(duplicates),
              "invalid_intervals": invalid, "interval_ms": distribution(intervals.values()) if valid else None,
              "source": "VK_GOOGLE_display_timing.actualPresentTime",
              "swapchain_reports": [line for line in log.splitlines() if "[WorldGI.DisplayTiming]" in line]}
    return report, intervals


def other_engine_processes(renderer_pid):
    if os.name == "nt":
        listing = subprocess.check_output(["tasklist", "/FO", "CSV", "/NH"],
                                          encoding="oem", errors="replace")
        processes = ((row[1], row[0]) for row in csv.reader(listing.splitlines()) if row)
    else:
        listing = subprocess.check_output(["ps", "-A", "-o", "pid=,comm="], text=True)
        processes = (line.strip().split(maxsplit=1) for line in listing.splitlines())

    others = []
    for pid, command in processes:
        name = Path(command).name
        if int(pid) != renderer_pid and re.fullmatch(
                r"(?:Test(?:Fluid|Vulkan|Metal|Modular)\w*|Primal(?:Player|Editor_Avalonia))(?:\.exe)?",
                name, re.IGNORECASE):
            others.append(f"{pid} {command}")
    return others


def read_measurements(lines, last, required, start=120, stop=720, all_passes=False):
    gpu = collections.defaultdict(dict)
    cpu = collections.defaultdict(dict)
    rejected = collections.Counter()
    expected = set(range(start, min(stop, 720, last - 3)))
    for line in lines:
        if "[VK_PASS_TIMESTAMP_AUDIT]" in line:
            item = dict(re.findall(r"(\w+)=([^ ]+)", line))
            frame = int(item.get("source_frame", -1))
            if frame not in expected:
                continue
            key = item.get("pass", "")
            if item.get("status") != "accepted":
                rejected[f'{key}/{item.get("status","unknown")}'] += 1
                continue
            if item["occurrence"] != "0":
                key += "." + item["occurrence"]
            ms = float(item["elapsed_ns"]) / 1e6
            if not math.isfinite(ms) or ms <= 0 or frame in gpu[key]:
                rejected[key + "/invalid_or_duplicate"] += 1
            else:
                gpu[key][frame] = ms
        elif "[FRAME_TIMING]" in line:
            item = dict(re.findall(r"(\w+)=([^ ]+)", line))
            frame = int(item.get("frame", -1))
            if frame not in expected:
                continue
            if item.get("acquire_ok") != "1" or item.get("fence_valid") != "1":
                rejected["frame_acquire_or_fence"] += 1
                continue
            for key in ["render_cpu_ms","interval_ms","submit_ms","endframe_ms","fence_ms","acquire_ms"]:
                cpu[key][frame] = float(item[key])
    missing = {key: sorted(expected - gpu[key].keys()) for key in required if gpu[key].keys() != expected}
    # A missing optional graph pass costs zero on a certified completed graph.
    # This metric includes shadow-reuse frames with no raster submission.
    if all_passes and not missing and not rejected:
        raster = {frame: 0.0 for frame in expected}
        for key, per_frame in gpu.items():
            if key.split(".")[0] == "WorldLightShadowRaster":
                for frame, ms in per_frame.items():
                    raster[frame] += ms
        gpu["WorldLightShadowRaster_per_frame"] = raster
    return {"expected": len(expected), "unavailable": missing, "rejected": rejected,
            "gpu_ms": {key: distribution(per_frame.values()) for key, per_frame in gpu.items() if per_frame},
            "host_ms": {key: distribution(per_frame.values()) for key, per_frame in cpu.items()},
            "valid_frame_window": not missing and not rejected and cpu["interval_ms"].keys() == expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--shader-root", type=Path, help="frozen root containing Engine/Graphics/Vulkan/shaders")
    parser.add_argument("--reuse", action="store_true", help="cache invariant inputs at the same camera and actual raster jitter")
    parser.add_argument("--moving-camera", action="store_true", help="Sponza slow move, fast yaw, translation, cut and settle")
    parser.add_argument("--present-timing",action="store_true",help="request the physical displayed timestamps reported by VK_GOOGLE_display_timing")
    parser.add_argument("--workload-audit", action="store_true",help="log actual per-frame near/far probe updates in a separate workload run")
    parser.add_argument("--sun-receiver-cache",action="store_true",help="retain source-certified individual directional visibility results")
    parser.add_argument("--sun-screen-cache",action="store_true",help="reuse exact primary directional visibility per raster phase and receiver")
    parser.add_argument("--sun-depth-reuse",action="store_true",help="reuse identical opaque cascade depths only when proven by the renderer")
    parser.add_argument("--sun-intervals",action="store_true",help="use conservative bounds of the primary directional light on certified opaque geometry")
    parser.add_argument("--fixed-gi-scale",type=float,choices=(.25,.5,1.0),help="freeze the adaptive probe and page budget for a workload-matched separate run")
    parser.add_argument("--keep-producers", action="store_true",help="restore far-probe and SSAO producers to compare final output against their removal")
    parser.add_argument("--memory-budget",action="store_true",help="sample device-local Vulkan heap usage every 30 frames")
    parser.add_argument("--visibility-divisor",type=int,choices=range(1,9),help="environment-visibility pixels per logical viewport dimension")
    parser.add_argument("--radiosity-stride",type=int,choices=range(1,65),help="Surface Cache tile trace phases")
    parser.add_argument("--spacing",type=int,choices=[16,32,48,64], default=16)
    parser.add_argument("--sc-pages", type=int, help="surface cache updated pages/frame; zero selects the engine's full-update setting")
    parser.add_argument("--wrc", choices=["on","off"])
    parser.add_argument("--light-grid", choices=["on","off"])
    parser.add_argument("--cell-capacity", type=int, choices=range(1,257), metavar="1..256")
    parser.add_argument("--shadow-reuse", choices=["on","off"])
    parser.add_argument("--shadow-pages", type=int, choices=range(17), default=0)
    parser.add_argument("--scene", type=Path, help="two_room.py output; omit to render full Sponza and its sun")
    caster_motion = parser.add_mutually_exclusive_group()
    caster_motion.add_argument("--shadow-motion-door", type=float, metavar="METRES",
                               help="alternate the fixture door's Y translation and rest pose each frame")
    caster_motion.add_argument("--shadow-motion-lights", type=Path, metavar="FILE",
                               help="alternate the specified and initial complete light lists each frame")
    parser.add_argument("--camera", help="x,y,z,pitch,yaw (degrees); defaults to saved Sponza or two-room pose")
    parser.add_argument("--sdf-cache", type=Path, help="isolated copy of the matching SDF cache for a Sponza light override")
    parser.add_argument("--lights", type=Path, help="world-lights-v1 file (two-room defaults to its authored spot)")
    parser.add_argument("--profile", choices=["frame","passes"], default="frame")
    parser.add_argument("--mode", choices=["legacy","probes","64","128","256","512","2048"], required=True)
    parser.add_argument("--frames", type=int, default=723, help="120 warmup frames, then up to 600 measured and 3 for fence retirement")
    args = parser.parse_args()
    if not 124 <= args.frames <= 747:
        parser.error("need 124..747 frames")
    if (args.moving_camera and (args.camera or args.scene)) or (args.sc_pages is not None and args.sc_pages < 0):
        parser.error("Sponza trajectory needs default Sponza scene/camera; page count must be nonnegative")
    binary = args.binary.resolve()
    config = dict(PRIMAL_TEST_NATIVE_1080="1", PRIMAL_RENDER_SCALE="0.5", PRIMAL_TONE_ADAPT="0", PRIMAL_TONE_EV="0",
                  PRIMAL_FIXED_DT="0.016", PRIMAL_FRAME_TIMING="1", SPONZA_TIMING_ONLY="1", SPONZA_REFERENCE="1",
                  SPGI_CAM_LOCK="1", SPONZA_MAX_FRAMES=str(args.frames), PRIMAL_RG_TIMESTAMPS="0",
                  PRIMAL_VK_PASS_TIMESTAMP_AUDIT="1", PRIMAL_VK_BOUNCE_TIMESTAMPS="all" if args.profile == "passes" else "1",
                  PRIMAL_VK_WORLD_LIGHTS="0" if args.mode == "legacy" else "1", PRIMAL_SC_OWNER_CARD_DIRECTORY="1",
                  DDGI_RAY_SAMPLE="7", DDGI_MEASURED_GEOMETRY="1", SPGI_DDGI_VISIBILITY="2")
    scene = args.scene.resolve() if args.scene else ROOT / "EngineTest/assets"
    if args.scene:
        config.update(PRIMAL_TEST_ASSET_DIR=str(scene), PRIMAL_TEST_MODEL="rooms.model",
                      PRIMAL_SDF_CACHE_PATH=str(scene / "rooms.sdf.cache"), PRIMAL_TEST_LIGHT_FILE=str(scene / "lights.txt"),
                      SPONZA_FIT_AUTO="1", SPONZA_FIT_SPACING="0.5", SPGI_CAM=CAMERA,
                      PRIMAL_DIRECT_LIGHT="0,0,0", PRIMAL_DDGI_LIGHT="0,0,0", PRIMAL_GI_SKY_INTENSITY="0")
    if args.sdf_cache:
        config["PRIMAL_SDF_CACHE_PATH"] = str(args.sdf_cache.resolve(strict=True))
    if args.lights and not args.scene and not args.sdf_cache:
        parser.error("Sponza with an explicit light list needs --sdf-cache")
    if args.lights:
        config["PRIMAL_TEST_LIGHT_FILE"] = str(args.lights.resolve())
    if args.shadow_motion_lights is not None or args.shadow_motion_door is not None:
        if not args.scene:
            parser.error("shadow motion needs the cooked two-room fixture")
        config.update(PRIMAL_TEST_STEP_FRAME="2", PRIMAL_TEST_STEP_RETURN_FRAME="3", PRIMAL_TEST_STEP_PERIOD="2")
        if args.shadow_motion_lights is not None:
            config["PRIMAL_TEST_STEP_LIGHT_FILE"] = str(args.shadow_motion_lights.resolve(strict=True))
        else:
            if not math.isfinite(args.shadow_motion_door) or args.shadow_motion_door == 0:
                parser.error("door movement must be a nonzero finite distance")
            config["PRIMAL_TEST_STEP_DOOR_Y"] = str(args.shadow_motion_door)
    if args.camera:
        config["SPGI_CAM"] = args.camera
    workdir = args.shader_root.resolve() if args.shader_root else ROOT
    shader_dir = workdir / "Engine/Graphics/Vulkan/shaders"
    config["PRIMAL_SHADER_ROOT"] = str(workdir)
    config["PRIMAL_VK_LIGHT_SHADOW_PAGES"] = str(args.shadow_pages)
    if args.workload_audit:
        config["DDGI_FAR_UPDATE_AUDIT"] = "1"
    if args.sun_receiver_cache:
        config["PRIMAL_VK_SUN_RECEIVER_CACHE"]="1"
    if args.sun_screen_cache:
        config["PRIMAL_VK_SUN_SCREEN_CACHE"]="1"
    if args.sun_depth_reuse:
        config["PRIMAL_VK_SUN_DEPTH_REUSE"]="1"
    if args.sun_intervals:
        config["PRIMAL_VK_SUN_INTERVALS"] = "1"
    if args.fixed_gi_scale is not None:
        config["PRIMAL_GI_FIXED_SCALE"] = str(args.fixed_gi_scale)
    if args.keep_producers:
        config["PRIMAL_VK_BOUNCE_KEEP_PRODUCERS"] = "1"
    if args.present_timing:
        config["PRIMAL_VK_PRESENT_TIMING"] = "1"
    if args.memory_budget:
        config["PRIMAL_VK_MEM_BUDGET_DIAG"] = "1"
    if args.visibility_divisor:
        config["PRIMAL_GI_VIS_DIVISOR"] = str(args.visibility_divisor)
    if args.radiosity_stride:
        config["PRIMAL_SC_RADIOSITY_STRIDE"] = str(args.radiosity_stride)
    config["PRIMAL_VK_WORLD_BOUNCE_SPACING"] = str(args.spacing)
    if args.reuse:
        config["PRIMAL_VK_WORLD_BOUNCE_REUSE"] = "1"
    for setting, option in [("PRIMAL_VK_LIGHT_GRID",args.light_grid),("PRIMAL_VK_SHADOW_PAGE_REUSE",args.shadow_reuse),
                            ("PRIMAL_WRC_ENABLE",args.wrc)]:
        if option is not None:
            config[setting] = "1" if option == "on" else "0"
    if args.cell_capacity is not None:
        config["PRIMAL_VK_LIGHT_CELL_CAPACITY"] = str(args.cell_capacity)
    if args.sc_pages is not None:
        config["PRIMAL_SC_BUDGET"] = str(args.sc_pages)
    if args.moving_camera:
        config["SPONZA_CAM_SCRIPT"] = "1"
    config.setdefault("PRIMAL_TEST_ASSET_DIR", str(scene))
    required = ["FrameCommandBuffer"]
    if args.mode.isdigit():
        required.append("WorldBounceReference")
        if args.mode == "2048":
            config["PRIMAL_VK_WORLD_BOUNCE_REFERENCE"] = "1"
        else:
            config["PRIMAL_VK_WORLD_BOUNCE_SAMPLES"] = args.mode
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LUMEN_COMPARE_", "PRIMAL_", "DDGI_", "SPGI_", "SPONZA_", "GI_", "SC_"))}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    model = scene / config.get("PRIMAL_TEST_MODEL","Sponza.model")
    light_file = config.get("PRIMAL_TEST_LIGHT_FILE")
    artifacts = {path.relative_to(shader_dir).as_posix(): digest(path) for path in sorted(shader_dir.rglob("*.spv"))}
    shader_manifest = json.dumps(artifacts, sort_keys=True).encode()
    run = {"vulkan_shader_manifest_sha256": hashlib.sha256(shader_manifest).hexdigest(), "binary_sha256": digest(binary), "environment": config, "model_sha256": digest(model), "mode": args.mode,
           "light_source": light_file or "Sponza sun entity 7001",
           "lights_sha256": digest(Path(light_file)) if light_file else None}
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    with (out / "render.log").open("w") as log, (out / "gpu-processes.jsonl").open("w") as observations:
        started = time.time()
        with subprocess.Popen([str(binary)], cwd=workdir, env=env | config, stdout=log, stderr=subprocess.STDOUT) as process:
            overlapping = set()
            while process.poll() is None:
                others = other_engine_processes(process.pid)
                overlapping.update(others)
                print(json.dumps([time.time(),others]),file=observations,flush=True)
                try:
                    process.wait(timeout=.75)
                except subprocess.TimeoutExpired:
                    pass
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode,[str(binary)])
    run["hardware_window"] = {"start_unix": started, "end_unix": time.time(),
                              "overlapping_engine_processes": sorted(overlapping)}
    (out / "run.json").write_text(json.dumps(run,indent=2)+"\n")
    log = (out / "render.log").read_text(errors="replace")
    if ("[WorldGI.NativeExtent] image=1920x1080 desc=1920x1080" not in log or " render=1920x1080" not in log or
        "[Vulkan validation] ERROR:" in log or f"clean exit at frame {args.frames}" not in log):
        raise ValueError("invalid resolution, render or session completion")
    lines = log.splitlines()
    metrics = read_measurements(lines,args.frames,required,all_passes=args.profile=="passes")
    if args.shadow_motion_lights is not None or args.shadow_motion_door is not None:
        motion = re.findall(r"\[WorldLightFixture\] step frame=(\d+) restore=(true|false) geometry_before=(\d+) geometry_after=(\d+)", log)
        observed = {int(frame): (restored == "true", before != after) for frame, restored, before, after in motion}
        for ordinal in range(2, args.frames+1):
            if observed.get(ordinal) != (ordinal % 2 == 1, args.shadow_motion_door is not None):
                raise ValueError(f"missing or incorrect shadow movement at ordinal {ordinal}")
        metrics["moving_shadow_frames"] = args.frames - 1
    if args.moving_camera:
        for marker in ("frame=120 phase=1","frame=240 phase=2","frame=300 phase=3","frame=360 phase=4"):
            if args.frames>int(marker.split(" ")[0][6:]) and "[CamScript] "+marker not in log:
                raise ValueError("trajectory did not reach "+marker)
        metrics["camera_phases"] = {name: read_measurements(lines,args.frames,required,start,stop,args.profile=="passes")
            for name,start,stop in [("slow",120,240),("fast_yaw",240,300),("translation",300,360),
                                    ("cut_and_reseed",360,376),("settled",376,720)] if start < args.frames-3}
    metrics.update(unit="ms", mode=args.mode, profile=args.profile, internal_and_present=[1920,1080],
                   frame_gpu_budget_ms=1000/30, frames=args.frames,
                   scope="one submitted graphics command buffer per rendered frame")
    if args.present_timing:
        display, intervals = displayed_intervals(log, range(120, min(720, args.frames - 3)))
        metrics["physical_display"] = display
        if display["valid"] and args.moving_camera:
            for phase, start, stop in (("slow",120,240),("fast_yaw",240,300),("translation",300,360),
                                      ("cut_and_reseed",360,376),("settled",376,720)):
                part = [ms for frame, ms in intervals.items() if start <= frame < stop]
                if part:
                    metrics["camera_phases"][phase]["physical_display_interval_ms"]=distribution(part)
    if args.workload_audit:
        counts={int(f):(int(n),int(v)) for f,n,v in re.findall(
            r"\[DDGI_FAR_FRAME\] native_frame=(\d+) near_count=(\d+) far_count=(\d+)",log)}
        measured=range(120,min(720,args.frames-3))
        metrics["near_far_updates"]={str(k):v for k,v in collections.Counter(counts[f] for f in measured).items()}
    if args.memory_budget:
        heaps = collections.defaultdict(list)
        for line in lines:
            if "[VK-MEMBUDGET]" not in line or "DEVICE_LOCAL" not in line.upper().replace("-","_"): continue
            values = re.search(r"heap=(\d+) used=([\d.]+)MB budget=([\d.]+)MB.*frame=(\d+)",line)
            if values and 120 <= int(values[4]) < min(720,args.frames-3):
                heaps[int(values[1])].append(dict(used_mib=float(values[2]),budget_mib=float(values[3]),frame=int(values[4])))
        metrics["device_local_heap_observations"] = {key: {"samples":len(values),"max_used":max(values,key=lambda v:v["used_mib"])} for key,values in heaps.items()} or "unavailable"
    if args.mode.isdigit():
        resolution = re.search(rf"\[WorldBounceReference\] grid=(\d+)x(\d+) cosine_samples={args.mode}\b", log)
        if not resolution:
            raise ValueError("configured estimator not active")
        metrics["workgroup_grid"] = list(map(int, resolution.groups()))
        metrics["max_primary_rays_per_frame"] = int(resolution[1]) * int(resolution[2]) * int(args.mode)
    for marker, name in (("[SunContract] ", "render_contract"), ("[ScreenProbeGI] Initialized", "screen_probes")):
        match = [line.split(marker)[1] for line in log.splitlines() if marker in line]
        if match:
            metrics[name] = json.loads(match[-1]) if name == "render_contract" else match[-1]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({k: metrics[k] for k in ["mode","expected","valid_frame_window","rejected","gpu_ms","host_ms"]}))


if __name__ == "__main__":
    main()

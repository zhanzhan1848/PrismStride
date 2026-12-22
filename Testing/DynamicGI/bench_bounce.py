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
import shlex
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CAMERA = "1,1,-0.251,-89.9427,90"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distribution(data):
    ordered = sorted(data)
    return {"samples": len(data), "median": statistics.median(data),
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


def parse_darwin_gpu_utilization(text):
    stats = {}
    for key, label in (("device_pct", "Device Utilization %"),
                       ("renderer_pct", "Renderer Utilization %"),
                       ("tiler_pct", "Tiler Utilization %")):
        values = [int(v) for v in re.findall(rf'"{re.escape(label)}"\s*=\s*(\d+)', text)]
        if values:
            stats[key] = max(values)
    return stats or None


def parse_darwin_power(batt_text, pmset_text, therm_text):
    power = {}
    source = re.search(r"Now drawing from '([^']+)'", batt_text)
    if source:
        power["power_source"] = source.group(1)
    mode = re.search(r"^\s*(?:low)?powermode\s+(\d+)\b", pmset_text, re.M | re.I)
    if mode:
        value = int(mode.group(1))
        if re.search(r"^\s*lowpowermode\s+", pmset_text, re.M | re.I):
            power["low_power_mode"] = value != 0
        else:
            power["powermode"] = value
            power["low_power_mode"] = value == 1
    speed = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm_text)
    therm_lvl = re.search(r"Thermal_Level\s*=\s*(\d+)", therm_text)
    if speed:
        power["cpu_speed_limit"] = int(speed.group(1))
    if therm_lvl:
        power["thermal_level"] = int(therm_lvl.group(1))
    if speed or therm_lvl:
        power["thermal_warning"] = (power.get("cpu_speed_limit", 100) < 100 or
                                    power.get("thermal_level", 0) > 0)
    elif therm_text:
        power["thermal_warning"] = "No thermal warning" not in therm_text
    return power


def sample_host_telemetry():
    sample = {"platform": sys.platform, "timestamp_unix": time.time()}
    if sys.platform != "darwin":
        return sample

    def read_cmd(cmd):
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=2)
        except (OSError, subprocess.SubprocessError):
            return ""

    gpu = parse_darwin_gpu_utilization(read_cmd(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"]))
    if gpu is not None:
        sample["gpu"] = gpu
    power = parse_darwin_power(read_cmd(["pmset", "-g", "batt"]),
                               read_cmd(["pmset", "-g"]),
                               read_cmd(["pmset", "-g", "therm"]))
    if power:
        sample["power"] = power
    return sample


def darwin_desktop_idle_seconds():
    """Aggregate desktop idle time only. No input event data."""
    text = subprocess.check_output(["ioreg", "-r", "-c", "IOHIDSystem", "-d", "1", "-w", "0"], text=True)
    match = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', text)
    if not match:
        raise ValueError("macOS desktop idle time unavailable")
    return int(match[1]) / 1e9


def wait_for_idle_window(timeout, gpu_idle_max, *, check_engines=True, consecutive=1, desktop_idle=0):
    """Defer launch only. Activity during a capture never changes its measurements."""
    deadline = time.monotonic() + timeout
    idle_samples = 0
    while True:
        busy_engine = check_engines and bool(other_engine_processes(-1))
        gpu_pct = None
        if not busy_engine and gpu_idle_max is not None:
            gpu_pct = (sample_host_telemetry().get("gpu") or {}).get("device_pct")
        busy_gpu = gpu_pct is not None and gpu_pct > gpu_idle_max
        busy_desktop = desktop_idle > 0 and sys.platform == "darwin" and darwin_desktop_idle_seconds() < desktop_idle
        idle_samples = 0 if busy_engine or busy_gpu or busy_desktop else idle_samples + 1
        if idle_samples >= consecutive:
            return gpu_pct
        if time.monotonic() >= deadline:
            if busy_desktop or idle_samples:
                raise ValueError("no sustained idle window within the timeout")
            if busy_gpu:
                raise ValueError(f"host GPU utilization stayed at {gpu_pct}% (> {gpu_idle_max}%) within timeout")
            raise ValueError("no idle engine window within the timeout")
        time.sleep(.5 if idle_samples else 2)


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
                r"(?:Test(?:Fluid|Vulkan|Metal|Modular|Dawn|D3D12|RHI|Sponza)\w*|Primal(?:Player|Editor_Avalonia|-engine))(?:\.exe)?",
                name, re.IGNORECASE):
            others.append(f"{pid} {command}")
    return others


def read_measurements(lines, last, required, start=120, stop=720, all_passes=False, strict=False):
    gpu = collections.defaultdict(dict)
    cpu = collections.defaultdict(dict)
    rejected = collections.Counter()
    expected = set(range(start, min(stop, 720, last - 3)))
    for line in lines:
        if "[VK_PASS_TIMESTAMP_AUDIT]" in line:
            item = dict(re.findall(r"(\w+)=([^ ]+)", line))
            if strict and "source_frame" not in item:
                rejected[item.get("status", "missing_frame")] += 1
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
                ms = float(item[key])
                if strict and (not math.isfinite(ms) or ms < 0 or frame in cpu[key]
                               or (ms == 0 and key in ("render_cpu_ms", "interval_ms"))):
                    rejected[key + "/invalid_or_duplicate"] += 1
                else:
                    cpu[key][frame] = ms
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--shader-root", type=Path, help="frozen root containing Engine/Graphics/Vulkan/shaders")
    parser.add_argument("--reuse", action="store_true", help="cache invariant inputs at the same camera and actual raster jitter")
    parser.add_argument("--moving-camera", action="store_true", help="Sponza slow move, fast yaw, translation, cut and settle")
    parser.add_argument("--present-timing",action="store_true",help="request the physical displayed timestamps reported by VK_GOOGLE_display_timing")
    parser.add_argument("--keep-visible", action="store_true",
                        help="float the macOS P4 test window on the current desktop during presentation timing")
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
    parser.add_argument("--light-sampling", nargs="?", const="temporal", choices=("spatial", "temporal", "neighbor"),
                        help="Vulkan 4B point lights (omit for exact, temporal recommended, neighbor experimental)")
    parser.add_argument("--wlg2", action="store_true", help="select WLG2 for a world-light timing run, without diagnostic shaders")
    parser.add_argument("--grid-sequence", help="P4 upload diagnostic, one path per trajectory frame (0 full, 1 WLG1, 2 WLG2)")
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
    parser.add_argument("--light-trajectory", type=Path, help="P4 source frames from p4_trajectory.py, with --lights and --scene")
    parser.add_argument("--trajectory-timeout", type=int, default=240, help="seconds per P4 process, keeping the log on timeout")
    parser.add_argument("--profile", choices=["frame","passes"], default="frame")
    parser.add_argument("--mode", choices=["legacy","probes","64","128","256","512","2048"])
    parser.add_argument("--p1-case", choices=["A", "SC", "Nanite", "both", "all"],
                        help="Frozen Vulkan V5: run A/A then two ABBA rounds per selected candidate")
    parser.add_argument("--p1-single", action="store_true", help="Run one 600-frame P1 window without comparisons")
    parser.add_argument("--p1-sun-legacy", action="store_true",
                        help="With --p1-case, run the frozen static legacy vs world-probes single-sun gate")
    parser.add_argument("--asset-dir", type=Path, help="P1 Sponza asset directory")
    parser.add_argument("--p1-window-attempts", type=int, choices=range(1, 5), default=1,
                        help="Wait for an idle engine and repeat only windows with overlap or invalid display data")
    parser.add_argument("--p1-gpu-idle-max", type=int, choices=range(0, 101), default=None, metavar="0..100",
                        help="Wait until host GPU Device Utilization %% is at or below this ceiling before each P1 window")
    parser.add_argument("--p1-cooldown", type=float, default=0.0,
                        help="Seconds to cool down between consecutive P1 windows")
    parser.add_argument("--p1-timeout", type=int, default=600, help="Seconds per P1 process")
    parser.add_argument("--frames", type=int, default=723, help="120 warmup frames, then up to 600 measured and 3 for fence retirement")
    args = parser.parse_args(argv)
    if args.p1_case:
        allowed = {"output", "binary", "shader_root", "asset_dir", "moving_camera", "p1_case",
                   "p1_single", "p1_timeout", "mode", "frames", "p1_sun_legacy", "p1_window_attempts",
                   "p1_gpu_idle_max", "p1_cooldown"}
        changed = [name for name, value in vars(args).items()
                   if name not in allowed and value != parser.get_default(name)]
        if changed or args.frames != 723 or args.p1_timeout <= 0 or not math.isfinite(args.p1_cooldown) or args.p1_cooldown < 0:
            parser.error("P1 fixes V5 Sponza, 723 frames, nonnegative cooldown and a positive timeout. Remove overrides " + ", ".join(changed))
        if args.p1_sun_legacy:
            modes = ("legacy", "probes") if args.p1_single else (None,)
            if args.moving_camera or args.mode not in modes:
                parser.error("P1 single sun is static. Specify --mode legacy or probes only with --p1-single")
        elif args.mode not in (None, "256"):
            parser.error("P1 production timing requires --mode 256")
        if args.p1_single and args.p1_case == "all":
            parser.error("--p1-single requires one case")
        return run_p1(args)
    if (not args.mode or args.p1_single or args.asset_dir or args.p1_sun_legacy or
            args.p1_window_attempts != 1 or args.p1_gpu_idle_max is not None or args.p1_cooldown != 0.0):
        parser.error("--mode is required outside P1. P1 options and --asset-dir require --p1-case")
    if args.grid_sequence is not None and (not args.light_trajectory or len(args.grid_sequence) != args.frames
                                           or set(args.grid_sequence) - set("012")):
        parser.error("--grid-sequence needs one 0/1/2 per --light-trajectory frame")
    if args.light_trajectory:
        if (not args.scene or not args.lights or args.mode == "legacy" or args.moving_camera or
                args.shadow_motion_lights or args.shadow_motion_door is not None):
            parser.error("P4 trajectories supply their own camera and lights in a world-lit room")
        if not 1 <= args.frames <= 728 or args.trajectory_timeout <= 0:
            parser.error("P4 requires 1..728 source frames and a positive timeout")
    elif not 124 <= args.frames <= 747:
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
        reference = scene / "reference.json"
        if reference.is_file() and json.loads(reference.read_text()).get("p4_world"):
            config.update(PRIMAL_TEST_P4_WORLD="1", SPONZA_FIT_SPACING="6")
    if args.light_trajectory:
        config.update(PRIMAL_TEST_LIGHT_TRAJECTORY=str(args.light_trajectory.resolve(strict=True)),
                      PRIMAL_P4_LIGHT_TIMING="1", PRIMAL_P1_TIMING="1", RHI_TEST_PLATFORM="vulkan")
        if args.grid_sequence:
            config.update(PRIMAL_TEST_LIGHT_GRID_SEQUENCE=args.grid_sequence,
                          PRIMAL_P1_TIMING="0", PRIMAL_VULKAN_SYNC_VALIDATION="1")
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
        if args.keep_visible and args.light_trajectory and sys.platform == "darwin":
            config["PRIMAL_P4_KEEP_VISIBLE"] = "1"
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
    if args.light_sampling:
        config["PRIMAL_VK_LIGHT_SAMPLING"] = args.light_sampling
    if args.wlg2:
        config["PRIMAL_P4_WLG2"] = "1"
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
    return capture_window(args, config, scene, workdir, binary, required)


def capture_window(args, config, scene, workdir, binary, required):
    shader_dir = workdir / "Engine/Graphics/Vulkan/shaders"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LUMEN_COMPARE_", "PRIMAL_", "DDGI_", "SPGI_", "SPONZA_", "GI_", "SC_"))}
    if args.p1_case:
        env = {k: v for k, v in env.items() if not k.startswith(("RHI_TEST_", "SDF_", "OFFLINE_SDF_", "FROXEL", "SSR"))}
        if args.p1_sun_legacy:
            env = {k: v for k, v in env.items() if not k.startswith(
                ("SSGI_", "TONE_OFF", "VK_INSTANCE_LAYERS", "VK_LOADER_LAYERS_ENABLE", "VK_LAYER_ENABLES"))}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    trajectory = config.get("PRIMAL_TEST_LIGHT_TRAJECTORY")
    if trajectory:
        for key in ("VK_INSTANCE_LAYERS", "VK_LOADER_LAYERS_ENABLE", "VK_LAYER_ENABLES"):
            env.pop(key, None)
    model = scene / config.get("PRIMAL_TEST_MODEL","Sponza.model")
    light_file = config.get("PRIMAL_TEST_LIGHT_FILE")
    artifacts = {path.relative_to(shader_dir).as_posix(): digest(path) for path in sorted(shader_dir.rglob("*.spv"))}
    shader_manifest = json.dumps(artifacts, sort_keys=True).encode()
    run = {"vulkan_shader_manifest_sha256": hashlib.sha256(shader_manifest).hexdigest(), "binary_sha256": digest(binary), "environment": config, "model_sha256": digest(model), "mode": args.mode,
           "light_source": light_file or "Sponza sun entity 7001",
           "lights_sha256": digest(Path(light_file)) if light_file else None}
    if trajectory:
        run["trajectory_sha256"] = digest(Path(trajectory))
        run["sdf_sha256"] = digest(Path(config["PRIMAL_SDF_CACHE_PATH"]))
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    pre_telemetry = sample_host_telemetry() if args.p1_case else None
    with (out / "render.log").open("w") as log, (out / "gpu-processes.jsonl").open("w") as observations:
        started = time.time()
        timeout = args.p1_timeout if args.p1_case else args.trajectory_timeout if trajectory else None
        deadline = time.monotonic() + timeout if timeout else None
        with subprocess.Popen([str(binary)], cwd=workdir, env=env | config, stdout=log, stderr=subprocess.STDOUT) as process:
            overlapping = set()
            while process.poll() is None:
                try:
                    if deadline and time.monotonic() > deadline:
                        raise subprocess.TimeoutExpired([str(binary)], timeout)
                    others = other_engine_processes(process.pid)
                except BaseException:
                    process.kill()
                    raise
                overlapping.update(others)
                print(json.dumps([time.time(),others]),file=observations,flush=True)
                try:
                    process.wait(timeout=.75)
                except subprocess.TimeoutExpired:
                    pass
            run["returncode"] = process.returncode
    run["hardware_window"] = {"start_unix": started, "end_unix": time.time(),
                              "overlapping_engine_processes": sorted(overlapping)}
    if args.p1_case:
        run["hardware_window"]["host_telemetry"] = {
            "pre_window": pre_telemetry,
            "post_window": sample_host_telemetry(),
        }
    (out / "run.json").write_text(json.dumps(run,indent=2)+"\n")
    if run["returncode"]:
        raise subprocess.CalledProcessError(run["returncode"], [str(binary)])
    log = (out / "render.log").read_text(errors="replace")
    metrics = window_metrics(args, log, required)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if args.p1_case or trajectory:
        return run, metrics, log
    print(json.dumps({k: metrics[k] for k in ["mode","expected","valid_frame_window","rejected","gpu_ms","host_ms"]}))


def window_metrics(args, log, required):
    """Decode the same frame window on capture and offline receipt replay."""
    if ("[WorldGI.NativeExtent] image=1920x1080 desc=1920x1080" not in log or " render=1920x1080" not in log or
        "[Vulkan validation] ERROR:" in log or f"clean exit at frame {args.frames}" not in log):
        raise ValueError("invalid resolution, render or session completion")
    lines = log.splitlines()
    trajectory = getattr(args, "light_trajectory", None)
    metrics = read_measurements(lines,args.frames,required,all_passes=args.profile=="passes",strict=bool(args.p1_case or trajectory))
    if trajectory and args.frames != 728:
        metrics["valid_frame_window"] = False  # Short runs only screen workload and upload integrity.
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
        if " window_visible=" in log:
            # A compositor may report callback times for skipped images. Keep
            # this diagnostic separate from the original interval validity.
            hidden = re.findall(r"\[FRAME_TIMING\] frame=(\d+)\b[^\n]* window_visible=0\b", log)
            display["occluded_frames"] = [int(f) for f in hidden if 120 <= int(f) < min(720, args.frames - 3)]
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
    return metrics


def p1_plan(case, single=False):
    if single:
        return [("single-" + case, case)]
    plan = [("aa-1", "A"), ("aa-2", "A")]
    for candidate in (("SC", "Nanite", "both") if case == "all" else (case,)):
        if candidate == "A":
            continue
        for repeat in (1, 2):
            for i, label in enumerate(("A", candidate, candidate, "A")):
                plan.append((f"{candidate}-r{repeat}-{i}-{label}", label))
    return plan


def sun_plan(case, single_mode=None):
    """54c3e32f sun-legacy-abba. Each P1 policy stays fixed across both paths."""
    if single_mode:
        return [(f"{case}/single-{single_mode}", case, single_mode)]
    result = []
    for policy in (("A", "SC", "Nanite", "both") if case == "all" else (case,)):
        result.extend((f"{policy}/aa-{n}-legacy", policy, "legacy") for n in (1, 2))
        for repeat in (1, 2):
            for i, mode in enumerate(("legacy", "probes", "probes", "legacy")):
                arm = "A" if mode == "legacy" else "B"
                result.append((f"{policy}/r{repeat}-{i}-{arm}-{mode}", policy, mode))
    return result


def sun_settings(config, mode):
    # Derive the original frame-only, non-bounce profile from the shared
    # V5 environment. Restore the default visibility, radiosity and SC budgets.
    settings = dict(config, PRIMAL_VK_BOUNCE_TIMESTAMPS="1", PRIMAL_VK_WORLD_BOUNCE_SPACING="16",
                    PRIMAL_VK_WORLD_LIGHTS="1" if mode == "probes" else "0")
    for name in ("PRIMAL_VK_WORLD_BOUNCE_SAMPLES", "PRIMAL_VK_WORLD_BOUNCE_REUSE",
                 "PRIMAL_GI_VIS_DIVISOR", "PRIMAL_SC_RADIOSITY_STRIDE", "PRIMAL_SC_BUDGET"):
        settings.pop(name)
    if mode == "legacy":
        for name in ("RECEIVER_CACHE", "SCREEN_CACHE", "DEPTH_REUSE", "INTERVALS"):
            settings.pop("PRIMAL_VK_SUN_" + name)
    return settings


def sun_policy(log, config):
    observations = re.findall(r"\[P1\] sc_requested=([01]) sc_effective=([01]) "
                              r"nanite_requested=([01]) nanite_effective=([01])\b", log)
    if len(observations) != 2 or observations[0] != observations[1]:
        raise ValueError("missing or inconsistent single-sun policies before/after warmup")
    sc, actual_sc, nanite, actual_nanite = observations[0]
    if (sc, nanite) != (config["PRIMAL_P1_SC"], config["PRIMAL_P1_NANITE"]):
        raise ValueError("host did not request the selected P1 policy")
    return {"sc_requested": sc == "1", "sc_effective": actual_sc == "1",
            "nanite_requested": nanite == "1", "nanite_effective": actual_nanite == "1",
            "fallback": [name for name, requested, effective in
                         (("SC", sc, actual_sc), ("Nanite", nanite, actual_nanite))
                         if requested == "1" and effective == "0"]}


def sun_observation(log, config, metrics, policy):
    legacy = metrics["mode"] == "legacy"
    # Legacy Surface Cache always retains all six atlases. A probes fallback
    # or an ineffective Nanite policy is not a measured candidate.
    expected_sc = policy["sc_requested"] and not legacy
    if policy["sc_effective"] != expected_sc or policy["nanite_effective"] != policy["nanite_requested"]:
        raise ValueError(f"unexpected policy or fallback in {metrics['mode']}: {policy}")
    initial = re.findall(r"\[P1\] sc_on_demand requested=(\d+) effective=(\d+) atlas_ledger_live=(\d+)"
                         r" owner_live_handles=(\d+) owner_live_bytes=(\d+)", log)
    count = 0 if expected_sc else 6
    expected = (int(policy["sc_requested"]), int(expected_sc), count, count, count * 2048 * 2048 * 8)
    if not initial or any(tuple(map(int, row)) != expected for row in initial):
        raise ValueError("missing initial SC allocation or fallback evidence")
    if (f"[WorldLightFixture] loaded lights=1 file={config['PRIMAL_TEST_LIGHT_FILE']}" not in log
            or f"[OfflineSDFMerger] Loaded cache: {config['PRIMAL_SDF_CACHE_PATH']}" not in log
            or "[Part37] IBL wired to pipeline" not in log or "[SC_P4] indirect block: on=true" not in log
            or "[SurfaceCache] LightEval dispatch:" not in log):
        raise ValueError("missing single sun, SDF, IBL or SC lighting evidence")
    # Producer-specific receipts. The single-sun shadow branch only runs
    # without world lights. A non-empty sun table requires the world snapshot.
    startup = log.partition("[FRAME_TIMING] frame=120 ")[0]
    bounds = re.search(r"\[WorldSunBounds\] digest=\d+ bytes=[1-9]\d* generation=\d+", startup)
    if (("[SC_SHADOW] dispatching" in startup) != legacy or bool(bounds) == legacy or
            (legacy and "[WorldSunBounds]" in log) or (not legacy and "[SC_SHADOW] dispatching" in log)):
        raise ValueError("single-sun renderer does not match the selected path")
    if (set(metrics["gpu_ms"]) != {"FrameCommandBuffer"} or
            re.search(r"\[WorldBounceReference\]|\[CamScript\]|\[LUMEN_COMPARE\]|captured to |"
                      r"\bVUID[-:]|VK_ERROR_|device[ _-]*(?:lost|removed|hung)", log, re.I)):
        raise ValueError("unexpected bounce, diagnostics, camera script or Vulkan error")
    frame_ids = [int(f) for f in re.findall(r"\[FRAME_TIMING\] frame=(\d+) [^\n]*?\btiming_only=1\b", log)
                 if 120 <= int(f) < 720]
    updates = [(int(f), int(n), int(v)) for f, n, v in re.findall(
        r"\[DDGI_FAR_FRAME\] native_frame=(\d+) near_count=(\d+) far_count=(\d+)", log) if 120 <= int(f) < 720]
    if frame_ids != list(range(120, 720)) or updates != [(f, 220, 2048) for f in range(120, 720)]:
        raise ValueError("expected 600 timing-only frames with 220 near and 2048 far probe updates")
    contract = metrics["render_contract"]
    passes = contract["passes"]
    if (not contract.get("camera") or contract["direct_light_color"] != [3.0, 2.64, 2.16] or
            contract["ddgi_probe_light_color"] != [4.5, 3.96, 3.24] or contract["sc_direct_scale"] != 50 or
            passes["render"] != [1920, 1080] or passes["shadow"]["map_resolution"] != 2048 or
            passes["shadow"]["cascades"] != 4 or passes["sc_atlas"]["size"] != 2048 or
            passes["sc_atlas"]["cards"] != 436 or passes["ddgi"]["probe_counts"] != [14, 7, 9] or
            contract["exposure"]["ev"] != 0 or contract["exposure"]["adapt_enabled"] is not False or
            "240x135 = 32400 probes, 16 rays/probe, downsample=8" not in metrics["screen_probes"]):
        raise ValueError("single-sun lighting or probe contract changed")
    return {"render_contract": contract, "screen_probes": metrics["screen_probes"]}


class IneligibleTimingWindow(ValueError):
    """Only an external overlap or invalid physical display record can be retried."""


def p1_window(log, config, run, metrics, sun=None):
    """Require both pre-warmup and post-warmup policy observations from this process."""
    from Tools.RenderBaseline import run_p1_native as native
    if ("[P1] validation=0 timing=1" not in log or "Initialized with validation layers enabled" in log
            or "PRIMAL_P1_TRACE" in config or "[P1Nanite]" in log):
        raise ValueError("missing clean P1 timing mode or validation/capture active")
    scene = native.scene_observation(log, "vulkan")
    if sun is not None:
        if scene["meshes"] != 393 or scene["proxies"] != 393:
            raise ValueError("incomplete single-sun Sponza geometry")
        scene.update(sun_observation(log, config, metrics, sun))
    else:
        strategy = re.findall(r"\[P1\] sc_requested=([01]) sc_effective=([01]) "
                              r"nanite_requested=([01]) nanite_effective=([01])\b", log)
        sc, nanite = config["PRIMAL_P1_SC"], config["PRIMAL_P1_NANITE"]
        if strategy != [(sc, sc, nanite, nanite)] * 2:
            raise ValueError(f"missing or mismatched P1 policy before/after warmup: {strategy}")
        scene.update(native.v5_observation(log, "vulkan", config))
    driver = re.search(r"\[VulkanDevice\] Driver: ([^\r\n]+)", log)
    if (not driver or not scene["adapter"] or
            re.search(r"llvmpipe|lavapipe|swiftshader|software", scene["adapter"], re.I)):
        raise ValueError("unidentified or software Vulkan adapter")
    scene["driver"] = driver[1]
    if not metrics["valid_frame_window"] or metrics["expected"] != 600:
        raise ValueError("incomplete or invalid 600-frame CPU/GPU window")
    display = metrics["physical_display"]
    samples = {"cpu": metrics["host_ms"]["render_cpu_ms"], "gpu": metrics["gpu_ms"]["FrameCommandBuffer"]}
    if sun is None:
        samples["bounce"] = metrics["gpu_ms"]["WorldBounceReference"]
    if display["valid"] and display["interval_ms"]:
        samples["present"] = display["interval_ms"]
    if any(d["samples"] != 600 or not math.isfinite(d["p95"]) or d["p95"] <= 0 for d in samples.values()):
        raise ValueError("missing or invalid P1 time samples")
    if run["hardware_window"]["overlapping_engine_processes"]:
        raise IneligibleTimingWindow("overlapping rendering processes during P1 window")
    if sun is None and "present" not in samples:
        raise IneligibleTimingWindow("physical display timing unavailable or incomplete")
    return scene, {k: d["p95"] for k, d in samples.items()}


def p1_comparisons(windows):
    """Compare within each round against same-binary A/A scatter in milliseconds."""
    result = {}
    for i in range(2, len(windows), 4):
        block = windows[i:i + 4]
        candidate = block[1]["case"]
        comparison = {}
        for key in windows[0]["p95_ms"]:
            noise = abs(windows[0]["p95_ms"][key] - windows[1]["p95_ms"][key])
            a1, b1, b2, a2 = [r["p95_ms"][key] for r in block]
            a, b = (a1 + a2) / 2, (b1 + b2) / 2
            comparison[key] = {"a_ms": a, "b_ms": b, "delta_ms": b - a, "delta_pct": (b / a - 1) * 100,
                               "aa_spread_ms": noise, "outside_aa_spread": abs(b - a) > noise}
        result.setdefault(candidate, []).append(comparison)
    return result


# Exact 30.000 FPS frame budget (1000/30 ms = 33.333333... ms). On 60/120 Hz FIFO
# displays, 30 Hz vblank intervals land at 33.3330..33.3335 ms (4 x 8.333333 ms);
# allow 5 us of Mach/vblank clock rounding on physical present only (5th vblank is 41.67 ms).
V5_FRAME_BUDGET_MS = 1000.0 / 30.0
V5_PRESENT_BUDGET_MS = V5_FRAME_BUDGET_MS + 0.005


def over_v5_budget(p95):
    limits = {"cpu": V5_FRAME_BUDGET_MS, "gpu": V5_FRAME_BUDGET_MS, "present": V5_PRESENT_BUDGET_MS}
    return [k for k in ("cpu", "gpu", "present") if p95[k] > limits[k]]


def sun_comparisons(windows):
    """Reproduce bench-sun-legacy-abba-rollup.json per policy and per round."""
    results = {}
    for case in dict.fromkeys(w["case"] for w in windows):
        series = [w for w in windows if w["case"] == case]
        if ([(w["folder"], case, w["mode"]) for w in series] != sun_plan(case) or
                any(w["status"] != "measured" for w in series)):
            raise ValueError("incomplete or misordered single-sun A/A and A/B/B/A series")
        gpu = [w["p95_ms"]["gpu"] for w in series]
        noise = abs(gpu[0] - gpu[1])
        rounds = []
        for start in (2, 6):
            a1, b1, b2, a2 = gpu[start:start+4]
            a, b = (a1 + a2) / 2, (b1 + b2) / 2
            margin = 1.05 * a - b
            rounds.append({"legacy_ms": a, "probes_ms": b, "delta_pct": 100 * (b - a) / a,
                           "within_5pct": margin >= 0, "aa_overlaps_limit": noise > 0 and abs(margin) <= noise})
        results[case] = {"aa_gpu_spread_ms": noise, "rounds": rounds,
                         "legacy_fallback": series[0]["policy"]["fallback"],
                         "probes_fallback": series[3]["policy"]["fallback"],
                         "gate": ("regression" if any(not r["within_5pct"] for r in rounds) else
                                  "needs_retest" if any(r["aa_overlaps_limit"] for r in rounds) else "within_limit")}
    return results


def run_p1(args):
    # Keep the legacy executable entry independent of the RenderBaseline package.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from Tools.RenderBaseline import run_p1_native as native
    root, binary = args.output.resolve(), args.binary.resolve()
    workdir = (args.shader_root or ROOT).resolve()
    scene = (args.asset_dir or ROOT / "EngineTest/assets").resolve()
    root.mkdir(parents=True, exist_ok=False)
    cache = root / "v5-sdf.cache"
    sun = args.p1_sun_legacy
    plan = sun_plan(args.p1_case, args.mode) if sun else p1_plan(args.p1_case, args.p1_single)
    process_check = (
        f"sampled concurrent engine processes and host GPU/power telemetry (pre-window GPU idle gate <= {args.p1_gpu_idle_max}%)"
        if args.p1_gpu_idle_max is not None
        else "sampled concurrent engine processes and recorded host GPU/power telemetry (non-engine GPU contention observed, not gated)"
    )
    report = {"phase": "P1", "status": "failed", "p1_signed_off": False, "windows": [], "plan": plan,
              "trajectory": "moving" if args.moving_camera else "static", "binary": str(binary),
              "process_check": process_check,
              "rerun_command": shlex.join([sys.executable, str(Path(__file__).resolve()), str(root) + "-rerun",
                  "--binary", str(binary), "--shader-root", str(workdir), "--asset-dir", str(scene),
                  "--p1-case", args.p1_case, "--p1-timeout", str(args.p1_timeout),
                  "--p1-window-attempts", str(args.p1_window_attempts)]
                  + (["--p1-gpu-idle-max", str(args.p1_gpu_idle_max)] if args.p1_gpu_idle_max is not None else [])
                  + (["--p1-cooldown", str(args.p1_cooldown)] if args.p1_cooldown > 0 else [])
                  + (["--moving-camera"] if args.moving_camera else []) + (["--p1-single"] if args.p1_single else [])
                  + (["--p1-sun-legacy"] if sun else []) + (["--mode", args.mode] if sun and args.p1_single else []))}
    if sun:
        report.update(profile="54c3e32f/sun-legacy-abba", metric="FrameCommandBuffer GPU P95",
                      control="legacy", candidate="probes", max_increase_pct=5,
                      scope="fixed P1 requests, legacy SC fallback recorded separately, quality unmeasured")
    try:
        report.update(sha=native.git("rev-parse", "HEAD"), worktree_dirty=bool(native.git("status", "--porcelain")),
                      binary_sha256=native.digest(binary), model_sha256=native.digest(scene / "Sponza.model"))
        native.prepare_v5_assets(scene, cache, report)
        config = dict(native.V5_VULKAN, PRIMAL_FIXED_DT="0.016", SPGI_CAM_LOCK="1", SPONZA_MAX_FRAMES="723",
                      PRIMAL_TEST_ASSET_DIR=str(scene), PRIMAL_TEST_MODEL="Sponza.model", PRIMAL_SHADER_ROOT=str(workdir),
                      PRIMAL_TEST_LIGHT_FILE=str(native.V5_SUN), PRIMAL_SDF_CACHE_PATH=str(cache),
                      RHI_TEST_PLATFORM="vulkan", PRIMAL_P1_TIMING="1")
        if args.moving_camera:
            config["SPONZA_CAM_SCRIPT"] = "1"
        args.profile = "frame" if sun else "passes"
        args.present_timing = args.memory_budget = args.workload_audit = True
        if not any((workdir / "Engine/Graphics/Vulkan/shaders").rglob("*.spv")):
            raise ValueError("missing Vulkan shader modules")
        schedule = plan if sun else [(folder, case, "256") for folder, case in plan]
        for index, (folder, case, mode) in enumerate(schedule):
            if index > 0 and args.p1_cooldown > 0:
                time.sleep(args.p1_cooldown)
            args.mode = mode
            args.output = root / folder
            entry = {"folder": folder, "case": case, "status": "failed"}
            if sun:
                entry["mode"] = mode
            report["windows"].append(entry)
            native.write_json(root / "report.json", report)
            sc, nanite = native.CASES[case]
            settings = dict(config, PRIMAL_P1_SC=str(int(sc)), PRIMAL_P1_NANITE=str(int(nanite)))
            if sun:
                settings = sun_settings(settings, mode)
            for attempt in range(1, args.p1_window_attempts + 1):
                if args.p1_window_attempts > 1 or args.p1_gpu_idle_max is not None:
                    wait_for_idle_window(args.p1_timeout, args.p1_gpu_idle_max,
                                         check_engines=args.p1_window_attempts > 1)
                # Preserve the entire ineligible capture. Never replace individual
                # frames, a slow measurement or a failed workload/validation check.
                args.output = root / (folder if attempt == 1 else f"{folder}-try{attempt}")
                entry["capture"] = str(args.output.relative_to(root))
                print(f"P1 {report['trajectory']} {folder}", flush=True)
                run, metrics, log = capture_window(args, settings, scene, workdir, binary,
                                                   ["FrameCommandBuffer"] if sun else ["FrameCommandBuffer", "WorldBounceReference"])
                telemetry = run["hardware_window"].get("host_telemetry")
                if telemetry:
                    pre = telemetry.get("pre_window") or {}
                    pre_gpu = (pre.get("gpu") or {}).get("device_pct")
                    pre_pwr = pre.get("power") or {}
                    if (pre_gpu is not None and pre_gpu > 25) or pre_pwr.get("low_power_mode") or pre_pwr.get("thermal_warning"):
                        print(f"[P1HostWarning] {folder}: pre_gpu_pct={pre_gpu} power={pre_pwr}", file=sys.stderr, flush=True)
                for key in ("binary_sha256", "model_sha256", "lights_sha256", "vulkan_shader_manifest_sha256"):
                    if report.setdefault(key, run[key]) != run[key]:
                        raise ValueError(f"{key} changed during P1 series")
                if native.digest(cache) != report["sdf_sha256"]:
                    raise ValueError("host changed V5 cache")
                if sun:
                    entry["policy"] = sun_policy(log, settings)
                    entry["display_status"] = "measured" if metrics["physical_display"]["valid"] else "unavailable"
                try:
                    observed, p95 = p1_window(log, settings, run, metrics, entry.get("policy"))
                    break
                except IneligibleTimingWindow as error:
                    entry.setdefault("discarded", []).append({"capture": entry["capture"], "reason": str(error)})
                    native.write_json(root / "report.json", report)
                    if attempt == args.p1_window_attempts:
                        raise
                    print(f"Retaining invalid window {entry['capture']}: {error}", flush=True)
            if report.setdefault("scene", observed) != observed:
                raise ValueError("Vulkan device, driver or scene changed during P1 series")
            distributions = {"cpu": metrics["host_ms"]["render_cpu_ms"], "gpu": metrics["gpu_ms"]["FrameCommandBuffer"],
                             "bounce": metrics["gpu_ms"].get("WorldBounceReference"),
                             "present": metrics["physical_display"].get("interval_ms")}
            entry.update(status="measured", p95_ms=p95, near_far_updates=metrics["near_far_updates"],
                         p99_ms={k: distributions[k]["p99"] for k in p95},
                         sample_counts={k: distributions[k]["samples"] for k in p95},
                         host_telemetry=run["hardware_window"].get("host_telemetry"))
            if not sun:
                entry["over_33_33_ms"] = over_v5_budget(p95)
            native.write_json(root / "report.json", report)
            print(f"{folder} p95_ms={p95}", flush=True)
        pre_gpu_vals = [w["host_telemetry"]["pre_window"]["gpu"]["device_pct"]
                        for w in report["windows"]
                        if w.get("host_telemetry") and (w["host_telemetry"].get("pre_window") or {}).get("gpu")]
        post_gpu_vals = [w["host_telemetry"]["post_window"]["gpu"]["device_pct"]
                         for w in report["windows"]
                         if w.get("host_telemetry") and (w["host_telemetry"].get("post_window") or {}).get("gpu")]
        power_samples = [(w["host_telemetry"].get(phase) or {}).get("power") or {}
                         for w in report["windows"] if w.get("host_telemetry")
                         for phase in ("pre_window", "post_window")]
        report["host_telemetry_summary"] = {
            "max_pre_gpu_device_pct": max(pre_gpu_vals) if pre_gpu_vals else None,
            "max_post_gpu_device_pct": max(post_gpu_vals) if post_gpu_vals else None,
            "power_sources": sorted({p["power_source"] for p in power_samples if "power_source" in p}),
            "any_low_power_mode": any(p.get("low_power_mode") is True for p in power_samples),
            "any_thermal_warning": any(p.get("thermal_warning") is True for p in power_samples),
        }
        report["status"] = "measured"
        if not sun:
            report["budget_ms"] = round(V5_FRAME_BUDGET_MS, 6)
            report["present_budget_ms"] = round(V5_PRESENT_BUDGET_MS, 6)
            report["within_budget"] = all(not row["over_33_33_ms"] for row in report["windows"])
        if sun and not args.p1_single:
            report["comparisons"] = sun_comparisons(report["windows"])
            aa_pct = {}
            for case, comp in report["comparisons"].items():
                pair = [w["p95_ms"]["gpu"] for w in report["windows"] if w["case"] == case][:2]
                mean = (pair[0] + pair[1]) / 2
                aa_pct[case] = round(100.0 * comp["aa_gpu_spread_ms"] / mean, 3) if mean > 0 else 0.0
            report["host_telemetry_summary"]["sun_aa_spread_pct"] = aa_pct
            report["host_telemetry_summary"]["unstable_aa_policies"] = [k for k, v in aa_pct.items() if v > 5.0]
            gates = {r["gate"] for r in report["comparisons"].values()}
            if "regression" in gates:
                raise ValueError("single-sun GPU P95 increased by more than 5% in at least one round")
            if "needs_retest" in gates:
                report["status"] = "needs_retest"
                report["reason"] = "A/A scatter overlaps the single-sun 5% limit"
        elif not args.p1_single:
            first, second = report["windows"][:2]
            report["aa_spread_ms"] = {k: abs(v - second["p95_ms"][k]) for k, v in first["p95_ms"].items()}
            report["comparisons"] = p1_comparisons(report["windows"])
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
        report["status"] = "failed"
        report["reason"] = str(error)
        print(f"P1 failed: {error}", file=sys.stderr)
    finally:
        if cache.is_file() and native.digest(cache) == report.get("sdf_sha256"):
            cache.unlink()
        native.write_json(root / "report.json", report)
    return 0 if report["status"] == "measured" else 1


if __name__ == "__main__":
    sys.exit(main())

"""Opt-in Sponza P8B Vulkan integration. Run controls, entry, overload, timing, then quality. Use cut if F360 was exact.
Use a new output root and keep the same one for all stages. 'verify' is offline.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from sponza_routes import bench, dense_lights, native, settings

END = 416
N = END + 3
MODES = ("auto", "exact", "temporal")
DENSE = ((144, 248), (280, 384))
HISTORY = 1920 * 1080 * 28 * 2
# Rejected second allocation, retry after disarm, pressure veto, rapid reentry,
# change of light membership, then a second period after the prior pair retires.
PROBE = "0"*12 + "FFF" + "0"*6 + "1111B1111111" + "0"*10 + "1111" + "0"*10


def rows(log, tag):
    return [dict(re.findall(r"(\w+)=([^ ]+)", l)) for l in log.splitlines() if tag in l]


def transitions(seq):
    return [n for n in range(1, len(seq)) if seq[n] != seq[n-1]]


def validate(log, count, start, *, probe_fusion=False):
    scene = native.scene_observation(log, "vulkan")
    frames = rows(log, "[FRAME_TIMING] frame=")
    if (f"clean exit at frame {count}" not in log or
            (("[WorldBounceReference] grid=" in log) if probe_fusion else "order=one cache_capacity=0" not in log) or
            scene["meshes"] != 393 or scene["proxies"] != 393 or "[WorldLightAudit] hardware=1" not in log or
            "IBL wired to pipeline" not in log or "[OfflineSDFMerger] Loaded cache:" not in log or
            [int(r["frame"]) for r in frames] != list(range(count)) or
            any(r["submitted"] != "1" or (sys.platform == "darwin" and r.get("window_visible") != "1")
                for r in frames[start:])):
        raise ValueError("invalid scene, visibility or submission")
    return frames


def audit(log, count, expected=None):
    receipts = rows(log, "[P8B] frame=")
    if [int(r["frame"]) for r in receipts] != list(range(count)):
        raise ValueError("missing P8B receipts")
    seq = "".join(r["temporal"] for r in receipts)
    if expected is not None and seq != expected:
        raise ValueError(f"unmatched routes {seq} vs {expected}")
    releases = []
    for n, r in enumerate(receipts):
        active = seq[n] == "1"
        if r["ready"] != "1" or int(r["submitted"]) != n+1:
            raise ValueError(f"missing PSO or ticket F{n}")
        if (not active or not n or seq[n-1] != "1" or int(r["cut"])) and int(r["valid"]):
            raise ValueError(f"stale DI at F{n}")
        if active and (int(r["last"]) != n+1 or int(r["bytes"]) != HISTORY):
            raise ValueError(f"missing reservoir F{n}")
        if n and int(receipts[n-1]["bytes"]) and not int(r["bytes"]):
            last = int(receipts[n-1]["last"])
            if last > int(r["completed"]):
                raise ValueError(f"early retirement F{n}")
            releases.append(dict(frame=n, last=last, completed=int(r["completed"])))
    if int(receipts[-1]["bytes"]):
        raise ValueError("reservoir not retired")
    return dict(sequence=seq, changes=transitions(seq), releases=releases,
                temporal_frames=seq.count("1"), valid_frames=sum(int(r["valid"]) for r in receipts))


def allocation_events(log):
    def events(action):
        return collections.Counter((r["block"], r["offset"], r["bytes"]) for r in
                                   rows(log, "[VmaLifetime] "+action+" ") if r.get("name") == "DeferredLightReservoirs")
    create, release = events("create"), events("release")
    if not create or create != release:
        raise ValueError(f"unpaired reservoir allocations {create} {release}")
    return sum(create.values())


def launch(a, name, config, probe, *, probe_fusion=False):
    """No pass timing in the validation and pixel readback windows."""
    root = a.output/a.stage/name
    root.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("PRIMAL_", "SPONZA_", "SC_", "LUMEN_COMPARE_", "SPGI_", "DDGI_", "GI_", "RHI_TEST_"))}
    native.write_json(root/"environment.json", config)
    idle = bench.wait_for_idle_window(120, 35, consecutive=3)
    others = set()
    with (root/"render.log").open("x") as file:
        with subprocess.Popen([str(a.binary)], cwd=a.shader_root, env=env | config, stdout=file,
                              stderr=subprocess.STDOUT) as process:
            while process.poll() is None:
                others.update(bench.other_engine_processes(process.pid))
                try:
                    process.wait(timeout=.75)
                except subprocess.TimeoutExpired:
                    pass
    native.write_json(root/"host.json", dict(idle=idle, overlapping=sorted(others), returncode=process.returncode))
    log = (root/"render.log").read_text(errors="replace")
    if (process.returncode or others or "synchronization validation enabled" not in log or
            "SYNC-HAZARD" in log or "Validation Error" in log):
        raise ValueError(f"invalid validation window at {root}")
    validate(log, int(config["SPONZA_MAX_FRAMES"]), 8 if probe else 120, probe_fusion=probe_fusion)
    return log


def run(a):
    root = a.output
    lamps = root/"courtyard.txt"
    manifest = dict(base=native.git("rev-parse", "HEAD"), binary=bench.digest(a.binary),
                    model_sha256=bench.digest(a.assets/"Sponza.model"), courtyard=bench.digest(lamps))
    with tempfile.TemporaryDirectory(dir=root, prefix="sdf-") as tmp:
        cache = Path(tmp)/"sponza.sdf.cache"
        native.prepare_v5_assets(a.assets, cache, manifest)
        native.write_json(root/(a.stage+"-inputs.json"), manifest)
        env = settings(a, "sun", cache, lamps)
        env.update(PRIMAL_VK_SUN_SCREEN_CACHE="0", PRIMAL_VK_LIGHT_SEED="17",
                   PRIMAL_TEST_STEP_LIGHT_FILE=str(lamps), PRIMAL_TEST_STEP_FRAME="145",
                   PRIMAL_TEST_STEP_RETURN_FRAME="249", PRIMAL_TEST_STEP_PERIOD="136", SPONZA_MAX_FRAMES=str(N))
        if a.stage == "timing":
            for mode in a.cases or MODES:
                opts = SimpleNamespace(output=root/"timing"/mode, frames=N, p1_case=True, p1_sun_legacy=False,
                                       p1_timeout=240, mode="256", profile="passes", present_timing=True,
                                       moving_camera=True, memory_budget=True, workload_audit=True,
                                       shadow_motion_lights=None, shadow_motion_door=None)
                flags = {"PRIMAL_P8B": "1"} if mode == "auto" else (
                    {"PRIMAL_VK_LIGHT_SAMPLING": "temporal"} if mode == "temporal" else {})
                print(mode, "idle", bench.wait_for_idle_window(120, 35, consecutive=3), flush=True)
                bench.capture_window(opts, env | flags, a.assets, a.shader_root, a.binary,
                                     ["FrameCommandBuffer", "DeferredLighting", "WorldBounceReference"])
                print(mode, json.dumps(timing(root, mode)), flush=True)
            return
        for key in ("PRIMAL_P1_TIMING", "SPONZA_TIMING_ONLY", "PRIMAL_VK_MEM_BUDGET_DIAG",
                    "PRIMAL_VK_PASS_TIMESTAMP_AUDIT", "PRIMAL_VK_BOUNCE_TIMESTAMPS", "PRIMAL_VK_PRESENT_TIMING"):
            env.pop(key)
        env.update(PRIMAL_VULKAN_SYNC_VALIDATION="1", PRIMAL_P8B_QUALITY="1")
        if a.stage == "overload":
            # Exceed the packed table limit without increasing the light
            # count at the receiver. Test fallback, not GPU throughput.
            extra = root/"over-limit.txt"
            extra.write_text(lamps.read_text() + "".join(
                f"{10000+i} 1 500 500 500 0 0 1 1 1 1 1 1 1 0 0\n" for i in range(3968)))
            seq = "0"*10 + "1"*10 + "0"*6
            env.update(PRIMAL_P8B="1", PRIMAL_P8B_REPLAY=seq, PRIMAL_TEST_LIGHT_FILE=str(lamps),
                       PRIMAL_TEST_STEP_LIGHT_FILE=str(extra), PRIMAL_TEST_STEP_FRAME="15",
                       PRIMAL_TEST_STEP_RETURN_FRAME="17", SPONZA_MAX_FRAMES=str(len(seq)))
            log = launch(a, "probe", env, True)
            # Hold exact through the first restored frame (source mismatch).
            results = audit(log, len(seq), "0"*10 + "1111000111" + "0"*6)
            frames = rows(log, "[FRAME_TIMING] frame=")
            if [int(f["wl_packed"]) for f in frames[13:17]] != [129,4097,4097,129]:
                raise ValueError("table overflow not exercised")
            native.write_json(root/"overload.json", results)
            print(results)
            return
        if a.stage in ("controls", "entry"):
            # Change group membership during temporal without changing density.
            extra = root/"changed.txt"
            extra.write_text(lamps.read_text().replace("8001 1 ", "9001 1 "))
            if a.stage == "entry":
                # The previous frame requested temporal for a different
                # population. Do not allocate until the source matches again.
                seq = "0"*10 + "1111" + "0"*6
                env.update(PRIMAL_P8B="1", PRIMAL_P8B_REPLAY=seq, PRIMAL_TEST_LIGHT_FILE=str(lamps),
                           PRIMAL_TEST_STEP_LIGHT_FILE=str(extra), PRIMAL_TEST_STEP_FRAME="11",
                           PRIMAL_TEST_STEP_RETURN_FRAME="16", SPONZA_MAX_FRAMES=str(len(seq)))
                log = launch(a, "probe", env, True)
                results = audit(log, len(seq), "0"*11 + "111" + "0"*6)
                draws = rows(log, "[P8B] frame=")
                frames = rows(log, "[FRAME_TIMING] frame=")
                if (draws[10]["request"] != "1" or int(draws[10]["bytes"]) or
                        frames[9]["wl_ids"] == frames[10]["wl_ids"]):
                    raise ValueError("cold entry across light groups not exercised")
                native.write_json(root/"entry.json", results)
                print(results)
                return
            env.update(PRIMAL_P8B="1", PRIMAL_P8B_REPLAY=PROBE, PRIMAL_P1_VMA_EVENTS="1",
                       PRIMAL_TEST_LIGHT_FILE=str(lamps), PRIMAL_TEST_STEP_LIGHT_FILE=str(extra),
                       PRIMAL_TEST_STEP_FRAME="30", PRIMAL_TEST_STEP_RETURN_FRAME="32", SPONZA_MAX_FRAMES=str(len(PROBE)))
            log = launch(a, "probe", env, True)
            results = audit(log, len(PROBE), PROBE.replace("F","0").replace("B","0"))
            receipts = rows(log, "[P8B] frame=")
            if (log.count("[P8BAllocation] history unavailable") != 1 or
                    any(receipts[n]["valid"] != "0" for n in (29, 31)) or
                    any(receipts[n]["valid"] != "1" for n in (28, 30, 32))):
                raise ValueError("allocation failure or light identity transition not exercised")
            results["vma_pairs"] = allocation_events(log)
            native.write_json(root/"controls.json", results)
            print(results)
            return
        if a.stage == "cut":
            # Separate gap probe when the automatic timing route was exact at F360.
            seq = "0"*10+"1"*20+"0"*9
            for k in ("SPONZA_CAM_SCRIPT", "PRIMAL_TEST_STEP_LIGHT_FILE", "PRIMAL_TEST_STEP_PERIOD"):
                env.pop(k)
            env.update(PRIMAL_P8B="1", PRIMAL_P8B_REPLAY=seq, SPONZA_MAX_FRAMES=str(len(seq)),
                       PRIMAL_TEST_LIGHT_FILE=str(lamps), PRIMAL_TEST_STEP_FRAME="19",
                       PRIMAL_TEST_STEP_RETURN_FRAME="25", SPGI_CAM="-12.5,1.7,-0.7,14,2",
                       PRIMAL_TEST_STEP_CAMERA="10,2.5,-6,10,178", PRIMAL_VK_DI_AUDIT="1",
                       LUMEN_COMPARE_RAW_STARTUP="1", LUMEN_COMPARE_FRAMES="18,19,20,24,25,26",
                       LUMEN_COMPARE_PASSES="DeferredLighting", LUMEN_COMPARE_DIR=str(root/"cut/probe"),
                       LUMEN_COMPARE_TEXTURE_ROIS="DeferredLighting/DeferredOutput@800,450,320,180")
            log = launch(a, "probe", env, True)
            results = audit(log, len(seq), seq)
            draws = rows(log, "[P8B] frame=")
            if any(draws[f]["cut"] != "1" or draws[f]["valid"] != "0" for f in (18,24)):
                raise ValueError("no cold start at camera cut")
            native.write_json(root/"cut.json", results)
            print(results)
            return
        seq = timing(root, "auto")["route"]["sequence"]
        first, out, second, off = transitions(seq)
        selected = sorted(set([*range(first-1, first+16), out-1, out, out+1, out+4,
                               second-1, second, second+1, *range(358, 365), off-1, off, off+1, off+4]))
        env.update(LUMEN_COMPARE_RAW_STARTUP="1", LUMEN_COMPARE_FRAMES=",".join(str(i+1) for i in selected),
                   LUMEN_COMPARE_PASSES="DeferredLighting,ToneMappingPass",
                   LUMEN_COMPARE_TEXTURE_ROIS="DeferredLighting/DeferredOutput@800,450,320,180;"
                                             "ToneMappingPass/ToneMapping_Output@800,450,320,180")
        for name in a.cases or ("auto","exact"):
            path = root/"quality"/name
            flags = dict(PRIMAL_P8B="1", PRIMAL_P8B_REPLAY=seq, PRIMAL_VK_DI_AUDIT="1",
                         PRIMAL_P1_VMA_EVENTS="1") if name == "auto" else {}
            log = launch(a, name, env | flags | dict(LUMEN_COMPARE_DIR=str(path), SPONZA_CAPTURE_DIR=str(path)), False)
            if name == "auto":
                summary = audit(log, N, seq)
                summary["vma_pairs"] = allocation_events(log)
                native.write_json(path/"audit.json", summary)
            print(name, "captured", len(selected), flush=True)


def timing(root, mode):
    path = root/"timing"/mode
    run = json.loads((path/"run.json").read_text())
    m = json.loads((path/"metrics.json").read_text())
    log = (path/"render.log").read_text(errors="replace")
    frames = validate(log, N, 120)
    if (run["returncode"] or run["hardware_window"]["overlapping_engine_processes"] or
            not m["valid_frame_window"] or not m["physical_display"]["valid"] or m["expected"] != END-120 or
            m["near_far_updates"] != {"(220, 0)": END-120} or
            ("proposal=temporal" in log) != (mode == "temporal")):
        raise ValueError(f"invalid timing window {mode}")
    history = {int(x["source_frame"]) for x in rows(log, "[VK_PASS_TIMESTAMP_AUDIT]")
               if x.get("pass") == "PrepareDeferredLightHistory" and x.get("status") == "accepted"}
    route = audit(log, N) if mode == "auto" else None
    for f in range(120, END):
        dense = any(first <= f < last for first, last in DENSE)
        if frames[f]["wl_packed"] != ("129" if dense else "1"):
            raise ValueError(f"wrong light count at {f}")
        if route and ((f in history) != (route["sequence"][f]=="1")):
            raise ValueError(f"history pass and PSO disagree F{f}")
    if route:
        changes = route["changes"]
        if (len(changes) != 4 or any(not lo < on < hi or off != hi
                for (lo, hi), on, off in zip(DENSE, changes[::2], changes[1::2]))):
            raise ValueError(f"unsteady automatic route {changes}")
    display = m["physical_display"]
    g = m["gpu_ms"]
    return dict(route=route, gpu_ms=g["FrameCommandBuffer"], direct_ms=g["DeferredLighting"],
                cpu_ms=m["host_ms"]["render_cpu_ms"], present_ms=display["interval_ms"],
                peak_mib=m["device_local_heap_observations"]["0"]["max_used"]["used_mib"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("stage", choices=("controls","entry","overload","timing","quality","cut","verify"))
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--assets", type=Path, default=bench.ROOT/"EngineTest/assets")
    ap.add_argument("--cases", nargs="+", choices=MODES)
    a = ap.parse_args()
    a.output = a.output.resolve()
    if a.stage == "quality" and "temporal" in (a.cases or []):
        ap.error("quality pairs auto and exact")
    if a.stage != "verify":
        a.binary = a.binary.resolve(strict=True)
        a.shader_root = a.binary.parent
        a.assets = a.assets.resolve(strict=True)
        a.output.mkdir(exist_ok=True, parents=True)
        fixture = a.output/"courtyard.txt"
        if not fixture.exists():
            fixture.write_text(dense_lights())
        if fixture.read_text() != dense_lights():
            raise ValueError("courtyard changed")
        run(a)
    else:
        runs = [a.output/"timing"/k for k in MODES]
        manifests = [json.loads((p/"run.json").read_text()) for p in runs]
        for key in ("binary_sha256", "model_sha256", "lights_sha256", "vulkan_shader_manifest_sha256"):
            if len({m[key] for m in manifests}) != 1:
                raise ValueError(f"mismatched workload {key}")

        def workload(path):
            return [(r["wl_records"], r["camera_pose"], r["wl_near_updates"], r["wl_far_updates"])
                    for r in rows((path/"render.log").read_text(errors="replace"), "[FRAME_TIMING] frame=")[120:END]]
        reference = workload(runs[0])
        if any(workload(p) != reference for p in runs[1:]):
            raise ValueError("effective lights, pose or update counts differ")
        native.write_json(a.output/"summary.json", {k:timing(a.output, k) for k in MODES})

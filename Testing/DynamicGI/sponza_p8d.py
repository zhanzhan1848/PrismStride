"""Vulkan Sponza P8D. Use a fresh OUT, first timing then quality.
python3 -B Testing/DynamicGI/sponza_p8d.py OUT timing --binary BIN --assets ASSETS
Use --conflict for the separate static window. Stage probes replays the main GI tiers without the V5 diffuse override.
Without variant flags, use the regular optimized build. Flags select isolated
ablations under OUT, enabling just the listed options. --dense-points adds
the experimental near-light temporal guard.
--coherent-bounce retains the same V5 rays and groups receivers by azimuth.
--paired-points additionally schedules independent pairs on the exact path.
In quality and verify, --reference OLD reuses the OLD/quality/locked schedule.
Add --replay-temporal to replay OLD's static switch trace in OUT/forced.
The verify stage is offline. compare_p8d.py OUT checks the pixel captures.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
import tempfile
from types import SimpleNamespace

from sponza_p8b import audit, launch, rows, validate
from sponza_routes import bench, dense_lights, native, settings

N = 723
MODES = ("auto", "locked")
PASSES = ["FrameCommandBuffer", "DeferredLighting", "WorldBounceReference", "LumenDDGI", "LumenSurfaceCache"]


def log(path):
    return (path/"render.log").read_text(errors="replace")


def load(path):
    return json.loads(path.read_text())


def route(root, name):
    text = log(root/"timing"/name)
    return rows(text, "[P8D] frame=")


def conflict_lights():
    # Double work at identical incident energy, preserving the camera.
    lines = dense_lights().splitlines()
    out = lines[:2]
    for line in lines[2:]:
        row = line.split()
        row[11] = str(float(row[11]) / 2)
        out.append(" ".join(row))
        row[0] = str(int(row[0]) + 128)
        out.append(" ".join(row))
    return "\n".join(out) + "\n"


def samples(root, conflict):
    if conflict:
        frames = {144, 174, 175, 190, 191, 192, 193, 194, 197, 215}
        for r in route(root, "auto"):
            if r["action"] == "temporal":
                f = int(r["frame"])
                frames.update((f-1, f, f+1, f+4))
        return sorted(frames)
    # A small paired region at the known highlights and around actual actions.
    frames = {144, 162, 177, 178, 251, 303, 304, 359, 360, 379, 464, 556, 557, 623, 624, 640, 718}
    for r in route(root, "auto"):
        f = int(r["frame"])
        if 120 <= f < 715 and r["action"] != "none":
            frames.update((f-1, f, f+1, f+4))
    return sorted(frames)


def probe_frames(root):
    keep = {303, 304, 305, 359, 360, 364, 464, 557, 718}
    for r in route(root, "auto"):
        f = int(r["frame"])
        if r["action"] in ("gi_up", "gi_down") and 120 <= f < 715:
            keep.update((f-1, f, f+1, f+4))
    return sorted(keep)


def dense_shaders(a):
    # Only the near-light experiment needs the private WLD1 variant.
    # The regular bounce shader retains explicit and cached higher orders.
    shaders = Path("Engine/Graphics/Vulkan/shaders")
    root = a.output/"dense"
    target = root/shaders
    if a.stage == "timing" and not target.exists():
        shutil.copytree(a.binary.parent/shaders, target)
    atlas = ["PRIMAL_WORLD_SHADOW_ATLAS"]
    temporal = atlas + ["PRIMAL_WORLD_LIGHT_SAMPLING", "PRIMAL_WORLD_LIGHT_TEMPORAL"]
    coherent = int(a.coherent_bounce)
    paired = int(a.paired_points)
    bounce = [f"PRIMAL_GI_COHERENT_BVH={coherent}", f"PRIMAL_GI_GROUP_AZIMUTH={coherent}",
              f"PRIMAL_GI_PAIRED_POINTS={paired}"]
    exact = atlas + [f"PRIMAL_GI_PAIRED_POINTS={paired}"]
    variants = [
        ("Forward/DeferredLighting.frag", "Forward/DeferredLighting_world_atlas.frag.spv", exact),
        ("Lumen/WorldBounceReference.comp", "Lumen/WorldBounceReference.comp.spv", bounce),
    ]
    if a.dense_points:
        variants.append(("Forward/DeferredLighting.frag",
                         "Forward/DeferredLighting_world_atlas_p8d_dense_temporal_sample.frag.spv",
                         temporal + ["PRIMAL_P8D_DENSE_POINTS"]))
    hashes = {}
    for source, name, defines in variants:
        if a.stage == "timing":
            subprocess.run(["glslangValidator", "--quiet", "-V",
                            *("-D"+d for d in defines), bench.ROOT/shaders/source, "-o", target/name], check=True)
        hashes[name] = bench.digest(target/name)
    a.shader_root = root
    return hashes


def run(a):
    root = a.output
    lamps = root/"courtyard.txt"
    fixture = conflict_lights() if a.conflict else dense_lights()
    count = 227 if a.conflict else N
    if not lamps.exists():
        lamps.write_text(fixture)
    if lamps.read_text() != fixture:
        raise ValueError("courtyard changed")
    manifest = dict(base=native.git("rev-parse", "HEAD"), binary=bench.digest(a.binary),
                    model_sha256=bench.digest(a.assets/"Sponza.model"), courtyard=bench.digest(lamps))
    if a.dense_points or a.coherent_bounce or a.paired_points:
        manifest["dense_shaders"] = dense_shaders(a)
    with tempfile.TemporaryDirectory(dir=root, prefix="sdf-") as tmp:
        cache = Path(tmp)/"sponza.sdf.cache"
        native.prepare_v5_assets(a.assets, cache, manifest)
        if a.stage != "timing" and manifest != load(root/"timing-inputs.json"):
            raise ValueError("use the same build and assets as timing")
        native.write_json(root/(a.stage+"-inputs.json"), manifest)
        env = settings(a, "sun", cache, lamps)
        env.pop("PRIMAL_GI_FIXED_SCALE")
        env.update(PRIMAL_VK_SUN_SCREEN_CACHE="0", PRIMAL_VK_LIGHT_SEED="17",
                   PRIMAL_TEST_STEP_LIGHT_FILE=str(lamps), PRIMAL_TEST_STEP_FRAME="145",
                   PRIMAL_TEST_STEP_RETURN_FRAME="305", PRIMAL_TEST_STEP_PERIOD="320",
                   PRIMAL_P8B="1", SPONZA_MAX_FRAMES=str(count))
        if a.conflict:
            env.pop("SPONZA_CAM_SCRIPT")
            env.update(PRIMAL_GI_FIXED_SCALE="1.0", SPGI_CAM="-12.5,1.7,-0.7,14,2")
        for name in a.cases or (("auto",) if a.conflict and a.stage == "timing" else MODES):
            flags = env.copy()
            if a.dense_points and name == "auto":
                flags["PRIMAL_P8D_DENSE_POINTS"] = "1"
                if a.stage == "quality":
                    flags["PRIMAL_VK_DI_AUDIT"] = "1"
            if name == "locked":
                flags.update(PRIMAL_GI_FIXED_SCALE="1.0", PRIMAL_VK_LIGHT_SAMPLING="exact")
            if a.stage == "timing":
                flags.update(PRIMAL_P8D="1", PRIMAL_P8D_TEST_CEILING="1")
                opts = SimpleNamespace(output=root/"timing"/name, frames=count, p1_case=True, p1_sun_legacy=False,
                                       p1_timeout=240, mode="256", profile="passes", present_timing=True,
                                       moving_camera=not a.conflict, memory_budget=True, workload_audit=True,
                                       shadow_motion_lights=None, shadow_motion_door=None)
                print(name, "pre-launch GPU %", bench.wait_for_idle_window(120, 35, consecutive=3), flush=True)
                _, _, text = bench.capture_window(opts, flags, a.assets, a.shader_root, a.binary, PASSES)
                validate(text, count, 120)
                print(name, [(x["frame"], x["action"]) for x in route(root, name) if x["action"] != "none"], flush=True)
            else:
                for key in ("PRIMAL_P1_TIMING", "SPONZA_TIMING_ONLY", "PRIMAL_VK_MEM_BUDGET_DIAG",
                            "PRIMAL_VK_PASS_TIMESTAMP_AUDIT", "PRIMAL_VK_BOUNCE_TIMESTAMPS", "PRIMAL_VK_PRESENT_TIMING"):
                    flags.pop(key)
                probes = a.stage == "probes"
                output = root/"probes" if probes else root/"forced" if a.replay_temporal else root
                path = output/"quality"/name
                selected = probe_frames(root) if probes else samples(root, a.conflict)
                if a.reference:
                    selected = sorted(int(f.parent.name[6:])-1 for f in
                                      (a.reference/"quality/locked").glob("frame-*/capture.json"))
                    if not selected:
                        raise ValueError("missing reference captures")
                if probes:
                    flags.pop("PRIMAL_VK_WORLD_BOUNCE_SAMPLES")
                    flags.pop("PRIMAL_VK_WORLD_BOUNCE_REUSE")
                    flags["PRIMAL_VK_LIGHT_SAMPLING"] = "exact"
                policy = route(a.reference if a.replay_temporal else root, "auto" if a.conflict else name)
                seq = "".join(x["temporal"] for x in policy) if not probes and name == "auto" else "0"*count
                flags.update(PRIMAL_VULKAN_SYNC_VALIDATION="1", PRIMAL_P8B_QUALITY="1",
                             PRIMAL_P8B_REPLAY=seq,
                             PRIMAL_P8D_REPLAY_GI="".join(str(round(1/float(x["scale"]))) for x in policy),
                             LUMEN_COMPARE_DIR=str(path), SPONZA_CAPTURE_DIR=str(path), LUMEN_COMPARE_RAW_STARTUP="1",
                             LUMEN_COMPARE_FRAMES=",".join(str(f+1) for f in selected),
                             LUMEN_COMPARE_PASSES="DeferredLighting,FusionIndirect,ToneMappingPass",
                             LUMEN_COMPARE_TEXTURE_ROIS="DeferredLighting/DeferredOutput@800,450,320,180;"
                               "FusionIndirect/FusionIndirect@800,450,320,180;ToneMappingPass/ToneMapping_Output@800,450,320,180")
                if a.coherent_bounce:
                    flags["PRIMAL_WORLD_BOUNCE_AUDIT"] = "1"
                    flags["LUMEN_COMPARE_PASSES"] += ",WorldBounce.Work"
                replay = SimpleNamespace(**vars(a))
                replay.output, replay.stage = output, "quality"
                launch(replay, name, flags, False, probe_fusion=probes)
                print(name, "paired ROI frames", len(selected), flush=True)


def timing_report(root, name, conflict):
    path = root/"timing"/name
    run, metrics, text = load(path/"run.json"), load(path/"metrics.json"), log(path)
    n = 227 if conflict else N
    frames = validate(text, n, 120)
    grants, shadow, light = [rows(text, tag) for tag in ("[P8D] frame=", "[P8Shadow] frame=", "[P8B] frame=")]
    if (run["returncode"] or run["hardware_window"]["overlapping_engine_processes"] or
            not metrics["valid_frame_window"] or not metrics["physical_display"]["valid"] or
            any([int(r["frame"]) for r in group] != list(range(n)) for group in (grants, shadow, light))):
        raise ValueError("incomplete or interfered run")
    if name == "auto":
        audit(text, n, "".join(x["temporal"] for x in grants))
    changes = [(f, r["action"]) for f, r in enumerate(grants) if r["action"] != "none"]
    released, = [f for f, k in changes if k == "released"]
    block = 256 << 20
    # A faster exact path may never win enough votes. This is a valid
    # pressure-only trace, not evidence of an actual lighting conflict.
    pressure_only = (conflict
                     and all(x["temporal"] == "0" for x in grants)
                     and all(x["advice"] != "evaluate_temporal" for x in shadow[144:192]))
    if (released != (193 if conflict and not pressure_only else 192) or
            int(grants[released]["before"])-int(grants[released]["after"]) != block or
            int(grants[released]["returned"]) != block or sum(int(x["returned"]) for x in grants) != block):
        raise ValueError("no dedicated return on expected ticket")
    if pressure_only:
        if changes != [(192, "released")]:
            raise ValueError("unexpected pressure-only transition")
    elif conflict:
        if (changes[0][1] != "temporal" or sum(k == "temporal" for _, k in changes) != 1 or grants[192]["action"] != "exact" or
                grants[192]["pool"] != "wait_lighting" or light[192]["valid"] != "0"):
            raise ValueError("missing actual priority conflict")
    elif grants[495]["action"] != "restore":
        raise ValueError("P7 did not restore after 300 low samples")
    next_free = 0
    for f, (row, decision, draw) in enumerate(zip(grants, shadow, light)):
        dense = 144 <= f < 304 or 464 <= f < 624
        count = (257 if conflict else 129) if dense else 1
        fixed = name == "locked" or conflict
        if (int(row["changes"]) > 1 or int(row["cooldown"]) != max(0, next_free-f) or
                row["action"] in ("gi_up", "gi_down", "temporal", "restore") and f < next_free or
                row["action"] == "gi_up" and row["limit"] == "1"):
            raise ValueError(f"conflict or cooling F{f}")
        if f and ((row["proposed"] == "1") != (shadow[f-1]["advice"] == "evaluate_temporal")):
            raise ValueError(f"unmatched proposal F{f}")
        if int(row["changes"]):
            next_free = f + 17
        if (int(frames[f]["wl_packed"]) != count or row["temporal"] != draw["temporal"] or
                (decision["gi_owner"] == "fixed") != fixed or fixed and float(row["scale"]) != 1 or
                name == "locked" and (draw["ready"] != "0" or draw["bytes"] != "0" or row["manual_sampled"] != "0") or
                row["temporal"] == "1" and (row["moving"] == "1" or row["limit"] == "1")):
            raise ValueError(f"wrong workload, lock or actual mode F{f}")
        if f < 120:
            continue
        if (int(row["prefix"]) != int(light[f-1]["completed"]) or
                int(row["prefix"]) <= int(grants[f-1]["prefix"]) or
                (row.get("pool_budget", row["budget"]) != row.get("pool_native", row["native"])) != (192 <= f < 196) or
                int(row["limit"]) != (1 if 192 <= f < 495 else 2) or
                int(frames[f]["wl_near_updates"]) != int(882*float(row["scale"]))):
            raise ValueError(f"wrong ticket, ceiling, limit or GI work F{f}")
        if row["action"] == "temporal" and (int(shadow[f-1]["votes"]) < 12 or int(shadow[f-1]["samples"]) < 16):
            raise ValueError("unattributed lighting entry")

    _, intervals = bench.displayed_intervals(text, range(120, n-3))
    gpu = {(int(r["source_frame"]), r["pass"]): float(r["elapsed_ns"])/1e6
           for r in rows(text, "[VK_PASS_TIMESTAMP_AUDIT]") if r.get("status") == "accepted" and
           r.get("occurrence") == "0" and r["pass"] in PASSES + ["PrepareDeferredLightHistory"]}
    for f in range(120, n-3):
        if ((f, "PrepareDeferredLightHistory") in gpu) != (grants[f]["temporal"] == "1"):
            raise ValueError(f"actual history and selection disagree F{f}")

    def measure(a, b):
        window = range(a, b)
        stats = {key: bench.distribution([gpu[f, key] for f in window]) for key in PASSES}
        stats["render_cpu"] = bench.distribution([float(frames[f]["render_cpu_ms"]) for f in window])
        stats["present"] = bench.distribution([intervals[f] for f in window])
        stats["within_30fps"] = all(stats[k]["p95"] <= 1000/30 + (.005 if k == "present" else 0)
                                   for k in ("FrameCommandBuffer", "render_cpu", "present"))
        return stats
    phases = ({"before": (144, changes[0][0]), "temporal": (changes[0][0], 192), "pressure": (192, 224)} if conflict else
              {"moving": (144, 304), "restricted_sun": (304, 464), "static": (464, 624), "sun": (624, 720)})
    if pressure_only:
        phases = {"cold": (144, 160), "steady": (160, 192), "pressure": (192, 224)}
    return dict(changes=changes, block=block, total=measure(120, n-3),
                phases={k:measure(a,b) for k,(a,b) in phases.items()})


def verify(root, conflict, reference=None):
    if (root/"probes").exists() and load(root/"probes-inputs.json") != load(root/"timing-inputs.json"):
        raise ValueError("different probe build")
    if load(root/"timing-inputs.json") != load(root/"quality-inputs.json"):
        raise ValueError("mixed builds")
    if reference:
        previous = load(reference/"quality-inputs.json")
        new = load(root/"timing-inputs.json")
        if any(new[k] != previous[k] for k in ("model_sha256", "sdf_sha256", "courtyard", "lights_sha256")):
            raise ValueError("different reference assets")
    timed = ("auto",) if conflict or reference else MODES
    result = {k:timing_report(root, k, conflict) for k in timed}
    common = far_work = None
    for name in MODES:
        base = "auto" if conflict else name
        source = reference if reference and name == "locked" else root
        text = log(source/"timing"/base)
        replay = log(source/"quality"/name)
        a, b = (rows(s, "[FRAME_TIMING] frame=") for s in (text, replay))
        host = load(source/"quality"/name/"host.json")
        if host["returncode"] or host["overlapping"] or "SYNC-HAZARD" in replay or "[Vulkan validation] ERROR" in replay:
            raise ValueError("invalid replay")
        validate(replay, 227 if conflict else N, 120)
        workload = [(r["camera_pose"], r["wl_records"]) for r in a]
        if common and common != workload:
            raise ValueError("different inputs")
        common = workload
        draws = rows(replay, "[P8B] frame=")
        if name == "auto":
            audit(replay, len(a), "".join(r["temporal"] for r in route(root, base)))
        elif any(x["temporal"] != "0" or x["bytes"] != "0" for x in draws):
            raise ValueError("inexact control")
        for f in range(len(a)):
            for k in ("camera_pose", "wl_records", "wl_near_updates", "wl_far_updates", "wl_sc_budget"):
                if a[f][k] != b[f][k]:
                    raise ValueError(f"{name} replay mismatch F{f} {k}")
        observed = sorted(int(p.parent.name[6:])-1 for p in (source/"quality"/name).glob("frame-*/capture.json"))
        if observed != samples(reference or root, conflict):
            raise ValueError("missing image sample")
        if (root/"probes").exists():
            probe = root/"probes/quality"/name
            signals = log(probe)
            probe_host = load(probe/"host.json")
            if probe_host["returncode"] or probe_host["overlapping"] or "SYNC-HAZARD" in signals or "[Vulkan validation] ERROR" in signals:
                raise ValueError("invalid probe capture")
            validate(signals, N, 120, probe_fusion=True)
            probe_work = rows(signals, "[FRAME_TIMING] frame=")
            # WorldBounce suppresses far updates in the main trajectory.
            # Verify equal far work in this separate pair, not against V5.
            far = [r["wl_far_updates"] for r in probe_work]
            if far_work is not None and far != far_work:
                raise ValueError("different far-field updates in the probe pair")
            far_work = far
            if (any(r["temporal"] != "0" for r in rows(signals, "[P8B] frame=")) or
                    any(r[k] != t[k] for r,t in zip(a,probe_work)
                        for k in ("wl_near_updates","camera_pose","wl_records","wl_sc_budget")) or
                    sorted(int(f.parent.name[6:])-1 for f in probe.glob("frame-*/capture.json")) != probe_frames(root)):
                raise ValueError("bad probe replay")
    native.write_json(root/"summary.json", result)
    for name, report in result.items():
        print(name, report["changes"], "30fps", report["total"]["within_30fps"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("stage", choices=("timing", "quality", "probes", "verify"))
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--assets", type=Path, default=bench.ROOT/"EngineTest/assets")
    ap.add_argument("--conflict", action="store_true", help="short static 256-light contention window")
    ap.add_argument("--cases", nargs="+", choices=MODES)
    ap.add_argument("--dense-points", action="store_true", help="isolated near-light temporal guard")
    ap.add_argument("--coherent-bounce", action="store_true", help="interleave TLAS and BLAS work in the V5 one-bounce shader")
    ap.add_argument("--paired-points", action="store_true", help="issue two exact point evaluations at a time")
    ap.add_argument("--reference", type=Path, help="reuse a previous exact capture schedule for quality")
    ap.add_argument("--replay-temporal", action="store_true", help="force the reference's static temporal sequence")
    a = ap.parse_args()
    if a.reference and a.stage != "verify" and (a.stage != "quality" or a.cases != ["auto"]):
        ap.error("--reference requires quality --cases auto or verify")
    if a.replay_temporal and not (a.stage == "quality" and a.reference and a.conflict and a.dense_points):
        ap.error("--replay-temporal requires --dense-points --conflict --reference OLD")
    if a.dense_points and a.stage == "probes":
        ap.error("dense points apply to the V5 one-bounce trajectory")
    if a.conflict and a.stage == "probes":
        ap.error("use probes on the main trajectory")
    a.output = a.output.resolve()
    if a.stage == "verify":
        verify(a.output, a.conflict, a.reference)
    else:
        a.binary = a.binary.resolve(strict=True)
        a.shader_root = a.binary.parent
        a.assets = a.assets.resolve(strict=True)
        a.output.mkdir(exist_ok=True, parents=True)
        run(a)

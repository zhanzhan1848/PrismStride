"""Native WLG2 checks on an exported two-room world, no performance gate.

Use --cases full wlg2 for a first pair, then append other cases in the same OUT.
--analyze-only reuses the captured frames and does not launch the player.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
import subprocess
import uuid

from check_receivers import Frame
from light_scale import HEADER, RECORD
from p4_audit import CONSUMERS, compare_audits, read_audit
from p4_quality import (FAULT_BITS, LAYERS, MAIN_FAILURES, ROI, UPLOAD_FAILURES,
                        compare_rgb, rgb, verify_wlg2)

DEFAULT = ("full", "wlg2", "plain", "wlg1", "overflow", "truncated", "generation", "index", "allocation", "main_truncated")
# A static scene has no guaranteed upload on frame six, so do not offer a forced slice-map failure.
FAULTS = {**FAULT_BITS, "allocation": UPLOAD_FAILURES["allocation"], **MAIN_FAILURES}


def room_input(out, *, spot=True):
    """Reproduce the packaged on-screen room without needing an editor or the asset cache."""
    from player_bounce_room import BOXES, guid, make_materials
    assets = out / "_assets"
    assets.mkdir(exist_ok=True)
    make_materials(assets)
    text = ('# primal-runtime-scene v2\nscene "Rooms"\n'
            'env 0 0 0 0 0.7 0.75 0.8 10 200 0.01 0 0 0 0 0 2 1 0 0 0 0 0 0 0\n'
            f'entity\nidentity {guid("camera")}\nname "camera"\npos 2 1 -1.6\n'
            'rot 0.53690296 -0.6375488 0\nscl 1 1 1\ncamera 0 60 0.1 1000 1\nend\n')
    for name, lo, hi, color in BOXES:
        if name == "door":
            continue
        center = " ".join(f"{(a+b)/2:g}" for a, b in zip(lo, hi))
        scale = " ".join(f"{b-a:g}" for a, b in zip(lo, hi))
        text += (f'entity\nidentity {guid(name)}\nname "{name}"\npos {center}\nrot 0 0 0\n'
                 f'scl {scale}\nbuiltin box\ntex 0 "_assets/{color}.texture"\nend\n')
    if not spot:
        return text
    return text + (f'entity\nidentity {guid("spot")}\nname "spot"\npos -1.5 1.5 -0.1\nrot 0 0 0\nscl 1 1 1\n'
                   'light 2 61.035484 1 1 1 0 0.34906584 0.5235988 1 v2_rad_half 1 1\nend\n')


def scene_fixture(world, out):
    # Keep the packaged unbounded spot. Pairs of overlapping lamps in both
    # rooms exercise overflow, while distant finite lights must be culled.
    if world:
        source, = world.glob("data/*/*.primalrun")
        text = source.read_text().rstrip() + "\n"
        if not (out / "_assets").exists():
            shutil.copytree(source.parent / "_assets", out / "_assets")
    else:
        text = room_input(out)
    points = [(-1.5, 1.8, -.5, 4), (-1, 1, .8, 3), (1, 1.8, .3, 4),
              (1.6, 1.2, -.7, 3), (5, 1, 0, 2), (5.5, 1, 0, 2),
              (24, 1, 0, 1), (-28, 1, 0, 1)]
    for i, (x, y, z, radius) in enumerate(points):
        uid = uuid.uuid5(uuid.NAMESPACE_URL, f"primal:p4-metal/point-{i}")
        text += (f'entity\nidentity {uid}\nname "point-{i}"\npos {x} {y} {z}\n'
                 f'light 1 24 1 0.6 0.3 {radius} 0 0 1 v2_rad_half 0 1\nend\n')
    scene = out / "rooms.primalrun"
    if scene.exists():
        if scene.read_text() != text:
            raise ValueError("Use a fresh output for a different fixture")
    else:
        scene.write_text(text)
    return scene


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def capture_settings(player, dest, case, backend):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LUMEN_COMPARE_", "PRIMAL_", "DDGI_", "SPGI_", "SPONZA_", "GI_", "SC_"))}
    settings = dict(PRIMAL_RENDER_SCALE=".5", PRIMAL_TONE_ADAPT="0", PRIMAL_TONE_EV="0",
                    PRIMAL_WORLD_BOUNCE_SAMPLES="64", PRIMAL_WORLD_BOUNCE_SPACING="64",
                    PRIMAL_VK_WORLD_BOUNCE_REUSE="0", PRIMAL_VK_WORLD_SKY_SAMPLES="0",
                    PRIMAL_LIGHT_SHADOW_PAGES="0", PRIMAL_P4_LIGHT_AUDIT="1",
                    PRIMAL_VK_LIGHT_GRID="0" if case == "full" else "1",
                    PRIMAL_P4_WLG2="0" if case == "wlg1" else "1",
                    PRIMAL_VK_LIGHT_CELL_CAPACITY="1" if case == "overflow" else "32",
                    LUMEN_COMPARE_DIR=str(dest), LUMEN_COMPARE_FRAMES="6",
                    LUMEN_COMPARE_PASSES="WorldLight.Audit,SurfaceCache.WorldLights,DeferredLighting,FusionIndirect,FusionComposite",
                    LUMEN_COMPARE_TEXTURE_ROIS=";".join(label + "@" + ",".join(map(str, ROI))
                                                        for label in LAYERS.values()))
    if backend == "metal":
        settings["MTL_DEBUG_LAYER"] = "1"
    else:
        settings.update(PRIMAL_GI_VIS_DIVISOR="4", PRIMAL_SC_RADIOSITY_STRIDE="4")
        if backend == "d3d12":
            settings.update(PRIMAL_SHADER_ROOT=str(Path(__file__).resolve().parents[2]),
                            PRIMAL_P1_D3D12_SCENE="1", PRIMAL_D3D12_VALIDATION="1", PRIMAL_D3D12_ERROR_LOG="1",
                            PRIMAL_P1_D3D12_EXACT_GI="1", PRIMAL_P1_D3D12_EXACT_NANITE="1",
                            PRIMAL_P1_D3D12_STABLE_TABLES="1")
        else:
            settings.update(PRIMAL_SHADER_ROOT=str(player.parent), PRIMAL_VULKAN_SYNC_VALIDATION="1")
    if case == "plain":
        settings.pop("PRIMAL_P4_LIGHT_AUDIT")
    if case in FAULTS:
        settings["PRIMAL_P4_WLG2_FAULT"] = case
    return env, settings


def capture(player, scene, case, backend):
    dest = scene.parent / case
    dest.mkdir()
    env, settings = capture_settings(player, dest, case, backend)
    cmd = [str(player), "--backend", backend, "--world-gi", "--offscreen", "--debug", "--fixed",
           "--scene", str(scene), "--width", "1920", "--height", "1080", "--dryrun", "6"]
    print("capture", case, flush=True)
    log = dest / "player.log"
    with log.open("w") as f:
        code = subprocess.run(cmd, env=env | settings, stdout=f, stderr=subprocess.STDOUT, timeout=180).returncode
    save(dest / "run.json", dict(backend=backend, command=cmd, settings=settings, returncode=code,
                                 fixture_sha256=hashlib.sha256(scene.read_bytes()).hexdigest()))


def check_device(log, backend, case, *, require_gtx=True):
    if backend == "metal":
        if "Metal API Validation Enabled" not in log or "failed assertion" in log:
            raise ValueError("missing or failed Metal validation")
        return {"metal_validation": True}
    adapter = re.search(r"\[WorldLightAudit\] hardware=1 adapter=([^\r\n]+)", log)
    if require_gtx and case != "plain" and (not adapter or "GTX 1060" not in adapter[1]):
        raise ValueError("missing GTX 1060 hardware receipt")
    if backend == "d3d12":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from Tools.RenderBaseline.run_p1_native import d3d12_validation
        evidence = d3d12_validation(log)
    else:
        if ("[VulkanDevice] Initialized with validation layers enabled." not in log or
                "[VulkanDevice] synchronization validation enabled" not in log or
                "[Vulkan validation] ERROR:" in log or "VK_ERROR_DEVICE_LOST" in log):
            raise ValueError("missing Vulkan validation or validation error")
        evidence = {"sync_validation": True, "errors": 0}
    if adapter:
        evidence["adapter"] = adapter[1]
    return evidence


def analyze(out, cases, backend):
    report, audits, frames = {}, {}, {}
    for case in cases:
        path = out / case
        run = json.loads((path / "run.json").read_text())
        log = (path / "player.log").read_text(errors="replace")
        if run.get("backend", "metal") != backend or f"[player] active RHI backend={backend}" not in log or "[WorldLights] in-flight slot" in log:
            raise ValueError(f"unexpected backend or slot error in {path}")
        info = report[case] = dict(validation=check_device(log, backend, case))
        if case in MAIN_FAILURES:
            if run["returncode"] != 4 or MAIN_FAILURES[case] not in log or "[player] rendering failed" not in log:
                raise ValueError(f"missing rejected frame in {path}")
            info["outcome"] = "main_table_rejected"
            continue
        if run["returncode"]:
            raise ValueError(f"{backend} player failed in {path}")
        frame = frames[case] = Frame(path, 6)
        size = frame.resources["SurfaceCache.WorldLights", "table"]["bytes"]
        raw = frame.read("SurfaceCache.WorldLights", "table", f"{size}s")[0]
        ids = [r[16] for r in RECORD.iter_unpack(raw[HEADER.size:])]
        if len(ids) != HEADER.unpack_from(raw)[1] or len(ids) != 9:
            raise ValueError("expected one spot and eight point lights")
        info["table_sha256"] = hashlib.sha256(raw).hexdigest()
        if case == "plain":
            continue
        info["grid_words"] = frame.resources["WorldLight.Audit", "deferred"]["source_offset"] // 4
        audit = info["audit"] = audits[case] = read_audit(frame, ids)
        if any(not audit.get(k, {}).get("queries") for k in CONSUMERS):
            raise ValueError(f"missing consumer queries in {path}")
        if backend == "d3d12":
            # WLA2 word 9 is the actual ByteAddressBuffer SRV length on this backend.
            words = {q.pop("cached_or_projected") for q in audit.values()}
            if len(words) != 1:
                raise ValueError(f"consumer SRV lengths disagree in {case}")
            info["grid_words"] = words.pop()
        if case == "full":
            if any(q["queries"] != q["full"] for q in audit.values()):
                raise ValueError("explicit full traversal did not take precedence")
        elif case == "wlg1":
            if any(not q["in_grid"] or q["readable_count"] != len(ids) for q in audit.values()):
                raise ValueError("expected the original grid without WLG2 metadata")
        else:
            info["rejected_by"] = verify_wlg2(audit, case if case in FAULTS else None)
            route = {"wlg2": "in_grid", "overflow": "overflow"}.get(case)
            if route and any(not q[route] for q in audit.values()):
                raise ValueError(f"expected {route} on all three paths in {case}")
        print(case, {k: (q["queries"], q["in_grid"], q["overflow"], q["fallback_mask"])
                     for k, q in audit.items()})
    if "truncated" in frames and "wlg2" in frames:
        if report["truncated"]["grid_words"] + 1 != report["wlg2"]["grid_words"]:
            raise ValueError("expected the effective grid prefix to be one word short")
    if "full" in frames:
        for case, frame in frames.items():
            if case == "full":
                continue
            info = report[case]
            if info["table_sha256"] != report["full"]["table_sha256"]:
                raise ValueError(f"light snapshot changed in {case}")
            linear = info["probe_linear"] = {}
            if case != "plain":
                info["matched"] = compare_audits(audits["full"], audits[case], allow_fallback=True, linear=linear)
                if not all(info["matched"].values()):
                    raise ValueError(f"incomplete probe coverage for {case}: {info['matched']}")
            info["roi"] = {k: compare_rgb(rgb(frames["full"], v), rgb(frame, v), case) for k, v in LAYERS.items()}
            if any(m["max_relative"] > 1e-4 for m in [*linear.values(), info["roi"]["direct"]]):
                raise ValueError(f"direct linear lighting mismatch in {case}")
            print(case, "matched", info.get("matched", "no audit"), "direct", info["roi"]["direct"]["max_relative"])
    save(out / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--backend", choices=("metal", "vulkan", "d3d12"), default="metal")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--world", type=Path)
    parser.add_argument("--cases", nargs="+", choices=tuple(dict.fromkeys((*DEFAULT, *FAULTS))))
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if not args.analyze_only:
        if not args.binary:
            parser.error("capture requires --binary")
        out.mkdir(parents=True, exist_ok=True)
        scene = scene_fixture(args.world.resolve() if args.world else None, out)
        for case in args.cases or DEFAULT:
            capture(args.binary.resolve(), scene, case, args.backend)
    cases = sorted(p.parent.name for p in out.glob("*/run.json"))
    analyze(out, args.cases if args.analyze_only and args.cases else cases, args.backend)


if __name__ == "__main__":
    main()

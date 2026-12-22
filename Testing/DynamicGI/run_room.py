"""Replay a cooked two_room.py fixture through the Vulkan production render graph."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--render-scale", type=float, default=0.5)
    p.add_argument("--frame", type=int, default=48)
    p.add_argument("--reuse", action="store_true", help="reuse only exact matches of verified static world-space input")
    p.add_argument("--spacing",type=int,choices=[16,32,48,64],default=16,help="native pixels per one-bounce quadrature receiver")
    p.add_argument("--sc-pages",type=int,help="ceiling on steady-state Surface Cache pages updated per frame")
    p.add_argument("--native-1080", action="store_true", help="request and verify 1920x1080 render and present textures")
    p.add_argument("--passes", default="DeferredLighting")
    initial = p.add_mutually_exclusive_group()
    initial.add_argument("--dark", action="store_true", help="submit an explicit empty light list")
    initial.add_argument("--lights", type=Path, help="initial world-lights-v1 file")
    p.add_argument("--light-trajectory", type=Path, help="world-light-trajectory-v1 replay starting at --lights")
    bounce = p.add_mutually_exclusive_group()
    bounce.add_argument("--bounce-reference", action="store_true", help="use the deterministic 2048-ray one-bounce reference")
    bounce.add_argument("--bounce-samples", type=int, choices=[64, 128, 256, 512],
                        help="measure a reduced ray budget with the same integration and scene")
    p.add_argument("--legacy", action="store_true", help="baseline legacy light consumers")
    p.add_argument("--camera", default="1.5,1.5,-1.4,-15,130")
    p.add_argument("--sample-frames", type=int, nargs="+", default=[],
                   help="additional frame ordinals to read back within the same process")
    p.add_argument("--texture-roi", action="append", default=[], metavar="PASS/NAME@X,Y,W,H",
                   help="read a native texture rectangle instead of full producer outputs")
    p.add_argument("--step-frame", type=int, help="1-based frame to publish the new state before drawing")
    p.add_argument("--step-camera", help="x,y,z,pitch,yaw camera pose on the step frame")
    p.add_argument("--step-lights", type=Path, help="complete replacement world-lights-v1 file")
    p.add_argument("--door-height", type=float, help="world Y translation of the closed room's door in metres")
    p.add_argument("--remove-mesh", help="remove a named render mesh at the step and reinsert it at the return frame")
    p.add_argument("--return-frame", type=int, help="1-based frame to restore the initial lights and door pose")
    args = p.parse_args()
    scene = args.scene.resolve()
    out = args.output.resolve()
    if not .1 < args.render_scale <= 2:
        p.error("render scale must be greater than 0.1 and at most 2")
    if len(args.camera.split(",")) != 5 or args.frame < 2:
        p.error("expected a five-component camera and a frame of at least 2")
    if any(f < 1 or f > args.frame for f in args.sample_frames):
        p.error("sample frames must be within the run")
    frames = sorted(set(args.sample_frames + [args.frame]))
    if bool(args.step_frame) != (args.step_camera is not None or args.step_lights is not None or args.door_height is not None or args.remove_mesh is not None):
        p.error("a step requires a frame and a light, door, camera or mesh state")
    if args.step_frame is not None and not 1 <= args.step_frame <= args.frame:
        p.error("step frame must be within the run")
    if args.return_frame is not None and (args.step_frame is None or not args.step_frame < args.return_frame <= args.frame):
        p.error("return frame must follow a step and be within the run")
    if args.light_trajectory and (not args.lights or args.step_frame):
        p.error("a light trajectory requires --lights and cannot be combined with a step")
    if args.step_lights and not args.step_lights.is_file():
        p.error("missing step light list")
    if args.door_height is not None and not math.isfinite(args.door_height):
        p.error("door height must be finite")
    for name in ("rooms.model", "reference.json", "lights.txt", "textures/hdr/sunset.hdr"):
        if not (scene / name).is_file():
            p.error(f"missing fixture input {name}")
    lamp_file = args.lights.resolve() if args.lights else scene / "lights.txt"
    if not lamp_file.is_file():
        p.error("missing initial world light list")
    if args.dark:
        lamp_file = scene / "empty-lights.txt"
        if not lamp_file.is_file() or lamp_file.read_text() != "world-lights-v1\n":
            p.error("missing explicit empty fixture list")
    env = dict(os.environ, PRIMAL_TEST_ASSET_DIR=str(scene), PRIMAL_TEST_MODEL="rooms.model",
               PRIMAL_TEST_LIGHT_FILE=str(lamp_file), PRIMAL_SDF_CACHE_PATH=str(scene / "rooms.sdf.cache"),
               PRIMAL_VK_WORLD_LIGHTS="0" if args.legacy else "1", PRIMAL_GI_SKY_INTENSITY="0",
               PRIMAL_DIRECT_LIGHT="0,0,0", PRIMAL_DDGI_LIGHT="0,0,0", DDGI_RAY_SAMPLE="7",
               DDGI_MEASURED_GEOMETRY="1", PRIMAL_SC_OWNER_CARD_DIRECTORY="1", SPGI_DDGI_VISIBILITY="2",
               SPGI_CAM=args.camera, SPONZA_FIT_AUTO="1", SPONZA_FIT_SPACING="0.5",
               PRIMAL_TONE_ADAPT="0", PRIMAL_TONE_EV="0", PRIMAL_FIXED_DT="0.016",
               PRIMAL_RENDER_SCALE=str(args.render_scale))
    if json.loads((scene / "reference.json").read_text()).get("p4_world"):
        env.update(PRIMAL_TEST_P4_WORLD="1", SPONZA_FIT_SPACING="6")
    if args.light_trajectory:
        env["PRIMAL_TEST_LIGHT_TRAJECTORY"] = str(args.light_trajectory.resolve())
    for key, value in (("PRIMAL_TEST_STEP_FRAME", args.step_frame),
                       ("PRIMAL_TEST_STEP_LIGHT_FILE", args.step_lights.resolve() if args.step_lights else None),
                       ("PRIMAL_TEST_STEP_DOOR_Y", args.door_height),
                       ("PRIMAL_TEST_STEP_REMOVE_MESH", args.remove_mesh),
                       ("PRIMAL_TEST_STEP_CAMERA", args.step_camera),
                       ("PRIMAL_TEST_STEP_RETURN_FRAME", args.return_frame)):
        if value is None:
            env.pop(key, None)
        else:
            env[key] = str(value)
    env.pop("PRIMAL_VK_WORLD_BOUNCE_REFERENCE", None)
    env.pop("PRIMAL_VK_WORLD_BOUNCE_SAMPLES", None)
    env["PRIMAL_VK_WORLD_BOUNCE_SPACING"] = str(args.spacing)
    if args.sc_pages is not None:
        if args.sc_pages < 0: p.error("page budget must be nonnegative")
        env["PRIMAL_SC_BUDGET"] = str(args.sc_pages)
    if args.reuse:
        env["PRIMAL_VK_WORLD_BOUNCE_REUSE"] = "1"
    if args.native_1080:
        env["PRIMAL_TEST_NATIVE_1080"] = "1"
    if args.bounce_reference:
        env["PRIMAL_VK_WORLD_BOUNCE_REFERENCE"] = "1"
    elif args.bounce_samples:
        env["PRIMAL_VK_WORLD_BOUNCE_SAMPLES"] = str(args.bounce_samples)
    if args.texture_roi:
        env["LUMEN_COMPARE_TEXTURE_ROIS"] = ";".join(args.texture_roi)
    env.pop("PRIMAL_SKY_IBL", None)
    cmd = [sys.executable, str(ROOT / "Tools/LumenCompare/capture.py"), "primal",
           "--output", str(out), "--binary", str(args.binary.resolve()), "--frames", ",".join(map(str, frames)),
           "--raw-startup", "--passes", args.passes, "--timeout", "240"]
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    meta = json.loads((out / f"frame-{args.frame}/capture.json").read_text())
    names = {r["pass"] for r in meta["resources"] if r["status"] == "captured"}
    log = next(out.glob("final/*/render.log")).read_text(errors="replace")
    # Deferred emits its descriptor receipt at the draw. SC copies the bytes
    # from the same snapshot after dispatch; the two hooks have distinct outputs.
    if "[Deferred.WorldLights] slot=" in log:
        names.add("Deferred.WorldLights")
    missing = [token for token in args.passes.split(",") if not any(token in n for n in names)]
    if not meta["complete"] or missing:
        raise ValueError(f"missing registered outputs {missing}")
    # Missing authored albedos or overlapping LOD geometry invalidate the oracle.
    expected_count = len(json.loads((scene / "rooms.gltf").read_text())["nodes"])
    if not re.search(rf"Textures: diffuse {expected_count} loaded / 0 fallback", log):
        raise ValueError("expected one textured base LOD per authored box")
    light_marker = f"[WorldLightFixture] loaded lights={len(lamp_file.read_text().splitlines())-1} "
    if args.light_trajectory:
        frames_in_file = len(args.light_trajectory.read_text().splitlines()) - 1
        light_marker = f"[WorldLightFixture] trajectory frames={frames_in_file} "
    for marker in (light_marker,
                   f"model path: {scene}/rooms.model", f"Loading HDR: {scene}/textures/hdr/sunset.hdr"):
        if marker not in log:
            raise ValueError(f"fixture input was not consumed: {marker}")
    expected_samples = 2048 if args.bounce_reference else args.bounce_samples
    if expected_samples and not re.search(rf"\[WorldBounceReference\] grid=\d+x\d+ cosine_samples={expected_samples} ", log):
        raise ValueError("requested bounce sample budget was not initialized")
    if args.native_1080 and ("[WorldGI.NativeExtent] image=1920x1080 desc=1920x1080" not in log or
                             " render=1920x1080" not in log):
        raise ValueError("render and present images did not both reach native 1920x1080")
    steps = []
    for f, restoring in ((args.step_frame, 0), (args.return_frame, 1)):
        if f is None:
            continue
        match = re.search(rf"\[WorldLightFixture\] step frame={f} restore={str(bool(restoring)).lower()} geometry_before=(\d+) geometry_after=(\d+)", log)
        if not match or (args.door_height is not None or args.remove_mesh) and match[1] == match[2]:
            raise ValueError(f"fixture state was not applied at frame {f}")
        if args.step_camera and f"[WorldLightFixture] camera frame={f} pose={args.camera if restoring else args.step_camera}" not in log:
            raise ValueError("camera event was not applied")
        if args.remove_mesh and not re.search(rf"\[WorldLightFixture\] mesh={re.escape(args.remove_mesh)} entity=\d+ resident={str(bool(restoring)).lower()} frame={f}\b", log):
            raise ValueError(f"Mesh removal/restore was not applied at frame {f}")
        steps.append({"frame": f, "restored": bool(restoring), "geometry_before": int(match[1]), "geometry_after": int(match[2])})
    manifest = {"bounce_reference": env.get("PRIMAL_VK_WORLD_BOUNCE_REFERENCE") == "1",
                "bounce_samples": expected_samples, "texture_rois": args.texture_roi, "steps": steps, "sample_frames": frames, "door_height": args.door_height,
                "removed_mesh": args.remove_mesh, "step_lights_sha256": hashlib.sha256(args.step_lights.read_bytes()).hexdigest() if args.step_lights else None,
                "reference_sha256": hashlib.sha256((scene / "reference.json").read_bytes()).hexdigest(),
                "lights_sha256": hashlib.sha256(lamp_file.read_bytes()).hexdigest(),
                "camera": args.camera, "frame": args.frame, "actual_passes": sorted(names),
                "validation_errors": log.count("[Vulkan validation] ERROR:")}
    if args.light_trajectory:
        manifest["trajectory_sha256"] = hashlib.sha256(args.light_trajectory.read_bytes()).hexdigest()
    (out / "fixture-capture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()

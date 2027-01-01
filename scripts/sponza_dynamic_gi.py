#!/usr/bin/env python3
"""Build and run a separate visual reference using the complete Sponza Play project.

    python3 scripts/sponza_dynamic_gi.py prepare path/to/Sponza path/to/Reference --assets EngineTest/assets
    python3 scripts/sponza_dynamic_gi.py run path/to/Reference -- <Play host> [args...]
    python3 scripts/sponza_dynamic_gi.py run --gi bounce path/to/Reference -- <Play host> [args...]

The host must load PRIMAL_OPEN_PROJECT or PRIMAL_PLAY_TEST_PROJECT and enter Play.
Use --follow before the project to keep the third-person camera. The default
locks the Dynamic GI reference view while the character and light orb remain playable.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FILL_LIGHTS = {"Arcade Light -9", "Arcade Light 4", "Arcade Light 10", "Courtyard Light", "Portal Beacon"}
TAG = "primal.sponza-dynamic-gi"


def component(entity, kind):
    matches = [c["Data"] for c in entity["Components"] if c["$type"] == kind]
    if len(matches) != 1:
        raise ValueError(f"Expected one {kind} on {entity['Name']}")
    return matches[0]


def reference_scene(scene):
    """Only transform the known default Play light rig. Reject unknown local lights."""
    entities = scene["Entities"]
    lights = [e for e in entities if any(c["$type"] == "light" for c in e["Components"])]
    if (scene["Name"] != "Sponza" or len(lights) != 6 or
            {e["Name"] for e in lights} != FILL_LIGHTS | {"Sun"}):
        raise ValueError("Expected the original Sponza Play Sun and five local lights")
    sun, = [e for e in lights if e["Name"] == "Sun"]
    spawn, = [e for e in entities if e["Name"] == "Player Init Point"]
    tags = component(spawn, "metadata")["Tags"]
    if "primal.player-init" not in tags:
        raise ValueError("Missing Play spawn")
    # Read the reference sun in legacy units. PackWorldLights applies the same
    # intensity conversion as the native renderer. ECS lights point along +Z.
    path = ROOT / "Testing/DynamicGI/sponza_reference_receivers/sponza-sun.txt"
    header, row = path.read_text().splitlines()
    light = list(map(float, row.split()))
    if header != "world-lights-v1" or len(light) != 16 or light[1] != 0:
        raise ValueError("Expected one directional reference light")
    x, y, z, red, green, blue, intensity = light[5:12]
    component(sun, "transform").update(RotationX=math.atan2(-y, math.hypot(x, z)),
                                       RotationY=math.atan2(x, z), RotationZ=0)
    component(sun, "light").update(LightType=0, Photometric=False, CastShadow=True,
                                   ColorR=red, ColorG=green, ColorB=blue, Intensity=intensity)
    tags.append(TAG)
    scene["Entities"] = [e for e in entities if e not in lights or e is sun]


def main_scene(project):
    project_data = json.loads((project / "Sponza.primal").read_text())
    return project / "Scenes" / (project_data["DefaultScene"] + ".scene")


def prepare(source, output, assets):
    from sponza_reference_materials import apply_reference_materials
    if output.exists() or source in output.parents:
        raise ValueError("Choose a new output directory outside the input project")
    scene = json.loads(main_scene(source).read_text())
    reference_scene(scene)
    hdr = assets / "textures/hdr/sunset.hdr"
    manifest = json.loads((ROOT / "asset-manifests/sponza.json").read_text())
    expected = next(a["sha256"] for a in manifest["assets"] if a["id"] == "sunset-hdr")
    if hashlib.sha256(hdr.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected sunset.hdr")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".sponza-gi-") as tmp:
        project = Path(tmp) / "project"
        # Copy only project inputs, excluding local editor settings, logs and build products.
        shutil.copytree(source / "Scenes", project / "Scenes")
        shutil.copytree(source / "Content", project / "Content")
        shutil.copyfile(source / "Sponza.primal", project / "Sponza.primal")
        main_scene(project).write_text(json.dumps(scene, indent=2) + "\n")
        apply_reference_materials(project, assets / "Sponza.model")
        shutil.copyfile(hdr, project / "Content/Sponza/DynamicGI/sunset.hdr")
        project.rename(output)
    print(output / "Sponza.primal")


def play_environment(project, gi, follow=False, *, surface_transport=True):
    scene = json.loads(main_scene(project).read_text())
    spawn, = [e for e in scene["Entities"] if e["Name"] == "Player Init Point"]
    if TAG not in component(spawn, "metadata")["Tags"]:
        raise ValueError("Prepare a reference project before running it")
    sun, = [e for e in scene["Entities"] if e["Name"] == "Sun"]
    if component(sun, "light").get("Photometric") is not False:
        raise ValueError("Obsolete solar units. Prepare a new reference project with this script.")
    measured = gi == "ssgi" and surface_transport
    return dict(PRIMAL_OPEN_PROJECT=str(project / "Sponza.primal"), PRIMAL_PLAY_TEST_PROJECT=str(project),
                PRIMAL_SPONZA_DYNAMIC_GI="1", PRIMAL_SPONZA_FOLLOW=str(int(follow)),
                PRIMAL_SPONZA_REFERENCE_HDR=str(project / "Content/Sponza/DynamicGI/sunset.hdr"),
                PRIMAL_TONE_ADAPT="1", PRIMAL_TONE_EV="-0.15", PRIMAL_RENDER_SCALE="1",
                PRIMAL_GI_FIXED_SCALE="1", PRIMAL_MODEL_MATERIALS="1", PRIMAL_WORLD_TEXTURE_MASKS="1",
                # Keep the reference lighting and the lower hemisphere policy.
                # Only the SSGI + DDGI preset binds measured first surfaces.
                PRIMAL_GI_SKY_INTENSITY="2", PRIMAL_VK_WORLD_SKY_SAMPLES="0",
                DDGI_RAY_SAMPLE="7" if measured else "8", DDGI_LOWER_ENV_SCALE="0.1",
                PRIMAL_DDGI_SURFACE_TRANSPORT=str(int(measured)),
                # Half-resolution gather and a settled EMA for local animation.
                # True light changes still trigger the rapid convergence window.
                **({"DDGI_MEASURED_GEOMETRY": "1", "PRIMAL_DDGI_GATHER_BASE_DIV": "1",
                    "PRIMAL_DDGI_TEMPORAL_ALPHA": "0.045"} if measured else {}),
                PRIMAL_NANITE_SKINNED_63="1", PRIMAL_NANITE_BATCH_OPAQUE="1",
                PRIMAL_NANITE_EARLY_MIXED="1", PRIMAL_SC_REMAP_PROJECTIONS="1",
                PRIMAL_NANITE_MIXED_STATIC="1", PRIMAL_NANITE_ORDERED_63="1",
                PRIMAL_NANITE_STATIC_HZB="auto", PRIMAL_VK_WORLD_SHADOW_MAP="1",
                PRIMAL_BATCH_VISIBILITY="1", PRIMAL_BATCH_FRUSTUM="1", PRIMAL_CULL_DENSE_EXPANSION="1",
                PRIMAL_SC_PATCH_TRANSFORMS="1", PRIMAL_SC_SPARSE_UPLOAD="1",
                PRIMAL_SC_RETAIN_STATIC_SURFACES="1", PRIMAL_SC_REFIT_TLAS="1", PRIMAL_SC_SAH12="1",
                PRIMAL_SC_REUSE_SUN_RAYS="1", PRIMAL_SC_REUSE_PROBE_VISIBILITY="1", PRIMAL_SC_EXACT_CARD_CHANGES="1",
                PRIMAL_SDF_PARALLEL_MOTION="1", PRIMAL_SDF_LOCAL_REBIND="1", PRIMAL_PLAY_COLLISION_CACHE="1",
                PRIMAL_SC_OWNER_CARD_DIRECTORY="1", PRIMAL_SC_INCLUDE_FALLBACK_CARDS="1",
                PRIMAL_WORLD_BOUNCE_SAMPLES="256" if gi == "bounce" else "0",
                PRIMAL_WORLD_BOUNCE_SPACING="64", PRIMAL_WORLD_BOUNCE_REUSE="1",
                PRIMAL_VK_WORLD_BOUNCE_REFERENCE="0")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tasks = parser.add_subparsers(dest="operation", required=True)
    build = tasks.add_parser("prepare", help="Copy a cooked Sponza Play project and restore the Dynamic GI camera and lighting")
    build.add_argument("source", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--assets", type=Path, default=ROOT / "EngineTest/assets")
    run = tasks.add_parser("run", help="Run Play with Dynamic GI reference settings and the selected GI mode")
    run.add_argument("--gi", choices=("ssgi", "bounce"), default="ssgi")
    run.add_argument("--follow", action="store_true")
    run.add_argument("project", type=Path)
    run.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare(args.source.resolve(), args.output.resolve(), args.assets.resolve())
    else:
        if not args.command:
            parser.error("Pass the Play host executable after the project directory")
        # Measured-geometry variants require a different producer and bindings.
        env = {k: v for k, v in os.environ.items() if not k.startswith("PRIMAL_DDGI_GEOMETRY_")}
        for key in ("PRIMAL_TONE_PASSTHROUGH", "PRIMAL_TONE_ACES", "PRIMAL_NANITE_DAG_DIR",
                    "PRIMAL_VK_WORLD_BOUNCE_SAMPLES", "PRIMAL_VK_WORLD_BOUNCE_SPACING",
                    "PRIMAL_VK_WORLD_BOUNCE_REUSE", "PRIMAL_SC_TILE_SKY_OVERRIDE",
                    "DDGI_LEGACY_CONSUMERS", "DDGI_MEASURED_GEOMETRY", "DDGI_PATH_DEBUG",
                    "PRIMAL_DDGI_TRAVERSAL_AUDIT", "PRIMAL_DDGI_TRAVERSAL_AUDIT_FRAME"):
            env.pop(key, None)
        preset = play_environment(args.project.resolve(), args.gi, args.follow,
                                  surface_transport=env.get("PRIMAL_DDGI_SURFACE_TRANSPORT") != "0")
        # Allow individual geometry and visibility caches to be disabled for A/B runs.
        for name in ("PRIMAL_NANITE_MIXED_STATIC", "PRIMAL_NANITE_ORDERED_63", "PRIMAL_NANITE_SKINNED_63",
                     "PRIMAL_NANITE_EARLY_MIXED", "PRIMAL_NANITE_BATCH_OPAQUE", "PRIMAL_SC_REMAP_PROJECTIONS",
                     "PRIMAL_SC_REUSE_PROBE_VISIBILITY", "PRIMAL_SC_EXACT_CARD_CHANGES"):
            if env.get(name) == "0":
                preset[name] = "0"
        if env.get("PRIMAL_NANITE_STATIC_HZB") in ("0", "1"):
            preset["PRIMAL_NANITE_STATIC_HZB"] = env["PRIMAL_NANITE_STATIC_HZB"]
        env.update(preset)
        return subprocess.run(args.command, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())

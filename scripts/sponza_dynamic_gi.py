#!/usr/bin/env python3
"""Build and run a separate visual reference using the complete Sponza Play project.

    python3 scripts/sponza_dynamic_gi.py prepare path/to/Sponza path/to/Reference --assets EngineTest/assets
    python3 scripts/sponza_dynamic_gi.py run path/to/Reference -- <Play host> [args...]
    python3 scripts/sponza_dynamic_gi.py run --gi spgi path/to/Reference -- <Play host> [args...]
    python3 scripts/sponza_dynamic_gi.py run --gi spgi-near --assets EngineTest/assets path/to/Reference -- <Play host> [args...]
    python3 scripts/sponza_dynamic_gi.py run --gi ssgi-edge --assets EngineTest/assets path/to/Reference -- <Play host> [args...]
    python3 scripts/sponza_dynamic_gi.py run --gi bounce path/to/Reference -- <Play host> [args...]

Prepare uses the native Vulkan Dynamic GI mode 7 sun, exposure and albedo.
Use prepare --art to reproduce the older art-directed reference instead.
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
MODE7_TAG = TAG + ".mode7"


def component(entity, kind):
    matches = [c["Data"] for c in entity["Components"] if c["$type"] == kind]
    if len(matches) != 1:
        raise ValueError(f"Expected one {kind} on {entity['Name']}")
    return matches[0]


def reference_scene(scene, *, art=False):
    """Accept the default Play light rig or a previously prepared reference."""
    entities = scene["Entities"]
    lights = [e for e in entities if any(c["$type"] == "light" for c in e["Components"])]
    spawn, = [e for e in entities if e["Name"] == "Player Init Point"]
    tags = component(spawn, "metadata")["Tags"]
    if "primal.player-init" not in tags:
        raise ValueError("Missing Play spawn")
    original = len(lights) == 6 and {e["Name"] for e in lights} == FILL_LIGHTS | {"Sun"}
    prepared = TAG in tags and len(lights) == 1 and lights[0]["Name"] == "Sun"
    if scene["Name"] != "Sponza" or not (original or prepared):
        raise ValueError("Expected the original Sponza Play lights or a prepared reference Sun")
    sun, = [e for e in lights if e["Name"] == "Sun"]
    # TestVulkanSponzaRenderGraph's default world light, in legacy units.
    # PackWorldLights applies the intensity conversion. ECS lights point along +Z.
    x, y, z = .5, -.7, .3
    red, green, blue, intensity = 1., .95, .9, 3.
    if art:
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
    # Keep the tag recognized by SceneRuntimeSynchronizer on both presets.
    if TAG not in tags:
        tags.append(TAG)
    if art and MODE7_TAG in tags:
        tags.remove(MODE7_TAG)
    elif not art and MODE7_TAG not in tags:
        tags.append(MODE7_TAG)
    scene["Entities"] = [e for e in entities if e not in lights or e is sun]


def main_scene(project):
    project_data = json.loads((project / "Sponza.primal").read_text())
    return project / "Scenes" / (project_data["DefaultScene"] + ".scene")


def prepare(source, output, assets, *, art=False):
    from sponza_reference_materials import apply_reference_materials
    if output.exists() or source in output.parents:
        raise ValueError("Choose a new output directory outside the input project")
    scene = json.loads(main_scene(source).read_text())
    reference_scene(scene, art=art)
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
        apply_reference_materials(project, assets / "Sponza.model", art=art)
        shutil.copyfile(hdr, project / "Content/Sponza/DynamicGI/sunset.hdr")
        project.rename(output)
    print(output / "Sponza.primal")


def play_environment(project, gi, follow=False, *, surface_transport=True):
    scene = json.loads(main_scene(project).read_text())
    spawn, = [e for e in scene["Entities"] if e["Name"] == "Player Init Point"]
    tags = component(spawn, "metadata")["Tags"]
    if TAG not in tags:
        raise ValueError("Prepare a reference project before running it")
    sun, = [e for e in scene["Entities"] if e["Name"] == "Sun"]
    if component(sun, "light").get("Photometric") is not False:
        raise ValueError("Obsolete solar units. Prepare a new reference project with this script.")
    mode7 = MODE7_TAG in tags
    measured = gi == "spgi" or (gi == "ssgi" and surface_transport)
    return dict(PRIMAL_OPEN_PROJECT=str(project / "Sponza.primal"), PRIMAL_PLAY_TEST_PROJECT=str(project),
                PRIMAL_PLAY_CAMERA_TAG=TAG, PRIMAL_PLAY_CAMERA_POSE="-12.5,1.7,-0.7,14,-102,0", PRIMAL_PLAY_CAMERA_FOLLOW=str(int(follow)),
                PRIMAL_HDR_NO_VERTICAL_FLIP_PATH=str(project / "Content/Sponza/DynamicGI/sunset.hdr"),
                PRIMAL_SPGI_ENABLE=str(int(gi == "spgi")),
                PRIMAL_TONE_ADAPT="1", PRIMAL_TONE_EV="0" if mode7 else "-0.15", PRIMAL_RENDER_SCALE="1",
                PRIMAL_GI_FIXED_SCALE="1", PRIMAL_MODEL_MATERIALS="1", PRIMAL_WORLD_TEXTURE_MASKS="1",
                # Older projects retain their original lower hemisphere and grading.
                PRIMAL_GI_SKY_INTENSITY="2", PRIMAL_VK_WORLD_SKY_SAMPLES="0",
                DDGI_RAY_SAMPLE="7" if measured else "8", DDGI_LOWER_ENV_SCALE="1" if mode7 else "0.1",
                PRIMAL_DDGI_SURFACE_TRANSPORT=str(int(measured)),
                # Half-resolution gather and a settled EMA for local animation.
                # True light changes still trigger the rapid convergence window.
                **({"DDGI_MEASURED_GEOMETRY": "1", "PRIMAL_DDGI_GATHER_BASE_DIV": "1",
                    "PRIMAL_DDGI_TEMPORAL_ALPHA": "0.025" if mode7 else "0.045",
                    "PRIMAL_DDGI_DEPTH_UPSAMPLE": str(int(mode7))} if measured else {}),
                PRIMAL_SC_PARALLEL_POSE_PACK=str(int(mode7)), PRIMAL_VK_RETAIN_RECORDING=str(int(mode7)),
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


def refinement_options(gi, field):
    options = dict(PRIMAL_VK_WORLD_ALBEDO_MIPS="1", PRIMAL_TAA_RESOLVE_JITTER="1",
                   PRIMAL_DDGI_SYNC_DEPTH_HISTORY="1", PRIMAL_DDGI_SCENE_FIT="1",
                   PRIMAL_DDGI_PLACEMENT_SDF=str(field))
    if gi == "spgi":
        options["PRIMAL_SPGI_ZERO_HIT_GEOMETRY"] = "2"
    else:
        options.update(PRIMAL_SSGI_HISTORY_DEPTH="1", PRIMAL_SSGI_EDGE_TRACE="1")
    return options


def placement_field(assets):
    manifest = json.loads((ROOT / "asset-manifests/sponza.json").read_text())
    entry = next(a for a in manifest["assets"] if a["id"] == "sponza-sdf-cache")
    path = assets / Path(entry["path"]).name
    if not path.is_file():
        raise ValueError(f"Missing mode 7 SDF cache at {path}. Use --assets to point to the reference assets.")
    digest = hashlib.sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"Unexpected mode 7 SDF cache at {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tasks = parser.add_subparsers(dest="operation", required=True)
    build = tasks.add_parser("prepare", help="Copy a cooked Sponza Play project and restore the Dynamic GI camera and lighting")
    build.add_argument("source", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--assets", type=Path, default=ROOT / "EngineTest/assets")
    build.add_argument("--art", action="store_true", help="Reproduce the older art-directed reference")
    run = tasks.add_parser("run", help="Run Play with Dynamic GI reference settings and the selected GI mode")
    run.add_argument("--gi", choices=("ssgi", "spgi", "bounce", "spgi-near", "ssgi-edge"), default="ssgi")
    run.add_argument("--assets", type=Path, default=ROOT / "EngineTest/assets",
                     help="Reference asset directory with the signed SDF cache for spgi-near and ssgi-edge")
    run.add_argument("--follow", action="store_true")
    run.add_argument("project", type=Path)
    run.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare(args.source.resolve(), args.output.resolve(), args.assets.resolve(), art=args.art)
    else:
        if not args.command:
            parser.error("Pass the Play host executable after the project directory")
        # Drop ad-hoc pass isolation and shader experiments. Keep the controlled
        # PRIMAL_SPGI_SPACING and SCREEN_PROBE_RAYS sweeps available.
        env = {k: v for k, v in os.environ.items()
               if k == "PRIMAL_SPGI_SPACING" or not k.startswith(
                   ("PRIMAL_SPONZA_", "PRIMAL_BISTRO_", "PRIMAL_DDGI_GEOMETRY_", "PRIMAL_SPGI_", "SPGI_"))}
        for key in ("PRIMAL_TONE_PASSTHROUGH", "PRIMAL_TONE_ACES", "PRIMAL_NANITE_DAG_DIR",
                    "PRIMAL_TONE_KEY", "PRIMAL_TONE_CONTRAST", "PRIMAL_TONE_SAT", "PRIMAL_TONE_VIGNETTE",
                    "PRIMAL_BLOOM_INTENSITY", "SPONZA_REFERENCE", "PRIMAL_TEST_LIGHT_FILE",
                    "GI_ISOLATE", "GI_ALL_OFF", "SSGI_FORCE", "SSGI_OFF", "SSGI_SILENCE", "DDGI_SILENCE",
                    "TONE_OFF", "TAA_OFF", "PRIMAL_TAA_RESOLVE_JITTER", "PRIMAL_VK_WORLD_ALBEDO_MIPS",
                    "PRIMAL_DDGI_SYNC_DEPTH_HISTORY", "PRIMAL_DDGI_SCENE_FIT", "PRIMAL_DDGI_PLACEMENT_SDF", "PRIMAL_DDGI_FIT_SPACING",
                    "PRIMAL_SSGI_HISTORY_DEPTH", "PRIMAL_SSGI_EDGE_TRACE",
                    "PRIMAL_DDGI_GATHER_BASE", "PRIMAL_DDGI_GATHER_BASE_DIV", "PRIMAL_DDGI_TEMPORAL_ALPHA",
                    "PRIMAL_VK_WORLD_BOUNCE_SAMPLES", "PRIMAL_VK_WORLD_BOUNCE_SPACING",
                    "PRIMAL_VK_WORLD_BOUNCE_REUSE", "PRIMAL_SC_TILE_SKY_OVERRIDE",
                    "DDGI_LEGACY_CONSUMERS", "DDGI_MEASURED_GEOMETRY", "DDGI_PATH_DEBUG",
                    "PRIMAL_DDGI_TRAVERSAL_AUDIT", "PRIMAL_DDGI_TRAVERSAL_AUDIT_FRAME"):
            env.pop(key, None)
        gi, _, refinement = args.gi.partition("-")
        preset = play_environment(args.project.resolve(), gi, args.follow,
                                  surface_transport=bool(refinement) or env.get("PRIMAL_DDGI_SURFACE_TRANSPORT") != "0")
        # Opt-in Vulkan variants. Both use the same albedo gradients and TAA resolve.
        if refinement:
            try:
                field = placement_field(args.assets.resolve())
            except (ValueError, OSError):
                # Let the renderer discover a project sidecar or use incremental GlobalSDF.
                field = "1"
            preset.update(refinement_options(gi, field))
        # Allow individual geometry and visibility caches to be disabled for A/B runs.
        for name in ("PRIMAL_NANITE_MIXED_STATIC", "PRIMAL_NANITE_ORDERED_63", "PRIMAL_NANITE_SKINNED_63",
                     "PRIMAL_NANITE_EARLY_MIXED", "PRIMAL_NANITE_BATCH_OPAQUE", "PRIMAL_SC_REMAP_PROJECTIONS",
                     "PRIMAL_SC_REUSE_PROBE_VISIBILITY", "PRIMAL_SC_EXACT_CARD_CHANGES",
                     "PRIMAL_SC_PARALLEL_POSE_PACK", "PRIMAL_VK_RETAIN_RECORDING", "PRIMAL_DDGI_DEPTH_UPSAMPLE"):
            if env.get(name) == "0":
                preset[name] = "0"
        if env.get("PRIMAL_NANITE_STATIC_HZB") in ("0", "1"):
            preset["PRIMAL_NANITE_STATIC_HZB"] = env["PRIMAL_NANITE_STATIC_HZB"]
        env.update(preset)
        if gi == "spgi":
            env.setdefault("PRIMAL_SPGI_SPACING", "16")
            env.setdefault("SCREEN_PROBE_RAYS", "8")
        return subprocess.run(args.command, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())

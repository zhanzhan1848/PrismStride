"""V5 Sponza one-bounce tone study on the synchronous Vulkan test host.

Use a new output directory per run. Quality captures include TAA input to
tone mapping, RGB8 across both cuts, and a few full-resolution views.
The detail variant requires naga and spirv-val. The resulting shader package
is private to OUTPUT. Use fixed to return to the original package.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import bench_bounce as bench
import sponza_bounce as bounce
from sponza_bounce import native
from sponza_p8b import rows

SAMPLES = [*range(128, 209), 215, 223]
VIEWS = (135, 159, 160, 191, 192, 223)
SHADERS = Path("Engine/Graphics/Vulkan/shaders")
TONE = SHADERS / "ToneMapping.spv"


def build_detail(root, package):
    # Private package only. The engine and Dawn continue using their original modules.
    source = bench.ROOT / "Engine/Graphics/Dawn/shaders/ToneMapping.wgsl"
    text = source.read_text()
    marker = "    return vec4<f32>(result, 1.0);"
    if text.count(marker) != 1:
        raise ValueError("review the HDR tone-mapping entry point")
    code = Path(__file__).with_name("sponza_shadow_detail.wgsl.inc").read_text()
    variant = root / "SponzaTone.wgsl"
    variant.write_text(text.replace(marker, code + marker))
    shutil.copytree(package / SHADERS, root / SHADERS)
    subprocess.run(["naga", variant, root / TONE], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", root / TONE], check=True)


def checked_window(root, run, log, frames):
    window = frames[120:bounce.END]
    if (run["returncode"] or run["hardware_window"]["overlapping_engine_processes"]
            or "[Vulkan validation] ERROR" in log or "order=one cache_capacity=0 " not in log
            or "[SponzaBounce] synchronous_frame=1" not in log or f"clean exit at frame {bounce.FRAMES}" not in log
            or [int(x["frame"]) for x in frames] != list(range(bounce.FRAMES))
            or any(r.get("window_visible") != "1" or r["submitted"] != "1" for r in window)):
        raise ValueError(f"invalid run, see {root}/one/render.log and host.json")
    return window


def capture(a, *, samples=SAMPLES, extra_rois=None, modules=None):
    root = a.output
    sun, camera = bounce.trajectory(root)
    manifest = dict(binary=bench.digest(a.binary), model_sha256=bench.digest(a.assets / "Sponza.model"),
                    trajectory_sha256=bench.digest(camera), profile=a.profile,
                    tone_sha256=bench.digest(a.shader_root / TONE))
    if modules:
        manifest["modules"] = modules
    with tempfile.TemporaryDirectory(prefix="sdf-", dir=root) as tmp:
        cache = Path(tmp) / "sponza.sdf.cache"
        native.prepare_v5_assets(a.assets, cache, manifest)
        native.write_json(root / "manifest.json", manifest)
        env = bounce.settings(a, "one", cache, sun, camera)
        if a.profile == "auto":
            env["PRIMAL_TONE_ADAPT"] = "1"
        if a.readback:
            env.pop("SPONZA_CAPTURE")
            env.pop("SPONZA_CAPTURE_FRAME")
            env.update(SPONZA_CAPTURE_DIR=str(root / "one"), SPONZA_CAPTURE_FRAMES=",".join(map(str, VIEWS)),
                       LUMEN_COMPARE_FRAMES=",".join(str(i+1) for i in samples))
            env["LUMEN_COMPARE_PASSES"] += ",TAAPass"
            env["LUMEN_COMPARE_TEXTURE_ROIS"] += ";TAAPass/TAA_Output@800,450,320,180"
            if extra_rois:
                passes = dict.fromkeys(key.split("/")[0] for key in extra_rois)
                env["LUMEN_COMPARE_PASSES"] += "," + ",".join(passes)
                env["LUMEN_COMPARE_TEXTURE_ROIS"] += "".join(f";{k}@{v}" for k, v in extra_rois.items())
        else:
            env["PRIMAL_VK_BOUNCE_TIMESTAMPS"] = "all"
        idle = bench.wait_for_idle_window(150, 35, consecutive=3)
        print(a.profile, a.stage, "pre-launch GPU %", idle, flush=True)
        if a.readback:
            run, _, log = bounce.capture_images(a, "one", env)
        else:
            required = ["FrameCommandBuffer", "ToneMappingPass", "WorldBounceReference", "TAAPass"]
            if modules:
                required.append("WorldBounceReconstruct")
            opts = SimpleNamespace(output=root / "one", p1_case=True, p1_sun_legacy=False, p1_timeout=240,
                                   frames=bounce.FRAMES, mode="256", profile="passes", present_timing=True,
                                   moving_camera=False, memory_budget=True, workload_audit=True,
                                   shadow_motion_lights=None, shadow_motion_door=None)
            run, metrics, log = bench.capture_window(opts, env, a.assets, a.shader_root, a.binary, required)
            if not metrics["valid_frame_window"]:
                raise ValueError("incomplete GPU timings")
        frames = rows(log, "[FRAME_TIMING] frame=")
        hidden = [int(x["frame"]) for x in frames if x.get("window_visible") != "1"]
        summary = dict(idle=idle, hidden=hidden, scene=native.scene_observation(log, "vulkan"),
                       warnings=log.count("[Vulkan validation] WARN"))
        native.write_json(root / "host.json", summary)
        checked_window(root, run, log, frames)
        print(summary, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("stage", choices=("quality", "timing"))
    ap.add_argument("profile", choices=("fixed", "auto", "detail"))
    ap.add_argument("--binary", required=True, type=Path)
    ap.add_argument("--assets", required=True, type=Path)
    args = ap.parse_args()
    args.binary = args.binary.resolve(strict=True)
    args.assets = args.assets.resolve(strict=True)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    args.readback, args.dark_roi = args.stage == "quality", True
    args.shader_root = args.binary.parent
    if args.profile == "detail":
        build_detail(args.output, args.binary.parent)
        args.shader_root = args.output
    capture(args)

"""Targeted Windows Player checks for the regular shaders. No timing gate."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import bench_bounce as bench
import p4b_native as dense
import p5a_native as host
import p5b_native as cache

sys.path.insert(0, str(bench.ROOT / "Tools/RenderBaseline"))
sys.path.insert(0, str(bench.ROOT / "scripts"))
from p7_windows import wait_idle
import build_d3d12_shaders as dxil

VK = Path("Engine/Graphics/Vulkan/shaders")
DX = Path("EngineTest/shaders/d3d12")
MODULES = ("Forward/DeferredLighting_world.frag", "Lumen/WorldBounceReference.comp",
           "Lumen/WorldBounceReconstruct.comp")
OFF = ["PRIMAL_GI_" + option + "=0" for option in ("PAIRED_POINTS", "COHERENT_BVH", "GROUP_AZIMUTH")]


def programs(args):
    vk = args.backend == "vulkan"
    root = args.shader_root / (VK if vk else DX)
    shaders = {name: bench.digest(root / (name + (".spv" if vk else ".cso"))) for name in MODULES}
    if not vk:
        manifest = dxil.load_manifest(root / "manifest.json")
        if any(manifest[name + ".cso"]["cso_sha256"] != sha for name, sha in shaders.items()):
            raise ValueError("DXIL deployment differs from its manifest")
    return dict(backend=args.backend, player_sha256=bench.digest(args.player), shaders=shaders)


def build_reference(backend, overlay):
    # Override only these two modules. ShaderRegistry resolves all others
    # from the unchanged production tree (also the working directory).
    hashes = {}
    for name in MODULES[:2]:
        if backend == "vulkan":
            target = overlay / VK / (name + ".spv")
            target.parent.mkdir(parents=True, exist_ok=True)
            flags = ["-D" + key for key in OFF]
            if name.startswith("Forward/"):
                flags.append("-DPRIMAL_WORLD_LIGHTS")
            source = bench.ROOT / VK / name.replace("_world.frag", ".frag")
            subprocess.run(["glslangValidator", "--quiet", "-V", *flags, source, "-o", target], check=True)
        else:
            entry, = dxil.select(dxil.catalog(), [name])
            record = dxil.recipe(entry)
            record["defines"] = record["defines"] + OFF
            target = overlay / DX / record["cso"]
            dxil.compile_one(record, target)
        hashes[name] = bench.digest(target)
    return hashes


class Preview(host.Preview):
    """One live readback window. Collect utilization only before each launch."""
    checks = 0
    max_instances = 0
    next_poll = 0

    def begin(self, label):
        self.root.title(label)
        wait_idle(self.root, self.colors[0])
        self.colors[0].configure(text="")
        self.display(label)

    def display(self, label, path=None):
        super().display(label, path)
        if not self.root.winfo_viewable() or self.root.state() != "normal":
            raise ValueError("GPU readback window hidden")
        if time.monotonic() >= self.next_poll:
            active = bench.other_engine_processes(-1)
            if len(active) > 1 or (active and not active[0].lower().endswith(" primalplayer.exe")):
                raise ValueError(f"concurrent engine workload: {active}")
            self.max_instances = max(self.max_instances, len(active))
            self.next_poll = time.monotonic() + 1
            self.checks += 1


def points(args, window, image, scene, label, root):
    dest = args.out / label
    dest.mkdir()
    env, settings = dense.capture_settings(args.player, dest, "plain", args.backend)
    settings.update(PRIMAL_SHADER_ROOT=str(root), PRIMAL_P4_WLG2="0", PRIMAL_VK_LIGHT_GRID="0",
                    PRIMAL_P4_LIGHT_TIMING="1", PRIMAL_WORLD_BOUNCE_SAMPLES="256",
                    PRIMAL_VK_WORLD_BOUNCE_REUSE="1",
                    LUMEN_COMPARE_PASSES="SurfaceCache.WorldLights,DeferredLighting,FusionIndirect,FusionComposite",
                    LUMEN_COMPARE_TEXTURE_ROIS=";".join(v + ("@0,0,640,360" if k == "direct" else "@304,164,32,32")
                                                       for k, v in dense.LAYERS.items()))
    cmd = [str(args.player), "--backend", args.backend, "--world-gi", "--debug", "--offscreen",
           "--fixed", "--scene", str(scene), "--width", "640", "--height", "360", "--dryrun", "6"]
    window.begin(f"{args.backend}  {label}")
    bench.wait_for_idle_window(90, None)
    with (dest / "player.log").open("wb") as stream:
        with subprocess.Popen(cmd, cwd=args.shader_root, env=env | settings, stdout=stream,
                              stderr=subprocess.STDOUT) as player:
            deadline = time.monotonic() + 180
            while player.poll() is None:
                window.display(f"{args.backend}  {label}  256 points")
                if time.monotonic() >= deadline:
                    player.terminate()
                    raise TimeoutError(label)
                time.sleep(.1)
    host.save(dest / "run.json", dict(command=cmd, settings=settings, returncode=player.returncode))
    log = (dest / "player.log").read_text(encoding="utf-8", errors="replace")
    if player.returncode or f"active RHI backend={args.backend}" not in log or "dryrun complete: 6 frames" not in log \
            or "order=one cache_capacity=0" not in log or "[WorldLightSampling] deferred" in log:
        raise ValueError(f"incomplete exact capture in {label}")
    validation = host.check_device(log, args.backend, label)
    frame = host.Frame(dest, 6)
    raw = frame.read(*dense.TABLE, f"{frame.resources[dense.TABLE]['bytes']}s")[0]
    lights = list(dense.RECORD.iter_unpack(raw[dense.HEADER.size:]))
    if len(lights) != 256 or dense.HEADER.unpack_from(raw)[1] != 256 or len({r[16] for r in lights}) != 256 \
            or any(r[17:20] != (1, 0, 1) for r in lights):
        raise ValueError("expected 256 calibrated unshadowed point lights")
    rgb = {}
    for key, resource in dense.LAYERS.items():
        name = resource.split("/")
        w, h = (640, 360) if key == "direct" else (32, 32)
        desc = frame.resources[tuple(name)]
        if (desc["width"], desc["height"], desc["format"]) != (w, h, 55):
            raise ValueError(f"unexpected RGBA16F region for {key}")
        rgba = frame.read(*name, f"<{w*h*4}e")
        rgb[key] = [v for i, v in enumerate(rgba) if i % 4 != 3]
    dense.preview(image, dest)
    return rgb, hashlib.sha256(raw).hexdigest(), validation


def rooms(args, window, reference):
    result = {}
    invalid = dict(PRIMAL_WORLD_BOUNCE_CACHE="1", PRIMAL_WORLD_BOUNCE_CAPACITY="3")
    for case, mode, pose, extra in (("relay", "baseline", "relay", {}), ("target", "baseline", "target", {}),
                                    ("combined", "2", "target", {}), ("fallback", "2", "relay", invalid)):
        path = args.out / case
        window.begin(f"{args.backend}  {case}")
        host.capture(args, window, path, mode, pose, extra=extra)
        info = result[case] = host.measure(path, pose, args.backend)
        host.save(path / "measurement.json", info)
        log = (path / "player.log").read_text(encoding="utf-8", errors="replace")
        order = "one+two" if case == "combined" else "one"
        if f"order={order} cache_capacity=0" not in log or bool(info["traced"][1]) != (case == "combined"):
            raise ValueError(f"incorrect bounce order in {case}")
        if case == "fallback" and "unsupported cache configuration, using one bounce" not in log:
            raise ValueError("missing rejection of unsupported cache capacity")
        if case != "combined":
            host.control.verify(pose, info, reference)
    if len({v["world_lights_sha256"] for v in result.values()}) != 1:
        raise ValueError("three-room spot snapshot changed")
    if any(result["relay"][k] != result["fallback"][k] for k in ("linear_sha256", "traced")):
        raise ValueError("fallback differs from one bounce")
    one, total = (result[k]["layers"] for k in ("target", "combined"))
    delta = total["composite"]["mean"][0] - one["composite"]["mean"][0]
    error = cache.relative(total["indirect"]["mean"], cache.CPU["target"])
    if one["direct"]["mean"] != total["direct"]["mean"] or max(error) > .1 \
            or not .9 < delta / reference["fine"]["target_two"][0] < 1.1:
        raise ValueError(f"unexpected two-bounce target: {error=}, {delta=}")
    return dict(cases=result, target_relative_error=error, target_red_composite_delta=delta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("vulkan", "d3d12"), required=True)
    for key in ("player", "rooms", "out"):
        parser.add_argument("--" + key, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    args.shader_root = args.player.parent if args.backend == "vulkan" else bench.ROOT
    args.out.mkdir(parents=True)
    scene = dense.fixture(args.out)
    ref_path = args.rooms / "three-room.json"
    reference = json.loads(ref_path.read_text())
    if reference["packages"] != host.three_room.validate_packages(args.rooms):
        raise ValueError("three-room packages changed")
    stock = programs(args)
    with tempfile.TemporaryDirectory() as tmp:
        overlay = Path(tmp)
        old = build_reference(args.backend, overlay)
        if any(sha == stock["shaders"][name] for name, sha in old.items()):
            raise ValueError("reference and deployed modules unexpectedly identical")
        report = dict(**stock, reference_shaders=old, reference_defines=OFF, fixture_sha256=bench.digest(scene),
                      rooms_sha256=bench.digest(ref_path))
        host.save(args.out / "inputs.json", report)
        import tkinter as tk
        window = Preview(None)
        try:
            window.root.geometry("640x360+40+100")
            image = tk.Label(window.root, text="Preparing 256 point lights")
            image.place(x=0, y=0, width=640, height=360)
            full, table, before = points(args, window, image, scene, "generic", overlay)
            actual, snapshot, after = points(args, window, image, scene, "production", args.shader_root)
            scores = {k: dense.compare_rgb(full[k], actual[k], "production") for k in full}
            report.update(table_sha256=table, validation=[before, after], linear=scores)
            host.save(args.out / "points.json", report)
            if table != snapshot or min(scores["direct"]["full_mean_rgb"]) <= 0 \
                    or max(v["max_relative"] for v in scores.values()) > .002:
                raise ValueError(f"dense output differs: {scores}")
            image.destroy()
            window.root.geometry("480x150+40+100")
            report.update(rooms=rooms(args, window, reference), window_checks=window.checks,
                          max_instances=window.max_instances)
        finally:
            window.close()
    if programs(args) != stock:
        raise ValueError("production program changed during checks")
    host.save(args.out / "summary.json", report)
    print(args.backend, scores, report["rooms"]["target_relative_error"])


if __name__ == "__main__":
    main()

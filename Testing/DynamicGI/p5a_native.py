"""P5A fixed-depth measurements on the same four worlds as the P0 control.

Keep the 1080p render target and display one small live preview of the three
linear ROI means. Preview exposure is independent of all numeric comparisons.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time

import capture_three_room as control
from bench_bounce import wait_for_idle_window
from check_receivers import Frame
from p4_native import check_device, save
from response import samples
import three_room


class Preview:
    def __init__(self, helper):
        self.pipe = subprocess.Popen([helper], stdin=subprocess.PIPE, text=True) if helper else None
        if not self.pipe:
            import tkinter as tk

            self.root = tk.Tk()
            self.root.attributes("-topmost", True)
            self.root.geometry("480x150+40+100")
            self.colors = []
            for i, label in enumerate(("Direct", "Indirect", "Composite")):
                cell = tk.Label(self.root, width=18, height=6)
                cell.grid(row=0, column=i, padx=10, pady=10)
                self.colors.append(cell)
                tk.Label(self.root, text=label).grid(row=1, column=i)

    def display(self, label, path=None):
        colors = []
        if path:
            for name in control.LAYERS.values():
                data = path.read(*name.split("/"), "<256e")
                rgb = [statistics.mean(data[i::4]) for i in range(3)]
                gain = 1 / max(1e-6, *rgb)
                colors.append("".join(f"{int(255*max(0, v*gain)**.4545):02x}" for v in rgb))
        if self.pipe:
            print("|".join([label, *colors]), file=self.pipe.stdin, flush=True)
        else:
            self.root.title("GI  " + label)
            for widget, color in zip(self.colors, colors):
                widget.configure(background="#" + color)
            self.root.update()

    def close(self):
        if self.pipe:
            self.pipe.stdin.close()
            self.pipe.wait(timeout=5)
        else:
            self.root.destroy()


def capture(args, window, path, mode, pose, *, frames=96, extra=None, timing=False):
    path.mkdir(parents=True)
    passes = [*control.LAYERS.values(), "GI.GBuffer/albedo", "GI.GBuffer/normal", "GI.GBuffer/depth"]
    settings = dict(
        PRIMAL_RENDER_SCALE=".5",
        PRIMAL_TONE_ADAPT="0",
        PRIMAL_TONE_EV="0",
        PRIMAL_WORLD_BOUNCE_SAMPLES="256",
        PRIMAL_VK_WORLD_BOUNCE_SPACING="64",
        PRIMAL_WORLD_BOUNCE_REUSE="1",
        PRIMAL_VK_WORLD_SKY_SAMPLES="0",
        PRIMAL_GI_VIS_DIVISOR="4",
        PRIMAL_SC_RADIOSITY_STRIDE="4",
        PRIMAL_TEST_PLAYER_GRAPH_ENTRY="external",
        PRIMAL_P4_LIGHT_TIMING="1",
        PRIMAL_WORLD_BOUNCE_AUDIT="1",
        PRIMAL_RG_TIMESTAMPS="1",
        PRIMAL_SHADER_ROOT=str(args.shader_root.resolve()),
        LUMEN_COMPARE_DIR=str(path),
        LUMEN_COMPARE_FRAMES=",".join(map(str, range(1, frames + 1))),
        LUMEN_COMPARE_PASSES="DeferredLighting,FusionIndirect,FusionComposite,GI.GBuffer,"
        "WorldBounceReference,WorldBounce.Work,SurfaceCache.WorldLights",
        LUMEN_COMPARE_TEXTURE_ROIS=";".join(
            [s + "@956,536,8,8" for s in passes] + ["WorldBounceReference/WorldBounceIrradiance@14,8,2,2"]
        ),
    )
    if mode != "baseline":
        settings["PRIMAL_WORLD_BOUNCE_DEPTH"] = mode
    if args.backend == "vulkan":
        settings["PRIMAL_VULKAN_SYNC_VALIDATION"] = "1"
    elif args.backend == "metal":
        settings["MTL_DEBUG_LAYER"] = "1"
    else:
        settings.update(
            PRIMAL_P1_D3D12_SCENE="1",
            PRIMAL_D3D12_VALIDATION="1",
            PRIMAL_D3D12_ERROR_LOG="1",
            PRIMAL_P1_D3D12_EXACT_GI="1",
            PRIMAL_P1_D3D12_EXACT_NANITE="1",
            PRIMAL_P1_D3D12_STABLE_TABLES="1",
        )
    cmd = [
        str(args.player),
        "--backend",
        args.backend,
        "--world-gi",
        "--debug",
        "--offscreen",
        "--fixed",
        "--world",
        str(args.rooms / (pose + "-world") / "project.primalworld"),
        "--width",
        "1920",
        "--height",
        "1080",
        "--dryrun",
        str(frames),
    ]
    if extra:
        settings.update(extra)
    if timing:
        cmd.remove("--debug")
        cmd.extend(["--clock-trace", str(path / "clock.csv")])
        for key in list(settings):
            if key.startswith("LUMEN_COMPARE") or "VALIDATION" in key or key in (
                "MTL_DEBUG_LAYER", "PRIMAL_WORLD_BOUNCE_AUDIT", "PRIMAL_P4_LIGHT_TIMING"
            ):
                del settings[key]
        settings["PRIMAL_WORLD_BOUNCE_TIMING"] = "1"
    label = f"{args.backend}   {mode}   {pose}"
    if timing:
        label += "   updates " + settings.get("PRIMAL_WORLD_BOUNCE_UPDATES", "explicit")
    window.display(label)
    gpu = wait_for_idle_window(120, 35, consecutive=3)
    print(label, "pre-launch GPU %", gpu, flush=True)
    start = time.monotonic()
    with (path / "player.log").open("wb") as stream:
        with subprocess.Popen(
            cmd,
            cwd=control.ROOT,
            env=control.clean_environment() | settings,
            stdout=stream,
            stderr=subprocess.STDOUT,
        ) as player:
            current = 0
            while player.poll() is None:
                if time.monotonic() - start > max(300, 3 * frames):
                    player.terminate()
                    raise TimeoutError(label)
                if timing:
                    window.display(f"{label}   {time.monotonic()-start:.0f}s")
                    time.sleep(0.25)
                    continue
                ready = [int(p.parent.name[6:]) for p in path.glob("frame-*/capture.json")]
                # Only show finished readbacks. The newest one may still be open.
                if len(ready) > 1 and max(ready) - 1 > current:
                    current = max(ready) - 1
                    window.display(f"{label}   {current}/{frames}", Frame(path, current))
                else:
                    window.display(label)
                time.sleep(0.1)
            code = player.returncode
    save(
        path / "run.json",
        dict(
            command=cmd,
            settings=settings,
            returncode=code,
            prelaunch_gpu=gpu,
            seconds=time.monotonic() - start,
            player_sha256=control.native.digest(args.player),
        ),
    )
    if code:
        raise ValueError(f"{label} exited {code}")
    window.display(f"{label}   {frames}/{frames}", None if timing else Frame(path, frames))


def measure(path, pose, backend):
    log = (path / "player.log").read_text(encoding="utf-8", errors="replace")
    if any(
        marker not in log
        for marker in (
            f"active RHI backend={backend}",
            "dryrun complete: 96 frames",
            "[WorldBounceReference] grid=30x17 cosine_samples=256 ",
        )
    ):
        raise ValueError(f"missing player or bounce receipt in {path}")
    validation = check_device(log, backend, "three", require_gtx=sys.platform == "win32")
    inputs = control.validate_inputs(path, pose, warmup=32)
    times = re.findall(
        r"\[WorldBounceTiming\] source=(\d+) bounce_ms=([\d.e+-]+) graph_ms=([\d.e+-]+) read_ok=(\d)", log
    )
    rays, digests = [], hashlib.sha256()
    for frame in range(1, 97):
        data = Frame(path, frame)
        counts = data.read("WorldBounce.Work", "rays", "<1020I")
        mask = data.read("WorldBounce.Work", "receivers", "<510I")
        if any(m not in (0, 1, 2) or (m != 1 and (a or b)) for m, a, b in zip(mask, counts[::2], counts[1::2])):
            raise ValueError(f"work mismatch at {frame}")
        rays.append([sum(counts[::2]), sum(counts[1::2]), mask.count(1), mask.count(2)])
        if frame in control.FRAMES:
            for layer in control.LAYERS.values():
                digests.update(data.read(*layer.split("/"), "<512s")[0])
    if not sum(r[0] for r in rays):
        raise ValueError("no actual bounce rays")
    save(
        path / "work.json",
        dict(
            columns=["primary", "secondary", "traced_tiles", "reused_tiles"],
            frames=rays,
            timings=times,
            timing_columns=["graph_sequence", "bounce_ms", "graph_ms", "read_ok"],
        ),
    )
    layers = {}
    for key, resource in control.LAYERS.items():
        values = samples(path, resource)
        layers[key] = control.summarize({n: values[n] for n in control.FRAMES})
    return dict(
        **inputs,
        validation=validation,
        layers=layers,
        linear_sha256=digests.hexdigest(),
        traced=[sum(x) for x in list(zip(*rays))[:2]],
        steady_rays=[sum(x) for x in list(zip(*rays[32:]))[:2]],
        steady_tile_coverage=sum(r[2] + r[3] for r in rays[32:]) / (64 * 510),
        gpu_median_ms=[statistics.median(float(row[k]) for row in times) for k in (1, 2)] if times else None,
    )


def acceptance(report, reference):
    # Authored sRGB8 and the actual linear RGBA8 albedo atlas have different
    # quantization. Report both, without fitting a scale to measured light.
    one, two, total, off = (report[key] for key in ("baseline", "second", "2", "1"))
    for key, cases in report.items():
        for pose, info in cases.items():
            if (info["traced"][1] > 0) != (key in ("second", "2")):
                raise ValueError(f"unexpected secondary ray count in {key}/{pose}")
    expected = reference["fine"]["target_two"]
    grey = three_room.room.srgb(reference["srgb8"]["grey"][0])
    red = [three_room.room.srgb(c) for c in reference["srgb8"]["red"]]

    def ratio(x):
        return (round(x * 255) / 255) / x

    represented = [y * ratio(c) * ratio(grey) ** 2 for c, y in zip(red, expected)]
    if reference["panel_incident_lux"] != 25 or max(reference["relative_change"].values()) > 0.025:
        raise ValueError("spot calibration or convergence failed")

    def rgb(cases, pose, layer="indirect"):
        return cases[pose]["layers"][layer]["mean"]

    residual = {}
    for pose in three_room.CAMERAS:
        control.verify(pose, one[pose], reference)
        for cases in (two, total):
            info = cases[pose]
            if info["world_lights_sha256"] != one[pose]["world_lights_sha256"]:
                raise ValueError(f"light snapshot changed at {pose}")
            if rgb(cases, pose, "direct") != rgb(one, pose, "direct"):
                raise ValueError(f"direct term changed at {pose}")
            if pose == "sealed" and any(max(layer["peak_abs"]) for layer in info["layers"].values()):
                raise ValueError("sealed receiver must remain exactly dark")
        # Independent fixed-depth captures, allowing RGBA16F rounding.
        combined = zip(rgb(one, pose), rgb(two, pose), rgb(total, pose))
        residual[pose] = max(abs(a + b - c) for a, b, c in combined)
        if residual[pose] > max(2**-23, 0.002 * max(rgb(total, pose))):
            raise ValueError(f"indirect energy does not add up at {pose}")
    for pose in ("relay", "target"):
        if off[pose]["linear_sha256"] != one[pose]["linear_sha256"] or off[pose]["traced"][1]:
            raise ValueError(f"one-bounce fallback changed at {pose}")
    if max(two["relay"]["layers"]["indirect"]["peak_abs"]) > 0.01 * expected[0]:
        raise ValueError("the relay received its own one-bounce contribution twice")
    value = rgb(two, "target")
    err = [abs(x / y - 1) for x, y in zip(value, represented)]
    authored = [abs(x / y - 1) for x, y in zip(value, expected)]
    composite_delta = [
        a - b for a, b in zip(rgb(total, "target", "composite"), rgb(one, "target", "composite"))
    ]
    # The composite also applies the dielectric Fresnel term. It is not the
    # Lambert reference. A bright raw signal alone must not pass the test.
    if max(err) > 0.10 or authored[0] > 0.10 or not 0.9 < composite_delta[0] / expected[0] < 1.1:
        raise ValueError(f"second-order energy outside tolerance: {value}, {composite_delta}")
    return dict(
        target=value,
        cpu=expected,
        cpu_unorm8=represented,
        relative_to_cpu=authored,
        relative_to_unorm8=err,
        max_additive_residual=residual,
        composite_delta=composite_delta,
        fallback_identity=["relay", "target"],
        sealed_exact_zero=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("rooms", "player", "out", "shader-root"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--backend", choices=("metal", "vulkan", "d3d12"), required=True)
    parser.add_argument(
        "--preview", type=Path, help="External preview reading label|RGB|RGB|RGB lines instead of Tk"
    )
    parser.add_argument(
        "--stage", choices=("baseline", "second", "2", "1", "all", "verify"), default="baseline"
    )
    parser.add_argument("--poses", nargs="+", choices=three_room.CAMERAS, default=list(three_room.CAMERAS))
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    args.rooms, args.player, args.out = args.rooms.resolve(), args.player.resolve(), args.out.resolve()
    ref = json.loads((args.rooms / "three-room.json").read_text())
    packages = ref.pop("packages")
    if packages != three_room.validate_packages(args.rooms) or ref != json.loads(
        json.dumps(three_room.reference(three_room.boxes()))
    ):
        raise ValueError("fixture or CPU reference changed")
    summary = args.out / "summary.json"
    report = json.loads(summary.read_text()) if summary.exists() else {}
    modes = ["baseline", "second", "2", "1"] if args.stage == "all" else [args.stage]
    if args.stage == "verify":
        modes = []
    window = Preview(args.preview) if modes and not args.analyze_only else None
    try:
        for mode in modes:
            cases = report.setdefault(mode, {})
            for pose in args.poses:
                if mode == "1" and pose not in ("relay", "target"):
                    continue
                path = args.out / mode / pose
                if window:
                    capture(args, window, path, mode, pose)
                info = cases[pose] = measure(path, pose, args.backend)
                print(
                    mode,
                    pose,
                    info["layers"]["indirect"]["mean"],
                    info["traced"],
                    info["gpu_median_ms"],
                    flush=True,
                )
                if mode in ("baseline", "1"):
                    control.verify(pose, info, ref)
                if mode in ("baseline", "1") and info["traced"][1]:
                    raise ValueError("unexpected second segment")
                if mode in ("second", "2") and not info["traced"][1]:
                    raise ValueError("missing second segment")
                if mode != "baseline":
                    order = {"second": "two", "2": "one+two", "1": "one"}[mode]
                    if f"order={order}" not in (path / "player.log").read_text(errors="replace"):
                        raise ValueError("missing order receipt")
                save(summary, report)
    finally:
        if window:
            window.close()
    if args.stage in ("all", "verify"):
        decision = acceptance(report, ref)
        save(args.out / "acceptance.json", decision)
        print(json.dumps(decision))


if __name__ == "__main__":
    main()

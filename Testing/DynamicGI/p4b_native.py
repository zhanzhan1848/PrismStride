"""Dense Player functional check. Use a fresh OUT, one backend at a time.

Compare full and overflow with the UID audit, then read actual production
output with that audit disabled (it would override the sampling shader).
The Windows Player has no swapchain blit. Show its linear GPU readback in
one small window. Timings are diagnostics only, never presentation timings.
"""
import argparse
import hashlib
from pathlib import Path
import re
import struct
import subprocess
import sys
from time import monotonic

from bench_bounce import wait_for_idle_window
from check_receivers import Frame
from light_scale import HEADER, RECORD
from p4_audit import compare_audits, read_audit
from p4_native import capture_settings, check_device, room_input, save
from p4_quality import LAYERS, compare_rgb
from p4b_rgb import history_stats
from player_bounce_room import guid

WIDTH, HEIGHT = 640, 360
OUTPUT = ("DeferredLighting", "DeferredOutput")
TABLE = ("SurfaceCache.WorldLights", "table")


def fixture(out):
    scene = out / "dense.primalrun"
    # Concentrate the 256 lights above the camera's floor receiver. Use
    # the same entity order on every API. Keep a red hero and two tail bands.
    text = room_input(out, spot=False)
    for i in range(256):
        x, y, z = 0.55 + .06 * (i % 16), 1.3 + .06 * (i // 16 % 8), -.5 + .5 * (i // 128)
        color = "48 1 0 0" if i == 255 else ("0.3 0 1 0" if i % 2 else "0.3 0 0 1")
        text += (f'entity\nidentity {guid(f"dense-{i}")}\nname "dense-{i}"\npos {x:g} {y:g} {z:g}\n'
                 f'light 1 {color} 6 0 0 1 v2_rad_half 0 1\nend\n')
    scene.write_bytes(text.encode())
    return scene


def preview(window, path):
    # Display the captured producer instead of an empty Win32 Player surface.
    import tkinter as tk
    frame = Frame(path, 6)
    data = frame.directory / frame.resources[OUTPUT]["file"]
    rgb = bytearray()
    for pixel in struct.iter_unpack("<4e", data.read_bytes()):
        rgb.extend(int(255 * min(1., max(0., c)) ** (1/2.2)) for c in pixel[:3])
    image = tk.PhotoImage(data=f"P6 {WIDTH} {HEIGHT} 255\n".encode() + rgb, format="PPM")
    window.image = image
    window.configure(image=image)
    window.update()


def capture(args, scene, case, window):
    dest = scene.parent / case
    dest.mkdir()
    env, settings = capture_settings(args.binary, dest, case, args.backend)
    settings.update(PRIMAL_P4_WLG2="0", PRIMAL_P4_LIGHT_TIMING="1", PRIMAL_RG_TIMESTAMPS="1",
                    PRIMAL_VK_LIGHT_SEED="17")
    # Capture direct lighting plus the same small indirect/composite ROI.
    settings["LUMEN_COMPARE_TEXTURE_ROIS"] = LAYERS["direct"] + "@0,0,640,360;" + ";".join(
        name + "@304,164,32,32" for name in (LAYERS["indirect"], LAYERS["composite"]))
    if case not in ("full", "overflow"):
        settings.pop("PRIMAL_P4_LIGHT_AUDIT")
        settings["PRIMAL_VK_LIGHT_SAMPLING"] = "spatial" if case == "spatial" else "temporal"
        settings["PRIMAL_VK_DI_AUDIT"] = "1"
        if case == "fallback":
            settings["PRIMAL_VK_LIGHT_GRID"] = "0"
    cmd = [str(args.binary), "--backend", args.backend, "--world-gi", "--debug", "--fixed",
           "--scene", str(scene), "--width", str(WIDTH), "--height", str(HEIGHT), "--dryrun", "6"]
    if window is not None:
        cmd.append("--offscreen")
        window.master.title(f"Primal • {args.backend} • {case} • GPU readback")
        window.update()
    pre = wait_for_idle_window(90, 35, consecutive=3)
    print("capture", args.backend, case, "pre-launch GPU %", pre, flush=True)
    with (dest / "player.log").open("wb") as f:
        with subprocess.Popen(cmd, env=env | settings, stdout=f, stderr=subprocess.STDOUT) as player:
            deadline = monotonic() + 180
            while player.poll() is None:
                if window is not None:
                    window.update()
                if monotonic() >= deadline:
                    player.terminate()
                    raise TimeoutError(case)
                try:
                    player.wait(timeout=.1)
                except subprocess.TimeoutExpired:
                    continue
            code = player.returncode
    save(dest / "run.json", dict(backend=args.backend, command=cmd, settings=settings, returncode=code,
                                 fixture_sha256=hashlib.sha256(scene.read_bytes()).hexdigest()))
    if code:
        raise ValueError(f"Player exited {code} in {case}")
    if window is not None:
        preview(window, dest)


def analyze(out, backend, cases):
    result, audits, baseline = {}, {}, {}
    for case in cases:
        dest = out / case
        log = (dest / "player.log").read_text(encoding="utf-8", errors="replace")
        if f"active RHI backend={backend}" not in log or "dryrun complete: 6 frames" not in log:
            raise ValueError(f"incomplete {backend} run in {case}")
        item = result[case] = dict(validation=check_device(log, backend, case, require_gtx=sys.platform == "win32"))
        frame = Frame(dest, 6)
        size = frame.resources[TABLE]["bytes"]
        raw = frame.read(*TABLE, f"{size}s")[0]
        ids = [r[16] for r in RECORD.iter_unpack(raw[HEADER.size:])]
        if len(set(ids)) != 256 or len(ids) != HEADER.unpack_from(raw)[1]:
            raise ValueError("incomplete dense snapshot")
        item["table_sha256"] = hashlib.sha256(raw).hexdigest()
        if case == "full":
            item["uids"] = ids
        if item["table_sha256"] != result["full"]["table_sha256"]:
            raise ValueError("light snapshot changed")
        if case in ("full", "overflow"):
            audit = audits[case] = read_audit(frame, ids)
            item["routes"] = {k: [v["queries"], v["full"], v["overflow"]] for k, v in audit.items()}
            if case == "overflow":
                linear = item["probe_linear"] = {}
                matches = compare_audits(audits["full"], audit, linear=linear)
                item["matches"] = matches
                if not matches["deferred"] or not all(q["overflow"] for q in audit.values()) or max(
                        v["max_relative"] for v in linear.values()) > 1e-4:
                    raise ValueError("missing overflow or exact receiver mismatch")
        for name in ("indirect", "composite"):
            rgba = frame.read(*LAYERS[name].split("/"), "<4096e")
            color = [v for i, v in enumerate(rgba) if i % 4 != 3]
            if case == "full":
                baseline[name] = color
            item[name] = compare_rgb(baseline[name], color, "actual")
        if item["indirect"]["max_relative"] > 1e-4:
            raise ValueError(f"indirect light changed in {case}")
        desc = frame.resources[OUTPUT]
        if (desc["width"], desc["height"], desc["format"]) != (WIDTH, HEIGHT, 55):
            raise ValueError("expected native RGBA16F")
        pixels = frame.read(*OUTPUT, f"<{WIDTH*HEIGHT*4}e")
        center = [v for y in range(164, 196) for v in pixels[4*(y*WIDTH+304):4*(y*WIDTH+336)]]
        rgb = [v for i, v in enumerate(center) if i % 4 != 3]
        if case == "full":
            reference = rgb
        measures = item["direct"] = compare_rgb(reference, rgb, "actual")
        target = measures["full_mean_rgb"]
        if min(target) <= 0:
            raise ValueError("unlit reference channel")
        error = item["mean_error"] = max(abs(x/y-1) for x, y in zip(measures["actual_mean_rgb"], target))
        proposal = re.search(r"\[WorldLightSampling\] deferred samples=8 seed=17 proposal=(\w+)", log)
        item["proposal"] = proposal[1] if proposal else "exact"
        if case in ("temporal", "spatial"):
            if item["proposal"] != case or error > .05 or measures["max_abs"] == 0:
                raise ValueError(f"unexpected {case}: {measures}, proposal={proposal}, error={error}")
            if case == "temporal":
                hist = item["history"] = history_stats(center[3::4], case)
                if hist["confidence"] <= 1 or hist["old_winners"] <= 0:
                    raise ValueError("missing historical samples")
        elif proposal or measures["max_relative"] > 1e-4:
            raise ValueError(f"exact fallback mismatch in {case}")
        item["gpu_ms"] = [(int(n), p, float(t)) for n, p, t in re.findall(
            r"\[WorldLightPass\] source=(\d+) pass=(\w+) gpu_ms=([\d.e+-]+)", log)]
        print(case, item["proposal"], target, error, item.get("history"), flush=True)
        save(out / "summary.json", result)
    if backend == "d3d12" and len({p for v in result.values() for _, p, ms in v["gpu_ms"] if ms > 0}) < 2:
        raise ValueError("missing D3D12 pass timings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--backend", required=True, choices=("metal", "vulkan", "d3d12"))
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    out = args.out.resolve()
    cases = ["full", "overflow"]
    if args.backend == "vulkan":
        cases += ["spatial", "temporal", "fallback"]
    else:
        cases.append("unsupported")
    if not args.analyze_only:
        out.mkdir(parents=True)
        scene = fixture(out)
        window = None
        if sys.platform == "win32":
            import tkinter as tk
            root = tk.Tk()
            root.attributes("-topmost", True)
            root.geometry(f"{WIDTH}x{HEIGHT}+32+32")
            window = tk.Label(root, text="Primal • Reading GPU output", borderwidth=0)
            window.pack()
        for case in cases:
            capture(args, scene, case, window)
        if window is not None:
            root.destroy()
    analyze(out, args.backend, cases)


if __name__ == "__main__":
    main()

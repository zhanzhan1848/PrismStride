"""Run Vulkan 4B single-frame direct-light steps on the existing two-room assets.

python3 -B Testing/DynamicGI/p4b_events.py ROOM_OPEN ROOM_WITH_DOOR OUT --binary VK_SPONZA
"""
import argparse
import json
from pathlib import Path
from statistics import fmean, median
import struct
import subprocess
import sys

if __package__:
    from . import p4b_rgb as rgb
    from .p4_quality import LAYERS
else:
    import p4b_rgb as rgb
    from p4_quality import LAYERS

# Looking down at the grey floor at x=1. Rays to the lamps cross the opening
# at positive Z and the fixed 16 cm partition at negative Z.
CAMERA = "1,1,-0.001,-89.9427,90"
CENTERS = {"door": 180, "wall": 900}
BEFORE, STEP, RESTORED = range(4, 8), range(8, 13), range(13, 18)


def lamps(shadows, z=0):
    rows = ["world-lights-v1"]
    for i in range(33):
        # Exact red is isolated. Only sampled lamps supply green and blue.
        color = (1, 0, 0) if not i else (0, i % 2, 1-i % 2)
        x = -1 + .015 * ((i % 8) - 3.5)
        y = 1 + .025 * ((i // 8) - 2)
        rows.append(" ".join(map(str, (9000+i, 1, round(x, 4), round(y, 4), z, 0, 0, 1,
                                       *color, 4, 6, 1, 0, int(shadows)))))
    return "\n".join(rows) + "\n"


def capture(args, event, proposal):
    control = event.endswith("unblocked")
    scene = args.closed if event.startswith("door") else args.open
    dest = args.out / (event + "-" + (proposal or "full"))
    if (dest / "fixture-capture.json").exists():
        return dest
    lights = args.out / ("unblocked.txt" if control else "projected.txt")
    lights.write_text(lamps(not control))
    env = rgb.capture_env(16, proposal, 17 if proposal else None, full=not proposal)
    if proposal in ("temporal", "neighbor"):
        env["PRIMAL_VK_DI_AUDIT"] = "1"
        if event == "door":
            env["PRIMAL_VULKAN_SYNC_VALIDATION"] = "1"
    cmd = [sys.executable, "-B", str(rgb.HERE / "run_room.py"), str(scene), str(dest),
           "--binary", str(args.binary), "--native-1080", "--lights", str(lights),
           "--camera=" + CAMERA, "--bounce-samples", "256", "--spacing", "64",
           "--passes", ",".join(layer.split("/")[0] for layer in LAYERS.values())]
    for layer in LAYERS.values():
        cmd += ["--texture-roi", layer + "@944,164,32,752"]
    if control:
        cmd += ["--frame", "6"]
    else:
        cmd += ["--frame", "17", "--sample-frames", *map(str, range(4, 17)),
                "--step-frame", "8", "--return-frame", "13"]
        if event == "door":
            cmd += ["--door-height", "3"]
        elif event == "camera":
            # 0.8 m pan moves the upper probe into full shadow without a camera cut.
            cmd += ["--step-camera=1,1,-0.801,-89.9427,90"]
        elif event == "move":
            moved = args.out / "moved.txt"
            moved.write_text(lamps(True, z=-1))
            cmd += ["--step-lights", str(moved)]
        else:
            cmd += ["--step-lights", str(scene / "empty-lights.txt")]
    print(dest.name, flush=True)
    with dest.with_suffix(".log").open("x") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return dest


def read_run(dest):
    proposal = dest.name.rsplit("-", 1)[1]
    receipt = rgb.check_receipt(dest, proposal, 17 if proposal != "full" else None)
    trace = {}
    for n in receipt["sample_frames"]:
        frame = rgb.Frame(dest, n)
        trace[n] = {}
        for name, layer in LAYERS.items():
            key = tuple(layer.split("/"))
            desc = frame.resources[key]
            if (desc["format"], desc["width"], desc["height"]) != (55, 32, 752):
                raise ValueError(f"expected a 32x752 RGBA16F strip at {layer}")
            raw = frame.read(*key, f"{desc['bytes']}s")[0]
            trace[n][name] = {}
            for zone, y in CENTERS.items():
                offset = (y - 16 - desc["source_y"]) * 32 * 8
                pixels = struct.iter_unpack("<4e", raw[offset:offset+32*32*8])
                r, g, b, a = zip(*pixels)
                trace[n][name][zone] = list(map(fmean, (r, g, b)))
                if proposal in ("temporal", "neighbor") and name == "direct":
                    # Optional alpha receipt from the real deferred lighting draw.
                    trace[n].setdefault("history", {})[zone] = rgb.history_stats(a, proposal)
    return trace


def steady(rows, frames):
    return list(map(median, zip(*(rows[i]["direct"]["door"] for i in frames))))


def response(rows, before, after, target):
    initial = steady(rows, before)
    c = max(range(3), key=lambda k: abs(target[k]-initial[k]))
    amplitude = abs(target[c]-initial[c])
    err = [abs(rows[i]["direct"]["door"][c]-target[c])/amplitude for i in after]
    first = next((j for j in range(len(err)-2) if max(err[j:j+3]) <= .10), None)
    return dict(initial=initial, target=target, channel="RGB"[c], f0=after.start, errors=err,
                t90_frames=first, stayed=first is not None and max(err[first:]) <= .10)


def analyze(trace):
    door, light = trace["door-spatial"], trace["light-spatial"]
    # Compare each step to the independent exhaustive run of the same asset.
    # The open and movable-door rooms may bind different floor materials.
    opened = steady(trace["door-full"], STEP[-3:])
    lit = steady(trace["light-full"], BEFORE)
    closed = steady(trace["door-full"], BEFORE)
    off = steady(trace["light-full"], STEP[-3:])
    steps = dict(open=response(door, BEFORE, STEP, opened),
                 close=response(door, STEP, RESTORED, closed),
                 off=response(light, BEFORE, STEP, off),
                 on=response(light, STEP, RESTORED, lit))
    reference = dict(door=trace["door-unblocked-full"][6]["direct"],
                     light=trace["unblocked-full"][6]["direct"])

    def leakage(scene, zone, frames):
        bright = reference[scene][zone]
        return [max(frame["direct"][zone][c] / bright[c] for frame in frames) for c in range(3)]

    hidden = dict(door_partition=leakage("door", "wall", door.values()),
                  light_partition=leakage("light", "wall", light.values()),
                  closed=leakage("door", "door", [door[i] for i in (*BEFORE, *RESTORED)]),
                  extinguished=leakage("light", "door", [light[i] for i in STEP]))
    residual = {name: max(abs(trace[name+"-full"][i]["direct"]["door"][c] -
                              trace[name+"-spatial"][i]["direct"]["door"][c])
                          for i in lit for c in (1, 2))
                for name, lit in (("door", STEP), ("light", BEFORE))}
    return dict(camera=CAMERA, steps=steps, unblocked=reference, max_dark_fraction=hidden,
                open_gb_delta=residual, trace=trace)


def temporal_events(args):
    # One independent full traversal per motion. The same 32x32 receiver
    # changes illumination on a door, lighting, light-position or camera step.
    report = {}
    for event in ("door", "light", "move", "camera"):
        ref = read_run(capture(args, event, None))
        rows = read_run(capture(args, event, args.sampling))
        before, after = steady(ref, BEFORE), steady(ref, STEP[-3:])
        steps = [response(rows, BEFORE, STEP, after), response(rows, STEP, RESTORED, before)]
        # Measure each sampled channel against its own full-traversal step.
        gb = {}
        for c in (1, 2):
            amplitude = abs(after[c] - before[c])
            gb["RGB"[c]] = [abs(rows[i]["direct"]["door"][c] - ref[i]["direct"]["door"][c]) /
                            amplitude for i in (*STEP, *RESTORED)]
        report[event] = dict(steps=steps, gb_error=gb, trace=rows, reference=ref)
        print(event, [step["t90_frames"] for step in steps],
              "worst G/B step residual", max(map(max, gb.values())), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("open", type=Path)
    p.add_argument("closed", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--binary", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--temporal", action="store_const", dest="sampling", const="temporal",
                      help="alias for --sampling temporal")
    mode.add_argument("--sampling", choices=("temporal", "neighbor"),
                      help="verify temporal or experimental neighbor reuse and motion against full traversal")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sampling:
        report = temporal_events(args)
        (args.out / (args.sampling + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return
    traces = {}
    for event in ("unblocked", "door-unblocked", "door", "light"):
        for proposal in ([None] if event.endswith("unblocked") else [None, "spatial"]):
            folder = capture(args, event, proposal)
            traces[folder.name] = read_run(folder)
    report = analyze(traces)
    (args.out / "events.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

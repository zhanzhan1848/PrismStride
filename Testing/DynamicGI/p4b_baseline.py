"""4B dense-light cost baseline. Run from the implementation checkout.

python3 -B Testing/DynamicGI/p4b_baseline.py ROOM OUT --binary VK_SPONZA
Use a fresh OUT. The two lists share positions, flux, IDs and motion.
Only shadow flags and their corresponding atlas budgets differ.
Full summation is the default. Use --sampling temporal for the recommended
Vulkan option, --sampling spatial for a single frame, or --sampling neighbor
for experimental high-quality reuse of an adjacent receiver.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from . import bench_bounce as bench, p4_baseline, p4_trajectory
else:
    import bench_bounce as bench
    import p4_baseline, p4_trajectory

CAMERA = "-1.5 1.5 -1.3 0 90"
PHASES = {"moving": (120, 420), "held": (420, 720)}
BUDGETS = {"single": 6, "multi": 16}


def lights(tick, multi):
    # Two depth slices in the open room. Keep P4.0's high-generation red
    # marker and total flux, but avoid degenerate co-located point lights.
    rows = ["world-lights-v1"]
    for i in range(256):
        marker = i == 255
        uid = (1 << 22) | 7002 if marker else 8000 + i
        x = -2.625 + .15 * (i % 16)
        y = .45 + .30 * ((i // 16) % 8)
        z = -.75 + 1.25 * (i // 128)
        if i % 4 == 0:
            y += .03 * (tick - 3)
        if marker:
            x, y, z = -1.5, 1.5, -.1
        rgb = (1, 0, 0) if marker else (0, 1 - i % 2, i % 2)
        flux = 100 if marker else 100 / 255
        casts = marker or (multi and i % 4 == 0)
        rows.append(" ".join(map(str, (uid, 1, round(x, 4), round(y, 4), z, 0, 0, 1,
                                       *rgb, flux, 3, 1, 0, int(casts)))))
    return "\n".join(rows) + "\n"


def prepare(folder, name):
    ids = []
    for tick in range(7):
        f = folder / f"step-{tick}.txt"
        f.write_text(lights(tick, name == "multi"))
        key = str(p4_baseline.reciprocal_hash(f))
        f.rename(folder / (key + ".txt"))
        ids.append(key)
    # A 12-frame ping-pong. Hold the last snapshot without moving the camera.
    records = [ids[6 - abs(6 - min(frame, 419) % 12)] for frame in range(728)]
    track = folder / "trajectory.txt"
    track.write_text("world-light-trajectory-v1\n" + "".join(
        f"{i} {key} {CAMERA}\n" for i, key in enumerate(records)))
    initial = folder / (records[0] + ".txt")
    return dict(id="256-dense-moving-" + name, lights=str(initial), trajectory=str(track),
                trajectory_sha256=bench.digest(track), record_fnv64=records,
                fixtures={key: bench.digest(folder / (key + ".txt")) for key in ids},
                id_fnv64=p4_trajectory.id_hash(initial), shadow_flags=65 if name == "multi" else 1,
                phases=PHASES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--sampling", nargs="?", const="temporal", choices=("spatial", "temporal", "neighbor"),
                        help="measure a 4B proposal in a separate window")
    parser.add_argument("--case", choices=BUDGETS, nargs="+", default=list(BUDGETS))
    parser.add_argument("--profile", choices=["frame", "passes"], nargs="+", default=["frame", "passes"])
    parser.add_argument("--keep-visible", action="store_true",
                        help="float the macOS test window on the current desktop during presentation timing")
    parser.add_argument("--desktop-idle-seconds", type=float, default=0,
                        help="on macOS wait for this many seconds of desktop inactivity before launch")
    parser.add_argument("--gpu-idle-max", type=int, choices=range(101), metavar="0..100",
                        help="wait for three consecutive idle checks before launch, with GPU usage at or below this percentage where reported")
    args = parser.parse_args()
    suffix = "-" + args.sampling if args.sampling else ""
    options = ["--light-sampling", args.sampling] if args.sampling else []
    if args.keep_visible:
        options.append("--keep-visible")
    for name in args.case:
        folder = args.out.resolve() / name
        spec = folder / "input.json"
        if spec.exists():
            case = json.loads(spec.read_text())
        else:
            folder.mkdir(parents=True, exist_ok=True)
            case = prepare(folder, name)
            spec.write_text(json.dumps(case, indent=2) + "\n")
        for profile in args.profile:
            window = folder / (profile + suffix)
            if args.gpu_idle_max is not None or args.desktop_idle_seconds > 0:
                usage = bench.wait_for_idle_window(900, args.gpu_idle_max, consecutive=3,
                                                   desktop_idle=args.desktop_idle_seconds)
                print("pre-window GPU %", usage, flush=True)
            print("start", name, window.name, flush=True)
            _, metrics, _ = bench.main([str(window), "--binary", str(args.binary), "--scene", str(args.scene),
                        "--lights", case["lights"], "--light-trajectory", case["trajectory"],
                        "--mode", "256", "--spacing", "64", "--fixed-gi-scale", "1",
                        "--profile", profile, "--light-grid", "on", "--cell-capacity", "32",
                        "--shadow-pages", str(BUDGETS[name]), "--trajectory-timeout", "900",
                        "--frames", "728", "--present-timing", *options])
            occluded = metrics["physical_display"].get("occluded_frames")
            if occluded:
                print(name, window.name, "occluded frames", len(occluded), "see metrics.json")
            if args.sampling:
                if f"[WorldLightSampling] deferred samples=8 seed=0 proposal={args.sampling}" not in (window / "render.log").read_text(errors="replace"):
                    raise ValueError(f"missing {args.sampling} sampling shader receipt")
            result = p4_baseline.observe(window, case, "wlg1", BUDGETS[name], 32)
            (window / "observed.json").write_text(json.dumps(result, indent=2) + "\n")
            print(name, window.name, result["gpu_ms"]["FrameCommandBuffer"], result["present_status"], flush=True)


if __name__ == "__main__":
    main()

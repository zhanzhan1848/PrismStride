"""Replay the Bistro + DefaultPlay robot fixture or inspect saved captures.

Run from the shader root with the Player libraries available. Requires Pillow.
Example: python RunClusterDagPlayer.py --out results --app /path/PrimalPlayer \
    --model /path/BistroExterior.model --robot /path/DefaultPlay

Use --cuts for unannounced camera changes at F13 and F25. The frozen
controls follow exactly the same route and residency checks as the actor.
Compare every sampled pose with its bind control and the full-residency render.
Use --stress-loops 5 for 121 animated frames without screenshots. Add
--require-recorded to reject any fallback to a synchronous submission.
Different pixels still require visual review. Jitter alone is not animation.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from PIL import Image, ImageChops


CASES = tuple(f"bistro-{mode}-{mb}" for mb in ("full", "8", "20") for mode in ("bind", "skin"))
# Fixed 960x540 view, covering the robot from head to feet.
ROBOT = (395, 190, 565, 460)


def replay(args):
    app = args.app.resolve(strict=True)
    model = args.model.resolve(strict=True)
    rig = args.robot.resolve(strict=True) / "robot_v1_play"
    paths = [model, *(rig.with_suffix(s).resolve(strict=True) for s in (".mesh", ".skel", ".anims"))]
    if any('"' in str(p) or "\n" in str(p) for p in paths):
        raise ValueError("unsupported scene path")
    model, mesh, skeleton, clips = (p.as_posix() for p in paths)
    source = Path(__file__).with_name("ClusterDagBistroRobot.primalrun.in").read_text(encoding="utf-8")
    args.out.mkdir(parents=True, exist_ok=False)
    for name in CASES:
        if args.stress_loops and "-bind-" in name:
            continue
        folder = args.out / name
        folder.mkdir()
        scene = folder / "scene.primalrun"
        animation = f'animation "{skeleton}" "{clips}" 0 1 1' if "-skin-" in name else ""
        scene.write_text(source.format(model=model, mesh=mesh, animation=animation), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith("PRIMAL_DAG_")}
        env.update(PRIMAL_FIXED_DT="0.016666667", PRIMAL_DAG_STREAM_STATS="1", PRIMAL_PASS_DEBUG="normal")
        env.pop("PRIMAL_TEST_DAG_CUT_VIEW", None)
        if args.cuts or args.stress_loops:
            env["PRIMAL_TEST_DAG_CUT_VIEW"] = "-6.5,1.7,-0.6,-0.244346,-1.6057,0"
        budget = name.rsplit("-", 1)[1]
        if budget != "full":
            env.update(PRIMAL_DAG_STREAMING="1", PRIMAL_DAG_INITIAL_ROOTS_FIRST="0", PRIMAL_DAG_STREAM_BUDGET_MB=budget)
        command = [str(app), "--scene", str(scene), "--width", "960", "--height", "540",
                   "--backend", "vulkan", "--offscreen", "--world-gi", "--mode", "3",
                   "--dryrun", str(24 * (args.stress_loops or 1) + 1),
                   "--animation-trace", str(folder / "animation.log"),
                   "--trace-out", str(folder / "trace.csv")]
        if not args.stress_loops:
            command += ["--record", str(folder), "--record-frames", "3", "--record-every", "12"]
        with (folder / "player.log").open("wb") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)


def changed_mask(a, b):
    red, green, blue = ImageChops.difference(a, b).split()
    return ImageChops.lighter(ImageChops.lighter(red, green), blue).point(lambda v: 255 if v else 0)


def check_cuts(name, log, stress_loops=0, require_recorded=False):
    if re.search(r"VUID-|GPU Address Fault|streaming prepare failed|skinning failed|\[DagStream\] kept", log):
        raise ValueError(f"{name}: rendering failure")
    markers = re.findall(r"\[DagPlayerCut\] frame=(\d+) away=(\d)", log)
    last = 24 * (stress_loops or 1) + 1
    frames = range(13, last + 1, 12)
    if markers != [(str(i), str((i // 12) % 2)) for i in frames]:
        raise ValueError(f"{name}: wrong camera route")
    streaming = not name.endswith("-full")
    animated = "-skin-" in name
    records = []
    for match in re.finditer(r"\[(DagPlayerCut|DagDemand|DagCut|DagStream|DagSkin|SavePNG)\] ([^\n]+)", log):
        records.append((match[1], dict(re.findall(r"(\w+)=([^\s]+)", match[2]))))
    skin = [row for tag, row in records if tag == "DagSkin"]
    if animated:
        if (len(skin) != last or any(int(r["cull"]) != i or r["ranges"] != "1"
                                     for i, r in enumerate(skin, 1))):
            raise ValueError(f"{name}: missing animated update")
        if require_recorded and any(r.get("recorded") != "true" for r in skin):
            raise ValueError(f"{name}: synchronous skinning fallback")
    elif skin:
        raise ValueError(f"{name}: unexpected bind control deformation")
    waits = []
    for start, (marker, row) in enumerate(records):
        if marker != "DagPlayerCut":
            continue
        frame = row["frame"]
        # A screenshot terminates a visual sample. In the longer trace the
        # deformation of this cull is the final event required for the frame.
        stop = "DagSkin" if stress_loops else "SavePNG"
        end = next((i for i in range(start+1, len(records)) if records[i][0] in (stop, "DagPlayerCut")), None)
        if end is None or records[end][0] != stop:
            raise ValueError(f"{name}: missing {stop} F{frame}")
        events = records[start + 1:end + 1] if stress_loops else records[start + 1:end]
        expected = (["DagDemand", "DagCut", "DagStream"] if streaming else []) + (["DagSkin"] if animated else [])
        if [tag for tag, row in events] != expected or any(r.get("cull", frame) != frame for tag, r in events):
            raise ValueError(f"{name}: missed cut or wrong publication order F{frame}")
        if streaming:
            demand, cut, publication = [r for tag, r in events[:3]]
            wait = float(cut["wait_ms"])
            if (demand["predicted"] != "false" or demand["generation"] == demand["applied"]
                    or cut["ready"] != "true" or cut["writable"] != "true"
                    or any(r["generation"] != demand["generation"] for tag, r in events)
                    or int(publication["reads"]) <= 0 or int(publication["evicted"]) <= 0
                    or not 0 <= wait <= 24):
                raise ValueError(f"{name}: late or unverified residency F{frame}")
            waits.append(wait)
    return waits


def inspect(root, cuts=False, stress_loops=0, require_recorded=False):
    control = []
    results = {}
    full_frames = []
    full_masks = []
    comparisons = {}
    waits = {}
    animated = None
    last = 24 * (stress_loops or 1) + 1
    for name in CASES:
        if stress_loops and "-bind-" in name:
            continue
        p = root / name
        log = (p / "player.log").read_text(encoding="utf-8", errors="replace")
        required = ["dagClusters=69404", "PassDebugView → normal", "[player] clean exit"]
        if not stress_loops:
            required.append("frames=3 rendered=25")
        if not all(s in log for s in required):
            raise ValueError(f"{name}: incomplete or wrong fixture")
        mb = name.rsplit("-", 1)[1]
        caches = re.findall(r"\[DagStream\] generation=.*?cache_bytes=(\d+)", log)
        if mb == "full":
            if caches or "ClusterDAG streaming:" in log:
                raise ValueError(f"{name}: unexpected streaming")
        else:
            capacity = int(mb) * 2**20
            if (not caches or max(map(int, caches)) > capacity
                    or not re.search(rf"ClusterDAG streaming: .*payload=\d+/{capacity} initial_fallback=(false|0)", log)):
                raise ValueError(f"{name}: streaming absent, wrong budget, fallback or over budget")
        if cuts or stress_loops:
            waits[name] = check_cuts(name, log, stress_loops, require_recorded)
        trace = [s.split(",") for s in (p / "animation.log").read_text().splitlines()
                 if s and not s.startswith("#")]
        if "-bind-" in name:
            control = []
            if trace:
                raise ValueError("bind control has an active animation")
        else:
            if ([r[0] for r in trace] != [str(i) for i in range(1, last + 1)]
                    or any(len(r) != 9 or r[-1] != "2" for r in trace)
                    or len({tuple(r[2:8]) for r in trace}) < 2):
                raise ValueError(f"{name}: missing or static joint trace")
            if animated is not None and animated != trace:
                raise ValueError(f"{name}: mismatched poses across budgets")
            if (cuts or stress_loops) and any(trace[i][2:8] == trace[i-1][2:8] for i in range(12, last, 12)):
                raise ValueError(f"{name}: no pose change on cut")
            animated = trace
        if stress_loops:
            continue
        changed = []
        poses = []
        comparison = []
        for i in range(3):
            with Image.open(p / f"frame_{i:04}.png") as im:
                if im.size != (960, 540):
                    raise ValueError(f"{name}: unexpected capture dimensions")
                crop = im.convert("RGB").crop(ROBOT)
            if "-bind-" in name:
                control.append(crop)
            else:
                mask = changed_mask(control[i], crop)
                if mb == "full":
                    full_frames.append(crop)
                    full_masks.append(mask)
                changed.append(mask.histogram()[255])
                poses.append(crop)
                comparison.append(dict(crop_pixels=changed_mask(crop, full_frames[i]).histogram()[255],
                                       mask_xor_pixels=ImageChops.difference(mask, full_masks[i]).histogram()[255]))
        if changed:
            results[name] = changed
            comparisons[name] = comparison
            if not all(changed) or any(a.tobytes() == b.tobytes() for a, b in zip(poses, poses[1:])):
                raise ValueError(f"{name}: bind pose or frozen robot crop despite advancing joints")
    if stress_loops:
        return dict(rendered=last, cut_wait_ms=waits)
    report = dict(frames=[1, 13, 25], crop=ROBOT, changed_pixels_vs_bind=results, vs_full=comparisons)
    if cuts:
        report["cut_wait_ms"] = waits
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("app", "model", "robot", "out"):
        parser.add_argument("--" + arg, type=Path, required=arg == "out")
    parser.add_argument("--inspect", action="store_true", help="inspect an existing run without launching Player")
    parser.add_argument("--cuts", action="store_true", help="require same-frame residency on F13 and F25")
    parser.add_argument("--stress-loops", type=int, default=0, help="animated round trips without captures")
    parser.add_argument("--require-recorded", action="store_true", help="require frame command skinning")
    args = parser.parse_args()
    if args.stress_loops < 0 or (args.stress_loops and args.cuts):
        parser.error("use either --cuts or a positive --stress-loops count")
    if args.require_recorded and not (args.cuts or args.stress_loops):
        parser.error("--require-recorded needs --cuts or --stress-loops")
    args.out = args.out.resolve()
    if not args.inspect:
        if not (args.app and args.model and args.robot):
            parser.error("--app, --model and --robot are required to run Player")
        replay(args)
    print(json.dumps(inspect(args.out, args.cuts, args.stress_loops, args.require_recorded)))

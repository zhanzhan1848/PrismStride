"""Check the A6 frozen animation replay and its unannounced yaw-cut variant.

Pass three M6 capture directories in full, 8 MiB, 20 MiB order. Each contains
run.json, result.json, timing/player.log, and five lossless PNGs. The cut
driver changes yaw only at UpdatePlayCamera, with no engine prefetch hints.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

CUTS = {134: 1, 140: 0, 180: 1, 238: 0}
IMAGES = ["view-%d.png" % frame for frame in CUTS] + ["bistro.png"]


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_run(root, budget, cuts):
    run = json.loads((root / "run.json").read_text())
    result = json.loads((root / "result.json").read_text())
    env = run["env"]
    check(result["exit"] == 0 and not result["concurrent"], root)
    check(run["host"] == ("cut" if cuts else "replay"), "wrong replay")
    check(env.get("PRIMAL_DAG_STREAMING") == ("1" if budget else None), "stream flag")
    check(int(env.get("PRIMAL_DAG_STREAM_BUDGET_MB", 0)) == budget, "budget")
    if cuts:
        check(env["PRIMAL_PLAYER_FRAME_GPU"] == "0", "expected in-frame recording")
    log = (root / "timing/player.log").read_text(errors="replace")
    check("clean exit" in log and "render=1920x1080" in log, "incomplete replay")
    check(not re.search("VUID-|VK_ERROR_|Validation Error|mvk-error|render failed", log), "GPU error")
    check(re.search(r"\[StaticDag\] owners=[1-9]", log), "no static geometry")
    poses, waits, events = [], {}, []
    generation = 0
    previous = None
    for line in log.splitlines():
        match = re.search(r"\[(DagPlayerCut|DagCut|DagSkin|DagWalk|A6.InputFrame)\] (.*)", line)
        if not match:
            continue
        kind, text = match.groups()
        data = dict(re.findall(r"(\w+)=(\S*)", text))
        frame = len(poses) + 1
        cutting = cuts and frame in CUTS
        if kind == "DagPlayerCut":
            check(cutting and not events and int(data["frame"]) == frame and
                  int(data["away"]) == CUTS[frame], f"bad cut marker at {frame}")
        elif kind == "DagCut":
            check(budget and int(data["frame"]) == frame and data["ready"] == "true",
                  f"missed publication at {frame}")
            check(events == (["DagPlayerCut"] if cutting else []), f"late publication at {frame}")
            check(0 < int(data["payload"]) <= int(data["budget"]) == budget << 20, "payload")
            check(int(data["owners"]) > 0 and int(data["generation"]) == generation + 1,
                  f"stale cut at {frame}")
            generation += 1
            wait = float(data["wait_ms"])
            check(0 <= wait <= 24, f"deadline at {frame}")
            if cutting:
                check(int(data["read_bytes"]) > 0, f"no page read at {frame}")
                waits[frame] = wait
        elif kind == "DagSkin":
            check(int(data["generation"]) == generation and int(data["ranges"]) > 0 and
                  data["recorded"] == "true", f"stale or missing skin at {frame}")
        elif kind == "DagWalk":
            check(int(data["tasks"]) > 0, f"empty walk at {frame}")
        else:
            check(int(data["render_frame"]) == frame and data["render_ok"] == "1", frame)
            expected = ["DagPlayerCut"] if cutting else []
            if budget and (cutting or "DagCut" in events):
                expected.append("DagCut")
            if frame > 1:  # F1 loads the scene.
                expected.extend(["DagSkin", "DagWalk"])
                check(not budget or generation, "no resident pages")
            check(events == expected, f"frame {frame} has {events}, expected {expected}")
            camera = tuple(float(data[k]) for k in "xyz")
            if cutting:
                check(math.dist(previous, camera) > 1, f"camera did not cut at {frame}")
            previous = camera
            poses.append(text)
            events.clear()
            continue
        events.append(kind)
    check(not events and len(poses) == 260, "missing frames")
    images = {name: hashlib.sha256((root / "timing" / name).read_bytes()).hexdigest()
              for name in IMAGES}
    check(images == result["png"] and len(set(images.values())) == len(IMAGES), "captures")
    return poses, images, waits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuts", action="store_true")
    parser.add_argument("runs", nargs=3, type=Path)
    args = parser.parse_args()
    reference = None
    for path, budget in zip(args.runs, (0, 8, 20)):
        poses, images, waits = read_run(path, budget, args.cuts)
        if reference is None:
            reference = poses, images
        check((poses, images) == reference, f"{path} trajectory or image mismatch")
        print(path.name, len(poses), "frames,", len(images), "identical captures, cut waits (ms)", waits)


if __name__ == "__main__":
    main()

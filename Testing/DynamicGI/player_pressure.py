"""Visible Vulkan Player pressure probe. Use an exported static World GI scene.
Build in a separate directory with -DENABLE_VULKAN=ON -DPRIMAL_ISOLATED_OUTPUTS=ON
and -DPRIMAL_P8C_TEST_PROBE=ON. Normal Player and EngineDLL builds omit injection.
python3 -B Testing/DynamicGI/player_pressure.py OUT --player BINARY --world project.primalworld
With only OUT, recheck an existing capture (including a SHA archive) offline.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import bench_bounce as bench
from check_receivers import Frame

FRAMES = 460
# Same jitter phase, before contraction, on the global SSBO, and after reload.
SAMPLES = (8, 136, 456)
ROI = (400, 225, 160, 90)


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def run(root, player, world, cold):
    root.mkdir(exist_ok=False, parents=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith(
        ("PRIMAL_", "SPGI_", "DDGI_", "LUMEN_COMPARE_", "SC_", "GI_", "RHI_TEST_"))}
    flags = dict(PRIMAL_SHADER_ROOT=str(player.parent), PRIMAL_P8C="1", PRIMAL_P8C_TEST_CEILING="1",
                 PRIMAL_P1_PAGE_DRAW="1", PRIMAL_P1_VMA_EVENTS="1", PRIMAL_TEST_PLAYER_GRAPH_ENTRY="external",
                 PRIMAL_VULKAN_SYNC_VALIDATION="1", PRIMAL_RENDER_SCALE="0.5",
                 PRIMAL_GI_VIS_DIVISOR="4", PRIMAL_SC_RADIOSITY_STRIDE="4", PRIMAL_GI_FIXED_SCALE="0.25",
                 PRIMAL_VK_WORLD_BOUNCE_SAMPLES="64", PRIMAL_VK_WORLD_BOUNCE_SPACING="32",
                 PRIMAL_VK_WORLD_BOUNCE_REUSE="1", PRIMAL_VK_WORLD_SKY_SAMPLES="0",
                 LUMEN_COMPARE_DIR=str(root), LUMEN_COMPARE_RAW_STARTUP="1",
                 LUMEN_COMPARE_FRAMES=",".join(str(f+1) for f in SAMPLES), LUMEN_COMPARE_PASSES="GI.GBuffer",
                 LUMEN_COMPARE_TEXTURE_ROIS=";".join(
                     "GI.GBuffer/"+k+"@"+",".join(map(str,ROI)) for k in ("albedo","normal","depth","orm")))
    if cold:
        # Default internal Player entry: the eager pool has never been referenced.
        flags = {k:v for k,v in flags.items() if not k.startswith("LUMEN_COMPARE_")}
        flags.pop("PRIMAL_P1_PAGE_DRAW")
        flags.pop("PRIMAL_TEST_PLAYER_GRAPH_ENTRY")
    cmd = [str(player), "--world", str(world), "--world-gi", "--backend", "vulkan", "--debug",
           "--fixed", "--width", "960", "--height", "540", "--dryrun", str(140 if cold else FRAMES)]
    idle = bench.wait_for_idle_window(120, 35, consecutive=3)
    meta = dict(command=cmd, env=flags, idle=idle, player=bench.digest(player), world=bench.digest(world))
    library = player.parent/"libEngineDLL.dylib"
    if library.exists():
        meta["engine"] = bench.digest(library)
    save(root/"inputs.json",meta)
    others = set()
    with (root/"player.log").open("x") as log:
        with subprocess.Popen(cmd, cwd=player.parent, env=env|flags, stdout=log, stderr=subprocess.STDOUT) as process:
            start = time.monotonic()
            while process.poll() is None:
                others.update(bench.other_engine_processes(process.pid))
                if time.monotonic() - start > 240:
                    process.terminate()
                    raise TimeoutError("Player probe")
                try:
                    process.wait(timeout=.75)
                except subprocess.TimeoutExpired:
                    pass
    save(root/"host.json",dict(overlapping=sorted(others), returncode=process.returncode))


def check_pixels(root):
    hashes = {}
    for f in SAMPLES:
        captures = Frame(root, f+1)
        meta = json.loads((captures.directory/"capture.json").read_text())
        if not meta["completion_checked"] or meta["engine_frame"] != f:
            raise ValueError("unconfirmed readback")
        for channel in ("albedo","normal","depth","orm"):
            info = captures.resources["GI.GBuffer",channel]
            if tuple(info[k] for k in ("source_x","source_y","width","height")) != ROI or info["bpp"] != 4:
                raise ValueError("wrong ROI")
            raw, = captures.read("GI.GBuffer", channel, f"{4*ROI[2]*ROI[3]}s")
            if channel == "depth" and len(set(raw[i:i+4] for i in range(0,len(raw),4))) == 1:
                raise ValueError("constant depth")
            key = hashlib.sha256(raw).hexdigest()
            if hashes.setdefault(channel, key) != key:
                raise ValueError(f"geometry output mismatch F{f} {channel}")
    return hashes


def verify(root):
    host = json.loads((root/"host.json").read_text())
    cold = "PRIMAL_P1_PAGE_DRAW" not in json.loads((root/"inputs.json").read_text())["env"]
    frames, entry = (140,"internal") if cold else (FRAMES,"external")
    log = (root/"player.log").read_text(errors="replace")
    markers = ("[P1PlayerDevice] hardware=1", "synchronization validation enabled",
               "[P8C] window shown=1", f"event=before_shutdown entry={entry} frame={frames} submitted={frames}",
               f"vkQueuePresentKHR successful={frames}", f"dryrun complete: {frames} frames", "[player] clean exit")
    if (host["returncode"] or host["overlapping"] or any(m not in log for m in markers) or
            any(m in log for m in ("[P8C] hidden", "[Vulkan validation] ERROR", "SYNC-HAZARD"))):
        raise ValueError("incomplete, occluded, concurrent or invalid Vulkan window")

    rows = []
    for line in log.splitlines():
        if "[P8C] frame=" in line:
            rows.append({k:int(v) if k != "action" else v for k,v in re.findall(r"(\w+)=(\w+)", line)})
    if len(rows) != frames or len({r["heap"] for r in rows}) != 1:
        raise ValueError("missing completion or changed heap")
    for f, r in enumerate(rows):
        low = 135 <= f < 446
        missing = 12 <= f < 16 or 143 <= f < 147
        if (r["frame"] != f or r["completed"] != f+1 or not r["native"] or not r["block"] or
                r["last"] > r["completed"] or r["limit"] != (1 if low else 2) or
                r["live"] == low or (r["budget"] == 0) != missing or
                (r["action"] == "no_budget") != missing or
                r["gap"] != (max(0,r["used"]-r["budget"]) if r["budget"] else 0)):
            raise ValueError(f"unexpected sample, action or ticket F{f}")
        if 16 <= f <= 135 and r["used"] <= r["budget"]*.85:
            raise ValueError("did not sustain high pressure")
        if f >= 147 and (r["budget"] != r["native"] or r["used"] >= .70*r["budget"]):
            raise ValueError("invalid recovery sample")
    release = rows[135]
    block = release["block"]
    if (release["action"] != "released" or release["last"] != (0 if cold else 136) or
            release["before"] - release["after"] != block or release["returned"] != block or
            release["expected"] != block or sum(r["returned"] for r in rows) != block or
            rows[136]["used"] > .85*rows[136]["budget"] or
            not re.search(r"\[P1SCRelease\] type=Buffer handle=\d+ last_use=136 completed=136", log)):
        raise ValueError("unconfirmed physical return")
    events = re.findall(r"\[VmaLifetime\] (create|release) block=(\d+) offset=0 bytes=\d+ block_bytes="
                        + str(block) + " dedicated=1 name=Nanite_PagePool", log)
    if ([k for k,_ in events] != ["create","release"]*(1 if cold else 2) or
            any(a[1] != b[1] for a,b in zip(events[::2],events[1::2]))):
        raise ValueError("unpaired dedicated allocations")
    result = dict(entry=entry, frames=frames, release=release, next_sample_delta=release["used"]-rows[136]["used"],
                  native_budget=rows[0]["native"], peak_usage=max(r["used"] for r in rows),
                  warnings=log.count("[Vulkan validation] WARN"))
    if cold:
        if any(r["draws"] or r["uploads"] for r in rows):
            raise ValueError("not an unused pool")
        return result
    if (min(r["gap"] for r in rows[140:143]) <= 0 or rows[446]["action"] != "restore" or
            rows[446]["generation"] != release["generation"]+1 or not release["draws"] or
            rows[446]["draws"] != release["draws"] or rows[446]["fallback"]-release["fallback"] != 311 or
            rows[447]["uploads"] <= release["uploads"] or rows[447]["draws"] <= release["draws"] or
            rows[-1]["fallback"] != rows[446]["fallback"]):
        raise ValueError("missing residual deficit, global fallback or generation revisit")
    result.update(residual_gap=rows[140]["gap"], restored=rows[446], revisit=rows[447],
                  pixel_sha256=check_pixels(root))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--player", type=Path)
    parser.add_argument("--world", type=Path)
    parser.add_argument("--cold", action="store_true", help="short internal-entry check without a page draw")
    args = parser.parse_args()
    root = args.out.resolve()
    if args.player:
        run(root, args.player.resolve(strict=True), args.world.resolve(strict=True), args.cold)
    result = verify(root)
    save(root/"summary.json", result)
    print(json.dumps(result))

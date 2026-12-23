"""Capture serial GTX 1060 VT probes and summarize the same native CSV on any host."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(samples, p):
    return sorted(samples)[math.ceil(len(samples)*p)-1] if samples else None


def summarize(rows, demand):
    # A unit of time is update + actual GPU read + verification. This is a
    # synchronous replay, not an estimate of production frame time.
    pending, latencies, revisits = {}, [], []
    elapsed = dropped = 0
    for frame, (r, pages) in enumerate(zip(rows, demand), 1):
        if (r["ticket"] != frame or len(pages) != r["requests"] or r["uploads"] > 8 or
                r["resident"] > 16*r["blocks"] or not 1 <= r["blocks"] <= 4):
            raise ValueError(f"invalid replay row {frame}")
        missing = set(map(int, r["missing"].split()))
        if len(missing) != r["fallback"] or not missing <= pages or 84 in missing:
            raise ValueError(f"invalid fallback set at {frame}")
        # A request that left the view has no measured first-ready time.
        for page in pending.keys() - pages:
            del pending[page]
            dropped += 1
        start = elapsed
        elapsed += r["read_us"]
        for page in missing:
            pending.setdefault(page, start)
        served = len(pages) - r["hits"] - len(missing)
        for page in pending.keys() - missing:
            latencies.append(elapsed - pending.pop(page))
            served -= 1
        if served < 0 or len(pages) - r["hits"] - len(missing) != r["uploads"] - r["migrations"]:
            raise ValueError(f"inconsistent fault count at {frame}")
        latencies.extend([r["read_us"]] * served)
        if r["reloads"]:
            revisits.append(r["read_us"])
    sums = {k: sum(r[k] for r in rows) for k in
            ("requests", "hits", "uploads", "evictions", "reloads", "migrations", "fallback", "allocations", "returned")}
    frame_times = [r["read_us"] + r.get("retire_us",0) for r in rows]
    return dict(**sums, frames=len(rows), fallback_frames=sum(bool(r["fallback"]) for r in rows),
                peak_bytes=max(r["committed"] for r in rows), final_bytes=rows[-1]["committed"],
                final_free=rows[-1]["blocks"]*16-rows[-1]["resident"],
                ready_samples=len(latencies), left_view=dropped, unresolved=len(pending),
                ready_p95_us=percentile(latencies,.95), reload_frames=len(revisits),
                reload_frame_p99_us=percentile(revisits,.99), total_us=elapsed,
                with_retire_us=sum(frame_times) if "retire_us" in rows[0] else None,
                frame_p95_us=percentile(frame_times,.95),
                frame_p99_us=percentile(frame_times,.99),
                sample_sha256=hashlib.sha256("".join(f"{r['checksum']}:{r['generation']}\n" for r in rows).encode()).hexdigest())


def analyze(out, api, trace, mode="software"):
    log = (out/f"{api}.log").read_text(errors="replace")
    caps = json.loads(re.search(r"\[P6Caps\] (.*)", log)[1])
    if "[P6Overlap]" not in log or re.search(r"VUID-|SYNC-HAZARD|DEVICE_LOST|Validation Error|GPU Fault", log):
        raise ValueError("missing overlap or GPU validation failure")
    if mode == "tiled" and not (caps["eligible"] and "op=bind " in log and "op=unbind " in log):
        raise ValueError("missing hardware mapping evidence")
    validation = {}
    if caps["api"] == "d3d12":
        from run_p1_native import d3d12_validation
        validation = d3d12_validation(log)
    if caps["api"] == "vulkan" and "synchronization validation enabled" not in log:
        raise ValueError("missing synchronization validation")
    demand = []
    for line in trace.read_text().splitlines():
        mask = sum(int(part,16) << (32*i) for i,part in enumerate(line.split()[1:]))
        demand.append({p for p in range(85) if (mask >> p) & 1})
    result = dict(device=re.search(r"\[P6Device\] (.*)",log)[1], caps=caps, validation=validation,
                  overlap=re.search(r"\[P6Overlap\] (.*)",log)[1])
    with (out/f"{api}.csv").open(newline="") as stream:
        data = [{k: v if k in ("route","missing") else int(v) for k,v in r.items()} for r in csv.DictReader(stream)]
    if mode in ("cycle","tiled"):
        cycle = [r for r in data if r["route"] == "cycle"]
        if len(cycle) != 90 or cycle[44]["blocks"] != 2 or cycle[-1]["blocks"] != 2:
            raise ValueError("incomplete contraction")
        result["cycle"] = summarize(cycle,(demand[90:100]+demand[150:185])*2)
        ready = next(i for i in range(45,55) if not cycle[i]["fallback"])
        result["cycle"].update(recovery_frames=ready-44,
                               recovery_us=sum(r["read_us"] + r["retire_us"] for r in cycle[45:ready+1]))
    routes = {"software": ("fixed","elastic"), "cycle": (), "tiled": ("elastic",)}
    for name in routes[mode]:
        rows = [r for r in data if r["route"] == name]
        if len(rows) != 240 or len(demand) != 240:
            raise ValueError("incomplete replay")
        result[name] = summarize(rows, demand)
    (out/f"{api}.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def run(args, api):
    import tkinter as tk
    tag = api if args.mode == "software" else f"{api}-{args.mode}"
    window = tk.Tk()
    window.geometry("460x110+32+32")
    window.attributes("-topmost", True)
    window.title("Primal VT • " + api)
    label = tk.Label(window, text="Waiting for an idle GTX 1060", font=("Segoe UI", 13))
    label.pack(expand=True)
    window.update()
    try:
        quiet = 0
        for _ in range(120):
            load = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu",
                                            "--format=csv,noheader,nounits"], text=True)
            quiet = quiet + 1 if max(map(int, load.split())) <= 35 else 0
            if quiet == 3:
                break
            time.sleep(.5)
            window.update()
        else:
            raise RuntimeError("GPU busy")
        label.configure(text=f"Sponza Arch • {api} • VT upload and readback")
        window.update()
        env = dict(os.environ, PRIMAL_VULKAN_SYNC_VALIDATION="1", PRIMAL_P1_D3D12_SCENE="1",
                   PRIMAL_D3D12_VALIDATION="1", PRIMAL_D3D12_ERROR_LOG="1")
        with (args.out/f"{tag}.log").open("wb") as log:
            cmd = [args.player, api, args.source, args.trace, args.out, args.out/f"{tag}.csv"]
            if args.mode != "software":
                cmd.append("--"+args.mode)
            with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env) as proc:
                while proc.poll() is None:
                    window.update()
                    time.sleep(.05)
                if proc.returncode:
                    raise RuntimeError(f"{api} failed with {proc.returncode}")
        result = analyze(args.out,tag,args.trace,args.mode)
        if "GTX 1060" not in result["device"]:
            raise ValueError(result["device"])
        print(api, json.dumps(result))
    finally:
        window.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("player","source","trace","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--api",choices=("all","vulkan","d3d12"),default="all")
    parser.add_argument("--mode",choices=("software","cycle","tiled"),default="software")
    args = parser.parse_args()
    paths = [args.player,args.source,args.trace,*args.out.glob("VTPageSample.*")]
    (args.out/"inputs.json").write_text(json.dumps({p.name:sha(p) for p in paths},indent=2))
    failed = []
    for api in (("vulkan","d3d12") if args.api == "all" else (args.api,)):
        try:
            run(args,api)
        except Exception as error:
            print(f"{api}: {error}")
            failed.append(api)
    if failed:
        raise SystemExit(f"failed: {failed}")

"""Native P5B correctness captures and replay. GPU timing is collected separately.

Generate worlds with p5b_rooms.py. Pass --base when its P5A worlds live outside
ROOMS/control. --out belongs to one backend. --analyze-only reads existing cases
without a player, a window or the original packages. --cases selects a subset.
"""
import argparse
import json
import math
from pathlib import Path
import re
import statistics as st
from types import SimpleNamespace

import p5a_native as host


# pose, depth, capacity, update budget, rendered frames
CASES = {
    "second":   ("target", "second", 8192, 128, 96),
    "combined": ("target", "2", 8192, 128, 96),
    "full":     ("relay", "2", 1, 128, 48),
    "sealed":   ("sealed", "2", 8192, 128, 48),
    "onscreen": ("onscreen", "2", 8192, 128, 96),
    "events":   ("events", "2", 8192, 128, 280),
    "thin":     ("thin", "2", 8192, 128, 192),
    "sides":    ("sides", "2", 8192, 128, 192),
    "motion":   ("motion", "2", 8192, 128, 129),
    "hot":      ("motion", "2", 512, 128, 129),
    "pressure": ("pressure", "2", 512, 128, 64),
    "third":    ("propagation", "third", 8192, 128, 96),
    "budget":   ("motion", "2", 8192, 506, 129),
    "explicit": ("motion", "2", 0, 0, 129),
}
COUNTERS = ("requests", "hits", "duplicates", "key_mismatches", "unique", "probe_rejects",
            "over_budget", "published", "fallback", "solve_primary", "solve_secondary",
            "owner_rays", "invalid", "accepted", "retained", "generation")
# P5A three-room.json, independent diffuse area integral, fine run (65536, seed 72931).
FINE = {
    "relay": [0.04839512150303918, 0.0008747455521685232, 0.00042365481917570647],
    "target": [0.00026333210006434626, 4.759748010138123e-06, 2.305230563971488e-06],
}


def represented(pose):
    # The linear RGBA8 card atlas quantizes each diffuse albedo once.
    room = host.three_room.room
    grey = room.srgb(room.COLORS["grey"][0])
    red = map(room.srgb, room.COLORS["red"])

    def factor(x):
        return round(255*x) / (255*x)

    return [v * factor(c) * factor(grey)**(1 if pose == "relay" else 2)
            for v, c in zip(FINE[pose], red)]


CPU = {p: represented(p) for p in FINE}


def read_frame(path, index):
    frame = host.Frame(path, index)
    meta = json.loads((frame.directory / "capture.json").read_text())
    if not meta["completion_checked"] or (meta["ordinal"], meta["engine_frame"]) != (index, index-1):
        raise ValueError(f"unconfirmed frame {frame.directory}")
    row = {"frame": index, "elapsed": meta["elapsed_seconds"]}
    for layer, value in host.control.LAYERS.items():
        key = tuple(value.split("/"))
        info = frame.resources[key]
        if (info["format"], info["source_x"], info["source_y"], info["width"], info["height"]) != (55, 956, 536, 8, 8):
            raise ValueError(f"wrong linear ROI at {frame.directory}/{layer}")
        values = frame.read(*key, "<256e")
        channels = [values[c::4] for c in range(3)]
        if not all(math.isfinite(v) for channel in channels for v in channel):
            raise ValueError(f"nonfinite {layer} at {frame.directory}")
        row[layer] = list(map(st.mean, channels))
        row[layer + "_peak"] = max(abs(v) for channel in channels for v in channel)
    # A clear background must never pass a dark-receiver check.
    row["normal_bgr"] = frame.read("GI.GBuffer", "normal", "<4B", (960, 540))[:3]
    row["albedo_bgr"] = frame.read("GI.GBuffer", "albedo", "<4B", (960, 540))[:3]
    row["depth"] = frame.read("GI.GBuffer", "depth", "<f", (960, 540))[0]
    rays = frame.read("WorldBounce.Work", "rays", "<1020I")
    mask = frame.read("WorldBounce.Work", "receivers", "<510I")
    if any(m not in (0, 1, 2) or (m != 1 and (a or b)) for m, a, b in zip(mask, rays[::2], rays[1::2])):
        raise ValueError(f"work/ray mismatch at {frame.directory}")
    row.update(primary=sum(rays[::2]), secondary=sum(rays[1::2]), traced_tiles=mask.count(1), reused_tiles=mask.count(2))
    if ("WorldBounce.Work", "cache") in frame.resources:
        row["cache"] = dict(zip(COUNTERS, frame.read("WorldBounce.Work", "cache", "<16I")))
    return row


def relative(rgb, reference):
    return [abs(x/y-1) for x, y in zip(rgb, reference)]


def energy(rows, reference):
    channels = list(zip(*(r["indirect"] for r in rows)))
    mean, sigma = list(map(st.mean, channels)), list(map(st.pstdev, channels))
    return dict(window=[rows[0]["frame"], rows[-1]["frame"]], mean=mean, sigma=sigma,
                relative_error=relative(mean, reference), sigma_over_reference=[s/x for s, x in zip(sigma, reference)],
                composite_red=st.mean(r["composite"][0] for r in rows))


def event_response(rows, log, gates):
    moves = {int(f): (label, float(z)) for label, f, z in
             re.findall(r"P5B_(DOOR|LIGHT) step=(\d+) xyz=[^,]+,[^,]+,([-\d.]+)", log)}
    bindings = re.findall(r"P5B_MATERIAL step=(\d+) entity=(\d+) albedo=(\d+)", log)
    gates["scene_events"] = (all(moves.get(i) == v for i, v in
                             {41: ("DOOR", 0.), 81: ("DOOR", 1.5), 121: ("LIGHT", 4.), 161: ("LIGHT", 1.)}.items())
                             and [b[0] for b in bindings] == ["201", "241"]
                             and bindings[0][1] == bindings[1][1] and bindings[0][2] != bindings[1][2])
    response = []
    for first in range(41, 242, 40):
        interval = rows[first-1:first+39]
        # Corroborate the scripted ordinal with the first invalidated render snapshot.
        prev, now = rows[first-2]["cache"], interval[0]["cache"]
        if now["generation"] == prev["generation"] or now["hits"]:
            raise ValueError(f"missing cache invalidation at event {first}")
        before = st.median(r["indirect"][0] for r in rows[first-9:first-1])
        after = st.median(r["indirect"][0] for r in interval[-8:])
        change = abs(before-after)
        # Last out-of-band sample + 1, followed by at least three in-band frames.
        delay = 1 + max((j for j, r in enumerate(interval)
                         if abs(r["indirect"][0]-after) > .1*change), default=-1)
        t90 = delay if change and delay <= len(interval)-3 else None
        elapsed = (interval[t90]["elapsed"] - interval[0]["elapsed"]) * 1000 if t90 is not None else None
        response.append(dict(ordinal=first, generation=now["generation"], before=before, after=after,
                             t90_frames=t90, t90_wall_ms=elapsed))
        gates[f"response_{first}"] = t90 is not None and t90 <= 32
        gates[f"energy_{first}"] = (not any(r["indirect_peak"] for r in interval) if first in (41, 121, 201)
                                    else max(energy(interval[-8:], CPU["target"])["relative_error"]) <= .10)
    return response


def cache_metrics(rows, capacity, updates, gates):
    active = [(r, r["cache"]) for r in rows if "cache" in r]
    if not active or len(active) != len(rows)-active[0][0]["frame"]+1:
        raise ValueError("cache audit missing after activation")
    counters = [c for _, c in active]
    totals = {k: sum(c[k] for c in counters) for k in COUNTERS[:-2]}
    full = [r for r, c in active if c["probe_rejects"] and c["retained"] + c["unique"] == capacity]
    gates["work_bounds"] = all(
        c["requests"] == c["hits"] + c["duplicates"] + c["unique"] + c["probe_rejects"]
        and c["requests"] + c["invalid"] == c["fallback"] + c["accepted"] == 510*64
        and c["retained"] + c["unique"] <= capacity and c["published"] <= updates
        and c["over_budget"] == max(0, c["unique"]-updates)
        and c["solve_primary"] == 8192*c["published"] for c in counters)
    if full:
        gates["full_rejects_tail"] = all(not (r["cache"]["accepted"] or r["cache"]["published"]
                                               or r["cache"]["solve_secondary"]) for r in full)
    requests = totals["requests"]
    if not requests:
        raise ValueError("no valid surface requests")
    return dict(totals=totals, first_active=active[0][0]["frame"], full_frames=[r["frame"] for r in full],
                peak_updates=max(c["published"] for c in counters),
                peak_slots=max(c["retained"]+c["unique"] for c in counters),
                hit_rate=totals["hits"]/requests, probe_reject_rate=totals["probe_rejects"]/requests,
                fallback_rate=totals["fallback"]/(len(counters)*510*64))

def measure(path, name, backend):
    pose, mode, capacity, updates, frames = CASES[name]
    log = (path / "player.log").read_text(encoding="utf-8", errors="replace")
    run = json.loads((path / "run.json").read_text())
    command = run["command"]
    world = command[command.index("--world")+1].replace("\\", "/").split("/")[-2]
    order = {"second": "two", "third": "three", "2": "one+two"}[mode]
    receipt = re.search(r"\[WorldBounceReference\] grid=30x17 cosine_samples=256 .* order=(\S+) "
                        r"cache_capacity=(\d+) cache_updates=(\d+) work_bytes=(\d+)", log)
    if (run["returncode"] or world != pose+"-world" or not receipt or
        receipt.groups()[:3] != (order, str(capacity), str(updates)) or
        f"active RHI backend={backend}" not in log or f"dryrun complete: {frames} frames" not in log):
        raise ValueError(f"wrong scene, order, budget or runtime receipt in {path}")
    windows = command[0].lower().endswith(".exe") or backend == "d3d12"
    validation = host.check_device(log, backend, name, require_gtx=windows)
    rows = [read_frame(path, i) for i in range(1, frames+1)]
    gates = {}
    result = dict(pose=pose, depth=mode, capacity=capacity, update_limit=updates, frames=frames,
                  work_bytes=int(receipt[4]), validation=validation, gates=gates)
    if capacity:
        cache = result["cache"] = cache_metrics(rows, capacity, updates, gates)
        counts = cache["totals"]
        if name not in ("full", "hot", "pressure"):
            gates["cache_exercised"] = bool(counts["hits"] and counts["published"] and counts["duplicates"]
                                             and counts["key_mismatches"] and not cache["full_frames"])
        if name in ("second", "combined", "motion"):
            gates["updates_limited"] = counts["over_budget"] > 0 and cache["peak_updates"] == updates
        if name == "full":
            gates["cold_overload"] = len(cache["full_frames"]) == frames-cache["first_active"]+1
        if name == "hot":
            gates["probe_pressure"] = counts["probe_rejects"] > 0 and counts["accepted"] > 0
        if name == "pressure":
            full = cache["full_frames"]
            gates["warm_overload"] = bool(full and full[0] == 33 and rows[31]["indirect"][0] > 0
                                          and rows[31]["cache"]["generation"] == rows[32]["cache"]["generation"]
                                          and not any(rows[f-1]["indirect_peak"] for f in full))
    else:
        if any("cache" in r for r in rows):
            raise ValueError("explicit control produced cache counters")
        counts = dict(owner_rays=0, solve_primary=0, solve_secondary=0)
    rays = result["rays"] = {k: sum(r[k] for r in rows) for k in ("primary", "secondary")}
    rays.update({k: counts[k] for k in ("owner_rays", "solve_primary", "solve_secondary")})
    rays["total"] = sum(rays.values())
    gates["path_segments"] = rays["primary"] > 0 and (rays["secondary"] == 0 if capacity else rays["secondary"] > 0)
    gates["no_direct_light"] = not any(r["direct_peak"] for r in (rows[32:] if name == "third" else rows))

    def valid_receiver(r):
        n = (128, 255, 128)
        if name in ("sides", "full", "third"):
            n = (0 if name == "sides" and 65 <= r["frame"] <= 128 else 255, 128, 128)
        return (0 < r["depth"] < 1 and all(abs(x-128) <= 2 for x in r["albedo_bgr"])
                and all(abs(x-y) <= 2 for x, y in zip(r["normal_bgr"], n)))

    gates["receiver"] = all(map(valid_receiver, rows[32:] if name == "third" else rows))
    if name == "sealed":
        gates["sealed_exact_zero"] = not any(r["indirect_peak"] or r["composite_peak"] for r in rows)
    elif name == "events":
        result["events"] = event_response(rows, log, gates)
    elif name in ("thin", "sides"):
        ref = CPU["target" if name == "thin" else "relay"]
        neutral = [ref[0]*128/204]*3
        result["visits"] = visits = [energy(rows[i+32:i+64], v) for i, v in
                                     zip((0, 64, 128), (ref, neutral, ref))]
        gates["opposite_faces"] = all(max(v["relative_error"]) <= .10 for v in visits)
        gates["same_generation"] = len({r["cache"]["generation"] for r in rows[32:]}) == 1
        gates["camera_steps"] = re.findall(rf"P5B_{name.upper()} step=(\d+)", log) == ["1", "65", "129"]
    elif name == "third":
        # Red panel -> relay -> red panel -> relay. The floor donor is outside the priming view.
        # Only red exceeds the FP16 floor. Never normalize a residual by a subnormal reference.
        red = [r["indirect"][0] for r in rows[64:]]
        cpu_red = 1.68118454e-5  # p5b_reference.py, linear_rgba8.relay_L3_via_red
        result["propagation"] = dict(cpu_red=cpu_red, mean=st.mean(red), sigma=st.pstdev(red),
                                     error=abs(st.mean(red)/cpu_red-1),
                                     drift=abs(st.mean(red[:16])-st.mean(red[16:]))/cpu_red)
        gates["previous_bank"] = (rows[31]["cache"]["generation"] == rows[-1]["cache"]["generation"]
                                  and "P5B_PROPAGATION step=33 " in log and rows[32]["cache"]["retained"] > 0)
        gates["third_return"] = (result["propagation"]["error"] <= .10 and
                                 result["propagation"]["drift"] <= .03)
    elif name not in ("hot", "pressure"):
        ref = CPU["relay" if name == "full" else "target"]
        steady = result["steady"] = energy(rows[32:], ref)
        gates["energy"] = max(steady["relative_error"]) <= .10
        if name in ("second", "combined", "onscreen"):
            gates["stationary_sigma"] = max(steady["sigma_over_reference"]) <= .03
        if name == "combined":
            gates["composite"] = abs(steady["composite_red"]/ref[0]-1) <= .10
    if pose == "motion":
        steps = [(int(f), float(x)) for f, x in re.findall(r"P5B_MOTION step=(\d+) xyz=([-\d.]+)", log)]
        gates["motion_path"] = steps == [(16*i+1, (3.5, 3.95, 3.5, 3.05)[i%4]) for i in range(9)]
        result["returns"] = [rows[i]["indirect"] for i in (64, 128)]
        if name != "hot":
            gates["revisit"] = all(max(relative(v, CPU["target"])) <= .10 for v in result["returns"])
    result["passed"] = all(gates.values())
    return result, rows


def summary(backend, cases):
    gates, ratios = {}, {}
    for name, other, gate, tolerance in (("onscreen", "combined", "screen_difference", .05),
                                         ("second", "combined", "zero_E1_at_target", .10)):
        if name in cases and other in cases:
            ref = cases[other]["steady"]["mean"]
            ratios[gate] = relative(cases[name]["steady"]["mean"], ref) if all(ref) else None
            gates[gate] = ratios[gate] is not None and max(ratios[gate]) <= tolerance
    for name in ("motion", "budget"):
        if name in cases and "explicit" in cases:
            # Measured work need not exhaust the common upper budget.
            explicit = cases["explicit"]
            rays = explicit["rays"]["total"]
            ratios[name+"_over_explicit_rays"] = cases[name]["rays"]["total"]/rays if rays else None
            ref = explicit["steady"]["mean"]
            ratios[name+"_vs_explicit_rgb"] = relative(cases[name]["steady"]["mean"], ref) if all(ref) else None
    return dict(backend=backend, scope="selected correctness cases only",
                cpu_authored=FINE, cpu_linear_atlas=CPU, cases=cases, comparisons=ratios, gates=gates,
                passed=all(v["passed"] for v in cases.values()) and all(gates.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("vulkan", "metal", "d3d12"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    for option in ("rooms", "base", "player", "shader-root", "preview"):
        parser.add_argument("--"+option, type=Path)
    parser.add_argument("--cases", choices=CASES, nargs="+")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    selected = args.cases or [k for k in CASES if not args.analyze_only or (out/k/"run.json").is_file()]
    if not selected:
        parser.error("no captured cases under --out")
    if not args.analyze_only and not (args.rooms and args.player and args.shader_root):
        parser.error("capture requires --rooms, --player and --shader-root")
    window = None if args.analyze_only else host.Preview(args.preview)
    results = {}
    try:
        for name in selected:
            path = out/name
            if window:
                pose, mode, capacity, updates, frames = CASES[name]
                base = args.base or args.rooms/"control"
                roots = base if pose in host.three_room.CAMERAS else args.rooms
                capture_args = SimpleNamespace(player=args.player.resolve(), shader_root=args.shader_root.resolve(),
                                               backend=args.backend, rooms=roots.resolve())
                extra = dict(PRIMAL_WORLD_BOUNCE_CACHE="1", PRIMAL_WORLD_BOUNCE_CAPACITY=str(capacity),
                             PRIMAL_WORLD_BOUNCE_UPDATES=str(updates)) if capacity else {}
                if name == "events":
                    extra["PRIMAL_P5B_MATERIAL_REBIND"] = "1"
                host.capture(capture_args, window, path, mode, pose, frames=frames, extra=extra)
            info, rows = measure(path, name, args.backend)
            results[name] = info
            host.save(path/"metrics.json", dict(case=name, backend=args.backend, summary=info, frames=rows))
            report = summary(args.backend, results)
            host.save(out/"summary.json", report)
            print(name, "PASS" if info["passed"] else "FAIL", [k for k, v in info["gates"].items() if not v], flush=True)
    finally:
        if window:
            window.close()
    if not report["passed"]:
        raise SystemExit("P5B correctness gates failed. See summary.json")


if __name__ == "__main__":
    main()

"""Check a macOS Bistro timing log from TestVulkanSponzaRenderGraph.

Use the private model copy described in DagColdProbe.h. Enable SPONZA_CAM_SCRIPT,
SPONZA_DAG_LOOP, SPONZA_DAG_EVICT_AT_CUT, PRIMAL_FRAME_TIMING and
PRIMAL_DAG_STREAM_STATS. Capture stderr and stdout in the same file.
Example: python CheckClusterDagCold.py --loops 10 --budget 20 4220-20.log
"""
import argparse
import json
from pathlib import Path
import re
from statistics import median


def check(text, loops, budget):
    def require(ok, reason):
        if not ok:
            raise ValueError(reason)

    require(loops >= 2 and budget > 0, "need a positive MiB budget and at least two loops")
    count = loops * 422
    # Tangent-frame and pre-tangent-frame cooks have different topology.
    cook = re.search(r"\bgroups=(7402 dagClusters=59867|7421 dagClusters=59880)\b", text)
    require(f"clean exit at frame {count}" in text and cook is not None,
            "incomplete run or unexpected cook")
    cache = re.search(r"ClusterDAG streaming: .*?payload=\d+/(\d+) initial_fallback=(?:false|0)", text)
    require(cache and int(cache[1]) == budget * 2**20, "wrong budget or initial fallback")
    failure = re.search(r"\[Vulkan validation\] ERROR|VUID-|GPU Address Fault|\[DagStream\] kept|"
                        r"streaming prepare failed|\[DagCold\] failed", text)
    require(not failure, failure and failure.group())
    frames, cuts, publications = [], [], []
    expected = [i for i in range(count) if i % 422 == 360 or (i and i % 422 == 0)]
    probe = demand = cut = None
    loaded = False
    for line in text.splitlines():
        tag = re.search(r"\[(DagCold|DagColdRead|DagCut|DagStream|DagDemand|FRAME_TIMING)\] ", line)
        if not tag:
            continue
        kind = tag[1]
        row = dict(re.findall(r"(\w+)=(\S+)", line[tag.end():]))
        n = len(frames)
        if kind == "DagCold":
            require(not probe and row["stage"] == ("cut" if loaded else "load") and
                    int(row["resident"]) == 0 and int(row["pages"]) > 0, f"invalid cold probe F{n}")
            probe = row["stage"]
        elif kind == "DagDemand" and probe == "cut":
            demand = row
        elif kind == "DagCut":
            require(probe == "cut" and not cut and demand and demand["predicted"] == "false"
                    and int(row["cull"]) == n + 1 and row["cull"] == demand["cull"]
                    and row["generation"] == demand["generation"], f"unexpected cut F{n}")
            require(row["ready"] == row["writable"] == "true", f"missed cut F{n}")
            cut = dict(frame=n, generation=int(row["generation"]), wait_ms=float(row["wait_ms"]))
        elif kind == "DagStream":
            require(int(row["cache_bytes"]) <= budget * 2**20, f"over budget F{n}")
            publications.append(row)
            if cut and int(row["generation"]) == cut["generation"]:
                cut["published"] = True
        elif kind == "DagColdRead":
            require(probe == row["stage"] and int(row["disk_bytes"]) > 0, f"missing disk read F{n}")
            if probe == "cut":
                require(cut and cut.get("published"), f"missing same-frame publication F{n}")
                cut["disk_bytes"] = int(row["disk_bytes"])
                cuts.append(cut)
            else:
                loaded = True
            probe = demand = cut = None
        elif kind == "FRAME_TIMING":
            require(not probe and loaded and int(row["frame"]) == n, f"frame ordering F{n}")
            frames.append(float(row["render_cpu_ms"]))
    require(not probe and len(frames) == count and [c["frame"] for c in cuts] == expected,
            "missing cold direction or frames")
    waits = [c["wait_ms"] for c in cuts]
    return dict(budget_mib=budget, frames=count, cuts=cuts, wait_max_ms=max(waits),
                observed_over_24ms=sum(w > 24 for w in waits),
                first_cpu_ms=frames[0], cut_cpu_median_ms=median(frames[i] for i in expected),
                publications=len(publications), repacks=sum(int(p["repack"]) for p in publications),
                upload_mib=sum(int(p["upload_bytes"]) for p in publications) / 2**20,
                publish_total_ms=sum(float(p["publish_ms"]) for p in publications))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loops", type=int, required=True)
    parser.add_argument("--budget", type=int, required=True, help="page cache in MiB")
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    try:
        result = check(args.log.read_text(encoding="utf-8", errors="replace"), args.loops, args.budget)
    except (KeyError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))

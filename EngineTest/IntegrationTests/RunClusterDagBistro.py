"""Replay the Bistro CDAG regression on a Vulkan or Windows D3D12 test host.

Run from the shader root with the target runtime libraries on the search path.
Example:
  python EngineTest/IntegrationTests/RunClusterDagBistro.py --api d3d12 --app path/to/TestVulkanSponzaRenderGraph.exe \
      --model path/to/BistroExterior.model --out results/bistro-d3d12
Use the group-paged Bistro cook (--no-lod --no-remesh --cluster-dag).
The output contains the launch parameters, logs and matching PPM samples.
Use --albedo --cases off one full small mid for matched GBuffer comparisons.
Off disables instance and DAG occlusion. Full uses the default two-pass HZB.
A successful replay still requires image review, especially at the cut at 360.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

BUDGETS = {"off": 0, "full": 0, "one": 0, "small": 8, "mid": 20, "all": 64, "return": 8}
MOTION = (119, 239, 240, 250, 260, 268, 269, 270, 271, 272, 280, 290, 299, 300, 359, 360)
RETURN = (299, 300, 301, 1199, 1200, 1201, 1216, 1299, 1799)


def inspect(api, case, log, folder):
    text = log.read_text(encoding="utf-8", errors="replace")
    def require(value, message):
        if not value:
            raise RuntimeError(f"{log}: {message}")

    # Tangent-frame and pre-tangent-frame cooks have different topology.
    cook = re.search(r"\bgroups=(7402 dagClusters=59867|7421 dagClusters=59880)\b", text)
    require("ClusterDAG GPU buffer built:" in text and cook is not None,
            "wrong cook or missing GPU traversal")
    active = "ClusterDAG hierarchical BVH4 + cluster MAX-HZB active" in text
    require(active == (case not in ("off", "one")), "unexpected DAG HZB state")
    if case == "off":
        instance = re.findall(r"\[CullDiag\] frame=.*? occ=(\d+)", text)
        require(instance and set(instance) == {"0"}, "instance occlusion still active or unconfirmed")
    retests = re.findall(r"\[CullDiag\] gpu_post_cull .*? retest=(true|false|1|0)\b", text)
    if retests:
        require(any(v in ("1", "true") for v in retests) == (case not in ("off", "one")),
                "unexpected second pass")
    require(f"clean exit at frame {1800 if case == 'return' else 422}" in text, "incomplete run")
    failure = re.search(r"\[Vulkan validation\] ERROR|VUID-|device removed:|GPU Address Fault|"
                        r"\[DagStream\] kept|streaming prepare failed|D3D12 (?:ERROR|CORRUPTION)|"
                        r"DXGI_ERROR_DEVICE|D3D12.*severity=(?:ERROR|CORRUPTION)", text, re.I)
    require(not failure, failure and failure.group())
    if api == "d3d12":
        require("[D3D12Device] initialized" in text and "(WARP)" not in text, "hardware D3D12 required")
    else:
        require("[D3D12Device] initialized" not in text and "[Vulkan" in text, "expected Vulkan")
    for frame in RETURN if case == "return" else MOTION:
        image = folder / f"reference_{frame}.ppm"
        with image.open("rb") as data:
            require(data.readline().strip() == b"P6", f"invalid PPM {frame}")
            width, height = map(int, data.readline().split())
            require(data.readline().strip() == b"255" and width * height > 0 and
                    image.stat().st_size == data.tell() + 3 * width * height, f"truncated frame {frame}")

    cuts = [dict(re.findall(r"(\w+)=([\d.]+)", line))
            for line in text.splitlines() if "[DagStream] generation=" in line]
    mb = BUDGETS[case]
    if not mb:
        require(not cuts and "ClusterDAG streaming:" not in text, "unexpected streaming")
    else:
        require(len(cuts) >= 2 and int(cuts[0]["reads"]) > 0, "no file-backed refinement")
        require(max(int(c["cache_bytes"]) for c in cuts) <= mb * 1024 * 1024, "page budget exceeded")
        require(int(cuts[-1]["positions"]) <= int(cuts[-1]["source_positions"]), "invalid vertex count")
        if case == "all":
            require(int(cuts[-1]["resident"]) == int(cook[1].split()[0]), "incomplete full-fit cut")
        if case == "return":
            changes = [c for c in cuts if int(c["evicted"]) and int(c["reads"])]
            require(len(changes) >= 2 and all(cuts[-1][key] == cuts[1][key]
                    for key in ("cache_bytes", "resident", "positions")), "no settled return after eviction")
    waits = re.findall(r"\[DagCut\].*?wait_ms=([0-9.]+).*?ready=(true|false)", text)
    return {"case": case, "api": api, "publications": len(cuts),
            "upload_bytes": sum(int(c["upload_bytes"]) for c in cuts),
            "repacks": sum(int(c["repack"]) for c in cuts),
            "cut_wait_ms": [float(ms) for ms, _ in waits],
            "missed_cuts": sum(ready != "true" for _, ready in waits),
            "max_publish_ms": max((float(c["publish_ms"]) for c in cuts), default=0)}


def compare_albedo(reference, candidate, frames=MOTION):
    # No image-library dependency on the Windows test machine. PPM headers
    # and payload lengths were already checked in inspect().
    rows = []
    for frame in frames:
        name = f"reference_{frame}.ppm"
        header_a = (reference / name).read_bytes().split(b"\n", 3)
        header_b = (candidate / name).read_bytes().split(b"\n", 3)
        if header_a[:3] != header_b[:3]:
            raise RuntimeError(f"mismatched dimensions: {name}")
        a, b = header_a[3], header_b[3]
        total = changed = above16 = peak = 0
        for i in range(0, len(a), 3):
            if a[i:i+3] == b[i:i+3]:
                continue
            r, g, bl = (abs(a[j] - b[j]) for j in (i, i+1, i+2))
            total += r + g + bl
            changed += 1
            above16 += max(r, g, bl) > 16
            peak = max(peak, r, g, bl)
        rows.append(dict(frame=frame, changed=changed, max_channel_above_16=above16,
                         mean_absolute_error=total/len(a), max_error=peak))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--api", choices=("vulkan", "d3d12"), required=True)
    parser.add_argument("--cases", nargs="+", choices=BUDGETS,
                        default=[case for case in BUDGETS if case != "off"])
    parser.add_argument("--albedo", action="store_true", help="capture and compare material colors")
    args = parser.parse_args()
    app = args.app.resolve(strict=True)
    model = args.model.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)  # stale captures cannot satisfy the checks
    for case in args.cases:
        folder = out / case
        folder.mkdir()
        frames = RETURN if case == "return" else MOTION
        env = {key: val for key, val in os.environ.items()
               if not key.startswith(("PRIMAL_OCCLUSION", "PRIMAL_MAX_HZB", "PRIMAL_PASS_DEBUG",
                                      "SPONZA_DAG_", "SPONZA_TIMING_ONLY", "PRIMAL_DAG_", "PRIMAL_TEST_STEP_", "SPONZA_CAPTUR", "SPONZA_CAM_",
                                      "SPGI_CAM", "PRIMAL_FRAME_TIMING", "PRIMAL_TEST_LIGHT_", "GI_ALL_OFF"))}
        if sys.platform == "darwin":
            # macOS strips DYLD_* from the environment of system Python.
            env.setdefault("DYLD_LIBRARY_PATH", str(app.parent) + ":/usr/local/lib")
        settings = dict(RHI_TEST_PLATFORM=args.api, PRIMAL_TEST_ASSET_DIR=str(model.parent),
                        PRIMAL_TEST_MODEL=model.name, PRIMAL_FIXED_DT="0.016666667",
                        PRIMAL_FRAME_TIMING="1", PRIMAL_DAG_STREAM_STATS="1", SPGI_CAM_LOCK="1",
                        PRIMAL_NANITE_RASTER_STATS="1",
                        SPONZA_MAX_FRAMES="1800" if case == "return" else "422",
                        SPONZA_CAPTURE_DIR=str(folder), SPONZA_CAPTURE_FRAMES=",".join(map(str, frames)))
        if case == "return":
            settings.update(SPGI_CAM="0,5,0,0,0", PRIMAL_TEST_STEP_CAMERA="10,2.5,-6,10,178",
                            PRIMAL_TEST_STEP_FRAME="301", PRIMAL_TEST_STEP_RETURN_FRAME="1201")
        else:
            settings["SPONZA_CAM_SCRIPT"] = "1"
        if args.albedo:
            settings["PRIMAL_PASS_DEBUG"] = "albedo"
        if case == "off":
            # Disabling only DAG traversal occlusion leaves instance tests
            # against the previous camera active during rapid turns.
            settings.update(PRIMAL_OCCLUSION="0", PRIMAL_DAG_HZB="0", PRIMAL_DAG_TWO_PASS_HZB="0")
        if case == "one":
            settings["PRIMAL_DAG_TWO_PASS_HZB"] = "0"
        if BUDGETS[case]:
            settings.update(PRIMAL_DAG_STREAMING="1", PRIMAL_DAG_INITIAL_ROOTS_FIRST="0", PRIMAL_DAG_STREAM_BUDGET_MB=str(BUDGETS[case]))
        (folder / "settings.json").write_text(json.dumps(settings, indent=2))
        log = folder / "run.log"
        with log.open("wb") as stream:
            subprocess.run([str(app)], env={**env, **settings}, stdout=stream,
                           stderr=subprocess.STDOUT, check=True, timeout=1200)
        result = inspect(args.api, case, log, folder)
        if args.albedo and "PassDebugView → albedo" not in log.read_text(encoding="utf-8", errors="replace"):
            raise RuntimeError(f"{case}: albedo view not confirmed")
        (folder / "summary.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)

    if args.albedo:
        for case in args.cases:
            if case in ("off", "return"):
                continue
            reference = "off" if case in ("one", "full") else "full"
            if reference in args.cases:
                data = compare_albedo(out / reference, out / case)
                (out / f"{case}-vs-{reference}.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()

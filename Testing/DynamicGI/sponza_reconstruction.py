"""Sponza V5 one-bounce sampling and reconstruction, isolated Vulkan test.

Use fresh output directories for each profile and stage. Compare control and
edge against reference with compare_sponza_reconstruction.py. For sun, rank, surface
and majority use edge as the paired baseline. Supply the stock --binary for
the shader package and a separate --surface-host from build_sponza_surface.py
for the two geometry profiles. For lit and local-lit, compare against edge
and use lit-audit once to supply the missing positive-hit counters for
sponza_lit_hits.py. The sun-grid and grid-focus experiments use the same
counter control and compare_sponza_discovery.py for post-cut recovery.
solar-card ranks projected surface cards with same-plane support.
solar-patch additionally requires two overlapping proposals. Use
compare_sponza_detail.py for the paired local contrast analysis.
Compare isolated and protected against solar-patch. Their trace and positive
hit counters must match. Use compare_sponza_retention.py to check prior gains.
The reference keeps stock reconstruction.
"""
import argparse
from pathlib import Path
import shutil
import subprocess

import bench_bounce as bench
from sponza_tone import capture, SAMPLES, SHADERS

CHECKS = [135, 144, 159, *range(160, 177), 183, 191, 192, 199, 207, 215, 223]
ROIS = {
    "WorldBounceReconstruct/WorldBounceReconstructed": "198,58,260,172",
    "GI.GBuffer/depth": "800,450,320,180",
    "GI.GBuffer/normal": "800,450,320,180",
}
TRACE = "WorldBounceReference.comp"
RECON = "WorldBounceReconstruct.comp"
FUSION = "FusionIndirect.frag"
SURFACE = ("surface", "majority")
EDGE = ("directions", "box", "edge")
HIT_ROI = {"WorldBounceReference/WorldBounceIrradiance": "0,0,30,17"}
LIT = EDGE + ("lit-audit",)
PROFILES = {
    "control": (),
    "reference": ("reference",),
    "sample": ("directions",),
    "filter": ("box",),
    "both": ("directions", "box"),
    "edge": EDGE,
    "lit-audit": LIT,
    "sun-grid": LIT + ("sun-grid",),
    "solar-card": LIT + ("sun-grid", "solar-card"),
    "solar-patch": LIT + ("sun-grid", "solar-card", "solar-patch"),
    "isolated": LIT + ("sun-grid", "solar-card", "solar-patch", "isolated"),
    "protected": LIT + ("sun-grid", "solar-card", "solar-patch", "isolated", "protected"),
    "grid-focus": LIT + ("sun-grid", "grid-focus"),
    "lit": LIT + ("lit",),
    "local-lit": LIT + ("lit", "local-lit"),
    "sun": EDGE + ("sun",),
    "rank": EDGE + ("rank",),
    "surface": EDGE + ("surface",),
    "majority": EDGE + ("surface", "majority"),
}


def package(root, binary, profile):
    """Patch local source copies only. Keep the stock shader package intact."""
    shaders = root / SHADERS
    shutil.copytree(binary.parent / SHADERS, shaders)
    names = (TRACE, RECON, FUSION) if profile in SURFACE else (TRACE, RECON)
    source = bench.ROOT / SHADERS / "Lumen"
    for name in names:
        shutil.copyfile(source / name, root / name)
    for part in PROFILES[profile]:
        diff = Path(__file__).resolve().with_name("reconstruction") / (part + ".patch")
        subprocess.run(["patch", "-s", "-F", "0", "-p0", "-i", diff], cwd=root, check=True)
    modules = {}
    for name in names:
        spv = shaders / "Lumen" / (name + ".spv")
        if (root / name).read_bytes() != (source / name).read_bytes():
            entry = ["--source-entrypoint", "main", "-e", "fusion_indirect"] if name == FUSION else []
            subprocess.run(["glslangValidator", "--quiet", "-V", "-I"+str(source), *entry,
                            root / name, "-o", spv], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.2", spv], check=True)
        modules[name] = bench.digest(spv)
    return modules


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("quality", "timing"))
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--surface-host", type=Path, help="private geometry executable")
    args = parser.parse_args()
    if (args.profile in SURFACE) != bool(args.surface_host):
        parser.error("--surface-host is required only for surface and majority")
    args.binary = args.binary.resolve(strict=True)
    args.assets = args.assets.resolve(strict=True)
    args.output = args.output.resolve()
    stock = args.binary
    if args.surface_host:
        args.binary = args.surface_host.resolve(strict=True)
        if args.binary.samefile(stock):
            parser.error("the stock host does not bind receiver geometry in FusionIndirect")
    args.output.mkdir(parents=True)
    args.shader_root = args.output
    args.readback, args.dark_roi = args.stage == "quality", True
    modules = package(args.output, stock, args.profile)
    frames = CHECKS if args.profile in ("reference", "sample") else SAMPLES
    regions = {**ROIS, **HIT_ROI} if "lit-audit" in PROFILES[args.profile] else ROIS
    capture(args, samples=frames, extra_rois=regions, modules=modules)

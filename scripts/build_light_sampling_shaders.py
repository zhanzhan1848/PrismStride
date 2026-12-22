"""Compile the same optional WLS1 variants for the engine and a standalone Player."""
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "Engine/Graphics/Vulkan/shaders/Forward/DeferredLighting.frag"


def build_sampling(destination, compiler="glslangValidator"):
    for atlas in (False, True):
        prefix = "DeferredLighting_world" + ("_atlas" if atlas else "")
        common = ["PRIMAL_WORLD_SHADOW_ATLAS" if atlas else "PRIMAL_WORLD_LIGHTS", "PRIMAL_WORLD_LIGHT_SAMPLING"]
        for mode in ("spatial", "temporal", "neighbor_temporal", "stable_neighbor_temporal"):
            if not atlas and mode.startswith("stable"):
                continue
            flags = common + ["PRIMAL_WORLD_LIGHT_" + flag.upper() for flag in reversed(mode.split("_"))
                              if flag != "spatial"]
            for shadowed in (False, True):
                if shadowed and (not atlas or mode == "spatial"):
                    continue
                name = prefix + ("_shadowed" if shadowed else "") + f"_{mode}_sample.frag.spv"
                defines = flags + (["PRIMAL_WORLD_SHADOWED_POINTS"] if shadowed else [])
                subprocess.run([compiler, "--quiet", "-V", *("-D" + d for d in defines),
                                SOURCE, "-o", destination / name], check=True)


if __name__ == "__main__":
    build_sampling(Path(sys.argv[1]))

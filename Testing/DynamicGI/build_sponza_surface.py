"""Build a private Sponza V5 Vulkan geometry host on macOS.

Use the same already-built ReleaseVulkan Ninja tree as the stock benchmark.
The two inactive GI slots become depth and normal. Only run this executable
with sponza_reconstruction.py surface or majority, never with stock shaders.
"""
import argparse
from pathlib import Path
import shlex
import shutil
import subprocess

import bench_bounce as bench


def build_host(build, output):
    target = "TestVulkanSponzaRenderGraph"
    source = bench.ROOT / "Engine/Graphics/RenderPipeline/Modules/WorldBounceReference.cpp"
    commands = subprocess.check_output(["ninja", "-t", "commands", target], cwd=build, text=True).splitlines()
    compile_cmd = shlex.split(next(line for line in commands if line.endswith(" -c " + str(source))))
    # Reuse the original flags and link inputs without invoking any Ninja build
    # steps, post-build copies or writes to the shared archive.
    link = shlex.split(commands[-1].split(" && ")[1])
    if link[0] != compile_cmd[0] or not link[link.index("-o")+1].endswith("/" + target):
        raise ValueError("expected the macOS ReleaseVulkan Ninja link command")
    obj = output / "geometry.o"
    compile_cmd = compile_cmd[:compile_cmd.index("-MD")] + [
        "-I"+str(source.parent), "-o", str(obj), "-c", str(output / source.name)]
    link[link.index("-o")+1] = str(output / target)
    link.insert(link.index("artifacts/Release/libEngine.a"), str(obj))
    output.mkdir(parents=True)
    shutil.copyfile(source, output / source.name)
    patch = Path(__file__).resolve().with_name("reconstruction") / "geometry-host.patch"
    subprocess.run(["patch", "-s", "-F", "0", "-p0", "-i", patch], cwd=output, check=True)
    for cmd in (compile_cmd, link):
        subprocess.run(cmd, check=True, cwd=build)
    (output / "libfbxsdk.dylib").symlink_to(build / "artifacts/Release/libfbxsdk.dylib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_host(args.build.resolve(strict=True), args.output.resolve())

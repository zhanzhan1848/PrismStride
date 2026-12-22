#!/usr/bin/env bash
# macos_build_vulkan_shaders.sh — Compile all Vulkan SPIR-V (.spv) shaders
# required by engine production passes and headless Vulkan RHI tests on a clean
# macOS checkout (since *.spv is .gitignore'd).
#
# macOS counterpart of scripts/win-ci/build_vulkan_shaders.ps1.
# Requirements:
#   - glslangValidator + spirv-link + spirv-val (LunarG Vulkan SDK)
#   - naga (brew install naga-cli)
#   - python3
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -n "${PRIMAL_CI_NAGA:-}" ] && [ -x "${PRIMAL_CI_NAGA}" ]; then
    export PATH="$(dirname "${PRIMAL_CI_NAGA}"):${PATH}"
fi

for tool in glslangValidator naga python3; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "ERROR: required Vulkan shader tool '$tool' not found in PATH." >&2
        exit 1
    fi
done

echo "==> [1/5] Engine/Graphics/Vulkan/shaders/build_spv.sh"
bash Engine/Graphics/Vulkan/shaders/build_spv.sh

echo "==> [2/5] Engine/Graphics/Vulkan/shaders/Forward/build_spv.sh"
bash Engine/Graphics/Vulkan/shaders/Forward/build_spv.sh

echo "==> [3/5] scripts/build_vulkan_tangent_frame_spv.py"
python3 scripts/build_vulkan_tangent_frame_spv.py

echo "==> [4/5] EngineTest/assets/shaders/build_spv.sh"
bash EngineTest/assets/shaders/build_spv.sh

echo "==> [5/5] Legacy SPIRV/ + P4c stem aliases + VT page-table SPV"
SHADER_DIR="EngineTest/assets/shaders"
mkdir -p "${SHADER_DIR}/SPIRV" Assets/Shaders

for f in \
    triangle.vert triangle.frag \
    pc_triangle.vert pc_triangle.frag pc_triangle_v2.vert \
    ubo_triangle.vert ubo_triangle.frag; do
    glslangValidator -V --aml -e main \
        -o "${SHADER_DIR}/SPIRV/${f}.spv" "${SHADER_DIR}/${f}"
done

# Tests read P4c*.spv without stage suffix for vertex/compute shaders.
for src in \
    P4cComputeBytesLarge.comp \
    P4cFormatGradient.vert \
    P4cLayered.vert \
    P4cSampleTexture.vert \
    P4cSecondaryDraw.vert; do
    stem="${src%.*}"
    glslangValidator -V --aml -e main \
        -o "${SHADER_DIR}/${stem}.spv" "${SHADER_DIR}/${src}"
done

glslangValidator --quiet -V \
    "${SHADER_DIR}/VTSys_UpdatePageTable.comp" \
    -o "Assets/Shaders/VTSys_UpdatePageTable.comp.spv"

# Invalidate stale UnitTestAssetsCopy stamps so CMake always re-copies the
# newly compiled .spv files into <build>/Tests/UnitTests/Assets/Shaders/.
touch EngineTest/assets "${SHADER_DIR}"
rm -f build*/Tests/UnitTests/assets_copy.stamp Darwin/*/Tests/UnitTests/assets_copy.stamp

echo "==> All macOS Vulkan SPIR-V shaders built successfully."

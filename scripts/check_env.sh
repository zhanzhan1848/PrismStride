#!/usr/bin/env bash
# check_env.sh — Check local macOS prerequisites by workflow profile.
#
# Usage:
#   ./scripts/check_env.sh                 # default: minimal (Metal engine + CLI)
#   ./scripts/check_env.sh --profile editor
#   ./scripts/check_env.sh --profile vulkan
#   ./scripts/check_env.sh --profile wasm
#   ./scripts/check_env.sh --profile shaders
#   ./scripts/check_env.sh --profile all
set -euo pipefail

PROFILE="minimal"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile)
            PROFILE="${2:-}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,10p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

case "$PROFILE" in
    minimal|editor|vulkan|wasm|shaders|all) ;;
    *)
        echo "Invalid profile '$PROFILE'. Expected: minimal | editor | vulkan | wasm | shaders | all" >&2
        exit 2
        ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MISSING_REQUIRED=0

ok()       { printf '  [OK]   %-28s %s\n' "$1" "$2"; }
miss_req() { printf '  [MISS] %-28s %s\n' "$1" "$2"; MISSING_REQUIRED=$((MISSING_REQUIRED + 1)); }
miss_opt() { printf '  [OPT]  %-28s %s\n' "$1" "$2"; }

has_profile() {
    [[ "$PROFILE" == "all" || "$PROFILE" == "$1" ]]
}

echo "=== PrismStride Environment Check (profile: ${PROFILE}) ==="

echo
echo "[Core / Minimal — Metal engine + ContentTools (glTF/OBJ) + CLI]"
if [[ -f "$ROOT/third_party/meshoptimizer/src/meshoptimizer.h" ]]; then
    ok "git submodules" "initialized"
else
    miss_req "git submodules" "Run: git submodule update --init --recursive"
fi

if command -v cmake >/dev/null 2>&1; then
    ok "cmake" "$(cmake --version | head -n 1)"
else
    miss_req "cmake" "brew install cmake"
fi

if command -v python3 >/dev/null 2>&1; then
    ok "python3" "$(python3 --version 2>&1)"
else
    miss_req "python3" "Included with Xcode CLT or: brew install python"
fi

if xcrun -sdk macosx metal --version >/dev/null 2>&1 && xcrun -sdk macosx -f metallib >/dev/null 2>&1; then
    ok "Xcode Metal toolchain" "$(xcrun -sdk macosx metal --version 2>&1 | head -n 1)"
else
    miss_req "Xcode Metal toolchain" "Install Xcode, then run: xcodebuild -downloadComponent MetalToolchain"
fi

FBX_FOUND_PATH=""
if [[ -f "$ROOT/third_party/FBX_SDK/Mac/include/fbxsdk.h" ]]; then
    FBX_FOUND_PATH="$ROOT/third_party/FBX_SDK/Mac"
else
    for d in "/Applications/Autodesk/FBX SDK"/*; do
        if [[ -f "$d/include/fbxsdk.h" ]]; then
            FBX_FOUND_PATH="$d"
        fi
    done
fi
if [[ -n "$FBX_FOUND_PATH" ]]; then
    ok "Autodesk FBX SDK (opt)" "installed at ${FBX_FOUND_PATH} (.fbx import enabled)"
else
    miss_opt "Autodesk FBX SDK" "Not installed — glTF/GLB/OBJ build & tests still work automatically"
fi

if [[ -f "/opt/homebrew/opt/boost/lib/libboost_iostreams.dylib" && -f "/opt/homebrew/opt/tbb/lib/libtbb.12.dylib" ]]; then
    ok "boost + tbb (opt)" "pfx_converter enabled"
else
    miss_opt "boost + tbb (pfx_converter)" "Not installed — pfx_converter auto-skipped (optional: brew install boost tbb)"
fi

if has_profile editor; then
    echo
    echo "[Editor / CLI (C# Avalonia)]"
    if command -v dotnet >/dev/null 2>&1; then
        DOTNET_MAJOR="$(dotnet --version | cut -d. -f1)"
        if [[ "$DOTNET_MAJOR" -ge 10 ]]; then
            ok ".NET SDK (>= 10)" "$(dotnet --version) (Avalonia 12 / Dock 12 Roslyn 5.0 + RollForward)"
        else
            miss_req ".NET SDK (>= 10)" "Found $(dotnet --version); Avalonia 12.1 / Dock 12.1 require Roslyn 5.0 (.NET 10+): brew install dotnet"
        fi
    else
        miss_req ".NET SDK (>= 10)" "brew install dotnet   (Avalonia 12.1 / Dock 12.1 require .NET 10+ SDK)"
    fi

    if command -v node >/dev/null 2>&1; then
        ok "node (opt, primal-mcp)" "$(node --version)"
    else
        miss_opt "node (primal-mcp)" "Only needed for MCP bridge: brew install node"
    fi
fi

if has_profile vulkan; then
    echo
    echo "[Vulkan Backend (-DENABLE_VULKAN=ON)]"
    VK_HDR=""
    for p in "${VULKAN_SDK:-}/Include" "${VULKAN_SDK:-}/include" "/usr/local/include" "/opt/homebrew/include"; do
        if [[ -n "$p" && -f "$p/vulkan/vulkan.h" ]]; then
            VK_HDR="$p/vulkan/vulkan.h"
            break
        fi
    done
    if [[ -n "$VK_HDR" ]]; then
        ok "Vulkan headers" "$VK_HDR"
    else
        miss_req "Vulkan headers/MoltenVK" "Install LunarG Vulkan SDK OR: brew install vulkan-headers vulkan-loader molten-vk"
    fi

    if [[ -f "/usr/local/share/vulkan/icd.d/MoltenVK_icd.json" ]]; then
        ok "MoltenVK ICD" "/usr/local/share/vulkan/icd.d/MoltenVK_icd.json"
    elif [[ -f "/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json" ]]; then
        ok "MoltenVK ICD (brew)" "/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json"
    elif [[ -n "${VK_ICD_FILENAMES:-${VK_DRIVER_FILES:-}}" ]]; then
        ok "MoltenVK ICD (env)" "${VK_ICD_FILENAMES:-${VK_DRIVER_FILES:-}}"
    else
        miss_req "MoltenVK ICD" "Install LunarG Vulkan SDK OR: brew install molten-vk"
    fi

    if command -v glslangValidator >/dev/null 2>&1; then
        ok "glslangValidator (opt)" "$(command -v glslangValidator)"
    else
        miss_opt "glslangValidator" "Not installed — build reuses checked-in .spv (optional: brew install glslang)"
    fi
fi

if has_profile shaders; then
    echo
    echo "[Vulkan Shader Authoring (Engine/Graphics/Vulkan/shaders/build_spv.sh)]"
    BASH_MAJOR="$("${BASH:-bash}" -c 'echo ${BASH_VERSINFO[0]}' 2>/dev/null || echo 3)"
    if command -v /opt/homebrew/bin/bash >/dev/null 2>&1 || [[ "$BASH_MAJOR" -ge 5 ]]; then
        ok "bash >= 5" "$(command -v bash)"
    else
        miss_req "bash >= 5" "brew install bash (macOS /bin/bash 3.2 crashes in freshness gate)"
    fi
    if command -v glslangValidator >/dev/null 2>&1; then
        ok "glslangValidator" "$(command -v glslangValidator)"
    else
        miss_req "glslangValidator" "brew install glslang (or LunarG Vulkan SDK)"
    fi
    if command -v spirv-link >/dev/null 2>&1 && command -v spirv-val >/dev/null 2>&1; then
        ok "spirv-tools" "$(command -v spirv-link)"
    else
        miss_req "spirv-tools" "brew install spirv-tools"
    fi
    if command -v naga >/dev/null 2>&1; then
        ok "naga (WGSL->SPIR-V)" "$(command -v naga)"
    else
        miss_req "naga" "brew install naga-cli   (NOT 'naga', which is a Snake game)"
    fi
fi

if has_profile wasm; then
    echo
    echo "[WebGPU / WASM Demo]"
    if command -v emcc >/dev/null 2>&1; then
        ok "emscripten (emcc)" "$(emcc --version | head -n 1)"
    else
        miss_req "emscripten" "brew install emscripten"
    fi
    if command -v node >/dev/null 2>&1; then
        ok "node (opt, play tests)" "$(node --version)"
    else
        miss_opt "node" "Only needed for wasm/tests: brew install node"
    fi
fi

echo
if [[ "$MISSING_REQUIRED" -eq 0 ]]; then
    echo "Result: READY for profile '${PROFILE}'."
    if [[ "$PROFILE" == "minimal" ]]; then
        echo "Next:   cmake --preset macos-minimal && cmake --build --preset macos-minimal -j"
    fi
    exit 0
else
    echo "Result: ${MISSING_REQUIRED} required item(s) missing for profile '${PROFILE}'."
    exit 1
fi

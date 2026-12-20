[English](README.md) | [简体中文](README.zh-CN.md)

# PrismStride · 棱跃引擎

[![CI](https://github.com/zhanzhan1848/PrismStride/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/zhanzhan1848/PrismStride/actions/workflows/ci.yml?query=branch%3Adev)

PrismStride is an open-source C++20 engine for real-time 3D and physics simulation.
Its render graph supports **Vulkan, Metal, Direct3D 12 and WebGPU (Dawn)**.
The [interactive demo](https://zhanzhan1848.github.io/PrismStride/) runs
in your browser. Push through a curtain in Sponza and the same deformed mesh
drives the displayed surface, shadows and indirect lighting.

Future work includes 3D digital twins, computer-aided engineering (CAE) and
further applications of neural networks in simulation and rendering.

![PrismStride rendering the Sponza courtyard with dynamic DDGI on Vulkan](dynamic-ddgi-vulkan.jpg)

## Play online — no install

Each demo runs PrismStride in your browser using WebAssembly.

| Demo | What you see | Stack |
|---|---|---|
| [Sponza Play](https://zhanzhan1848.github.io/PrismStride/#play) | Control the robot, change its lights, throw glowing orbs and push through moving curtains | WebGPU (Dawn) + Dynamic GI |
| [WFC procedural dungeon](https://zhanzhan1848.github.io/PrismStride/wfc.html) | Live Wave Function Collapse solving + instant rendering, Kenney dungeon tilesets, composable styles | WebGPU (Dawn) |
| [WebGPU renderer + DDGI](https://zhanzhan1848.github.io/PrismStride/wasm.html) | Sponza scene with the full render graph & GI pipeline in one WASM module | WebGPU (Dawn) + Emscripten |
| [Real-time fluid](https://zhanzhan1848.github.io/PrismStride/fluid/index.html) | Explosion / water / trail burst / cluster bloom interactive cases | WebGL 2 (mobile OK) |

WFC, the renderer and Sponza Play require a WebGPU-capable browser. In Sponza Play, move with WASD, drag to look around, jump with Space, cycle the lights with E and throw up to five orbs with Q. Use J/L to turn the sun left/right, I/K to raise/lower it and R to reset the scene.

Sponza Play uses the engine's Jolt character, rigid-body and soft-body systems. It shares the Dynamic GI demo's DDGI and screen probes (SPGI). WorldBounce computes indirect light from the robot and orbs.

## Highlights

- **Render-graph RHI across four graphics APIs** — one high-level pipeline kept in
  lockstep on Vulkan, Metal, D3D12 and Dawn (WebGPU) by a maintained parity matrix.
- **Dynamic global illumination** — card-based surface cache, screen-probe GI, WRC,
  DDGI (static + dynamic), GlobalSDF; readable as a reference implementation.
- **GPU-driven rendering** — multi-stage compute culling + DrawIndirect; 17,000+
  cullable dynamic point lights in real time.
- **Nanite-style virtualized geometry** — meshlet pipeline with background streaming.
- **Volumetric rendering** — Froxel fog, Global SDF carving, VSM/PCSS volumetric shadows.
- **AI-native toolchain** — `primal` CLI + MCP bridge over a stable C ABI facade
  (~320 exports): an AI agent can cook assets, build scenes, render-test and diagnose
  the engine end to end.
- **Generative asset pipeline** — glTF/GLB import; AI-generated meshes → auto-rig and
  skin → engine-ready cooked assets.
- **Full engine staples** — Jolt physics, Lua scripting, GPU particle FX, WFC procedural
  generation, Avalonia cross-platform editor.

## Build

The build instructions follow the [dev branch](https://github.com/zhanzhan1848/PrismStride/tree/dev), which powers the live demos.
The native code uses the short name **Prism**. Write new C++ code in
`namespace prism`. Include [PrismNamespace.h](https://github.com/zhanzhan1848/PrismStride/blob/dev/Engine/Common/PrismNamespace.h)
for the `Prism::` and legacy `primal::` aliases when using standalone headers.
Rebuild C++ clients and change any namespace definitions to `namespace prism`.
The C exports, `primal` CLI, `PRIMAL_*` settings and `.primal` project files
retain their existing names.

Prerequisites: CMake ≥ 3.24, a C++20 toolchain, the
[Vulkan SDK](https://vulkan.lunarg.com/) (Vulkan backend), and the
[.NET 8 SDK](https://dotnet.microsoft.com/) (editor & CLI tools).

```bash
git clone --branch dev --recurse-submodules https://github.com/zhanzhan1848/PrismStride.git
cd PrismStride

# Engine core + DLL facade + offline executor
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j

# Vulkan backend + render tests (use a separate build tree)
cmake -S . -B build-vulkan -DCMAKE_BUILD_TYPE=Debug -DENABLE_VULKAN=ON
cmake --build build-vulkan -j

# Avalonia editor + primal CLI (C#)
dotnet build PrimalEditor_Avalonia/PrimalEditor_Avalonia.csproj -c DebugEditor
```

The WASM demos are built with Emscripten and deployed to GitHub Pages by CI on every
push to `dev`.

## Repository layout

| Path | What it is |
|---|---|
| `Engine/` | Engine core (C++20): RHI, render graph, GI, physics, scripting |
| `EngineDLL/` | Stable C ABI facade (~320 exports) |
| `PrimalEditor_Avalonia/` | Cross-platform editor (C# / Avalonia) |
| `Primal.CliFramework/`, `PrimalCli/`, `Tools/primal-mcp/` | AI/agent interface: command framework, CLI client, MCP bridge |
| `Tools/PrimalBuild/`, `Tools/PrimalEngineCli/` | Offline scene packaging & engine executor |
| `ContentTools/` | Offline asset cooking (mesh, texture, GI bakes) |
| `wasm/`, `wfc/`, `index.html` | WebGPU/WASM demo pages (deployed to GitHub Pages) |

## Credits

This project started from the **Primal+** overlay
([TheGameEngineers/PrimalPlus](https://github.com/TheGameEngineers/PrimalPlus)) —
community platform/API code for **Primal Engine** by **Arash Khatami**. Primal
Engine itself is built live on his YouTube channel
[Game Engine Series](https://www.youtube.com/c/gameengineseries) in the
*Game Engine Programming* series — the main source is not public, and the
videos are where development happens. Since then the two lines have evolved in
different directions: this repository grew into a full engine of its own —
Vulkan/Metal/D3D12/WebGPU render graph, dynamic GI, GPU-driven culling,
AI-native tooling — while upstream continues on its own path. None of this
would exist without the original series. Thank you!

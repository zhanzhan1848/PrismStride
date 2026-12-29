#!/usr/bin/env bash
# build_spv.sh — dev tool for Tier 4 production Vulkan shaders.
#
# shebang 用 env bash（优先 Homebrew bash 5）：2026-09-22 实测 /bin/bash 3.2.57
# 在 darwin25 上有 malloc 堆损坏 heisenbug（POINTER_BEING_FREED，crash 报告
# bash-*.ips），经由 make/cmake 中间层调用时确定性崩溃致 VulkanShaderFreshnessGate
# Error 134；bash 5 无此问题。无 Homebrew bash 的机器回退 /bin/bash 行为不变。
#
# Compiles engine WGSL shaders (from Engine/Graphics/Dawn/shaders/) and
# hand-written GLSL shaders (colocated) into SPIR-V .spv files for use by
# the production ForwardRenderer via ShaderRegistry.
#
# Not part of CMake build. Re-run after touching any source shader:
#     ./build_spv.sh
#
# Requirements:
#   - naga  (cargo install naga-cli --locked)   — WGSL → SPIR-V
#   - glslangValidator (/usr/local/bin or brew) — GLSL → SPIR-V
#   - spirv-link (SPIRV-Tools) — link multi-entry-point modules

SPV_FAILURES=0
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ENGINE_DAWN_DIR="../../Dawn/shaders"
DEST_DIR="."
SHADER_PYTHON="${PRIMAL_SHADER_PYTHON:-python3}"

# The Vulkan integration tests load checked-in/generated .spv files directly
# from this directory.  Keep an explicit freshness check next to the compiler
# entry point so a source/include edit cannot silently leave the test running
# an older module.  This mode intentionally does not require any shader
# compiler: a clean tree remains buildable on machines which only consume the
# pre-generated SPIR-V.  If regeneration is required, the diagnostic below
# names the missing tool(s) and the command to run.
shader_mtime() {
    if stat -f %m "$1" >/dev/null 2>&1; then
        stat -f %m "$1"
    else
        stat -c %Y "$1"
    fi
}

freshness_stale=0
freshness_missing_include=0
freshness_missing_tools=""

freshness_has_tool() {
    command -v "$1" >/dev/null 2>&1
}

freshness_note_tool_for_source() {
    case "$1" in
        *.wgsl)
            if ! freshness_has_tool naga && [[ "$freshness_missing_tools" != *" naga"* ]]; then
                freshness_missing_tools="$freshness_missing_tools naga"
            fi
            ;;
        *)
            if ! freshness_has_tool glslangValidator && [[ "$freshness_missing_tools" != *" glslangValidator"* ]]; then
                freshness_missing_tools="$freshness_missing_tools glslangValidator"
            fi
            ;;
    esac
}

# build_spv.sh historically inlines includes relative to the root shader's
# directory (the same base passed to inline_includes).  Use that exact rule so
# this check tracks the byte stream that the compiler actually sees.
freshness_check_tree() {
    local source="$1"
    local include_base="$2"
    local output="$3"
    local output_mtime include include_path include_mtime

    output_mtime="$(shader_mtime "$output")"
    while IFS= read -r include; do
        [ -n "$include" ] || continue
        include_path="$include_base/$include"
        if [ ! -f "$include_path" ]; then
            echo "  MISSING INCLUDE: $source -> $include_path" >&2
            freshness_missing_include=1
            continue
        fi
        include_mtime="$(shader_mtime "$include_path")"
        if [ "$include_mtime" -gt "$output_mtime" ]; then
            echo "  STALE: $output (include newer: $include_path)" >&2
            freshness_stale=1
            freshness_note_tool_for_source "$source"
        fi
        freshness_check_tree "$include_path" "$include_base" "$output"
    done < <(sed -n 's/^[[:space:]]*#include[[:space:]]*"\([^"]*\)".*/\1/p' "$source")
}

freshness_candidates_for_spv() {
    local rel="$1"
    local stem name candidate
    stem="${rel%.spv}"
    name="$(basename "$stem")"

    # 历史遗留孤儿产物：运行时加载 GlobalSDFVoxelization / GlobalSDFMipmap
    # （GlobalSDF.cpp:570/712），本 spv 无生产者亦无消费者（全仓 0 引用）。
    # 按孤儿忽略，否则 .comp 任何编辑都会让门禁永久 STALE。必须放在
    # Foo.comp→Foo.comp.spv 快路径之前——否则快路径会先命中同名源文件。
    case "$rel" in
        Nanite/GlobalSDFVoxelizationGLSL.comp.spv)
            return 1
            ;;
    esac

    # Most hand-written GLSL outputs keep the source stage suffix in the SPV
    # name (Foo.comp -> Foo.comp.spv).  Resolve these before the exceptional
    # build products below; doing this explicitly also works on Bash 3.2.
    candidate="$DEST_DIR/$stem"
    if [ -f "$candidate" ]; then
        printf '%s\n' "$candidate"
        return 0
    fi

    case "$rel" in
        BlurPassRG32F.spv)
            printf '%s\n' "$ENGINE_DAWN_DIR/BlurPass.wgsl"
            ;;
        Nanite/ShadowDepthMasked.spv)
            printf '%s\n' "$ENGINE_DAWN_DIR/Nanite/ShadowDepth.wgsl" "$DEST_DIR/Nanite/WorldSurfaceMaterial.wgsl" "$DEST_DIR/Nanite/build_world_surface.py"
            return
            ;;
        Nanite/GPUDrivenDrawSurface.spv)
            printf '%s\n' "$DEST_DIR/Nanite/GPUDrivenDraw.wgsl" "$DEST_DIR/Nanite/WorldSurfaceMaterial.wgsl"
            ;;
        */CardCapture_surface.frag.spv)
            printf '%s\n' "$DEST_DIR/Nanite/CardCapture.frag"
            ;;
        Nanite/EditorTextureCopy.spv)
            printf '%s\n' "$DEST_DIR/Nanite/EditorTextureCopy.wgsl"
            ;;
        Nanite/GPUDrivenDraw.spv)
            printf '%s\n' "$DEST_DIR/Nanite/GPUDrivenDraw.wgsl"
            ;;
        */GPUDrivenDrawAlbedoMips.frag.spv)
            printf '%s\n' "$DEST_DIR/Nanite/GPUDrivenDrawAlbedoMips.wgsl"
            ;;
        */DDGIGIGather_geometry.comp.spv|*/DDGIGIGather_geometry_replace.comp.spv|*/DDGIGIGather_geometry_anyhit.comp.spv|*/DDGIGIGather_geometry_compact.comp.spv|*/DDGIGIGather_geometry_compact_packed.comp.spv|*/DDGIGIGather_geometry_traversal_audit.comp.spv|*/DDGIGIGather_geometry_query_kernel.comp.spv|*/DDGIGIGather_geometry_bounds_first.comp.spv|*/DDGIGIGather_geometry_cacheless64.comp.spv|*/DDGIGIGather_geometry_cacheless32.comp.spv|*/DDGIGIGather_geometry_equal_box.comp.spv|*/DDGIGIGather_geometry_instance_payload.comp.spv|*/DDGIGIGather_geometry_pair.comp.spv|*/DDGIGIGather_instance_cache.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/DDGIGIGather.comp"
            ;;
        */EnvironmentVisibility_trace.comp.spv|*/EnvironmentVisibility_trace_fast.comp.spv|*/EnvironmentVisibility_trace_wg32.comp.spv|*/EnvironmentVisibility_trace_pair.comp.spv|*/EnvironmentVisibility_resolve.comp.spv|*/EnvironmentVisibility_resolve_fast.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/EnvironmentVisibility.comp"
            ;;
        */DDGIFirstNormalProof_named.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/DDGIFirstNormalProof.comp"
            ;;
        */DDGIShProducerAudit_shadow.comp.spv|*/DDGIShProducerAudit_compare.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/DDGIShProducerAudit.comp"
            ;;
        Bloom.spv)
            printf '%s\n' "$DEST_DIR/Bloom.vert" "$DEST_DIR/Bloom.frag"
            ;;
        IBL_SpecularPrefilter.spv)
            printf '%s\n' "$DEST_DIR/IBL_SpecularPrefilter.comp"
            ;;
        Nanite/VisibilityBuffer.spv)
            printf '%s\n' "$DEST_DIR/Nanite/VisibilityBuffer.vert" "$DEST_DIR/Nanite/VisibilityBuffer.frag"
            ;;
        Nanite/GlobalSDFMipmap.spv|Nanite/GlobalSDFMipmap_r16f.spv|Nanite/GlobalSDFVoxelization_r32f.spv|Nanite/GlobalSDFVoxelization_r16f.spv)
            printf '%s\n' "$DEST_DIR/Nanite/GlobalSDFVoxelizationGLSL.comp"
            ;;
        */DDGITraceSDFCone.comp.spv|*/DDGITraceSDF_firstsurface.comp.spv|*/DDGITraceSDF_firstnative.comp.spv|*/DDGITraceSDF_first_zero_cross.comp.spv|*/DDGITraceSDF_shared_reloc.comp.spv|*/DDGITraceSDF_measured_geometry_shared_reloc.comp.spv|*/DDGITraceSDF_measured_geometry_fast_bvh.comp.spv|*/DDGITraceSDF_measured_geometry_fast_bvh_shared_reloc.comp.spv|*/DDGITraceSDF_hw_linear.comp.spv|*/DDGITraceSDF_shared_reloc_hw_linear.comp.spv|*/DDGITraceSDF_aabb_clip.comp.spv|*/DDGITraceSDF_hw_linear_aabb_clip.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/DDGITraceSDF.comp"
            ;;
        */ScreenProbeTraceSDF_hw_linear.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/ScreenProbeTraceSDF.comp"
            ;;
        */TAA_fast.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/TAA.comp"
            ;;
        */ScreenProbeSpatialEdges_fast.comp.spv|*/ScreenProbeSpatialApply_fast.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/ScreenProbeSpatialFilter.comp"
            ;;
        */SSAOTrace_fast.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/SSAOTrace.comp"
            ;;
        */SSAOFilter_fast.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/SSAOFilter.comp"
            ;;
        */ScreenProbeTraceHZB_fast.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/ScreenProbeTraceHZB.comp"
            ;;
        */ScreenProbeSpatialFilter_fast.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/ScreenProbeSpatialFilter.comp"
            ;;
        */ScreenProbeDenoise_fast.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/ScreenProbeDenoise.comp"
            ;;
        */ScreenProbeGather_fast.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/ScreenProbeGather.comp"
            ;;
        */ScreenProbeTraceFinalize_fast.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/ScreenProbeTraceFinalize.comp"
            ;;
        */WRCTraceFinalize_fast.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/WRCTraceFinalize.comp"
            ;;
        */WRCTraceSDF_hw_linear.comp.spv|*/WRCTraceSDF_aabb_clip.comp.spv|*/WRCTraceSDF_hw_linear_aabb_clip.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/WRCTraceSDF.comp"
            ;;
        */SurfaceCacheCardFill_writer.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/SurfaceCacheCardFill.comp"
            ;;
        */CardCapture_writer.vert.spv|*/CardCapture_geometry.vert.spv)
            printf '%s\n' "$DEST_DIR/Nanite/CardCapture.vert"
            ;;
        */CardCapture_writer.frag.spv|*/CardCapture_geometry.frag.spv)
            printf '%s\n' "$DEST_DIR/Nanite/CardCapture.frag"
            ;;
        */DDGIGIGather_source.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/DDGIGIGather.comp"
            ;;
        */DDGITraceFinalize_measured_geometry.comp.spv|*/DDGITraceFinalize_measured_geometry_pathdbg.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/DDGITraceFinalize.comp"
            ;;
        */DDGITraceFinalize_pathdbg.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/DDGITraceFinalize.comp"
            ;;
        */DDGITraceFinalize_analytic_first_rho.comp.spv|*/DDGITraceFinalize_analytic_first_rho_pathdbg.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/DDGITraceFinalize.comp"
            ;;
        */DDGIUpdateDepth_provenance.comp.spv|*/DDGIUpdateDepth_peaks.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/DDGIUpdateDepth.comp"
            ;;
        Lumen/SurfaceCacheIndirectResolve_geometry.comp.spv|Lumen/SurfaceCacheIndirectResolve_consumer.comp.spv|Lumen/SurfaceCacheIndirectResolve_p1.comp.spv|Lumen/SurfaceCacheIndirectResolve_fast.comp.spv|Lumen/SurfaceCacheIndirectResolve_fast_rp.comp.spv|Lumen/SurfaceCacheIndirectResolve_fast_rp_ind.comp.spv|Lumen/SurfaceCacheIndirectResolve_wg.comp.spv|Lumen/SurfaceCacheIndirectResolve_fast_wg.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/SurfaceCacheIndirectResolve.comp"
            ;;
        Lumen/SurfaceCacheIndirectTrace_geometry.comp.spv|Lumen/SurfaceCacheIndirectTrace_wg.comp.spv|Lumen/SurfaceCacheIndirectTrace_fast.comp.spv|Lumen/SurfaceCacheIndirectTrace_fast_ind.comp.spv|Lumen/SurfaceCacheIndirectTrace_fast_wg.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/SurfaceCacheIndirectTrace.comp"
            ;;
        Lumen/SurfaceCacheIndirectReconstruct_fast.comp.spv|Lumen/SurfaceCacheIndirectReconstruct_fast_ind.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/SurfaceCacheIndirectReconstruct.comp"
            ;;
        Lumen/SurfaceCacheActiveTileReset.comp.spv|Lumen/SurfaceCacheActiveTileCompact.comp.spv|Lumen/SurfaceCacheActiveTileArgs.comp.spv|Lumen/SurfaceCacheIndirectCarry.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/SurfaceCacheActiveTileCompact.comp"
            ;;
        Lumen/SCGeometrySupportProof_echo.comp.spv|Lumen/SCGeometrySupportProof_trace.comp.spv|Lumen/SCGeometrySupportProof_fixed.comp.spv|Lumen/SCGeometrySupportProof_ray.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/SCGeometrySupportProof.comp"
            ;;
        */*_legacy.comp.spv)
            printf '%s\n' "$DEST_DIR/${rel%_legacy.comp.spv}.comp"
            ;;
        Lumen/FusionIndirect_no*.frag.spv)
            printf '%s\n' "$DEST_DIR/Lumen/FusionIndirect.frag"
            ;;
        Lumen/SurfaceCacheCaptureWrite.comp.spv|Lumen/SurfaceCacheCaptureClear.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/SurfaceCacheCapture.comp"
            ;;
        Lumen/WorldBounceReference_p4.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/WorldBounceReference.comp"
            ;;
        Forward/DeferredLighting_world*_sample.frag.spv|Forward/DeferredLighting_world*_p4.frag.spv|Forward/DeferredLighting_world_atlas_screen*.frag.spv|Forward/DeferredLighting_world_atlas.frag.spv|Forward/DeferredLighting_world.frag.spv|Forward/DeferredLighting_probeocc.frag.spv|Forward/DeferredLighting_specocc.frag.spv)
            printf '%s\n' "$DEST_DIR/Forward/DeferredLighting.frag"
            ;;
        Lumen/SurfaceCacheLightEval_world*_p4.comp.spv|Lumen/SurfaceCacheLightEval_world_atlas.comp.spv|Lumen/SurfaceCacheLightEval_world.comp.spv|Lumen/SurfaceCacheLightEval_pi.comp.spv|Lumen/SurfaceCacheLightEval_pi_r2.comp.spv|Lumen/SurfaceCacheLightEval_r2.comp.spv)
            printf '%s\n' "$DEST_DIR/Lumen/SurfaceCacheLightEval.comp"
            ;;
        *.spv)
            # WGSL-backed modules have no stage suffix.  Keep Vulkan source
            # candidates first, then look in the Dawn source tree by output
            # family (root/Nanite/Lumen).
            printf '%s\n' "$DEST_DIR/$stem.comp" "$DEST_DIR/$stem.frag" "$DEST_DIR/$stem.vert" "$DEST_DIR/$stem.wgsl"
            printf '%s\n' "$ENGINE_DAWN_DIR/$stem.wgsl" \
                "$ENGINE_DAWN_DIR/Nanite/$name.wgsl" \
                "$ENGINE_DAWN_DIR/Lumen/$name.wgsl"
            ;;
    esac
}

check_spv_freshness() {
    local spv rel source source_mtime output_mtime candidate_count
    echo "==> Vulkan SPIR-V freshness check ===="
    if [ ! -f "$DEST_DIR/BlurPassRG32F.spv" ]; then
        echo "MISSING: BlurPassRG32F.spv (VSM moments). Regenerate with: $SCRIPT_DIR/build_spv.sh" >&2
        return 1
    fi
    # Shader paths in this tree do not contain whitespace.  Use a plain for
    # loop here instead of nested process substitutions: the latter can make
    # Bash 3.2 interleave the candidate stream with the recursive include
    # walk, which would turn valid mappings into false UNMAPPED reports.
    for spv in $(find "$DEST_DIR" -type f -name '*.spv' -print | sort); do
        rel="${spv#./}"
        candidate_count=0
        for source in $(freshness_candidates_for_spv "$rel"); do
            [ -f "$source" ] || continue
            candidate_count=$((candidate_count + 1))
            source_mtime="$(shader_mtime "$source")"
            output_mtime="$(shader_mtime "$spv")"
            if [ "$source_mtime" -gt "$output_mtime" ]; then
                echo "  STALE: $spv (source newer: $source)" >&2
                freshness_stale=1
                freshness_note_tool_for_source "$source"
            fi
            freshness_check_tree "$source" "$(dirname "$source")" "$spv"
        done
        # Some checked-in modules are historical A/B products or are emitted
        # by external asset tools.  They are not allowed to weaken the gate:
        # every output which *does* have a source mapping is checked, while an
        # orphan output is ignored until its producing tool registers one.
    done

    if [ "$freshness_missing_include" -ne 0 ]; then
        echo "Vulkan SPIR-V freshness check FAILED: an input include is missing." >&2
        echo "Fix the include or remove the obsolete SPIR-V before rebuilding." >&2
        return 1
    fi
    if [ "$freshness_stale" -ne 0 ]; then
        echo "Vulkan SPIR-V freshness check FAILED: generated SPIR-V is older than source/include input." >&2
        if [ -n "$freshness_missing_tools" ]; then
            echo "Missing compiler(s) needed to regenerate:$freshness_missing_tools" >&2
            echo "Install them, then run: $SCRIPT_DIR/build_spv.sh" >&2
        else
            echo "Regenerate with: $SCRIPT_DIR/build_spv.sh" >&2
        fi
        return 1
    fi

    echo "Vulkan SPIR-V freshness check passed."
}

if [ "${1:-}" = "--check-freshness" ]; then
    "$SHADER_PYTHON" "$DEST_DIR/../../../../scripts/build_vulkan_albedo_mips_spv.py" --check-source || exit 1
    "$SHADER_PYTHON" "$DEST_DIR/../../../../scripts/build_ddgi_connections_spv.py" --check-adapter || exit 1

    check_spv_freshness
    exit $?
fi

# WGSL shaders consumed by ForwardRenderer (T4.1.3) + IBL precomputer (T4.0.4).
WGSL_SHADERS=(
    CameraDepth                  # depth pre-pass
    ShadowDepth                  # shadow pass + CSM
    DeferredLighting             # deferred lit pass
    DeferredLighting_Meshlet     # meshlet deferred
    GBuffer                      # gbuffer fill
    ForwardPBR                   # forward PBR main
    ForwardPBR_NoShadow          # forward PBR no-shadow variant
    BlurPass                     # RGBA16F bloom and RG32F VSM moments
    ToneMapping                  # tonemap
    IBL_BRDFIntegration          # IBL precompute
    IBL_IrradianceConvolution
    IBL_EquirectangularToCube
    SSRPass                      # SSR (compute)
    SSRTrace
    SSRComposite
    SSGITrace                    # SSGI (Phase 3)
    SSGITemporal
    SSGIFilter
    SSGIHalfResDenoise
)

inline_includes() {
    local src="$1"
    local dir
    dir="$(dirname "$src")"
    # Recursive include inlining. Phase 0.6: GLSL headers may themselves
    # include other headers (RHIShaderCommon.glsl → RHIShaderConstants.glsl
    # + RHIShaderTypes.glsl + RHIShaderFunctions.glsl → RHIShaderPBR.glsl).
    # All headers live in the same dir, so include resolution uses a single
    # base directory. Include guards (#ifndef ... #endif) prevent duplicate
    # emission when a header is reached via multiple paths.
    awk -v file="$src" -v base="$dir" '
        function process(f, b,    line, inc, inc_path) {
            while ((getline line < f) > 0) {
                if (line ~ /^#include[[:space:]]*"[^"]+"/) {
                    match(line, /"[^"]+"/)
                    inc = substr(line, RSTART+1, RLENGTH-2)
                    inc_path = b "/" inc
                    process(inc_path, b)
                } else {
                    print line
                }
            }
            close(f)
        }
        BEGIN { process(file, base) }
    '
}

"$SHADER_PYTHON" "$DEST_DIR/../../../../scripts/build_ddgi_connections_spv.py" --adapter-only || exit 1
echo "==> WGSL (naga) ===="
for s in "${WGSL_SHADERS[@]}"; do
    src="$ENGINE_DAWN_DIR/$s.wgsl"
    if [ ! -f "$src" ]; then
        echo "MISS  $s.wgsl (skipped)"
        continue
    fi
    tmpdir="$(mktemp -d)"
    tmp="$tmpdir/$s.wgsl"
    inline_includes "$src" > "$tmp"
    if naga "$tmp" "$DEST_DIR/$s.spv" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$DEST_DIR/$s.spv")
        printf "OK    %-36s (%d bytes)\n" "$s.spv" "$sz"
    else
        echo "FAIL  $s.wgsl"; SPV_FAILURES=$((SPV_FAILURES+1))
        sed 's/^/    /' "$tmpdir/err"
    fi
    if [ "$s" = BlurPass ]; then
        # Use the same taps and uniform layout for VSM, with its RG32F image
        # view and the same zero-valued out-of-bounds samples as Metal.
        vsm_src="$tmpdir/BlurPassRG32F.wgsl"
        if awk '{ n += sub(/texture_storage_2d<rgba16float, write>/, "texture_storage_2d<rg32float, write>"); print }
                END { exit (n != 1) }' "$tmp" > "$vsm_src" &&
            naga --image-load-bounds-check-policy ReadZeroSkipWrite "$vsm_src" "$DEST_DIR/BlurPassRG32F.spv"; then
            echo "OK    BlurPassRG32F.spv"
        else
            echo "FAIL  BlurPassRG32F.spv (expected one RGBA16F storage image in BlurPass.wgsl)" >&2
            SPV_FAILURES=$((SPV_FAILURES+1))
        fi
    fi
    rm -rf "$tmpdir"
done

# Vulkan's prefilter frame repair has a dedicated GLSL authority. Keep it out
# of WGSL_SHADERS so a full rebuild cannot restore the reversed-axis module.
if [ -f "$DEST_DIR/IBL_SpecularPrefilter.comp" ]; then
    if glslangValidator --quiet -V --source-entrypoint main -e cs_main \
           "$DEST_DIR/IBL_SpecularPrefilter.comp" -o "$DEST_DIR/IBL_SpecularPrefilter.spv"; then
        printf "OK    IBL_SpecularPrefilter.spv (Vulkan GLSL frame)\n"
    else
        echo "FAIL  IBL_SpecularPrefilter.comp"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
else
    echo "MISS  IBL_SpecularPrefilter.comp (skipped)"
fi

# Bloom bright extraction uses a Vulkan-specific GLSL source because the HDR
# threshold/soft-knee is intentionally independent of the Metal/Dawn display
# paths.  Link the two entry points into the single module consumed by
# BloomPass.cpp (which creates each stage by entry-point name).
if [ -f "$DEST_DIR/Bloom.vert" ] && [ -f "$DEST_DIR/Bloom.frag" ]; then
    tmpdir="$(mktemp -d)"
    if glslangValidator --quiet -V --source-entrypoint main -e bloom_vs \
           "$DEST_DIR/Bloom.vert" -o "$tmpdir/Bloom.vert.spv" 2>"$tmpdir/err_v" && \
       glslangValidator --quiet -V --source-entrypoint main -e bright_pass_fs \
           "$DEST_DIR/Bloom.frag" -o "$tmpdir/Bloom.frag.spv" 2>"$tmpdir/err_f" && \
       spirv-link "$tmpdir/Bloom.vert.spv" "$tmpdir/Bloom.frag.spv" \
           -o "$DEST_DIR/Bloom.spv" 2>"$tmpdir/err_link"; then
        sz=$(wc -c < "$DEST_DIR/Bloom.spv")
        printf "OK    Bloom.spv (Vulkan GLSL soft-knee, %d bytes)\n" "$sz"
    else
        echo "FAIL  Bloom.vert/Bloom.frag"
        [ -s "$tmpdir/err_v" ] && sed 's/^/    [v] /' "$tmpdir/err_v"
        [ -s "$tmpdir/err_f" ] && sed 's/^/    [f] /' "$tmpdir/err_f"
        [ -s "$tmpdir/err_link" ] && sed 's/^/    [link] /' "$tmpdir/err_link"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
else
    echo "MISS  Bloom.vert/Bloom.frag (skipped)"
fi

# Nanite subdir (T4.4.1+) — WGSL shaders in Dawn/shaders/Nanite/, output to Vulkan/shaders/Nanite/
NANITE_SHADERS=(
    HZBCopy                      # HZB base mip copy (compute, depth-tex read)
    HZBMip                       # HZB mip reduction (compute, color-tex read)
    EditorTextureCopy            # Player material atlas layer copy (vertex and fragment)
    ShadowBlit                   # D32 → R32 depth blit (compute, depth-tex read)
    GlobalSDFVoxelization        # T4.4.2: SDF voxelization (3D storage image write)
    ShadowDepth                  # T4.4.3: shadow depth vertex shader (vertex pulling)
    GPUCullingPipeline           # T4.4.4: 8-stage GPU culling (compute, multi-entry)
    GPUDrivenDraw                # T4.4.5: meshlet draw VS+FS (vertex pulling, MRT)
    ShadowCulling                # T4.6.5 part 17.1: shadow cluster culling (compute, 2 entries)
)

echo
echo "==> Nanite WGSL (naga) ===="
mkdir -p "$DEST_DIR/Nanite"
for s in "${NANITE_SHADERS[@]}"; do
    src="$ENGINE_DAWN_DIR/Nanite/$s.wgsl"
    if [ "$s" = GPUDrivenDraw ] || [ "$s" = EditorTextureCopy ]; then src="$DEST_DIR/Nanite/$s.wgsl"; fi
    if [ ! -f "$src" ]; then
        echo "MISS  Nanite/$s.wgsl (skipped)"
        continue
    fi
    tmpdir="$(mktemp -d)"
    tmp="$tmpdir/$s.wgsl"
    inline_includes "$src" > "$tmp"
    if naga "$tmp" "$DEST_DIR/Nanite/$s.spv" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$DEST_DIR/Nanite/$s.spv")
        printf "OK    Nanite/%-30s (%d bytes)\n" "$s.spv" "$sz"
    else
        echo "FAIL  Nanite/$s.wgsl"; SPV_FAILURES=$((SPV_FAILURES+1))
        sed 's/^/    /' "$tmpdir/err"
    fi
    rm -rf "$tmpdir"
done

echo
echo "==> Hand-written GLSL (glslangValidator) ===="
# T4.6.5 part 16.3+: Particle + Line shaders are hand-written GLSL (no WGSL
# source). Compile each .vert/.frag pair to .spv. Format: rel path without
# extension → adds .vert/.frag and outputs .vert.spv/.frag.spv next to source.
# Bash 3.2 (macOS default) lacks associative arrays — use parallel arrays.
#
# Phase 0.6: GLSL sources may `#include "RHIShader*.glsl"` for shared structs /
# helpers. inline_includes (awk-based) inlines those headers before passing to
# glslangValidator. Headers themselves are not compiled standalone.
GLSL_NAMES=( "Particle/Particle" "Forward/Line" "Forward/DeferredLighting"
             "Debug/MeshletDebug" "Debug/SDFDebug" "Debug/VectorFieldDebug" "Debug/VoxelDebug"
             "Lightmap/LightmapUVPass" )
for pair in "${GLSL_NAMES[@]}"; do
    src_dir="$(dirname "$pair")"
    src_name="$(basename "$pair")"
    for stage in vert frag; do
        src="$DEST_DIR/$src_dir/$src_name.$stage"
        if [ ! -f "$src" ]; then
            echo "MISS  $src_dir/$src_name.$stage (skipped)"
            continue
        fi
        out="$DEST_DIR/$src_dir/$src_name.$stage.spv"
        tmpdir="$(mktemp -d)"
        tmp="$tmpdir/$src_name.$stage"
        inline_includes "$src" > "$tmp"
        if glslangValidator --quiet -V "$tmp" -o "$out" 2>"$tmpdir/err"; then
            sz=$(wc -c < "$out")
            printf "OK    %-36s (%d bytes)\n" "$src_dir/$src_name.$stage.spv" "$sz"
        else
            echo "FAIL  $src_dir/$src_name.$stage"; SPV_FAILURES=$((SPV_FAILURES+1))
            sed 's/^/    /' "$tmpdir/err"
        fi
        rm -rf "$tmpdir"
    done
done

# T4.6.5 part 17.2+: Nanite hand-written GLSL. Each is a single-stage compute
# or a combined vert+frag (VisibilityBuffer) that needs spirv-link to merge.
# Compute: simple glslangValidator call with --source-entrypoint main -e NAME.
# VisibilityBuffer: compile vert+frag separately, then spirv-link into one .spv.
# Phase 0.6: all Nanite GLSL also goes through inline_includes to support
# `#include "RHIShader*.glsl"` headers.
echo
echo "==> Nanite hand-written GLSL ===="

# Rebuild the native fluid modules from the same GLSL used by CMake.
for fluid_shader in FluidComposite GasStep PbfStep PbfLargeStep SmokeVolumeStep OceanSample CoupledSphereStep; do
    src="$DEST_DIR/Fluid/$fluid_shader.comp"
    out="$src.spv"
    if glslangValidator --quiet -V "$src" -o "$out" && spirv-val "$out"; then
        echo "OK    Fluid/$fluid_shader.comp.spv"
    else
        echo "FAIL  Fluid/$fluid_shader.comp"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
done

# ClusterBinning (compute, entry cluster_binning_kernel)
src="$DEST_DIR/Nanite/ClusterBinning.comp"
if [ -f "$src" ]; then
    out="$DEST_DIR/Nanite/ClusterBinning.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/ClusterBinning.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e cluster_binning_kernel "$tmp" -o "$out" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$out"); printf "OK    Nanite/ClusterBinning.spv          (%d bytes)\n" "$sz"
    else echo "FAIL  Nanite/ClusterBinning.comp"; SPV_FAILURES=$((SPV_FAILURES+1)); sed 's/^/    /' "$tmpdir/err"; fi
    rm -rf "$tmpdir"
else echo "MISS  Nanite/ClusterBinning.comp (skipped)"; fi

# VisibilityBuffer (combined vert+frag, 2 entries)
vb_dir="$DEST_DIR/Nanite"
if [ -f "$vb_dir/VisibilityBuffer.vert" ] && [ -f "$vb_dir/VisibilityBuffer.frag" ]; then
    tmpdir="$(mktemp -d)"
    inline_includes "$vb_dir/VisibilityBuffer.vert" > "$tmpdir/vb.vert"
    inline_includes "$vb_dir/VisibilityBuffer.frag" > "$tmpdir/vb.frag"
    if glslangValidator --quiet -V --source-entrypoint main -e visibility_vertex_shader \
           "$tmpdir/vb.vert" -o "$tmpdir/vb.vert.spv" 2>"$tmpdir/err_v" && \
       glslangValidator --quiet -V --source-entrypoint main -e visibility_fragment_shader \
           "$tmpdir/vb.frag" -o "$tmpdir/vb.frag.spv" 2>"$tmpdir/err_f" && \
       spirv-link "$tmpdir/vb.vert.spv" "$tmpdir/vb.frag.spv" -o "$vb_dir/VisibilityBuffer.spv" 2>"$tmpdir/err_link"; then
        sz=$(wc -c < "$vb_dir/VisibilityBuffer.spv")
        printf "OK    Nanite/VisibilityBuffer.spv         (%d bytes)\n" "$sz"
    else echo "FAIL  Nanite/VisibilityBuffer (vert+frag link)"; SPV_FAILURES=$((SPV_FAILURES+1));
        [ -s "$tmpdir/err_v" ] && sed 's/^/    [v] /' "$tmpdir/err_v"
        [ -s "$tmpdir/err_f" ] && sed 's/^/    [f] /' "$tmpdir/err_f"
        [ -s "$tmpdir/err_link" ] && sed 's/^/    [link] /' "$tmpdir/err_link"
    fi
    rm -rf "$tmpdir"
else echo "MISS  Nanite/VisibilityBuffer.vert/.frag (skipped)"; fi

# VisibilityBufferResolve (compute, entry ComputeMain)
src="$DEST_DIR/Nanite/VisibilityBufferResolve.comp"
if [ -f "$src" ]; then
    out="$DEST_DIR/Nanite/VisibilityBufferResolve.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/VisibilityBufferResolve.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e ComputeMain "$tmp" -o "$out" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$out"); printf "OK    Nanite/VisibilityBufferResolve.spv (%d bytes)\n" "$sz"
    else echo "FAIL  Nanite/VisibilityBufferResolve.comp"; SPV_FAILURES=$((SPV_FAILURES+1)); sed 's/^/    /' "$tmpdir/err"; fi
    rm -rf "$tmpdir"
else echo "MISS  Nanite/VisibilityBufferResolve.comp (skipped)"; fi

# T4.6.5 part 40: ShadowFilter (compute, entry main) — half-res visibility
# producer consumed by DeferredLighting binding 6. Mirrors
# EngineTest/shaders/ShadowFilter.metal:94-148.
src="$DEST_DIR/ShadowFilter.comp"
if [ -f "$src" ]; then
    out="$DEST_DIR/ShadowFilter.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/ShadowFilter.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e main "$tmp" -o "$out" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$out"); printf "OK    ShadowFilter.spv                       (%d bytes)\n" "$sz"
    else echo "FAIL  ShadowFilter.comp"; SPV_FAILURES=$((SPV_FAILURES+1)); sed 's/^/    /' "$tmpdir/err"; fi
    rm -rf "$tmpdir"
else echo "MISS  ShadowFilter.comp (skipped)"; fi

# Toon cel-shading post process (compute, entry main) — color quantization +
# depth Sobel edges. Mirrors Metal/shaders/ToonShader.metal (entry toon_main).
src="$DEST_DIR/PostProcess/Toon.comp"
if [ -f "$src" ]; then
    out="$DEST_DIR/PostProcess/Toon.comp.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/Toon.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e main "$tmp" -o "$out" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$out"); printf "OK    PostProcess/Toon.comp.spv              (%d bytes)\n" "$sz"
    else echo "FAIL  PostProcess/Toon.comp"; SPV_FAILURES=$((SPV_FAILURES+1)); sed 's/^/    /' "$tmpdir/err"; fi
    rm -rf "$tmpdir"
else echo "MISS  PostProcess/Toon.comp (skipped)"; fi

"$SHADER_PYTHON" "$DEST_DIR/Nanite/build_world_surface.py" || SPV_FAILURES=$((SPV_FAILURES+1))
glslangValidator --quiet -V -DPRIMAL_SURFACE_MATERIAL=1 "$DEST_DIR/Nanite/CardCapture.frag" \
    -o "$DEST_DIR/Nanite/CardCapture_surface.frag.spv" || SPV_FAILURES=$((SPV_FAILURES+1))

# Compile the ordinary card raster and both diagnostic MRT layouts from the
# same material evaluation. The two audit vertex and fragment interfaces match.
for stage in vert frag; do
    for variant in base writer geometry; do
        defines=()
        suffix=""
        if [ "$variant" != base ]; then
            suffix="_$variant"
            defines+=(-DSC_CAPTURE_SOURCE_AUDIT_VARIANT=1)
        fi
        if [ "$variant" = geometry ]; then
            defines+=(-DSC_CAPTURE_GEOMETRY_AUDIT_VARIANT=1)
        fi
        glslangValidator --quiet -V "${defines[@]}" "$DEST_DIR/Nanite/CardCapture.$stage" \
            -o "$DEST_DIR/Nanite/CardCapture$suffix.$stage.spv" || SPV_FAILURES=$((SPV_FAILURES+1))
    done
done

# VSM shadow moments fragment (entry main) — lone fragment; the vertex stage
# reuses ShadowDepth.spv's shadow_depth_vs. Mirrors
# EngineTest/shaders/ShadowMoments.metal (entry shadow_moments_fs).
src="$DEST_DIR/Nanite/ShadowMoments.frag"
if [ -f "$src" ]; then
    out="$DEST_DIR/Nanite/ShadowMoments.frag.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/ShadowMoments.frag"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V "$tmp" -o "$out" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$out"); printf "OK    Nanite/ShadowMoments.frag.spv         (%d bytes)\n" "$sz"
    else echo "FAIL  Nanite/ShadowMoments.frag"; SPV_FAILURES=$((SPV_FAILURES+1)); sed 's/^/    /' "$tmpdir/err"; fi
    rm -rf "$tmpdir"
else echo "MISS  Nanite/ShadowMoments.frag (skipped)"; fi

# Mirror planar reflection — vertex-pulling forward-lit raster into the
# mirror's 1024² RT. Mirrors EngineTest/shaders/MirrorReflection.metal
# (entries mirror_reflection_vs/fs).
if [ -f "$DEST_DIR/Nanite/MirrorReflection.vert" ] && [ -f "$DEST_DIR/Nanite/MirrorReflection.frag" ]; then
    for stage in vert frag; do
        tmpdir="$(mktemp -d)"
        inline_includes "$DEST_DIR/Nanite/MirrorReflection.$stage" > "$tmpdir/mr.$stage"
        if glslangValidator --quiet -V "$tmpdir/mr.$stage" -o "$DEST_DIR/Nanite/MirrorReflection.$stage.spv" 2>"$tmpdir/err"; then
            sz=$(wc -c < "$DEST_DIR/Nanite/MirrorReflection.$stage.spv")
            printf "OK    Nanite/MirrorReflection.%s.spv        (%d bytes)\n" "$stage" "$sz"
        else echo "FAIL  Nanite/MirrorReflection.$stage"; SPV_FAILURES=$((SPV_FAILURES+1)); sed 's/^/    /' "$tmpdir/err"; fi
        rm -rf "$tmpdir"
    done
else echo "MISS  Nanite/MirrorReflection.vert/.frag (skipped)"; fi

# Mirror composite — draws the mirror quad, samples the reflection RT
# (SrcAlpha blend over HDR). Mirrors Metal/shaders/MirrorComposite.metal.
if [ -f "$DEST_DIR/PostProcess/MirrorComposite.vert" ] && [ -f "$DEST_DIR/PostProcess/MirrorComposite.frag" ]; then
    for stage in vert frag; do
        tmpdir="$(mktemp -d)"
        inline_includes "$DEST_DIR/PostProcess/MirrorComposite.$stage" > "$tmpdir/mc.$stage"
        if glslangValidator --quiet -V "$tmpdir/mc.$stage" -o "$DEST_DIR/PostProcess/MirrorComposite.$stage.spv" 2>"$tmpdir/err"; then
            sz=$(wc -c < "$DEST_DIR/PostProcess/MirrorComposite.$stage.spv")
            printf "OK    PostProcess/MirrorComposite.%s.spv   (%d bytes)\n" "$stage" "$sz"
        else echo "FAIL  PostProcess/MirrorComposite.$stage"; SPV_FAILURES=$((SPV_FAILURES+1)); sed 's/^/    /' "$tmpdir/err"; fi
        rm -rf "$tmpdir"
    done
else echo "MISS  PostProcess/MirrorComposite.vert/.frag (skipped)"; fi

# ============================================================================
# Lumen WGSL (naga) — Phase 2 DDGI shaders from Dawn/shaders/Lumen/.
# DDGI uses WGSL "Mode 11 canonical" path (self-circulating irradiance_history +
# gbuffer_albedo, not Metal's SurfaceCache-sampling). Decision D3-A in
# Docs/2026-08-09-vulkan-lumen-gi-port-design.md.
# Output to Vulkan/shaders/Lumen/<name>.spv (no .comp infix — WGSL single entry).
# ============================================================================
echo
echo "==> Lumen WGSL (naga) ===="
mkdir -p "$DEST_DIR/Lumen"

LUMEN_WGSL_SHADERS=(
    DDGITraceRays                # ray tracing via GlobalSDF + irradiance self-circulation
    DDGIUpdateIrradiance         # EMA blend ray results into probe SH irradiance
    DDGIUpdateDepth              # update octahedral probe depth (mean+variance)
    DDGIGIGather                 # DDGI probe irradiance -> half-res screen GI texture
)

for s in "${LUMEN_WGSL_SHADERS[@]}"; do
    src="$ENGINE_DAWN_DIR/Lumen/$s.wgsl"
    if [ ! -f "$src" ]; then
        printf "MISS  Lumen/%s.wgsl (skipped)\n" "$s"
        continue
    fi
    tmpdir="$(mktemp -d)"
    tmp="$tmpdir/$s.wgsl"
    inline_includes "$src" > "$tmp"
    if naga "$tmp" "$DEST_DIR/Lumen/$s.spv" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$DEST_DIR/Lumen/$s.spv")
        printf "OK    Lumen/%-26s (%d bytes)\n" "$s.spv" "$sz"
    else
        printf "FAIL  Lumen/%s.wgsl\n" "$s"; SPV_FAILURES=$((SPV_FAILURES+1))
        sed 's/^/    /' "$tmpdir/err"
    fi
    rm -rf "$tmpdir"
done

# ============================================================================
# Lumen hand-written GLSL (Phase 1+ of Vulkan Lumen/GI port).
# SSAO/SSGI/GIGather/Fusion are hand-written GLSL ports of Metal .metal shaders
# (decisions D2-A / D7 in Docs/2026-08-09-vulkan-lumen-gi-port-design.md —
# hand-written GLSL replicating Metal algorithms for visual parity, rather than
# reusing the divergent Dawn WGSL hemisphere-sampling variants).
# DDGI uses the existing Dawn WGSL (compiled via LUMEN_WGSL_SHADERS above, to be
# added in Phase 2). This block only compiles the hand-written GLSL .comp files.
#
# Each entry: "<Subdir>/<Name> <entry_point>"
#   - source:   $DEST_DIR/<Subdir>/<Name>.comp
#   - output:   $DEST_DIR/<Subdir>/<Name>.comp.spv
#   - compile:  inline_includes | glslangValidator -V --source-entrypoint main -e <entry>
# ============================================================================
echo
echo "==> Lumen hand-written GLSL ===="
mkdir -p "$DEST_DIR/Lumen"

# Parallel arrays (Bash 3.2 on macOS lacks associative arrays).
# Compute shaders use .comp → .comp.spv; fragment shaders use .frag → .frag.spv.
LUMEN_GLSL_NAMES=( "Lumen/SSAOTrace" "Lumen/SSAOFilter" "Lumen/DDGIGIGather" "Lumen/FusionIndirect" "Lumen/FusionComposite" "Lumen/DDGITraceRays" "Lumen/DDGIUpdateIrradiance" "Lumen/DDGIUpdateDepth" "Lumen/SSGITrace" "Lumen/SSGITemporal" "Lumen/SSGIFilter" "Lumen/SSGIHalfResDenoise" "Lumen/SSRTrace" "Lumen/SSRTemporal" "Lumen/SSRComposite" "Lumen/TAA" "Lumen/SurfaceCacheDilate" "Lumen/SurfaceCacheLightCull" "Lumen/SurfaceCacheLightEval" "Lumen/SurfaceCacheShadow" "Lumen/SurfaceCacheIndirectTrace" "Lumen/SurfaceCacheIndirectResolve" "Lumen/SurfaceCacheIndirectReconstruct" "Lumen/SurfaceCacheAtlasInit" "Lumen/ScreenProbePlace" "Lumen/ScreenProbeTraceRays" "Lumen/ScreenProbeAverage" "Lumen/ScreenProbeTemporal" "Lumen/ScreenProbeSpatialFilter" "Lumen/ScreenProbeGather" "Lumen/ScreenProbeDenoise" "Lumen/DDGICardRadianceAvg" "Lumen/DDGIProbeIrradianceFromCards" "Lumen/SurfaceCacheCapture" "Lumen/DDGITraceSDF" "Lumen/DDGITraceFinalize" "Lumen/ScreenProbeTraceHZB" "Lumen/ScreenProbeTraceSDF" "Lumen/ScreenProbeTraceFinalize" "Lumen/ScreenProbeCompact" "Lumen/ScreenProbeLightVar" "Volume/FroxelDensityInject" "Volume/FroxelLightIntegrate" "Volume/FroxelResolve" "Volume/FroxelReproject" "Lumen/EyeAdaptation" "Lumen/SurfaceCacheCardFill" "Lumen/SurfaceCacheStaticComposite" "Lumen/SurfaceCachePageClear" "Lumen/WRCTraceSDF" "Lumen/WRCTraceFinalize" "Lumen/WRCUpdateRadiance" "Lumen/WRCPrefilterIrradiance" "Lumen/WRCCardInject" "Lumen/ReflSpecularTrace" )
LUMEN_GLSL_ENTRIES=( "ssao_trace" "ssao_filter" "ddgi_gi_gather" "fusion_indirect" "fusion_composite" "ddgi_trace_rays" "ddgi_update_irradiance" "ddgi_update_depth" "ssgi_trace" "ssgi_temporal" "ssgi_filter" "ssgi_halfres_denoise" "ssr_trace" "ssr_temporal" "ssr_composite" "taa_main" "surface_cache_dilate" "surface_cache_light_cull" "surface_cache_light_eval" "surface_cache_shadow" "surface_cache_indirect_trace" "surface_cache_indirect_resolve" "surface_cache_indirect_reconstruct" "surface_cache_atlas_init" "screen_probe_place" "screen_probe_trace_rays" "screen_probe_average" "screen_probe_temporal" "screen_probe_spatial_filter" "screen_probe_gather" "screen_probe_denoise" "ddgi_card_radiance_avg" "ddgi_probe_irradiance_from_cards" "surface_cache_capture" "ddgi_trace_sdf" "ddgi_trace_finalize" "screen_probe_trace_hzb" "screen_probe_trace_sdf" "screen_probe_trace_finalize" "screen_probe_compact" "screen_probe_light_var" "froxel_density_inject" "froxel_light_integrate" "froxel_resolve" "froxel_reproject" "eye_adaptation" "surface_cache_card_fill" "surface_cache_static_composite" "surface_cache_page_clear" "wrc_trace_sdf" "wrc_trace_finalize" "wrc_update_radiance" "wrc_prefilter_irradiance" "wrc_card_inject" "refl_specular_trace" )
LUMEN_GLSL_STAGES=("comp" "comp" "comp" "frag" "frag" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp" "comp")
# Keep the parallel name/entry/stage arrays in lockstep. SurfaceCacheShadow
# and FroxelReproject are ordinary entries in the base arrays above.
LUMEN_GLSL_NAMES+=( "Lumen/WorldBounceReconstruct" )
LUMEN_GLSL_ENTRIES+=( "main" )
LUMEN_GLSL_STAGES+=( "comp" )
LUMEN_GLSL_NAMES+=( "Lumen/WorldBounceReference" )
LUMEN_GLSL_ENTRIES+=( "main" )
LUMEN_GLSL_STAGES+=( "comp" )
LUMEN_GLSL_NAMES+=( "Lumen/SCSurfaceLookupTest" )
LUMEN_GLSL_ENTRIES+=( "sc_surface_lookup_test" )
LUMEN_GLSL_STAGES+=( "comp" )
LUMEN_GLSL_NAMES+=( "Lumen/SCGeometryFirstHitTest" )
LUMEN_GLSL_ENTRIES+=( "main" )
LUMEN_GLSL_STAGES+=( "comp" )
LUMEN_GLSL_NAMES+=( "Lumen/SCBoundaryIndexTest" )
LUMEN_GLSL_ENTRIES+=( "main" )
LUMEN_GLSL_STAGES+=( "comp" )
LUMEN_GLSL_NAMES+=( "Lumen/SCGeometrySupportProof" )
LUMEN_GLSL_ENTRIES+=( "main" )
LUMEN_GLSL_STAGES+=( "comp" )
LUMEN_GLSL_NAMES+=( "Lumen/SCMaterialSampleProof" )
LUMEN_GLSL_ENTRIES+=( "main" )
LUMEN_GLSL_STAGES+=( "comp" )
# Independent default-ray oracle; no production TraceSDF variant.
LUMEN_GLSL_NAMES+=( "Lumen/DDGIDefaultFirstOracle" )
LUMEN_GLSL_ENTRIES+=( "ddgi_default_first_oracle" )
LUMEN_GLSL_STAGES+=( "comp" )
# Private first-hit raster companion.  The production GPUDrivenDraw module is
# loaded separately by the integration proof; this fragment only writes the
# six RGBA32F witness attachments.
LUMEN_GLSL_NAMES+=( "Lumen/DDGIFirstPrimaryRasterWitness" )
LUMEN_GLSL_ENTRIES+=( "main" )
LUMEN_GLSL_STAGES+=( "frag" )
# Lightmap 旁路（2026-10-19 计划）：独立 Lightmap/ 目录，不与 Lumen shader
# 混排。composite 自定义 entry；UV pre-pass 是 vert+frag 对（GLSL_NAMES
# 循环按对编译，entry main）。
LUMEN_GLSL_NAMES+=( "Lightmap/LightmapComposite" )
LUMEN_GLSL_ENTRIES+=( "lightmap_composite" )
LUMEN_GLSL_STAGES+=( "frag" )

for i in "${!LUMEN_GLSL_NAMES[@]}"; do
    pair="${LUMEN_GLSL_NAMES[$i]}"
    entry="${LUMEN_GLSL_ENTRIES[$i]}"
    stage="${LUMEN_GLSL_STAGES[$i]}"
    src_dir="$(dirname "$pair")"
    src_name="$(basename "$pair")"
    src="$DEST_DIR/$src_dir/$src_name.$stage"
    if [ ! -f "$src" ]; then
        printf "MISS  %s/%s.%s (skipped)\n" "$src_dir" "$src_name" "$stage"
        continue
    fi
    out="$DEST_DIR/$src_dir/$src_name.$stage.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/$src_name.$stage"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e "$entry" "$tmp" -o "$out" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$out")
        printf "OK    %s/%-26s (%d bytes)\n" "$src_dir" "$src_name.$stage.spv" "$sz"
    else
        printf "FAIL  %s/%s.%s\n" "$src_dir" "$src_name" "$stage"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

# Legacy Vulkan artifact aliases follow the authoritative GLSL modules, not
# the older WGSL exports. Runtime DDGI loads .comp.spv; retain fresh aliases.
for name in DDGITraceRays DDGIUpdateIrradiance DDGIUpdateDepth DDGIGIGather; do
    cp "$DEST_DIR/Lumen/$name.comp.spv" "$DEST_DIR/Lumen/$name.spv"
done

# Runtime-selectable diagnostic/quality variants must be regenerated by the
# same build entry point as their canonical source.  Otherwise an environment
# variable can silently select an older module even when the default is fresh.
src="$DEST_DIR/Lumen/SurfaceCacheIndirectTrace.comp"
out="$DEST_DIR/Lumen/SurfaceCacheIndirectTrace_geometry.comp.spv"
tmpdir="$(mktemp -d)"; tmp="$tmpdir/SurfaceCacheIndirectTrace.comp"
inline_includes "$src" > "$tmp"
if glslangValidator --quiet -V --source-entrypoint main -e surface_cache_indirect_trace \
        -DSC_GEOMETRY_FIRST=1 "$tmp" -o "$out" 2>"$tmpdir/err" && spirv-val "$out" 2>>"$tmpdir/err"; then
    printf "OK    Lumen/SurfaceCacheIndirectTrace_geometry.comp.spv\n"
else
    printf "FAIL  Lumen/SurfaceCacheIndirectTrace_geometry.comp.spv\n"
    sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
fi
for variant in wg fast fast_ind fast_wg; do
    defines="-DPRIMAL_SC_WG_STRIDE=1"
    [ "$variant" = fast ] && defines="-DPRIMAL_SC_FAST_RESOLVE=1"
    [ "$variant" = fast_ind ] && defines="-DPRIMAL_SC_FAST_RESOLVE=1 -DSC_ACTIVE_TILE_INDIRECT=1"
    [ "$variant" = fast_wg ] && defines="-DPRIMAL_SC_FAST_RESOLVE=1 -DPRIMAL_SC_WG_STRIDE=1"
    out="$DEST_DIR/Lumen/SurfaceCacheIndirectTrace_${variant}.comp.spv"
    if glslangValidator --quiet -V --source-entrypoint main -e surface_cache_indirect_trace \
            $defines "$tmp" -o "$out" 2>"$tmpdir/err" && spirv-val "$out" 2>>"$tmpdir/err"; then
        printf "OK    Lumen/SurfaceCacheIndirectTrace_%s.comp.spv\n" "$variant"
    else
        printf "FAIL  Lumen/SurfaceCacheIndirectTrace_%s.comp.spv\n" "$variant"
        sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
    fi
done
rm -rf "$tmpdir"

src="$DEST_DIR/Lumen/SurfaceCacheIndirectReconstruct.comp"
tmpdir="$(mktemp -d)"; tmp="$tmpdir/SurfaceCacheIndirectReconstruct.comp"
inline_includes "$src" > "$tmp"
for variant in fast fast_ind; do
    defines="-DPRIMAL_SC_FAST_RESOLVE=1"
    [ "$variant" = fast_ind ] && defines="-DPRIMAL_SC_FAST_RESOLVE=1 -DSC_ACTIVE_TILE_INDIRECT=1"
    out="$DEST_DIR/Lumen/SurfaceCacheIndirectReconstruct_${variant}.comp.spv"
    if glslangValidator --quiet -V --source-entrypoint main -e surface_cache_indirect_reconstruct \
            $defines "$tmp" -o "$out" 2>"$tmpdir/err" && spirv-val "$out" 2>>"$tmpdir/err"; then
        printf "OK    Lumen/SurfaceCacheIndirectReconstruct_%s.comp.spv\n" "$variant"
    else
        printf "FAIL  Lumen/SurfaceCacheIndirectReconstruct_%s.comp.spv\n" "$variant"
        sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
    fi
done
rm -rf "$tmpdir"

src="$DEST_DIR/Lumen/SurfaceCacheActiveTileCompact.comp"
tmpdir="$(mktemp -d)"; tmp="$tmpdir/SurfaceCacheActiveTileCompact.comp"
inline_includes "$src" > "$tmp"
for spec in \
    "SurfaceCacheActiveTileReset:surface_cache_active_tile_reset:-DSC_COMPACT_RESET=1" \
    "SurfaceCacheActiveTileCompact:surface_cache_active_tile_compact:-DSC_COMPACT_MAIN=1" \
    "SurfaceCacheActiveTileArgs:surface_cache_active_tile_args:-DSC_COMPACT_ARGS=1" \
    "SurfaceCacheIndirectCarry:surface_cache_indirect_carry:-DSC_INDIRECT_CARRY=1"; do
    out_name="${spec%%:*}"
    rest="${spec#*:}"
    entry="${rest%%:*}"
    def="${rest#*:}"
    out="$DEST_DIR/Lumen/${out_name}.comp.spv"
    if glslangValidator --quiet -V --source-entrypoint main -e "$entry" \
            $def "$tmp" -o "$out" 2>"$tmpdir/err" && spirv-val "$out" 2>>"$tmpdir/err"; then
        printf "OK    Lumen/%s.comp.spv\n" "$out_name"
    else
        printf "FAIL  Lumen/%s.comp.spv\n" "$out_name"
        sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
    fi
done
rm -rf "$tmpdir"

for spec in \
    "SSAOTrace:ssao_trace" \
    "SSAOFilter:ssao_filter"; do
    ssao_name="${spec%%:*}"
    ssao_entry="${spec#*:}"
    src="$DEST_DIR/Lumen/${ssao_name}.comp"
    out="$DEST_DIR/Lumen/${ssao_name}_fast.comp.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/${ssao_name}.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e "$ssao_entry" \
            -DPRIMAL_SSAO_FAST=1 "$tmp" -o "$out" 2>"$tmpdir/err" && spirv-val "$out" 2>>"$tmpdir/err"; then
        printf "OK    Lumen/%s_fast.comp.spv\n" "$ssao_name"
    else
        printf "FAIL  Lumen/%s_fast.comp.spv\n" "$ssao_name"
        sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

src="$DEST_DIR/Lumen/TAA.comp"
out="$DEST_DIR/Lumen/TAA_fast.comp.spv"
tmpdir="$(mktemp -d)"; tmp="$tmpdir/TAA.comp"
inline_includes "$src" > "$tmp"
if glslangValidator --quiet -V --source-entrypoint main -e taa_main \
        -DPRIMAL_TAA_FAST=1 "$tmp" -o "$out" 2>"$tmpdir/err" && spirv-val "$out" 2>>"$tmpdir/err"; then
    printf "OK    Lumen/TAA_fast.comp.spv\n"
else
    printf "FAIL  Lumen/TAA_fast.comp.spv\n"
    sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
fi
rm -rf "$tmpdir"

for spec in \
    "ScreenProbeSpatialEdges:screen_probe_spatial_edges:PRIMAL_SPGI_SPATIAL_EDGES" \
    "ScreenProbeSpatialApply:screen_probe_spatial_apply:PRIMAL_SPGI_SPATIAL_APPLY"; do
    sp_name="${spec%%:*}"
    rest="${spec#*:}"
    sp_entry="${rest%%:*}"
    sp_def="${rest#*:}"
    src="$DEST_DIR/Lumen/ScreenProbeSpatialFilter.comp"
    out="$DEST_DIR/Lumen/${sp_name}_fast.comp.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/${sp_name}.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e "$sp_entry" \
            -DPRIMAL_SPGI_FAST=1 "-D${sp_def}=1" "$tmp" -o "$out" 2>"$tmpdir/err" && spirv-val "$out" 2>>"$tmpdir/err"; then
        printf "OK    Lumen/%s_fast.comp.spv\n" "$sp_name"
    else
        printf "FAIL  Lumen/%s_fast.comp.spv\n" "$sp_name"
        sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

src="$DEST_DIR/Lumen/WRCTraceFinalize.comp"
out="$DEST_DIR/Lumen/WRCTraceFinalize_fast.comp.spv"
tmpdir="$(mktemp -d)"; tmp="$tmpdir/WRCTraceFinalize.comp"
inline_includes "$src" > "$tmp"
if glslangValidator --quiet -V --source-entrypoint main -e wrc_trace_finalize \
        -DPRIMAL_WRC_FAST=1 "$tmp" -o "$out" 2>"$tmpdir/err" && spirv-val "$out" 2>>"$tmpdir/err"; then
    printf "OK    Lumen/WRCTraceFinalize_fast.comp.spv\n"
else
    printf "FAIL  Lumen/WRCTraceFinalize_fast.comp.spv\n"
    sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
fi
rm -rf "$tmpdir"

for spec in \
    "ScreenProbeTraceHZB:screen_probe_trace_hzb" \
    "ScreenProbeSpatialFilter:screen_probe_spatial_filter" \
    "ScreenProbeDenoise:screen_probe_denoise" \
    "ScreenProbeGather:screen_probe_gather" \
    "ScreenProbeTraceFinalize:screen_probe_trace_finalize"; do
    sp_name="${spec%%:*}"
    sp_entry="${spec#*:}"
    src="$DEST_DIR/Lumen/${sp_name}.comp"
    out="$DEST_DIR/Lumen/${sp_name}_fast.comp.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/${sp_name}.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e "$sp_entry" \
            -DPRIMAL_SPGI_FAST=1 "$tmp" -o "$out" 2>"$tmpdir/err" && spirv-val "$out" 2>>"$tmpdir/err"; then
        printf "OK    Lumen/%s_fast.comp.spv\n" "$sp_name"
    else
        printf "FAIL  Lumen/%s_fast.comp.spv\n" "$sp_name"
        sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

src="$DEST_DIR/Lumen/SurfaceCacheIndirectResolve.comp"
tmpdir="$(mktemp -d)"; tmp="$tmpdir/SurfaceCacheIndirectResolve.comp"
inline_includes "$src" > "$tmp"
# The P1 tile observer uses the ordinary resolve and its existing 18 bindings.
for variant in geometry p1 fast fast_rp fast_rp_ind wg fast_wg; do
    defines="-DSC_GEOMETRY_FIRST=1"
    [ "$variant" = p1 ] && defines="-DPRIMAL_P1_TILE_EMA=1"
    [ "$variant" = fast ] && defines="-DPRIMAL_SC_FAST_RESOLVE=1"
    [ "$variant" = fast_rp ] && defines="-DPRIMAL_SC_FAST_RESOLVE=1 -DSC_RAY_PARALLEL_RESOLVE=1"
    [ "$variant" = fast_rp_ind ] && defines="-DPRIMAL_SC_FAST_RESOLVE=1 -DSC_RAY_PARALLEL_RESOLVE=1 -DSC_ACTIVE_TILE_INDIRECT=1"
    [ "$variant" = wg ] && defines="-DPRIMAL_SC_WG_STRIDE=1"
    [ "$variant" = fast_wg ] && defines="-DPRIMAL_SC_FAST_RESOLVE=1 -DPRIMAL_SC_WG_STRIDE=1"
    out="$DEST_DIR/Lumen/SurfaceCacheIndirectResolve_${variant}.comp.spv"
    if glslangValidator --quiet -V --source-entrypoint main -e surface_cache_indirect_resolve \
            $defines "$tmp" -o "$out" 2>"$tmpdir/err" && spirv-val "$out" 2>>"$tmpdir/err"; then
        printf "OK    Lumen/SurfaceCacheIndirectResolve_%s.comp.spv\n" "$variant"
    else
        printf "FAIL  Lumen/SurfaceCacheIndirectResolve_%s.comp.spv\n" "$variant"
        sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
    fi
done
rm -rf "$tmpdir"

src="$DEST_DIR/Lumen/SurfaceCacheShadow.comp"
out="$DEST_DIR/Lumen/SurfaceCacheShadow_validzero.comp.spv"
tmpdir="$(mktemp -d)"; tmp="$tmpdir/SurfaceCacheShadow.comp"
inline_includes "$src" > "$tmp"
if glslangValidator --quiet -V --source-entrypoint main -e surface_cache_shadow \
        -DSC_SHADOW_VALID_ZERO=1 "$tmp" -o "$out" 2>"$tmpdir/err" &&
        spirv-val "$out" 2>>"$tmpdir/err"; then
    printf "OK    Lumen/SurfaceCacheShadow_validzero.comp.spv\n"
else
    printf "FAIL  Lumen/SurfaceCacheShadow_validzero.comp.spv\n"
    sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
fi
rm -rf "$tmpdir"

for v in "SurfaceCacheLightEval_world_atlas:PRIMAL_WORLD_SHADOW_ATLAS" \
         "SurfaceCacheLightEval_world:PRIMAL_WORLD_LIGHTS" \
         "SurfaceCacheLightEval_pi:" \
         "SurfaceCacheLightEval_r2:PRIMAL_SC_GATHER_R2" \
         "SurfaceCacheLightEval_pi_r2:PRIMAL_SC_GATHER_R2"; do
    out_name="${v%%:*}"; define="${v#*:}"
    src="$DEST_DIR/Lumen/SurfaceCacheLightEval.comp"
    out="$DEST_DIR/Lumen/$out_name.comp.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/SurfaceCacheLightEval.comp"
    inline_includes "$src" > "$tmp"
    args=(--quiet -V --source-entrypoint main -e surface_cache_light_eval)
    [ -n "$define" ] && args+=("-D$define")
    if glslangValidator "${args[@]}" "$tmp" -o "$out" 2>"$tmpdir/err"; then
        printf "OK    Lumen/%s.comp.spv\n" "$out_name"
    else
        printf "FAIL  Lumen/%s.comp.spv\n" "$out_name"
        sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

"$SHADER_PYTHON" "$DEST_DIR/../../../../scripts/build_light_sampling_shaders.py" "$DEST_DIR/Forward" || SPV_FAILURES=$((SPV_FAILURES+1))

for v in "DeferredLighting_world_atlas_screen_audit:PRIMAL_WORLD_SHADOW_ATLAS" \
         "DeferredLighting_world_atlas_screen_fast:PRIMAL_WORLD_SHADOW_ATLAS" \
         "DeferredLighting_world_atlas_screen:PRIMAL_WORLD_SHADOW_ATLAS" \
         "DeferredLighting_world_atlas:PRIMAL_WORLD_SHADOW_ATLAS" \
         "DeferredLighting_world:PRIMAL_WORLD_LIGHTS" \
         "DeferredLighting_specocc:PRIMAL_SPEC_OCC" \
         "DeferredLighting_probeocc:PRIMAL_PROBE_OCC"; do
    out_name="${v%%:*}"; define="${v#*:}"
    extra_flags=()
    if [[ "$out_name" = DeferredLighting_world_atlas_screen* ]]; then
        extra_flags+=("-DPRIMAL_WORLD_SCREEN_CACHE")
    fi
    if [ "$out_name" = "DeferredLighting_world_atlas_screen_fast" ]; then
        extra_flags+=("-DPRIMAL_WORLD_SCREEN_FAST")
    fi
    if [ "$out_name" = "DeferredLighting_world_atlas_screen_audit" ]; then
        extra_flags+=("-DPRIMAL_WORLD_SCREEN_AUDIT")
    fi
    if ! glslangValidator --quiet -V -I"$DEST_DIR" "-D$define" "${extra_flags[@]}" \
            --source-entrypoint main -e main \
            "$DEST_DIR/Forward/DeferredLighting.frag" \
            -o "$DEST_DIR/Forward/$out_name.frag.spv"; then
        printf "FAIL  Forward/%s.frag.spv\n" "$out_name"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
done
if ! glslangValidator --quiet -V -I"$DEST_DIR" \
        --source-entrypoint main -e main \
        "$DEST_DIR/Forward/DeferredLighting_miss.comp" \
        -o "$DEST_DIR/Forward/DeferredLighting_miss.comp.spv"; then
    printf "FAIL  Forward/DeferredLighting_miss.comp.spv\n"
    SPV_FAILURES=$((SPV_FAILURES+1))
fi

# P4 diagnostics use the production light loops, with writes enabled only
# in these variants. The numeric define selects the consumer's WLA1 block.
for variant in world world_atlas; do
    define=PRIMAL_WORLD_LIGHTS
    [ "$variant" = world_atlas ] && define=PRIMAL_WORLD_SHADOW_ATLAS
    glslangValidator --quiet -V -I"$DEST_DIR" "-D$define" -DPRIMAL_P4_LIGHT_AUDIT=0u \
        "$DEST_DIR/Forward/DeferredLighting.frag" -o "$DEST_DIR/Forward/DeferredLighting_${variant}_p4.frag.spv"
    glslangValidator --quiet -V -I"$DEST_DIR/Lumen" "-D$define" -DPRIMAL_P4_LIGHT_AUDIT=1u \
        --source-entrypoint main -e surface_cache_light_eval "$DEST_DIR/Lumen/SurfaceCacheLightEval.comp" \
        -o "$DEST_DIR/Lumen/SurfaceCacheLightEval_${variant}_p4.comp.spv"
done
glslangValidator --quiet -V -DPRIMAL_P4_LIGHT_AUDIT=2u "$DEST_DIR/Lumen/WorldBounceReference.comp" \
    -o "$DEST_DIR/Lumen/WorldBounceReference_p4.comp.spv"

# One-shot true-position SC boundary lighting diagnostic. Reuses production
# shadow/gather functions and never writes the atlas or enables cache hits.
for name in SurfaceCacheShadow SurfaceCacheLightEval; do
    entry=surface_cache_shadow
    [ "$name" = SurfaceCacheLightEval ] && entry=surface_cache_light_eval
    if ! glslangValidator --quiet -V -DSC_BOUNDARY_LIGHT_PROOF=1 -I"$DEST_DIR/Lumen" \
        --source-entrypoint main -e "$entry" "$DEST_DIR/Lumen/$name.comp" \
        -o "$DEST_DIR/Lumen/${name}_boundary.comp.spv" || \
       ! spirv-val "$DEST_DIR/Lumen/${name}_boundary.comp.spv"; then
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
done

for name in SurfaceCacheIndirectTrace SurfaceCacheIndirectResolve; do
    entry=surface_cache_indirect_trace
    [ "$name" = SurfaceCacheIndirectResolve ] && entry=surface_cache_indirect_resolve
    if ! glslangValidator --quiet -V -DSC_BOUNDARY_RADIOSITY_PROOF=1 -DSC_GEOMETRY_FIRST=1 -I"$DEST_DIR/Lumen" \
        --source-entrypoint main -e "$entry" "$DEST_DIR/Lumen/$name.comp" \
        -o "$DEST_DIR/Lumen/${name}_boundary.comp.spv" || \
       ! spirv-val "$DEST_DIR/Lumen/${name}_boundary.comp.spv"; then
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
done

if ! glslangValidator --quiet -V --source-entrypoint main -e main \
        "$DEST_DIR/Debug/ProbeSphereWRC.frag" \
        -o "$DEST_DIR/Debug/ProbeSphereWRC.frag.spv"; then
    echo "FAIL  Debug/ProbeSphereWRC.frag.spv"
    SPV_FAILURES=$((SPV_FAILURES+1))
fi

# T3.5: RadianceCascadeUpdate — 32³ world-space radiance cascade update.
for variant in echo trace fixed ray; do
    proof_define="SC_GPU_PROOF_ECHO"
    if [ "$variant" = trace ]; then proof_define="SC_GPU_PROOF_TRACE"; fi
    if [ "$variant" = fixed ]; then proof_define="SC_GPU_PROOF_FIXED_ARRAYS"; fi
    if [ "$variant" = ray ]; then proof_define="SC_GPU_PROOF_RAY"; fi
    if ! glslangValidator --quiet -V "-D${proof_define}=1" \
            "$DEST_DIR/Lumen/SCGeometrySupportProof.comp" \
            -o "$DEST_DIR/Lumen/SCGeometrySupportProof_${variant}.comp.spv"; then
        printf "FAIL  Lumen/SCGeometrySupportProof_%s.comp.spv\n" "$variant"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
done

src="$DEST_DIR/Lumen/RadianceCascadeUpdate.comp"
if [ -f "$src" ]; then
    out="$DEST_DIR/Lumen/RadianceCascadeUpdate.comp.spv"
    tmpdir="$(mktemp -d)"
    if glslangValidator --quiet -V "$src" -o "$out" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$out")
        printf "OK    Lumen/RadianceCascadeUpdate.comp.spv (%d bytes)\n" "$sz"
    else
        echo "FAIL  Lumen/RadianceCascadeUpdate.comp.spv"
        sed 's/^/    /' "$tmpdir/err"
    fi
    rm -rf "$tmpdir"
fi

# T3.2 (D7): DDGITraceSDFCone — PRIMAL_SDF_CONE variant for cone-mip far stepping.
src="$DEST_DIR/Lumen/DDGITraceSDF.comp"
if [ -f "$src" ]; then
    out="$DEST_DIR/Lumen/DDGITraceSDFCone.comp.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGITraceSDF.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V -DPRIMAL_SDF_CONE --source-entrypoint main -e ddgi_trace_sdf "$tmp" -o "$out" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$out")
        printf "OK    Lumen/DDGITraceSDFCone.comp.spv (%d bytes)\n" "$sz"
    else
        echo "FAIL  Lumen/DDGITraceSDFCone.comp.spv"
        sed 's/^/    /' "$tmpdir/err"
    fi
    rm -rf "$tmpdir"
fi

if ! "$SHADER_PYTHON" "$DEST_DIR/../../../../scripts/build_environment_pair_spv.py"; then
    echo "Error: Environment Visibility pair shader build failed" >&2
    exit 1
fi
if ! "$SHADER_PYTHON" "$DEST_DIR/../../../../scripts/build_environment_trace_workgroup_spv.py"; then
    SPV_FAILURES=$((SPV_FAILURES+1))
fi

# Real-scene environment reflection visibility and qualified full-res resolve.
for variant in trace resolve trace_fast resolve_fast; do
    defines=""
    [ "$variant" = resolve ] && defines="-DENV_VIS_RESOLVE=1"
    [ "$variant" = trace_fast ] && defines="-DPRIMAL_ENV_FAST_BVH=1"
    [ "$variant" = resolve_fast ] && defines="-DENV_VIS_RESOLVE=1 -DPRIMAL_ENV_FAST_BVH=1"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/EnvironmentVisibility.comp"
    inline_includes "$DEST_DIR/Lumen/EnvironmentVisibility.comp" > "$tmp"
    if glslangValidator --quiet -V $defines --source-entrypoint main -e main \
            "$tmp" -o "$DEST_DIR/Lumen/EnvironmentVisibility_${variant}.comp.spv" 2>"$tmpdir/err" &&
            spirv-val "$DEST_DIR/Lumen/EnvironmentVisibility_${variant}.comp.spv" 2>>"$tmpdir/err"; then
        printf "OK    Lumen/EnvironmentVisibility_%s.comp.spv\n" "$variant"
    else
        printf "FAIL  Lumen/EnvironmentVisibility_%s.comp.spv\n" "$variant"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

# Opt-in geometry-primary DDGI. The wrapper expands the canonical source;
# its macro replaces the march without changing the incumbent artifacts.
tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGITraceSDF_measured_geometry.comp"
inline_includes "$DEST_DIR/Lumen/DDGITraceSDF_measured_geometry.comp" > "$tmp"
if glslangValidator --quiet -V -DDDGI_MEASURED_GEOMETRY=1 \
        --source-entrypoint main -e ddgi_trace_sdf "$tmp" \
        -o "$DEST_DIR/Lumen/DDGITraceSDF_measured_geometry.comp.spv" 2>"$tmpdir/err"; then
    printf "OK    Lumen/DDGITraceSDF_measured_geometry.comp.spv\n"
else
    printf "FAIL  Lumen/DDGITraceSDF_measured_geometry.comp.spv\n"
    sed 's/^/    /' "$tmpdir/err"
    SPV_FAILURES=$((SPV_FAILURES+1))
fi
rm -rf "$tmpdir"

# P9A-2 opt-in workgroup-shared relocation, P9B-1 hardware linear SDF filtering, P9C-1 AABB clip, P9.0 trace audit & fast measured BVH variants.
for variant in shared_reloc measured_geometry_shared_reloc measured_geometry_fast_bvh measured_geometry_fast_bvh_shared_reloc hw_linear shared_reloc_hw_linear aabb_clip hw_linear_aabb_clip audit hw_linear_aabb_clip_audit; do
    defines="-DDDGI_SHARED_RELOC=1"
    src_file="$DEST_DIR/Lumen/DDGITraceSDF.comp"
    if [ "$variant" = measured_geometry_shared_reloc ]; then
        defines="-DDDGI_MEASURED_GEOMETRY=1 -DDDGI_SHARED_RELOC=1"
        src_file="$DEST_DIR/Lumen/DDGITraceSDF_measured_geometry.comp"
    elif [ "$variant" = measured_geometry_fast_bvh ]; then
        defines="-DDDGI_MEASURED_GEOMETRY=1 -DPRIMAL_DDGI_FAST_BVH=1"
        src_file="$DEST_DIR/Lumen/DDGITraceSDF_measured_geometry.comp"
    elif [ "$variant" = measured_geometry_fast_bvh_shared_reloc ]; then
        defines="-DDDGI_MEASURED_GEOMETRY=1 -DPRIMAL_DDGI_FAST_BVH=1 -DDDGI_SHARED_RELOC=1"
        src_file="$DEST_DIR/Lumen/DDGITraceSDF_measured_geometry.comp"
    elif [ "$variant" = hw_linear ]; then
        defines="-DPRIMAL_SDF_HW_LINEAR=1"
    elif [ "$variant" = shared_reloc_hw_linear ]; then
        defines="-DDDGI_SHARED_RELOC=1 -DPRIMAL_SDF_HW_LINEAR=1"
    elif [ "$variant" = aabb_clip ]; then
        defines="-DPRIMAL_SDF_AABB_CLIP=1"
    elif [ "$variant" = hw_linear_aabb_clip ]; then
        defines="-DPRIMAL_SDF_HW_LINEAR=1 -DPRIMAL_SDF_AABB_CLIP=1"
    elif [ "$variant" = audit ]; then
        defines="-DPRIMAL_SDF_AABB_CLIP=1 -DPRIMAL_SDF_TRACE_AUDIT=1"
    elif [ "$variant" = hw_linear_aabb_clip_audit ]; then
        defines="-DPRIMAL_SDF_HW_LINEAR=1 -DPRIMAL_SDF_AABB_CLIP=1 -DPRIMAL_SDF_TRACE_AUDIT=1"
    fi
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGITraceSDF_${variant}.comp"
    inline_includes "$src_file" > "$tmp"
    if glslangValidator --quiet -V $defines \
            --source-entrypoint main -e ddgi_trace_sdf "$tmp" \
            -o "$DEST_DIR/Lumen/DDGITraceSDF_${variant}.comp.spv" 2>"$tmpdir/err"; then
        printf "OK    Lumen/DDGITraceSDF_%s.comp.spv\n" "$variant"
    else
        printf "FAIL  Lumen/DDGITraceSDF_%s.comp.spv\n" "$variant"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

for pair in "ScreenProbeTraceSDF:screen_probe_trace_sdf" "WRCTraceSDF:wrc_trace_sdf" "ReflSpecularTrace:refl_specular_trace"; do
    base="${pair%%:*}"
    entry="${pair##*:}"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/${base}_hw_linear.comp"
    inline_includes "$DEST_DIR/Lumen/${base}.comp" > "$tmp"
    if glslangValidator --quiet -V -DPRIMAL_SDF_HW_LINEAR=1 \
            --source-entrypoint main -e "$entry" "$tmp" \
            -o "$DEST_DIR/Lumen/${base}_hw_linear.comp.spv" 2>"$tmpdir/err"; then
        printf "OK    Lumen/%s_hw_linear.comp.spv\n" "$base"
    else
        printf "FAIL  Lumen/%s_hw_linear.comp.spv\n" "$base"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

# P9B-1 offline SDF visualization hardware linear variant
tmpdir="$(mktemp -d)"; tmp="$tmpdir/OfflineSDFViz_hw_linear.comp"
inline_includes "$DEST_DIR/Debug/OfflineSDFViz.comp" > "$tmp"
if glslangValidator --quiet -V -DPRIMAL_SDF_HW_LINEAR=1 \
        --source-entrypoint main -e main "$tmp" \
        -o "$DEST_DIR/Debug/OfflineSDFViz_hw_linear.comp.spv" 2>"$tmpdir/err"; then
    printf "OK    Debug/OfflineSDFViz_hw_linear.comp.spv\n"
else
    printf "FAIL  Debug/OfflineSDFViz_hw_linear.comp.spv\n"
    sed 's/^/    /' "$tmpdir/err"
    SPV_FAILURES=$((SPV_FAILURES+1))
fi
rm -rf "$tmpdir"

for variant in aabb_clip hw_linear_aabb_clip audit hw_linear_aabb_clip_audit; do
    defines="-DPRIMAL_SDF_AABB_CLIP=1"
    if [ "$variant" = hw_linear_aabb_clip ]; then
        defines="-DPRIMAL_SDF_HW_LINEAR=1 -DPRIMAL_SDF_AABB_CLIP=1"
    elif [ "$variant" = audit ]; then
        defines="-DPRIMAL_SDF_AABB_CLIP=1 -DPRIMAL_SDF_TRACE_AUDIT=1"
    elif [ "$variant" = hw_linear_aabb_clip_audit ]; then
        defines="-DPRIMAL_SDF_HW_LINEAR=1 -DPRIMAL_SDF_AABB_CLIP=1 -DPRIMAL_SDF_TRACE_AUDIT=1"
    fi
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/WRCTraceSDF_${variant}.comp"
    inline_includes "$DEST_DIR/Lumen/WRCTraceSDF.comp" > "$tmp"
    if glslangValidator --quiet -V $defines \
            --source-entrypoint main -e wrc_trace_sdf "$tmp" \
            -o "$DEST_DIR/Lumen/WRCTraceSDF_${variant}.comp.spv" 2>"$tmpdir/err"; then
        printf "OK    Lumen/WRCTraceSDF_%s.comp.spv\n" "$variant"
    else
        printf "FAIL  Lumen/WRCTraceSDF_%s.comp.spv\n" "$variant"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

for variant in audit hw_linear_audit; do
    defines="-DPRIMAL_SDF_TRACE_AUDIT=1"
    if [ "$variant" = hw_linear_audit ]; then
        defines="-DPRIMAL_SDF_HW_LINEAR=1 -DPRIMAL_SDF_TRACE_AUDIT=1"
    fi
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/ScreenProbeTraceSDF_${variant}.comp"
    inline_includes "$DEST_DIR/Lumen/ScreenProbeTraceSDF.comp" > "$tmp"
    if glslangValidator --quiet -V $defines \
            --source-entrypoint main -e screen_probe_trace_sdf "$tmp" \
            -o "$DEST_DIR/Lumen/ScreenProbeTraceSDF_${variant}.comp.spv" 2>"$tmpdir/err"; then
        printf "OK    Lumen/ScreenProbeTraceSDF_%s.comp.spv\n" "$variant"
    else
        printf "FAIL  Lumen/ScreenProbeTraceSDF_%s.comp.spv\n" "$variant"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

# Paired geometry-qualified Finalize modules. Both use the independent trace
# owner/status contract; preserve normal and path-debug production controls.
for variant in measured_geometry measured_geometry_pathdbg; do
    defines="-DDDGI_MEASURED_GEOMETRY=1"
    if [ "$variant" = measured_geometry_pathdbg ]; then
        defines="$defines -DDDGI_PATH_DEBUG"
    fi
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGITraceFinalize.comp"
    inline_includes "$DEST_DIR/Lumen/DDGITraceFinalize.comp" > "$tmp"
    if glslangValidator --quiet -V $defines --source-entrypoint main -e ddgi_trace_finalize \
            "$tmp" -o "$DEST_DIR/Lumen/DDGITraceFinalize_${variant}.comp.spv" 2>"$tmpdir/err"; then
        printf "OK    Lumen/DDGITraceFinalize_%s.comp.spv\n" "$variant"
    else
        printf "FAIL  Lumen/DDGITraceFinalize_%s.comp.spv\n" "$variant"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

# Shared probe sampler changes must also reach both first-surface variants.
# Their descriptor/entry contracts match their existing runtime loads.
for variant in firstsurface firstnative; do
    defines="-DDDGI_FIRST_SURFACE=1 -DDDGI_FIRST_SURFACE_VARIANT=1"
    if [ "$variant" = firstnative ]; then
        defines="$defines -DDDGI_FIRST_NATIVE_NORMAL_VARIANT=1"
    fi
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGITraceSDF.comp"
    inline_includes "$DEST_DIR/Lumen/DDGITraceSDF.comp" > "$tmp"
    if glslangValidator --quiet -V $defines --source-entrypoint main -e ddgi_trace_sdf \
            "$tmp" -o "$DEST_DIR/Lumen/DDGITraceSDF_${variant}.comp.spv" 2>"$tmpdir/err"; then
        printf "OK    Lumen/DDGITraceSDF_%s.comp.spv\n" "$variant"
    else
        printf "FAIL  Lumen/DDGITraceSDF_%s.comp.spv\n" "$variant"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

# Bounded opt-in DDGI_FIRST_ZERO_CROSS TraceSDF variant. It shares the
# first-surface BVH/audit descriptor contract, but only permits a certified
# first-triangle distance to replace an incumbent signed zero crossing.
# Keep this recipe separate so the incumbent DDGITraceSDF and the existing
# FIRST_SURFACE/FIRST_NATIVE_NORMAL variants remain byte-stable when the
# candidate is not requested.
src="$DEST_DIR/Lumen/DDGITraceSDF.comp"
if [ -f "$src" ]; then
    out="$DEST_DIR/Lumen/DDGITraceSDF_first_zero_cross.comp.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGITraceSDF.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V \
            -DDDGI_FIRST_SURFACE=1 \
            -DDDGI_FIRST_SURFACE_VARIANT=1 \
            -DDDGI_FIRST_ZERO_CROSS_VARIANT=1 \
            --source-entrypoint main -e ddgi_trace_sdf "$tmp" -o "$out" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$out")
        printf "OK    Lumen/DDGITraceSDF_first_zero_cross.comp.spv (%d bytes)\n" "$sz"
    else
        echo "FAIL  Lumen/DDGITraceSDF_first_zero_cross.comp.spv"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
fi

# T3.2 + P9B-2: GlobalSDF voxelization (R32F + R16F) and min-mipmap (R32F + R16F)
# with dirty-region support, all compiled from Nanite/GlobalSDFVoxelizationGLSL.comp.
src="$DEST_DIR/Nanite/GlobalSDFVoxelizationGLSL.comp"
if [ -f "$src" ]; then
    for spec in \
        "GlobalSDFVoxelization_r32f.spv:voxelize_sdf:" \
        "GlobalSDFVoxelization_r16f.spv:voxelize_sdf:-DSDF_FORMAT_R16F=1" \
        "GlobalSDFMipmap.spv:global_sdf_mipmap:-DSDF_MIPMAP_ENTRY=1" \
        "GlobalSDFMipmap_r16f.spv:global_sdf_mipmap:-DSDF_MIPMAP_ENTRY=1 -DSDF_FORMAT_R16F=1"; do
        out_name="${spec%%:*}"
        rest="${spec#*:}"
        entry_name="${rest%%:*}"
        defs="${rest#*:}"
        out="$DEST_DIR/Nanite/${out_name}"
        tmpdir="$(mktemp -d)"; tmp="$tmpdir/GlobalSDFVoxelizationGLSL.comp"
        inline_includes "$src" > "$tmp"
        # shellcheck disable=SC2086
        if glslangValidator --quiet -V $defs --source-entrypoint main -e "$entry_name" "$tmp" -o "$out" 2>"$tmpdir/err"; then
            sz=$(wc -c < "$out")
            printf "OK    Nanite/%-34s (%d bytes)\n" "$out_name" "$sz"
        else
            echo "FAIL  Nanite/${out_name}"
            sed 's/^/    /' "$tmpdir/err"
            SPV_FAILURES=$((SPV_FAILURES+1))
        fi
        rm -rf "$tmpdir"
    done
fi

# [SC per-mesh 计划 P2] SurfaceCacheCardFill_writer 审计变体（同一源
# + SC_CAPTURE_SOURCE_AUDIT_VARIANT define）。此前是手工编译孤儿——每次
# SurfaceCacheCardFill.comp / SurfaceCacheData.glsl 更新都会让 freshness
# 门禁永久 STALE。随主构建再生成。
{
    src="$DEST_DIR/Lumen/SurfaceCacheCardFill.comp"
    out="$DEST_DIR/Lumen/SurfaceCacheCardFill_writer.comp.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/SurfaceCacheCardFill.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e surface_cache_card_fill \
            -DSC_CAPTURE_SOURCE_AUDIT_VARIANT=1 "$tmp" -o "$out" 2>"$tmpdir/err"; then
        printf "OK    Lumen/SurfaceCacheCardFill_writer.comp.spv\n"
    else
        printf "FAIL  Lumen/SurfaceCacheCardFill_writer.comp.spv\n"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
}

# A7: SurfaceCacheCapture write/clear phases — extra entry points of the SAME
# source (SurfaceCacheCapture.comp), each into its own .comp.spv because the
# Vulkan runtime loads one entry point per file (SurfaceCachePass.cpp
# CompileComputeShader names: SurfaceCacheCaptureWrite / SurfaceCacheCaptureClear).
for v in "surface_cache_capture_write:SurfaceCacheCaptureWrite" \
         "surface_cache_capture_clear:SurfaceCacheCaptureClear"; do
    entry="${v%%:*}"; out_name="${v##*:}"
    src="$DEST_DIR/Lumen/SurfaceCacheCapture.comp"
    if [ ! -f "$src" ]; then
        printf "MISS  Lumen/SurfaceCacheCapture.comp for %s (skipped)\n" "$out_name"
        continue
    fi
    out="$DEST_DIR/Lumen/$out_name.comp.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/SurfaceCacheCapture.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e "$entry" "$tmp" -o "$out" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$out")
        printf "OK    Lumen/%-26s (%d bytes)\n" "$out_name.comp.spv" "$sz"
    else
        printf "FAIL  Lumen/%s.comp.spv\n" "$out_name"
        sed 's/^/    /' "$tmpdir/err"
    fi
    rm -rf "$tmpdir"
done

# Mode 7 writes the per-probe maxima alongside the depth field for CPU scheduling.
glslangValidator --quiet -V -I"$DEST_DIR" -DDDGI_DEPTH_PEAKS \
    --source-entrypoint main -e ddgi_update_depth \
    "$DEST_DIR/Lumen/DDGIUpdateDepth.comp" \
    -o "$DEST_DIR/Lumen/DDGIUpdateDepth_peaks.comp.spv"
spirv-val "$DEST_DIR/Lumen/DDGIUpdateDepth_peaks.comp.spv"

# Keep the path diagnostic on the same descriptor/UBO layout as production.
glslangValidator --quiet -V -I"$DEST_DIR" -DDDGI_DEPTH_PROVENANCE \
    --source-entrypoint main -e ddgi_update_depth \
    "$DEST_DIR/Lumen/DDGIUpdateDepth.comp" \
    -o "$DEST_DIR/Lumen/DDGIUpdateDepth_provenance.comp.spv"

glslangValidator --quiet -V -I"$DEST_DIR" -DDDGI_PATH_DEBUG \
    --source-entrypoint main -e ddgi_trace_finalize \
    "$DEST_DIR/Lumen/DDGITraceFinalize.comp" \
    -o "$DEST_DIR/Lumen/DDGITraceFinalize_pathdbg.comp.spv"

# Bounded opt-in analytic-first-rho Finalize variants.  The entry points share
# the incumbent ddgi_trace_finalize source, while the candidate has its own
# descriptor layout and is never selected unless DDGI_ANALYTIC_FIRST_RHO is
# explicitly requested.  Keep both normal and path-debug files registered so
# DDGI_PATH_DEBUG cannot silently fall back to the incumbent module.
for variant in "analytic_first_rho:ddgi_analytic_first_rho" \
               "analytic_first_rho_pathdbg:ddgi_analytic_first_rho"; do
    suffix="${variant%%:*}"; entry="${variant##*:}"
    defines="-DDDGI_ANALYTIC_FIRST_RHO_VARIANT=1"
    if [ "$suffix" = "analytic_first_rho_pathdbg" ]; then
        defines="$defines -DDDGI_PATH_DEBUG"
    fi
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGITraceFinalize.comp"
    inline_includes "$DEST_DIR/Lumen/DDGITraceFinalize.comp" > "$tmp"
    out="$DEST_DIR/Lumen/DDGITraceFinalize_${suffix}.comp.spv"
    if glslangValidator --quiet -V $defines -I"$DEST_DIR" \
            -Dddgi_trace_finalize=main --source-entrypoint main -e "$entry" "$tmp" \
            -o "$out" 2>"$tmpdir/err" && spirv-val "$out" 2>>"$tmpdir/err"; then
        sz=$(wc -c < "$DEST_DIR/Lumen/DDGITraceFinalize_${suffix}.comp.spv")
        printf "OK    Lumen/DDGITraceFinalize_%s.comp.spv (%d bytes)\n" "$suffix" "$sz"
    else
        printf "FAIL  Lumen/DDGITraceFinalize_%s.comp.spv\n" "$suffix"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

# Same unchanged first-normal proof body, distinct zero-parent native identity.
src="$DEST_DIR/Lumen/DDGIFirstNormalProof.comp"
if [ -f "$src" ]; then
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGIFirstNormalProof.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e ddgi_first_normal_proof \
            "$tmp" -o "$DEST_DIR/Lumen/DDGIFirstNormalProof_named.comp.spv" 2>"$tmpdir/err"; then
        printf "OK    Lumen/DDGIFirstNormalProof_named.comp.spv\n"
    else
        cat "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
fi

# Private zero-parent N-only replay of resident P/rho/previous SH.
src="$DEST_DIR/Lumen/DDGIZeroNormalFactor.comp"
if [ -f "$src" ]; then
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGIZeroNormalFactor.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e ddgi_zero_normal_factor \
            "$tmp" -o "$DEST_DIR/Lumen/DDGIZeroNormalFactor.comp.spv" 2>"$tmpdir/err" && \
       spirv-val --target-env vulkan1.2 "$DEST_DIR/Lumen/DDGIZeroNormalFactor.comp.spv" 2>>"$tmpdir/err"; then
        printf "OK    Lumen/DDGIZeroNormalFactor.comp.spv\n"
    else
        cat "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
fi

# Read-only DUMP2 first point/native shading-normal witness. This module is
# loaded by the test host only when DDGI_FIRST_RECORD_PROOF_PREFIX is nonempty.
tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGIFirstRecordProof.comp"
inline_includes "$DEST_DIR/Lumen/DDGIFirstRecordProof.comp" > "$tmp"
if glslangValidator --quiet -V --source-entrypoint main -e ddgi_first_record_proof \
        "$tmp" -o "$DEST_DIR/Lumen/DDGIFirstRecordProof.comp.spv" 2>"$tmpdir/err"; then
    printf "OK    Lumen/DDGIFirstRecordProof.comp.spv\n"
else
    printf "FAIL  Lumen/DDGIFirstRecordProof.comp.spv\n"
    sed 's/^/    /' "$tmpdir/err"
    SPV_FAILURES=$((SPV_FAILURES+1))
fi
# Private strict variant: explicit scalar normalization, core NoContraction,
# and supported float32 RTE/SignedZeroInfNanPreserve execution modes.
if glslangValidator --quiet -V -DDDGI_FIRST_RECORD_STRICT=1 --source-entrypoint main -e ddgi_first_record_proof \
        "$tmp" -o "$tmpdir/strict-uncontrolled.spv" 2>"$tmpdir/strict-err" && \
   "$SHADER_PYTHON" "$SCRIPT_DIR/../../../../scripts/make_ddgi_strict_spirv.py" \
        "$tmpdir/strict-uncontrolled.spv" "$DEST_DIR/Lumen/DDGIFirstRecordProof_strict.comp.spv" \
        >"$tmpdir/strict-metadata" && \
   spirv-val --target-env vulkan1.2 "$DEST_DIR/Lumen/DDGIFirstRecordProof_strict.comp.spv" 2>>"$tmpdir/strict-err"; then
    printf "OK    Lumen/DDGIFirstRecordProof_strict.comp.spv\n"
else
    printf "FAIL  Lumen/DDGIFirstRecordProof_strict.comp.spv\n"
    sed 's/^/    /' "$tmpdir/strict-err"
    SPV_FAILURES=$((SPV_FAILURES+1))
fi
# Single-variable private fallback-axis alignment; original strict stays control.
if glslangValidator --quiet -V -DDDGI_FIRST_RECORD_STRICT=1 -DDDGI_FIRST_RECORD_PRIMARY_FRAME=1 --source-entrypoint main -e ddgi_first_record_proof \
        "$tmp" -o "$tmpdir/strict-primary-uncontrolled.spv" 2>"$tmpdir/primary-err" && \
   "$SHADER_PYTHON" "$SCRIPT_DIR/../../../../scripts/make_ddgi_strict_spirv.py" \
        "$tmpdir/strict-primary-uncontrolled.spv" "$DEST_DIR/Lumen/DDGIFirstRecordProof_strict_primary.comp.spv" \
        >"$tmpdir/primary-metadata" && \
   spirv-val --target-env vulkan1.2 "$DEST_DIR/Lumen/DDGIFirstRecordProof_strict_primary.comp.spv" 2>>"$tmpdir/primary-err"; then
    printf "OK    Lumen/DDGIFirstRecordProof_strict_primary.comp.spv\n"
else
    printf "FAIL  Lumen/DDGIFirstRecordProof_strict_primary.comp.spv\n"
    sed 's/^/    /' "$tmpdir/primary-err"
    SPV_FAILURES=$((SPV_FAILURES+1))
fi
# Private endpoint-interval arithmetic variant.  It is a separate module so
# the default 41-vec4 proof and the strict-primary single-variable candidate
# remain byte-stable.  Runtime selection additionally requires STRICT and
# PRIMARY_FRAME host gates; this build output never feeds production buffers.
if glslangValidator --quiet -V -DDDGI_FIRST_RECORD_STRICT=1 -DDDGI_FIRST_RECORD_PRIMARY_FRAME=1 \
        -DDDGI_FIRST_RECORD_INTERVAL=1 --source-entrypoint main -e ddgi_first_record_proof \
        "$tmp" -o "$tmpdir/strict-primary-interval-uncontrolled.spv" 2>"$tmpdir/interval-err" && \
   "$SHADER_PYTHON" "$SCRIPT_DIR/../../../../scripts/make_ddgi_strict_spirv.py" \
        "$tmpdir/strict-primary-interval-uncontrolled.spv" \
        "$DEST_DIR/Lumen/DDGIFirstRecordProof_strict_primary_interval.comp.spv" \
        >"$tmpdir/interval-metadata" && \
   spirv-val --target-env vulkan1.2 \
        "$DEST_DIR/Lumen/DDGIFirstRecordProof_strict_primary_interval.comp.spv" \
        2>>"$tmpdir/interval-err"; then
    printf "OK    Lumen/DDGIFirstRecordProof_strict_primary_interval.comp.spv\n"
else
    printf "FAIL  Lumen/DDGIFirstRecordProof_strict_primary_interval.comp.spv\n"
    sed 's/^/    /' "$tmpdir/interval-err"
    SPV_FAILURES=$((SPV_FAILURES+1))
fi
rm -rf "$tmpdir"

# Private same-record GPU history replay; never selected by a production pass.
tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGIFirstCoherentReplay.comp"
inline_includes "$DEST_DIR/Lumen/DDGIFirstCoherentReplay.comp" > "$tmp"
if glslangValidator --quiet -V --source-entrypoint main -e ddgi_first_coherent_replay \
        "$tmp" -o "$DEST_DIR/Lumen/DDGIFirstCoherentReplay.comp.spv" 2>"$tmpdir/err" && \
   spirv-val --target-env vulkan1.2 "$DEST_DIR/Lumen/DDGIFirstCoherentReplay.comp.spv" 2>>"$tmpdir/err"; then
    printf "OK    Lumen/DDGIFirstCoherentReplay.comp.spv\n"
else
    printf "FAIL  Lumen/DDGIFirstCoherentReplay.comp.spv\n"
    sed 's/^/    /' "$tmpdir/err"
    SPV_FAILURES=$((SPV_FAILURES+1))
fi
rm -rf "$tmpdir"

# Private eight-combination GPU history replay; never selected by a production pass.
tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGIFirstFactorReplay.comp"
inline_includes "$DEST_DIR/Lumen/DDGIFirstFactorReplay.comp" > "$tmp"
if glslangValidator --quiet -V --source-entrypoint main -e ddgi_first_factor_replay \
        "$tmp" -o "$DEST_DIR/Lumen/DDGIFirstFactorReplay.comp.spv" 2>"$tmpdir/err" && \
   spirv-val --target-env vulkan1.2 "$DEST_DIR/Lumen/DDGIFirstFactorReplay.comp.spv" 2>>"$tmpdir/err"; then
    printf "OK    Lumen/DDGIFirstFactorReplay.comp.spv\n"
else
    printf "FAIL  Lumen/DDGIFirstFactorReplay.comp.spv\n"
    sed 's/^/    /' "$tmpdir/err"
    SPV_FAILURES=$((SPV_FAILURES+1))
fi
rm -rf "$tmpdir"

# Private producer shadow and after-compare; the original 8-binding module is unchanged.
tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGIShProducerAudit.comp"
inline_includes "$DEST_DIR/Lumen/DDGIShProducerAudit.comp" > "$tmp"
for variant in shadow compare; do
    audit_def=""
    if [ "$variant" = compare ]; then audit_def="-DDDGI_SH_PRODUCER_COMPARE=1"; fi
    if glslangValidator --quiet -V $audit_def --source-entrypoint main -e "ddgi_sh_producer_$variant" \
            "$tmp" -o "$DEST_DIR/Lumen/DDGIShProducerAudit_$variant.comp.spv" 2>"$tmpdir/err" && \
       spirv-val --target-env vulkan1.2 "$DEST_DIR/Lumen/DDGIShProducerAudit_$variant.comp.spv" 2>>"$tmpdir/err"; then
        printf "OK    Lumen/DDGIShProducerAudit_%s.comp.spv\n" "$variant"
    else
        printf "FAIL  Lumen/DDGIShProducerAudit_%s.comp.spv\n" "$variant"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
done
rm -rf "$tmpdir"

# Opt-in receiver-source audit: regenerate from the same gather/include tree.
# This variant is never selected by the default production descriptor layout.
tmpdir="$(mktemp -d)"; tmp="$tmpdir/DDGIGIGather.comp"
inline_includes "$DEST_DIR/Lumen/DDGIGIGather.comp" > "$tmp"
if glslangValidator --quiet -V -DDDGI_GLOSSY_SOURCE_AUDIT \
        --source-entrypoint main -e ddgi_gi_gather "$tmp" \
        -o "$DEST_DIR/Lumen/DDGIGIGather_source.comp.spv" 2>"$tmpdir/err"; then
    printf "OK    Lumen/DDGIGIGather_source.comp.spv\n"
else
    printf "FAIL  Lumen/DDGIGIGather_source.comp.spv\n"
    sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
fi
rm -rf "$tmpdir"

# 2026-09-17 归因 A/B 变体：DDGI_LEGACY_CONSUMERS=1 时 C++ 加载本变体——
# Finalize/Gather 回到旧原格点消费行为（relocated origins 缓冲仍照常写）。
for pair in "DDGITraceFinalize:ddgi_trace_finalize" "DDGIGIGather:ddgi_gi_gather"; do
    name="${pair%%:*}"; entry="${pair##*:}"
    src="$DEST_DIR/Lumen/$name.comp"
    out="$DEST_DIR/Lumen/${name}_legacy.comp.spv"
    if [ -f "$src" ]; then
        tmpdir="$(mktemp -d)"; tmp="$tmpdir/$name.comp"
        inline_includes "$src" > "$tmp"
        if glslangValidator --quiet -V -DDDGI_LEGACY_CONSUMERS --source-entrypoint main -e "$entry" "$tmp" -o "$out" 2>"$tmpdir/err"; then
            sz=$(wc -c < "$out"); printf "OK    Lumen/%-26s (%d bytes)\n" "${name}_legacy.comp.spv" "$sz"
        else
            echo "FAIL  Lumen/${name}_legacy.comp.spv"; sed 's/^/    /' "$tmpdir/err"; SPV_FAILURES=$((SPV_FAILURES+1))
        fi
        rm -rf "$tmpdir"
    fi
done

# M8/T8.7 GI_ISOLATE A/B variants of FusionIndirect (one source zeroed each).
# Compiled from the same source with a -D so they can never drift semantically
# from the main variant above.
echo "==> Lumen GI_ISOLATE FusionIndirect variants =="
for v in "noSsgi:GI_NO_SSGI" "noDdgi:GI_NO_DDGI" "noSpgi:GI_NO_SPGI" "noAll:GI_NO_ALL"; do
    suffix="${v%%:*}"
    define="${v##*:}"
    src="$DEST_DIR/Lumen/FusionIndirect.frag"
    out="$DEST_DIR/Lumen/FusionIndirect_${suffix}.frag.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/FusionIndirect.frag"
    glslangValidator --quiet -V -D"$define" --source-entrypoint main -e fusion_indirect \
        "$src" -o "$out" 2>"$tmpdir/err" \
        && printf "OK    Lumen/FusionIndirect_%s.frag.spv\n" "$suffix" \
        || { printf "FAIL  Lumen/FusionIndirect_%s.frag\n" "$suffix"; sed 's/^/    /' "$tmpdir/err"; }
    rm -rf "$tmpdir"
done

# ============================================================================
# Debug visualization GLSL shaders.
# Hand-written GLSL fragment shaders for fullscreen debug views (e.g. SDF
# visualization).  All use entry point "main".
# Each entry: "<Subdir>/<Name>"
#   - source:   $DEST_DIR/<Subdir>/<Name>.frag
#   - output:   $DEST_DIR/<Subdir>/<Name>.frag.spv
# ============================================================================
echo
echo "==> Debug GLSL ===="
mkdir -p "$DEST_DIR/Debug"

DEBUG_GLSL_NAMES=( "Debug/SDFVisualization" "Debug/SDFVisualization" "Debug/OfflineSDFViz" "Debug/SDFVizBlit"
                   "Debug/ProbeSphere" "Debug/ProbeSphere" "Debug/ProbeSphereIrradiance"
                   "Debug/PassDebugView" "Debug/PassDebugView" "Debug/PassDebugViewSimple" )
DEBUG_GLSL_STAGES=( "frag" "comp" "comp" "frag" "vert" "frag" "frag" "vert" "frag" "frag" )

for i in "${!DEBUG_GLSL_NAMES[@]}"; do
    pair="${DEBUG_GLSL_NAMES[$i]}"
    stage="${DEBUG_GLSL_STAGES[$i]}"
    src_dir="$(dirname "$pair")"
    src_name="$(basename "$pair")"
    src="$DEST_DIR/$src_dir/$src_name.$stage"
    if [ ! -f "$src" ]; then
        printf "MISS  %s/%s.%s (skipped)\n" "$src_dir" "$src_name" "$stage"
        continue
    fi
    out="$DEST_DIR/$src_dir/$src_name.$stage.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/$src_name.$stage"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V "$tmp" -o "$out" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$out")
        printf "OK    %s/%-26s (%d bytes)\n" "$src_dir" "$src_name.$stage.spv" "$sz"
    else
        printf "FAIL  %s/%s.%s\n" "$src_dir" "$src_name" "$stage"
        sed 's/^/    /' "$tmpdir/err"
        SPV_FAILURES=$((SPV_FAILURES+1))
    fi
    rm -rf "$tmpdir"
done

# M0 neural debug inference kernel + blit (hand-written GLSL, MSL twin in
# Engine/Graphics/Metal/shaders/Neural/MLPInferDebug.metal).
src="$DEST_DIR/Neural/MLPInfer.comp"
if [ -f "$src" ]; then
    out="$DEST_DIR/Neural/MLPInfer.comp.spv"
    tmpdir="$(mktemp -d)"; tmp="$tmpdir/MLPInfer.comp"
    inline_includes "$src" > "$tmp"
    if glslangValidator --quiet -V --source-entrypoint main -e main "$tmp" -o "$out" 2>"$tmpdir/err"; then
        sz=$(wc -c < "$out"); printf "OK    Neural/MLPInfer.comp.spv              (%d bytes)\n" "$sz"
    else echo "FAIL  Neural/MLPInfer.comp"; SPV_FAILURES=$((SPV_FAILURES+1)); sed 's/^/    /' "$tmpdir/err"; fi
    rm -rf "$tmpdir"
else echo "MISS  Neural/MLPInfer.comp (skipped)"; fi

for stage in vert frag; do
    src="$DEST_DIR/Neural/NeuralDebugView.$stage"
    if [ -f "$src" ]; then
        out="$DEST_DIR/Neural/NeuralDebugView.$stage.spv"
        tmpdir="$(mktemp -d)"; tmp="$tmpdir/NeuralDebugView.$stage"
        inline_includes "$src" > "$tmp"
        if glslangValidator --quiet -V "$tmp" -o "$out" 2>"$tmpdir/err"; then
            sz=$(wc -c < "$out"); printf "OK    Neural/NeuralDebugView.%s.spv        (%d bytes)\n" "$stage" "$sz"
        else echo "FAIL  Neural/NeuralDebugView.$stage"; SPV_FAILURES=$((SPV_FAILURES+1)); sed 's/^/    /' "$tmpdir/err"; fi
        rm -rf "$tmpdir"
    else echo "MISS  Neural/NeuralDebugView.$stage (skipped)"; fi
done

# M1 neural capture kernels (Welford accumulation + pack), GLSL twins of
# Metal/shaders/Neural/NeuralCapture.metal.
for s in Neural/NeuralCaptureUpdate.comp Neural/NeuralCapturePack.comp Neural/NeuralDenoisePack.comp Neural/NeuralConv.comp; do
    if [ -f "$DEST_DIR/$s" ]; then
        out="$DEST_DIR/$s.spv"
        tmpdir="$(mktemp -d)"; tmp="$tmpdir/$(basename "$s")"
        inline_includes "$DEST_DIR/$s" > "$tmp"
        if glslangValidator --quiet -V --source-entrypoint main -e main "$tmp" -o "$out" 2>"$tmpdir/err"; then
            sz=$(wc -c < "$out"); printf "OK    %-37s (%d bytes)\n" "$s.spv" "$sz"
        else echo "FAIL  $s"; SPV_FAILURES=$((SPV_FAILURES+1)); sed 's/^/    /' "$tmpdir/err"; fi
        rm -rf "$tmpdir"
    else echo "MISS  $s (skipped)"; fi
done

echo
echo "Done."
if [ "$SPV_FAILURES" -ne 0 ]; then
    echo "FAILED: $SPV_FAILURES shader(s) failed to compile" >&2
    exit 1
fi

# Current-frame auxiliary radiance composition; no production lookup binding.
if ! glslangValidator --quiet -V -I"$DEST_DIR/Lumen" "$DEST_DIR/Lumen/SCBoundaryCompose.comp" \
    -o "$DEST_DIR/Lumen/SCBoundaryCompose.comp.spv" || ! spirv-val "$DEST_DIR/Lumen/SCBoundaryCompose.comp.spv"; then
    exit 1
fi

if ! glslangValidator --quiet -V -I"$DEST_DIR/Lumen" "$DEST_DIR/Lumen/SCBoundaryLookupProof.comp" \
    -o "$DEST_DIR/Lumen/SCBoundaryLookupProof.comp.spv" || ! spirv-val "$DEST_DIR/Lumen/SCBoundaryLookupProof.comp.spv"; then
    exit 1
fi

# Opt-in main resolve consumer; existing geometry variant remains available.
if ! glslangValidator --quiet -V -DSC_BOUNDARY_CONSUMER=1 -DSC_GEOMETRY_FIRST=1 -Dsurface_cache_indirect_resolve=main -I"$DEST_DIR/Lumen" \
    --source-entrypoint main -e surface_cache_indirect_resolve "$DEST_DIR/Lumen/SurfaceCacheIndirectResolve.comp" \
    -o "$DEST_DIR/Lumen/SurfaceCacheIndirectResolve_consumer.comp.spv" || ! spirv-val "$DEST_DIR/Lumen/SurfaceCacheIndirectResolve_consumer.comp.spv"; then
    exit 1
fi

# Geometry bindings adapter is generated from the canonical query helper.
if ! "$SHADER_PYTHON" "$DEST_DIR/../../../../scripts/build_ddgi_instance_cache_spv.py"; then
    SPV_FAILURES=$((SPV_FAILURES+1))
fi
if ! "$SHADER_PYTHON" "$DEST_DIR/../../../../scripts/build_ddgi_connections_spv.py"; then
    echo "FAIL Lumen/DDGIGIGather_geometry.comp.spv"
    exit 1
fi

if ! "$SHADER_PYTHON" "$DEST_DIR/../../../../scripts/build_vulkan_albedo_mips_spv.py"; then
    echo "FAIL Nanite/GPUDrivenDrawAlbedoMips.frag.spv"
    exit 1
fi

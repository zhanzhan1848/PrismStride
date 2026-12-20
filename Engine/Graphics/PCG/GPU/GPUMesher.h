#pragma once

#include "CommonHeaders.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/PCG/MarchingCubes.h"

namespace prism::graphics::nanite { class GlobalSDF; }
namespace prism::graphics { struct StreamingMesh; }

namespace prism::graphics::pcg {

// Singleton owning the RHI device pointer and cached compute pipelines for GPU
// meshing. Lifetime bound to StandardRenderPipeline (Initialize on pipeline init,
// Shutdown on pipeline shutdown). PCG nodes access via Get(); if IsReady() is
// false (test environment without RHI device), callers must fall back to CPU.
//
// Mirrors the GlobalSDF::Get() pattern so PCGNode::Execute() can reach the device
// without its signature changing.
class GPUMesher {
public:
    static GPUMesher& Get();

    // Called by StandardRenderPipeline::InitializeSubsystems after the RHI device
    // is ready. Idempotent — safe to call twice.
    void Initialize(rhi::RHIDeviceBase* device);

    // Called by StandardRenderPipeline::ShutdownSubsystems. Frees all cached
    // pipelines and buffers. Safe to call without Initialize.
    void Shutdown();

    bool IsReady() const { return device_ != nullptr; }

    // Expose the device pointer so PCG node lifecycle code (CreateStreamingMesh,
    // buffer mapping for counter readback) can reach the RHI without a second
    // singleton lookup. Returns nullptr when !IsReady().
    rhi::RHIDeviceBase* GetDevice() const { return device_; }

    // Queue a buffer handle for destruction at the next frame boundary.
    // Used by StreamingMesh owners that may die mid-frame (see spec §7.2).
    void EnqueueDeferredDestroy(rhi::ResourceHandle handle);

    // Free all queued handles. Called by StandardRenderPipeline at frame end.
    // On Metal this is safe even while command buffers are in-flight because
    // Metal retains resources referenced by encoders. A Vulkan/D3D12 backend
    // would need a GPU fence wait before calling this.
    void DrainDeferredDestroys();

    // Run SurfaceNets on the GPU. Reads `field` on CPU (Pass 0), uploads scalar
    // volume, dispatches 4 compute passes, blocking-reads back vertex/index
    // buffers, returns MarchingCubesResult identical in shape to the CPU kernel.
    //
    // Returns empty result if !IsReady() (caller should fall back to CPU).
    MarchingCubesResult GenerateSurfaceNets(
        const PCGField& field,
        const math::v3& bounds_min,
        const math::v3& bounds_max,
        u32 resolution,
        f32 iso_value);

    // Run SurfaceNets directly on GlobalSDF cascade textures. Skips Pass 0
    // (no CPU sample loop, no scalar upload). Writes into the caller-owned
    // `target` StreamingMesh buffers. Returns true on successful dispatch.
    //
    // Caller responsibility: after return, read back target.counters
    // (8 bytes) for vertex/index counts and call
    // PipelineUpdateStreamingMeshEntity. Counters are zeroed internally.
    bool GenerateSurfaceNetsFromGlobalSDF(
        const prism::graphics::nanite::GlobalSDF& sdf,
        const math::v3& bounds_min,
        const math::v3& bounds_max,
        u32 resolution,
        f32 iso_value,
        prism::graphics::StreamingMesh& target);

private:
    GPUMesher() = default;
    ~GPUMesher() = default;
    GPUMesher(const GPUMesher&) = delete;
    GPUMesher& operator=(const GPUMesher&) = delete;

    rhi::RHIDeviceBase* device_{nullptr};

    // Pipeline state — populated lazily by CreatePipelines() on first
    // GenerateSurfaceNets call. Destroyed by DestroyPipelines() in Shutdown.
    bool pipelines_created_{false};
    void CreatePipelines();
    void DestroyPipelines();

    // 4 descriptor set layouts — one per kernel binding signature.
    // Slots 3/4 conflict across kernels (positions vs indices vs counters),
    // so we cannot share one layout.
    rhi::DescriptorSetLayoutHandle classify_set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::DescriptorSetLayoutHandle emit_vertices_set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::DescriptorSetLayoutHandle emit_faces_set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::DescriptorSetLayoutHandle write_indirect_set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};

    // 4 pipeline layouts (one per descriptor set layout).
    rhi::PipelineLayoutHandle classify_layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::PipelineLayoutHandle emit_vertices_layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::PipelineLayoutHandle emit_faces_layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::PipelineLayoutHandle write_indirect_layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};

    // 6 compute pipelines (emit_faces has 3 entry points sharing one layout).
    rhi::PipelineHandle classify_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineHandle emit_vertices_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineHandle emit_faces_x_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineHandle emit_faces_y_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineHandle emit_faces_z_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineHandle write_indirect_pipeline_{rhi::handles::INVALID_PIPELINE};

    // 6 compiled shader handles (CreateShader returns one per entry point;
    // pipelines reference these but do not own them — must be destroyed here).
    rhi::ShaderHandle classify_shader_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle emit_vertices_shader_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle emit_faces_x_shader_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle emit_faces_y_shader_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle emit_faces_z_shader_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle write_indirect_shader_{rhi::handles::INVALID_SHADER};

    // --- SDF-variant pipeline state (Phase 9.3b) ---
    // fill_scalar_from_sdf writes scalar[] from GlobalSDF texture3D samples,
    // 1 sample per grid vertex. After it runs, the 9.3a classify_cells kernel
    // (above) reads scalar[] as a pure buffer lookup — no texture sampling.
    // This split keeps per-thread texture3D samples at 1 (well below Apple
    // Silicon's ~4-sample budget) and eliminates the WAW race on scalar[idx].
    rhi::DescriptorSetLayoutHandle fill_scalar_set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::PipelineLayoutHandle      fill_scalar_layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::ShaderHandle              fill_scalar_shader_{rhi::handles::INVALID_SHADER};
    rhi::PipelineHandle            fill_scalar_pipeline_{rhi::handles::INVALID_PIPELINE};
    bool sdf_pipelines_created_{false};

    void CreateSDFPipelines();
    void DestroySDFPipelines();

    // Handles queued by StreamingMesh owners that may die mid-frame.
    // Freed by DrainDeferredDestroys() at the next frame boundary. On Metal,
    // in-flight command buffers retain their referenced resources, so the
    // queued handles are safe to release without an explicit GPU fence wait
    // (spec §7.2). A Vulkan/D3D12 backend would need to wait on a fence first.
    utl::vector<rhi::ResourceHandle> deferred_destroy_queue_;

    // --- Persistent transient buffers (Phase 9.3b Task 13a bug fix) ---
    // Previously allocated fresh every call (3 buffers/frame = pool churn).
    // The pool churn caused memory aliasing / hazard-tracking issues that
    // surfaced after ~55 frames as NaN corruption in scalar_buf. Persistent
    // allocation eliminates the churn — same buffer reused across frames.
    // Caller waits for completion before returning, so no cross-frame race.
    // Reallocated only if resolution changes (different n³ size).
    rhi::ResourceHandle cached_uni_buf_{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle cached_scalar_buf_{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle cached_dual_id_buf_{rhi::handles::INVALID_RESOURCE};
    u32                 cached_resolution_{0};  // resolution of cached buffers
};

} // namespace prism::graphics::pcg

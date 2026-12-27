#pragma once

#include "CommonHeaders.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RenderGraph/RenderGraphDefinitions.h"

namespace prism::graphics::rhi {
    class RHIDeviceBase;
}

namespace prism::graphics::rendergraph {
    class RenderGraph;
}

namespace prism::graphics::lumen {

/// SSAO (GTAO) quality / performance tuning parameters.
struct SSAOParams {
    float radius = 2.0f;                // Medium-scale geometric occlusion only
    float power = 1.0f;                 // Linear AO — let tone mapping handle contrast
    u32   direction_count = 6;
    u32   sample_count = 3;
    float filter_sigma_depth = 2.0f;    // Relaxed depth tolerance for smoother filtering
    float filter_sigma_normal = 32.0f;  // Relaxed normal tolerance to blur out grain
    u32   filter_kernel_radius = 2;     // 5x5 — stays within Apple Silicon texture read limits
};

/// Per-frame camera data that the caller must provide.
struct SSAOCameraData {
    math::m4x4 view_matrix;
    math::m4x4 proj_matrix;
    math::m4x4 prev_view_matrix;
    math::m4x4 prev_proj_matrix;
    u32        frame_index;
    float      delta_time;
};

/// Opaque result returned from AddPass.
struct LumenSSAOOutput {
    rendergraph::RGResourceHandle ssao_output;   ///< Full-res R16_Float filtered AO
};

/**
 * @brief Self-contained SSAO pass: Trace (half-res) -> Filter (full-res).
 *
 * Lifecycle:
 *   1. Initialize(device, width, height, params)   -- once
 *   2. AddPass(graph, ..., camera_data, ...)        -- every frame
 *   3. Shutdown()                                    -- once
 *
 * The pass owns all persistent GPU resources (pipelines, descriptor sets,
 * constant buffers, textures).
 */
class LumenSSAOPass {
public:
    LumenSSAOPass() = default;
    ~LumenSSAOPass();

    bool Initialize(rhi::RHIDeviceBase* device, u32 render_width, u32 render_height,
                    const SSAOParams& params = {});
    void Shutdown();

    LumenSSAOOutput AddPass(
        rendergraph::RenderGraph& graph,
        rendergraph::RGResourceHandle gbuffer_normal,
        rendergraph::RGResourceHandle gbuffer_depth,
        const SSAOCameraData& camera_data,
        u32 current_frame_index);

    // The next graph build selects the legacy Trace after a candidate failure.
    static void RequestLegacyFallback();

    // After queue completion both persistent and transient passes may resize.
    bool Resize(u32 width, u32 height);
    // With work still in flight only the tracked, transient path may resize.
    bool Resize(rendergraph::RenderGraph& graph, u32 width, u32 height);
    bool IsTransientRequested() const { return transient_requested_; }
    bool HasSubmittedFilter() const { return filter_submitted_; }
    void InvalidateSubmittedFilter() { filter_submitted_ = false; }
    void ResolveRecording(bool submitted) {
        filter_submitted_ |= submitted && filter_recorded_;
        filter_recorded_ = false;
    }

    bool IsInitialized() const { return initialized_; }

    /// Get the filter output texture for binding in downstream passes.
    rhi::ResourceHandle GetFilterTexture() const { return filter_texture_; }

private:
    void CreateDescriptorSetLayouts();
    void CreatePipelines();
    void CreateConstantBuffers();
    rhi::ResourceHandle CreateLegacyTrace(u32 width, u32 height);
    bool ResizeTextures(u32 width, u32 height, rendergraph::RenderGraph* graph);

    bool transient_requested_ = false;
    bool audit_enabled_ = false;
    bool filter_recorded_ = false;
    bool filter_submitted_ = false;

    bool              initialized_{ false };
    utl::vector<rhi::ShaderHandle> owned_shaders_;
    rhi::RHIDeviceBase* device_{ nullptr };
    u32               render_width_{ 0 };
    u32               render_height_{ 0 };
    SSAOParams        params_{};

    // Pipelines
    rhi::PipelineHandle    trace_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle    filter_pipeline_{ rhi::handles::INVALID_PIPELINE };

    // Pipeline layouts
    rhi::PipelineLayoutHandle trace_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineLayoutHandle filter_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };

    // Descriptor set layouts
    rhi::DescriptorSetLayoutHandle trace_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetLayoutHandle filter_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };

    // Descriptor sets (triple-buffered)
    rhi::DescriptorSetHandle trace_ds_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetHandle filter_ds_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };

    // Constant buffers (triple-buffered)
    rhi::ResourceHandle global_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    rhi::ResourceHandle trace_params_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    rhi::ResourceHandle filter_params_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };

    // Persistent output textures
    rhi::ResourceHandle trace_texture_{ rhi::handles::INVALID_RESOURCE };       // Half-res R16_Float
    rhi::ResourceHandle filter_texture_{ rhi::handles::INVALID_RESOURCE };      // Full-res R16_Float
};

} // namespace prism::graphics::lumen

#pragma once

#include "Graphics/RenderGraph/RenderGraphDefinitions.h"
#include "Graphics/RenderPipeline/PipelineQualityConfig.h"
#include <array>
#include <functional>

namespace prism::graphics::rendergraph {
    class RenderGraph;
}
namespace prism::graphics::rhi { class RHIDeviceBase; }

namespace prism::graphics {

using namespace rendergraph;

namespace PostProcess {

// Call after draining the device that created the pass resources.
void ShutdownTAAPass(rhi::RHIDeviceBase& device);

struct TAAPassData {
    RGResourceHandle output;
};

/**
 * @brief Optional depth-history inputs for matrix reprojection + disocclusion.
 * @details When provided (and prevDepth valid), the TAA shader reprojects each
 *          pixel through currInvViewProj/prevViewProj instead of relying on the
 *          velocity buffer, and rejects history pixels whose reprojected depth
 *          disagrees with the previous frame's depth copy (DepthHistoryManager).
 */
struct TAADepthInputs {
    rhi::ResourceHandle currDepth{ rhi::handles::INVALID_RESOURCE }; // GBuffer depth (sampleable)
    rhi::ResourceHandle prevDepth{ rhi::handles::INVALID_RESOURCE }; // previous frame R32 depth copy
    math::m4x4 currInvViewProj{};
    math::m4x4 prevViewProj{};
    // Vulkan/Metal/D3D12: evaluated after the GBuffer producer executed. Never use
    // an expected Halton value or a getter evaluated while constructing RG.
    std::function<bool(math::v2&)> raster_jitter_provider;
    bool require_raster_jitter{false}; // explicit raster contract, missing provider fails closed
    u32 previous_depth_frame{~u32(0)};
    RGResourceHandle current_depth_rg{}; // canonical GBuffer producer identity
};

/**
 * @brief Adds a TAA (Temporal Anti-Aliasing) pass.
 * @details Resolves jittered HDR into clean HDR using velocity-based reprojection
 *          + YCoCg variance clip. Maintains triple-buffered history textures internally.
 *
 * @param inputHDR       Jittered HDR color from ForwardPass
 * @param velocityTexture Per-pixel motion vectors (MRT from ForwardPass)
 * @param width,height   Resolution
 * @param frameIndex     Advances Halton jitter sequence + selects history slot
 * @param depth          Optional depth-history inputs (Vulkan/Metal only; Dawn
 *                       keeps the velocity-only shader and ignores this)
 */
const TAAPassData& AddTAAPass(RenderGraph& graph, RGResourceHandle inputHDR,
                              RGResourceHandle velocityTexture,
                              u32 width, u32 height, u32 frameIndex,
                              const TAADepthInputs* depth = nullptr, bool accumulateHistory = true,
                              TAAConfig config = {});

// Marks all internal history slots as uninitialized so the next TAA pass treats
// the input as a fresh frame (no blend with stale HDR). Call on render-mode or
// scene transitions to prevent ghosting from the previous mode's image.
void ResetTAAHistory();

// A camera cut clears every slot while encoding. An unsubmitted editor
// recording can restore their metadata only while the same textures exist.
struct TAAHistory {
    struct Raster {
        u32 frame{~u32(0)};
        math::v2 jitter{};
        rhi::ResourceHandle depthSource{rhi::handles::INVALID_RESOURCE};
        bool valid{false};
    };
    u64 resourceGeneration{}, resetGeneration{};
    u32 lastFrame{~u32(0)};
    std::array<bool, 3> initialized{};
    std::array<Raster, 3> raster{};
};
TAAHistory CaptureTAAHistory();
bool RestoreTAAHistory(const TAAHistory& history);

// Completed-frame diagnostics; frameIndex is the native pipeline frame.
rhi::ResourceHandle GetTAAOutputTexture(u32 frameIndex);

// Opt-in Metal diagnostic: exact bindings recorded at dispatch, consumed only
// after that frame completes and before starting another frame. Binding 4 is
// the 160-byte uniform buffer; all other entries are texture handles.
struct TAADiagnosticView {
    u32 frame{~u32(0)};
    rhi::ResourceHandle bindings[7]{};
};
bool GetTAADiagnosticView(u32 frameIndex, TAADiagnosticView& view);

} // namespace PostProcess
} // namespace prism::graphics

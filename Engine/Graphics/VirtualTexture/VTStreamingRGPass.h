/**
 * @file VTStreamingRGPass.h
 * @brief VT M2.2 — Virtual Texture 流送 pass 的 RenderGraph 声明
 * @details update() 通过独立命令缓冲上传并更新页表，内部完成
 *          SRV → UAV → SRV。图只记录发布后的可采样状态，保留写依赖。
 *          feedback 在材质 pass 上由 record_feedback/AttachVTFeedback 记录。
 *
 * @author GameEngine VulkanCPP Team
 * @date 2026-08-23
 */

#pragma once

#include "VirtualTextureSystem.h"
#include "../RenderGraph/RenderGraph.h"
#include "../RenderGraph/RenderGraphBuilder.h"

namespace prism::graphics::vt {

struct VTStreamingPassInputs {
    u32 frame_index = 0;
};

struct VTStreamingPassData {
    rendergraph::RGResourceHandle page_table;
};

inline void AddVTStreamingPass(rendergraph::RenderGraph& graph,
                               const VTStreamingPassInputs& inputs) {
    auto& sys = virtual_texture_system::instance();
    if (!sys.is_initialized()) return;

    auto ptRG = graph.ImportResource("VT_PageTable", sys.page_table_texture(),
                                      ResourceState::ShaderResource);
    graph.AddPass<VTStreamingPassData>("VTStreaming",
        rendergraph::RGPassType::Compute,
        rendergraph::RGPassCategory::None,
        [ptRG](VTStreamingPassData& data, rendergraph::RenderGraphBuilder& builder) {
            // The graph command is submitted *after* update's private commands.
            // A pre-pass UAV transition recorded here would run too late, and
            // the private command would see a layout that only exists on paper.
            builder.SideEffect();
            data.page_table = builder.Write(ptRG, ResourceState::ShaderResource);
        },
        [inputs](const VTStreamingPassData&, rendergraph::RenderGraphContext&) {
            virtual_texture_system::instance().update(inputs.frame_index);
        });
}

} // namespace prism::graphics::vt

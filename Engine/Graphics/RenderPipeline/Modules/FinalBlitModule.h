#pragma once

#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RenderGraph/RenderGraphDefinitions.h"
#include <unordered_map>

namespace prism::graphics {
namespace rendergraph { class RenderGraph; }

struct FinalBlitInputs {
    rendergraph::RGResourceHandle input_rg;
    rhi::ResourceHandle input_tex;
    rendergraph::RGResourceHandle backbuffer_rg;
    bool* draw_recorded = nullptr;
    u32 current_buffer_index = 0;
    u32 render_width = 0;
    u32 render_height = 0;
    // Actual caller-owned backbuffer format (e.g. Editor BGRA8, Player RGBA16F).
    rhi::DataFormat output_format = rhi::DataFormat::BGRA8_UNorm;
};

class FinalBlitModule {
public:
    bool Initialize(rhi::RHIDeviceBase* device,
                    rhi::ShaderHandle vertex_shader, rhi::ShaderHandle pixel_shader);
    void Shutdown();

    void AddPass(rendergraph::RenderGraph& graph, const FinalBlitInputs& inputs);

    // Record a format conversion inside a caller-owned BGRA8 render pass.
    bool DrawWindow(rhi::RHICommandBuffer* cmd, rhi::ResourceHandle input, u32 width, u32 height);

    rhi::PipelineHandle GetPipeline() const { return pipeline_; }
    rhi::PipelineHandle GetPipeline(rhi::DataFormat format);
    rhi::PipelineLayoutHandle GetPipelineLayout() const { return layout_; }
    rhi::DescriptorSetHandle GetDescriptorSet(u32 idx) const { return idx < 3 ? descriptor_sets_[idx] : rhi::handles::INVALID_DESCRIPTOR_SET; }

private:
    void Draw(rhi::RHICommandBuffer* cmd, rhi::PipelineHandle pipeline, rhi::DescriptorSetHandle set,
              rhi::ResourceHandle input, u32 width, u32 height);
    rhi::DescriptorSetHandle window_set_ = rhi::handles::INVALID_DESCRIPTOR_SET;
    rhi::PipelineHandle EnsurePipeline(rhi::DataFormat format);
    rhi::RHIDeviceBase* device_ = nullptr;

    rhi::ShaderHandle vertex_shader_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle pixel_shader_{rhi::handles::INVALID_SHADER};
    rhi::PipelineHandle pipeline_{rhi::handles::INVALID_PIPELINE};
    std::unordered_map<u32, rhi::PipelineHandle> pipelines_by_format_;
    rhi::PipelineLayoutHandle layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::DescriptorSetLayoutHandle set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::DescriptorSetHandle descriptor_sets_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET,
        rhi::handles::INVALID_DESCRIPTOR_SET,
        rhi::handles::INVALID_DESCRIPTOR_SET
    };
    // T4.6.5 part 24.10: separate Sampler binding for Vulkan — Metal has
    // implicit default samplers, Vulkan requires an explicit descriptor.
    rhi::SamplerHandle default_sampler_{rhi::handles::INVALID_SAMPLER};
};

} // namespace prism::graphics

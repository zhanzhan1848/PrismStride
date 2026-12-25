#include "FinalBlitModule.h"
#include "Engine/Common/CoreLogStream.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderGraph/RenderGraphBuilder.h"

#include <cstdlib>

namespace prism::graphics {

using namespace rhi;

struct DescData {
    u32 binding;
    DescriptorType type;
    ResourceHandle resource;
    SamplerHandle sampler;
    u32 count = 1;
};

static void UpdateDesc(RHIDeviceBase* device, DescriptorSetHandle set, const DescData* params, u32 count) {
    std::vector<WriteDescriptorSet> writes(count);
    std::vector<DescriptorImageInfo> imageInfos(count);

    for (u32 i = 0; i < count; ++i) {
        writes[i].dstSet = set;
        writes[i].dstBinding = params[i].binding;
        writes[i].descriptorCount = params[i].count;
        writes[i].descriptorType = params[i].type;
        // T4.6.5 part 24.10: Sampler descriptors only populate the sampler
        // field; SampledImage descriptors populate imageView + imageLayout.
        if (params[i].type == DescriptorType::Sampler) {
            imageInfos[i].sampler = params[i].sampler;
            imageInfos[i].imageView = handles::INVALID_RESOURCE;
            imageInfos[i].imageLayout = ResourceState::Unknown;
        } else {
            imageInfos[i].imageView = params[i].resource;
            imageInfos[i].imageLayout = ResourceState::ShaderResource;
        }
        writes[i].imageInfo = &imageInfos[i];
    }
    device->UpdateDescriptorSets(count, writes.data());
}

bool FinalBlitModule::Initialize(RHIDeviceBase* device,
                                  ShaderHandle vertex_shader, ShaderHandle pixel_shader) {
    if (device_) Shutdown();
    if (!device || vertex_shader == handles::INVALID_SHADER ||
        pixel_shader == handles::INVALID_SHADER) return false;
    device_ = device;
    vertex_shader_ = vertex_shader;
    pixel_shader_ = pixel_shader;

    // T4.6.5 part 24.10: Vulkan needs both SampledImage + Sampler descriptors
    // to satisfy Blit.frag's combined sampler2D(inputTex, inputSamp) idiom.
    // Metal has implicit default samplers, so the extra binding is unused there.
    DescriptorSetLayoutBinding bindings[] = {
        {0, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr},
        {1, DescriptorType::Sampler,      1, ShaderStage::Pixel, nullptr}
    };
    set_layout_ = device->CreateDescriptorSetLayout({2, bindings});
    layout_ = device->CreatePipelineLayout({1, &set_layout_});

    for (int i = 0; i < 3; ++i)
        descriptor_sets_[i] = device->CreateDescriptorSet({set_layout_});

    SamplerDesc samplerDesc{};
    samplerDesc.minFilter = FilterMode::Linear;
    samplerDesc.magFilter = FilterMode::Linear;
    samplerDesc.mipFilter = FilterMode::Linear;
    samplerDesc.addressU = TextureAddressMode::Clamp;
    samplerDesc.addressV = TextureAddressMode::Clamp;
    samplerDesc.addressW = TextureAddressMode::Clamp;
    samplerDesc.comparisonFunc = ComparisonFunc::Never;
    default_sampler_ = device->CreateSampler(samplerDesc);

    // Preserve the legacy BGRA8 pipeline for existing no-format callers. Other
    // output variants are created lazily from FinalBlitInputs::output_format.
    return EnsurePipeline(DataFormat::BGRA8_UNorm) != handles::INVALID_PIPELINE;
}

void FinalBlitModule::Shutdown() {
    if (device_ == nullptr) return;
    for (const auto& [format, pipeline] : pipelines_by_format_) {
        (void)format;
        if (pipeline != handles::INVALID_PIPELINE) device_->DestroyPipeline(pipeline);
    }
    pipelines_by_format_.clear();
    pipeline_ = handles::INVALID_PIPELINE;
    if (window_set_ != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(window_set_);
    window_set_ = handles::INVALID_DESCRIPTOR_SET;
    for (auto& set : descriptor_sets_) {
        if (set != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(set);
        set = handles::INVALID_DESCRIPTOR_SET;
    }
    if (layout_ != handles::INVALID_PIPELINE_LAYOUT) {
        device_->DestroyPipelineLayout(layout_);
        layout_ = handles::INVALID_PIPELINE_LAYOUT;
    }
    if (set_layout_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        device_->DestroyDescriptorSetLayout(set_layout_);
        set_layout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    }
    if (default_sampler_ != handles::INVALID_SAMPLER) {
        device_->DestroySampler(default_sampler_);
        default_sampler_ = handles::INVALID_SAMPLER;
    }
    vertex_shader_ = handles::INVALID_SHADER;
    pixel_shader_ = handles::INVALID_SHADER;
    device_ = nullptr;
}

PipelineHandle FinalBlitModule::EnsurePipeline(DataFormat format) {
    if (!device_ || vertex_shader_ == handles::INVALID_SHADER ||
        pixel_shader_ == handles::INVALID_SHADER) return handles::INVALID_PIPELINE;
    if (format == DataFormat::Unknown) format = DataFormat::BGRA8_UNorm;
    const u32 key = static_cast<u32>(format);
    if (auto it = pipelines_by_format_.find(key); it != pipelines_by_format_.end())
        return it->second;

    GraphicsPipelineDesc pd{};
    pd.layout = layout_;
    pd.vertexShader = vertex_shader_;
    pd.pixelShader = pixel_shader_;
    pd.renderTargetFormats[0] = format;
    pd.renderTargetCount = 1;
    pd.depthStencilFormat = DataFormat::Unknown;
    pd.enableDepthTest = false;
    pd.enableDepthWrite = false;
    pd.cullMode = CullMode::None;
    pd.vertexAttributes.clear();
    pd.vertexBindings.clear();
    const PipelineHandle created = device_->CreateGraphicsPipeline(pd);
    if (created == handles::INVALID_PIPELINE) return created;
    pipelines_by_format_.emplace(key, created);
    if (format == DataFormat::BGRA8_UNorm) pipeline_ = created;
    return created;
}

PipelineHandle FinalBlitModule::GetPipeline(DataFormat format) {
    return EnsurePipeline(format);
}

void FinalBlitModule::Draw(RHICommandBuffer* cmd, PipelineHandle targetPipeline, DescriptorSetHandle set,
                           ResourceHandle inputTex, u32 width, u32 height) {
    DescData params[] = {
        {0, DescriptorType::SampledImage, inputTex, handles::INVALID_SAMPLER},
        {1, DescriptorType::Sampler,      handles::INVALID_RESOURCE, default_sampler_},
    };
    UpdateDesc(device_, set, params, 2);

    cmd->SetViewport({{0, 0}, {static_cast<float>(width), static_cast<float>(height)}, 0, 1});
    cmd->SetScissor({{0, 0}, {width, height}});

    cmd->BindGraphicsPipeline(targetPipeline);
    cmd->BindDescriptorSets(PipelineBindPoint::Graphics, layout_, 0, 1, &set, 0, nullptr);
    cmd->Draw(3, 0, 1, 0);
}

bool FinalBlitModule::DrawWindow(RHICommandBuffer* cmd, ResourceHandle input, u32 width, u32 height) {
    if (!device_ || pipeline_ == handles::INVALID_PIPELINE) return false;
    // Keep the graph's descriptor (the pre-UI scene) intact. The window reads the completed UI target.
    if (window_set_ == handles::INVALID_DESCRIPTOR_SET)
        window_set_ = device_->CreateDescriptorSet({set_layout_});
    if (window_set_ == handles::INVALID_DESCRIPTOR_SET) return false;
    Draw(cmd, pipeline_, window_set_, input, width, height);
    return true;
}

void FinalBlitModule::AddPass(rendergraph::RenderGraph& graph, const FinalBlitInputs& inputs) {
    const PipelineHandle targetPipeline = EnsurePipeline(inputs.output_format);
    if (targetPipeline == handles::INVALID_PIPELINE) return;

    struct BlitData {
        rendergraph::RGResourceHandle output;
    };

    graph.AddPass<BlitData>("FinalBlit",
        rendergraph::RGPassType::Graphics,
        rendergraph::RGPassCategory::PostProcess,
        [inputs](BlitData& data, rendergraph::RenderGraphBuilder& builder) {
            if (inputs.input_rg.IsValid())
                builder.Read(inputs.input_rg, ResourceState::ShaderResource);
            data.output = builder.Write(inputs.backbuffer_rg, ResourceState::RenderTarget);

            rendergraph::RGRenderPassDesc rpDesc;
            rpDesc.colors.push_back({
                .texture = data.output,
                .loadOp = LoadAction::DontCare,
                .storeOp = StoreAction::Store,
                .clearColor = { math::v4{0, 0, 0, 1} }
            });
            builder.DeclareRenderPass(rpDesc);
        },
        [this, inputs, targetPipeline](const BlitData&, rendergraph::RenderGraphContext& context) {
            auto cmd = context.cmdBuffer;
            u32 cbIdx = inputs.current_buffer_index % 3;

            // 输入物理句柄必须在 exec 时解析：RG 瞬态纹理（如 ToneMapping_Output）
            // 在 Compile/AllocateResources 之后才有 physical handle——在 AddPass
            // 时预解析会拿到 INVALID，曾使 FinalBlit 永久回退到 fusion 原始帧，
            // TAA→Bloom→ToneMapping 整条后处理链被 RG 裁剪（两侧平台同样中招），
            // 屏幕显示未经 TAA 解析的原始帧（噪点+几何锯齿）。
            ResourceHandle inputTex = inputs.input_tex;
            if (inputs.input_rg.IsValid()) {
                auto* res = context.graph->GetResource(inputs.input_rg);
                if (res) {
                    inputTex = res->GetPhysicalHandle();
                    static const bool traceSource = std::getenv("PRIMAL_TEST_NEURAL_PRESENT_TRACE") != nullptr;
                    if (traceSource && inputTex != handles::INVALID_RESOURCE) {
                        PRIMAL_LOG_STREAM(Info, "Render") << "[NeuralPresent] FinalBlit source="
                            << res->GetName() << std::endl;
                    }
                }
            }

            if (!cmd || inputTex == handles::INVALID_RESOURCE) return;
            Draw(cmd, targetPipeline, descriptor_sets_[cbIdx], inputTex, inputs.render_width, inputs.render_height);
            if (inputs.draw_recorded) *inputs.draw_recorded = true;
        }
    );
}

} // namespace prism::graphics

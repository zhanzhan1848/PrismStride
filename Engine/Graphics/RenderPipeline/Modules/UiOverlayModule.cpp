#include "UiOverlayModule.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderGraph/RenderGraphBuilder.h"
#include "Engine/Common/CoreLogStream.h"

#include <cstring>
#include <string>
#include <vector>

namespace prism::graphics
{
    using namespace rhi;
    using namespace rendergraph;

    namespace
    {
        // Metal：复用 fullscreen triangle + 采样 UI 纹理（alpha 混合由 PSO 完成）。
        static const char* kUiOverlayMetal = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct VSOut { float4 position [[position]]; float2 uv; };
vertex VSOut ui_overlay_vs(uint vid [[vertex_id]]) {
    VSOut o;
    float2 p = float2((vid << 1) & 2, vid & 2);
    o.position = float4(p * 2.0f - 1.0f, 0.0f, 1.0f);
    o.uv = float2(p.x, 1.0f - p.y);
    return o;
}
fragment float4 ui_overlay_fs(VSOut in [[stage_in]],
                              texture2d<float> src [[texture(0)]],
                              sampler smp [[sampler(1)]]) {
    return src.sample(smp, in.uv);
}
)MSL";

        struct DescData
        {
            u32 binding;
            DescriptorType type;
            ResourceHandle resource;
            SamplerHandle sampler;
            u32 count = 1;
        };

        void UpdateDesc(RHIDeviceBase* device, DescriptorSetHandle set, const DescData* params, u32 count)
        {
            std::vector<WriteDescriptorSet> writes(count);
            std::vector<DescriptorImageInfo> imageInfos(count);
            for (u32 i = 0; i < count; ++i)
            {
                writes[i].dstSet = set;
                writes[i].dstBinding = params[i].binding;
                writes[i].descriptorCount = params[i].count;
                writes[i].descriptorType = params[i].type;
                if (params[i].type == DescriptorType::Sampler)
                {
                    imageInfos[i].sampler = params[i].sampler;
                    imageInfos[i].imageView = handles::INVALID_RESOURCE;
                    imageInfos[i].imageLayout = ResourceState::Unknown;
                }
                else
                {
                    imageInfos[i].imageView = params[i].resource;
                    imageInfos[i].imageLayout = ResourceState::ShaderResource;
                }
                writes[i].imageInfo = &imageInfos[i];
            }
            device->UpdateDescriptorSets(count, writes.data());
        }
    }

    bool UiOverlayModule::Initialize(RHIDeviceBase* device, ShaderHandle fullscreen_vs,
                                     const std::vector<u8>& pixel_shader)
    {
        Shutdown();
        if (!device) return false;
        device_ = device;

        DescriptorSetLayoutBinding bindings[] = {
            { 0, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr },
            { 1, DescriptorType::Sampler, 1, ShaderStage::Pixel, nullptr }
        };
        set_layout_ = device->CreateDescriptorSetLayout({ 2, bindings });
        layout_ = device->CreatePipelineLayout({ 1, &set_layout_ });
        for (int i = 0; i < 3; ++i)
            descriptor_sets_[i] = device->CreateDescriptorSet({ set_layout_ });

        SamplerDesc samplerDesc{};
        samplerDesc.minFilter = FilterMode::Linear;
        samplerDesc.magFilter = FilterMode::Linear;
        samplerDesc.mipFilter = FilterMode::Nearest;
        samplerDesc.addressU = TextureAddressMode::Clamp;
        samplerDesc.addressV = TextureAddressMode::Clamp;
        samplerDesc.addressW = TextureAddressMode::Clamp;
        sampler_ = device->CreateSampler(samplerDesc);

        // The Metal shader pair uses its own UV convention. Vulkan and D3D12
        // share the fullscreen blit vertex shader and sample unmodified alpha.
        if (device->GetPlatform() == RHIPlatform::Metal)
        {
            const std::string src(kUiOverlayMetal);
            vs_ = device->CreateShader(src.data(), src.size(), ShaderStage::Vertex, "ui_overlay_vs");
            ps_ = device->CreateShader(src.data(), src.size(), ShaderStage::Pixel, "ui_overlay_fs");
            owns_vs_ = vs_ != handles::INVALID_SHADER;
            if (vs_ != handles::INVALID_SHADER && ps_ != handles::INVALID_SHADER)
                PRIMAL_LOG_STREAM(Info, "Render") << "[UiOverlay] Metal shaders ready" << std::endl;
            else
                PRIMAL_LOG_STREAM(Error, "Render") << "[UiOverlay] Metal shader create failed" << std::endl;
        }
        else if (!pixel_shader.empty())
        {
            vs_ = fullscreen_vs;
            ps_ = device->CreateShader(pixel_shader.data(), pixel_shader.size(), ShaderStage::Pixel, "main");
        }
        return true;
    }

    void UiOverlayModule::Shutdown()
    {
        if (!device_) return;
        if (texture_ != handles::INVALID_RESOURCE)
        {
            device_->DestroyTexture(texture_);
            texture_ = handles::INVALID_RESOURCE;
        }
        if (pipeline_ != handles::INVALID_PIPELINE)
        {
            device_->DestroyPipeline(pipeline_);
            pipeline_ = handles::INVALID_PIPELINE;
        }
        for (auto& set : descriptor_sets_)
        {
            if (set != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(set);
            set = handles::INVALID_DESCRIPTOR_SET;
        }
        if (layout_ != handles::INVALID_PIPELINE_LAYOUT)
        {
            device_->DestroyPipelineLayout(layout_);
            layout_ = handles::INVALID_PIPELINE_LAYOUT;
        }
        if (set_layout_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT)
        {
            device_->DestroyDescriptorSetLayout(set_layout_);
            set_layout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
        }
        if (sampler_ != handles::INVALID_SAMPLER)
        {
            device_->DestroySampler(sampler_);
            sampler_ = handles::INVALID_SAMPLER;
        }
        if (ps_ != handles::INVALID_SHADER)
        {
            device_->DestroyShader(ps_);
            ps_ = handles::INVALID_SHADER;
        }
        if (owns_vs_ && vs_ != handles::INVALID_SHADER)
            device_->DestroyShader(vs_);
        vs_ = handles::INVALID_SHADER;
        owns_vs_ = false;
        device_ = nullptr;
        tex_w_ = tex_h_ = 0;
        pipeline_format_ = DataFormat::Unknown;
    }

    void UiOverlayModule::PrepareCpuRaster()
    {
        cpu_image_.width = static_cast<int>(width_);
        cpu_image_.height = static_cast<int>(height_);
        if (!draw_list_)
        {
            cpu_image_.rgba.clear();
            cpu_dirty_ = false;
            return;
        }
        ui::RasterizeUiDrawList(*draw_list_, cpu_image_, 0x00000000u, atlas_, images_);
        cpu_dirty_ = true;
    }

    bool UiOverlayModule::UploadCpuImage()
    {
        if (!cpu_dirty_) return texture_ != handles::INVALID_RESOURCE;
        if (!device_ || ps_ == handles::INVALID_SHADER || vs_ == handles::INVALID_SHADER ||
            cpu_image_.rgba.empty()) return false;
        const u32 w = static_cast<u32>(cpu_image_.width);
        const u32 h = static_cast<u32>(cpu_image_.height);

        if (texture_ == handles::INVALID_RESOURCE || tex_w_ != w || tex_h_ != h)
        {
            if (texture_ != handles::INVALID_RESOURCE)
            {
                device_->DestroyTexture(texture_);
                texture_ = handles::INVALID_RESOURCE;
            }
            TextureDesc td{};
            td.size = { w, h, 1 };
            td.mipLevels = 1;
            td.arraySize = 1;
            td.format = DataFormat::RGBA8_UNorm;
            td.type = TextureType::Texture2D;
            td.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
            td.memoryUsage = GPUMemoryUsage::Dynamic;
            td.name = "UiOverlay";
            texture_ = device_->CreateTexture(td);
            tex_w_ = w;
            tex_h_ = h;
            if (texture_ == handles::INVALID_RESOURCE) return false;
        }

        TextureRegionUpdate region{};
        region.width = w;
        region.height = h;
        region.depth = 1;
        if (!device_->UpdateTextureRegion(texture_, cpu_image_.rgba.data(), cpu_image_.rgba.size(), region))
            return false;
        cpu_dirty_ = false;
        return true;
    }

    bool UiOverlayModule::PrepareTarget(DataFormat format)
    {
        // The layout owns the raster dimensions. Different camera targets scale
        // that same texture in Draw, without replacing it during recording.
        if (!HasContent() || cpu_dirty_ || texture_ == handles::INVALID_RESOURCE) return false;
        if (pipeline_ == handles::INVALID_PIPELINE || pipeline_format_ != format)
        {
            if (pipeline_ != handles::INVALID_PIPELINE)
            {
                device_->DestroyPipeline(pipeline_);
                pipeline_ = handles::INVALID_PIPELINE;
            }
            GraphicsPipelineDesc pd{};
            pd.layout = layout_;
            pd.vertexShader = vs_;
            pd.pixelShader = ps_;
            pd.renderTargetFormats[0] = format;
            pd.renderTargetCount = 1;
            pd.depthStencilFormat = DataFormat::Unknown;
            pd.enableDepthTest = false;
            pd.enableDepthWrite = false;
            pd.cullMode = CullMode::None;
            pd.enableBlend = true;
            pd.srcColorBlendFactor = BlendFactor::SrcAlpha;
            pd.dstColorBlendFactor = BlendFactor::InvSrcAlpha;
            pd.colorBlendOp = BlendOp::Add;
            pd.srcAlphaBlendFactor = BlendFactor::One;
            pd.dstAlphaBlendFactor = BlendFactor::InvSrcAlpha;
            pd.alphaBlendOp = BlendOp::Add;
            pd.vertexAttributes.clear();
            pd.vertexBindings.clear();
            pipeline_ = device_->CreateGraphicsPipeline(pd);
            pipeline_format_ = format;
        }
        return pipeline_ != handles::INVALID_PIPELINE && texture_ != handles::INVALID_RESOURCE;
    }

    void UiOverlayModule::Draw(RHICommandBuffer* cmd, u32 frame_index, u32 width, u32 height)
    {
        const auto set = descriptor_sets_[frame_index % 3];
        DescData params[] = {
            {0, DescriptorType::SampledImage, texture_, handles::INVALID_SAMPLER},
            {1, DescriptorType::Sampler, handles::INVALID_RESOURCE, sampler_},
        };
        UpdateDesc(device_, set, params, 2);
        cmd->SetViewport({{0, 0}, {static_cast<float>(width), static_cast<float>(height)}, 0, 1});
        cmd->SetScissor({{0, 0}, {width, height}});
        cmd->BindGraphicsPipeline(pipeline_);
        cmd->BindDescriptorSets(PipelineBindPoint::Graphics, layout_, 0, 1, &set, 0, nullptr);
        cmd->Draw(3, 0, 1, 0);
    }

    void UiOverlayModule::Render(RHICommandBuffer* cmd, ResourceHandle target, u32 frame_index,
                                 u32 width, u32 height, DataFormat format)
    {
        if (!PrepareTarget(format)) return;
        RenderPassDesc pass{};
        pass.colorAttachments.resize(1);
        auto& color = pass.colorAttachments[0];
        color.texture = target;
        color.format = format;
        color.loadOp = LoadAction::Load;
        color.storeOp = StoreAction::Store;
        cmd->BeginRenderPass(pass);
        Draw(cmd, frame_index, width, height);
        cmd->EndRenderPass();
    }

    void UiOverlayModule::AddPass(RenderGraph& graph, const UiOverlayInputs& inputs)
    {
        if (!PrepareTarget(inputs.output_format)) return;

        struct PassData { RGResourceHandle output; };
        const u32 cbIdx = inputs.current_buffer_index;
        const u32 rw = inputs.render_width > 0 ? inputs.render_width : width_;
        const u32 rh = inputs.render_height > 0 ? inputs.render_height : height_;

        graph.AddPass<PassData>(
            "UiOverlay",
            RGPassType::Graphics,
            RGPassCategory::PostProcess,
            [inputs](PassData& data, RenderGraphBuilder& builder) {
                if (inputs.blit_output_rg.IsValid())
                    builder.Read(inputs.blit_output_rg, ResourceState::RenderTarget);
                data.output = builder.Write(inputs.backbuffer_rg, ResourceState::RenderTarget);
                RGRenderPassDesc rp;
                rp.colors.push_back({
                    .texture = data.output,
                    .loadOp = LoadAction::Load,
                    .storeOp = StoreAction::Store,
                    .clearColor = { math::v4{ 0, 0, 0, 1 } }
                });
                builder.DeclareRenderPass(rp);
            },
            [this, cbIdx, rw, rh](const PassData&, RenderGraphContext& ctx) {
                Draw(ctx.cmdBuffer, cbIdx, rw, rh);
            });
    }
}

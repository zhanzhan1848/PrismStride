#pragma once
// runtime-ui S1：ACES ToneMapping / FinalBlit 之后的极薄 UI 叠绘模块。
// CPU：UiDrawList → 软件栅格；GPU：上传 RGBA8 纹理并以 alpha 混合叠到 backbuffer。
// Metal 使用内嵌着色器；Vulkan 和 D3D12 复用最终拷贝顶点着色器。
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RenderGraph/RenderGraphDefinitions.h"
#include "UI/UiDrawList.h"
#include "UI/UiFontAtlas.h"
#include "UI/UiImageStore.h"
#include "UI/UiSoftwareRaster.h"

#include <cstdint>
#include <vector>

namespace prism::graphics
{
    namespace rendergraph { class RenderGraph; }

    struct UiOverlayInputs
    {
        rendergraph::RGResourceHandle backbuffer_rg;
        rendergraph::RGResourceHandle blit_output_rg; // 排序依赖
        u32 current_buffer_index = 0;
        u32 render_width = 0;
        u32 render_height = 0;
        rhi::DataFormat output_format = rhi::DataFormat::BGRA8_UNorm;
    };

    class UiOverlayModule
    {
    public:
        bool Initialize(rhi::RHIDeviceBase* device, rhi::ShaderHandle fullscreen_vs,
                        const std::vector<u8>& pixel_shader);
        void Shutdown();
        bool IsInitialized() const { return device_ != nullptr; }
        bool GpuReady() const { return pipeline_ != rhi::handles::INVALID_PIPELINE; }

        void SetDrawList(const ui::UiDrawList* list) { draw_list_ = list; }
        void SetFontAtlas(const ui::UiFontAtlas* atlas) { atlas_ = atlas; }
        void SetImageStore(const ui::UiImageStore* images) { images_ = images; }
        const ui::UiDrawList* DrawList() const { return draw_list_; }
        const ui::UiFontAtlas* FontAtlas() const { return atlas_; }
        const ui::UiImageStore* ImageStore() const { return images_; }

        void SetViewport(std::uint32_t width, std::uint32_t height)
        {
            width_ = width > 0 ? width : 1;
            height_ = height > 0 ? height : 1;
        }
        std::uint32_t Width() const { return width_; }
        std::uint32_t Height() const { return height_; }

        bool HasContent() const
        {
            return draw_list_ && !draw_list_->Commands().empty();
        }

        /// 将当前 DrawList 栅格化到 CPU 缓冲（供 GPU 上传与 TGA dump）。
        void PrepareCpuRaster();
        bool UploadCpuImage();
        const ui::UiSoftwareImage& CpuImage() const { return cpu_image_; }

        void AddPass(rendergraph::RenderGraph& graph, const UiOverlayInputs& inputs);
        void Render(rhi::RHICommandBuffer* cmd, rhi::ResourceHandle target, u32 frame_index,
                    u32 width, u32 height, rhi::DataFormat format);

    private:
        bool PrepareTarget(rhi::DataFormat format);
        void Draw(rhi::RHICommandBuffer* cmd, u32 frame_index, u32 width, u32 height);

        rhi::RHIDeviceBase* device_ = nullptr;
        rhi::ShaderHandle vs_{ rhi::handles::INVALID_SHADER };
        rhi::ShaderHandle ps_{ rhi::handles::INVALID_SHADER };
        bool owns_vs_ = false;
        rhi::PipelineHandle pipeline_{ rhi::handles::INVALID_PIPELINE };
        rhi::PipelineLayoutHandle layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
        rhi::DescriptorSetLayoutHandle set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
        rhi::DescriptorSetHandle descriptor_sets_[3]{
            rhi::handles::INVALID_DESCRIPTOR_SET,
            rhi::handles::INVALID_DESCRIPTOR_SET,
            rhi::handles::INVALID_DESCRIPTOR_SET
        };
        rhi::SamplerHandle sampler_{ rhi::handles::INVALID_SAMPLER };
        rhi::ResourceHandle texture_{ rhi::handles::INVALID_RESOURCE };
        u32 tex_w_ = 0;
        u32 tex_h_ = 0;
        rhi::DataFormat pipeline_format_ = rhi::DataFormat::Unknown;

        const ui::UiDrawList* draw_list_ = nullptr;
        const ui::UiFontAtlas* atlas_ = nullptr;
        const ui::UiImageStore* images_ = nullptr;
        std::uint32_t width_ = 1;
        std::uint32_t height_ = 1;
        ui::UiSoftwareImage cpu_image_{};
        bool cpu_dirty_ = false;
    };
}

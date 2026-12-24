#pragma once

#include "Graphics/Lumen/GICacheView.h"
#include "Graphics/Scene/WorldLightBinding.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include <functional>

namespace primal::graphics {
namespace rendergraph { class RenderGraph; }
struct FusionInputs;

// Fixed-depth diffuse irradiance. One bounce remains the default.
// A single workgroup integrates a receiver on a coarse raster grid.
class WorldBounceReference {
public:
    enum class Order { One, Second, Combined, Third };
    static Order RequestedOrder();
    static bool CacheRequested();
    bool Initialize(rhi::RHIDeviceBase& device, rhi::ShaderHandle shader, u32 width, u32 height, u32 samples,
                    u32 spacing, rhi::ShaderHandle reconstructShader, Order order, u32 cacheSlotLimit);
    bool MultiBounceConfigured() const { return IsEnabled() && depth_flags_ != 0; }
    bool ReusesStaticInputs() const { return IsEnabled() && reuse_; }
    void Invalidate();
    void ResolveRecording(bool completed);
    void Shutdown(rhi::RHIDeviceBase& device);
    bool IsEnabled() const { return pipeline_ != rhi::handles::INVALID_PIPELINE; }
    void AddPass(rendergraph::RenderGraph& graph, FusionInputs& fusion,
                 const WorldLightBinding& lights, const lumen::SurfaceCacheView& cache,
                 rhi::ResourceHandle normalAtlas, rhi::ResourceHandle depth, rhi::ResourceHandle normal,
                 rendergraph::RGResourceHandle depthRG, rendergraph::RGResourceHandle normalRG,
                 rendergraph::RGResourceHandle cacheRG,
                 const std::function<bool(math::v2&)>& jitterProvider);
private:
    struct CacheStage {
        rhi::ResourceHandle uniform{rhi::handles::INVALID_RESOURCE};
        rhi::DescriptorSetHandle set{rhi::handles::INVALID_DESCRIPTOR_SET};
    };
    struct Slot {
        rhi::ResourceHandle texture{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle work{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle uniform{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle reconstructed{rhi::handles::INVALID_RESOURCE};
        rhi::DescriptorSetHandle reconstruct_set{rhi::handles::INVALID_DESCRIPTOR_SET};
        rhi::DescriptorSetHandle set{rhi::handles::INVALID_DESCRIPTOR_SET};
    };
    rhi::RHIDeviceBase* device_{};
    rhi::DescriptorSetLayoutHandle set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::PipelineLayoutHandle layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::PipelineHandle pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::ShaderHandle shader_{rhi::handles::INVALID_SHADER};
    rhi::TextureDesc output_desc_{};
    rhi::TextureDesc reconstruct_desc_{};
    rhi::ShaderHandle reconstruct_shader_{rhi::handles::INVALID_SHADER};
    rhi::PipelineHandle reconstruct_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineLayoutHandle reconstruct_layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::DescriptorSetLayoutHandle reconstruct_set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    struct Phase {
        math::m4x4 inverse_view_projection{};
        math::v2 jitter{};
        u64 scene_epoch{}, capture_revision{};
        rhi::ResourceHandle material{}, sky{};
        bool valid{};
    };
    Phase phases_[16]{};
    math::m4x4 previous_camera_{};
    bool have_camera_{};
    rhi::ResourceHandle cache_buffer_{rhi::handles::INVALID_RESOURCE};
    // Only the synchronous owner may share work storage across frame slots.
    struct CacheRevision {
        u64 scene_epoch{}, capture_revision{};
        rhi::ResourceHandle material{}, sky{};
        bool operator==(const CacheRevision&) const = default;
    } revision_{};
    CacheStage cache_stages_[4]{};
    rhi::ResourceHandle radiance_work_{rhi::handles::INVALID_RESOURCE};
    u32 capacity_{}, updates_{}, generation_{}, sequence_{1};
    bool published_{}, pending_{};
    u64 WorkBytes() const;
    void ReleaseRadianceCache(rhi::RHIDeviceBase& device);
    bool audit_rays_{};
    u32 depth_flags_{};
    bool reuse_{};
    bool fine_field_{};
    u32 samples_{};
    Slot slots_[3]{};
};
}

#pragma once

#include "HZBSystem.h"
#include "../RHI/Core/RHIMath.h"
#include <span>
#include <vector>

namespace prism::graphics::nanite {

// Same-view Vulkan Player depth used only by this frame's cluster culling.
// Prepare once after the physical slot's wait. No cross-frame depth reuse.
class StaticOccluderDepth {
public:
    StaticOccluderDepth() = default;
    DISABLE_COPY_AND_MOVE(StaticOccluderDepth);
    ~StaticOccluderDepth() { Shutdown(); }

    bool Prepare(rhi::RHIDeviceBase* device, u32 width, u32 height, u32 slot,
                 const rhi::math::m4x4& view, const rhi::math::m4x4& projection,
                 rhi::math::v2 jitter, std::span<const u32> segments, bool reuseResources = false);
    bool Raster(rhi::RHICommandBuffer* cmd, u32 slot);
    bool Reduce(rhi::RHICommandBuffer* cmd, u32 slot);
    // The handle is available during graph setup. Consume only after Reduce succeeds.
    rhi::ResourceHandle Texture(u32 slot) const;
    u32 MipCount() const { return mip_count_; }
    void Shutdown();

private:
    struct Frame {
        HZBSystem pyramid;
        rhi::ResourceHandle depth{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle camera{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle ids{rhi::handles::INVALID_RESOURCE};
        rhi::DescriptorSetHandle set{rhi::handles::INVALID_DESCRIPTOR_SET};
        std::array<rhi::ResourceHandle, 6> geometry{};
        std::vector<u32> uploaded;
        rhi::ResourceHandle boundIds{rhi::handles::INVALID_RESOURCE};
        bool reuseResources{};
        u32 capacity{}, count{};
        const rhi::RHICommandBuffer* raster_command{};
    };

    bool InitPipeline();
    bool EnsureImages(Frame& frame, u32 width, u32 height);

    std::array<Frame, 3> frames_;
    rhi::RHIDeviceBase* device_{};
    rhi::DescriptorSetLayoutHandle bindings_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::PipelineLayoutHandle layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::PipelineHandle pipeline_{rhi::handles::INVALID_PIPELINE};
    u32 mip_count_{};
};

} // namespace prism::graphics::nanite

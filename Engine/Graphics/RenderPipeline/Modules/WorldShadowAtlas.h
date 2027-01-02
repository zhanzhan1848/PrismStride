#pragma once

#include "Graphics/RenderGraph/RenderGraphDefinitions.h"
#include "Graphics/Scene/WorldLightSnapshot.h"
#include <array>

namespace prism::graphics {
class RenderSceneSnapshot;
namespace rhi { class RHIDeviceBase; }
namespace rendergraph { class RenderGraph; }
namespace nanite { class GPUDrivenDrawPipeline; }

struct WorldShadowPages {
    rendergraph::RGResourceHandle depth_rg{};
    rhi::ResourceHandle depth{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle views{rhi::handles::INVALID_RESOURCE};
    u32 count{};
    bool failed{}; // An allocated view could not be supplied. No eligible light is a valid empty result.
};

class WorldShadowAtlas {
public:
    // Page residency belongs to the completed physical frame slot.
    // Every remaining light continues to use the scene BVH.
    static constexpr u32 kPages = 16, kPageSize = 256, kColumns = 4;
    bool Prepare(rhi::RHIDeviceBase& device, const RenderSceneSnapshot& snapshot,
                 std::span<const WorldLightRecord> lights, u32 slot, u32 budget);
    WorldShadowPages AddPass(rendergraph::RenderGraph& graph, nanite::GPUDrivenDrawPipeline& draw,
                             const RenderSceneSnapshot& snapshot, std::span<const WorldLightRecord> lights,
                             u32 slot, u32 budget, u64 geometry_epoch, u64 geometry_digest);
    void Shutdown(rhi::RHIDeviceBase& device);

private:
    struct PageKey {
        std::array<float,16> projection{};
        u32 entity{}, face{}, type{};
        u64 lodConfigKey{};
        bool operator==(const PageKey&) const = default;
    };
    struct Slot {
        std::array<PageKey,kPages> resident{};
        u64 geometry_epoch{}, geometry_digest{};
        rhi::ResourceHandle mask_table{rhi::handles::INVALID_RESOURCE};
        u32 resident_count{};
        rhi::ResourceHandle atlas{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle views{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle uniforms{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle clusters{rhi::handles::INVALID_RESOURCE};
        u32 cluster_capacity{};
        bool identity_stream{};
        std::array<rhi::DescriptorSetHandle, kPages> sets;
        Slot() { sets.fill(rhi::handles::INVALID_DESCRIPTOR_SET); }
    };
    static bool CreateAtlas(rhi::RHIDeviceBase& device, Slot& slot);
    std::array<Slot, 3> slots_;
    u32 map_frames_{};
};
} // namespace prism::graphics

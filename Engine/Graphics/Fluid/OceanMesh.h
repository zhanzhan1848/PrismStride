#pragma once

#include "Fluid/OceanSurface.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include <array>
#include <optional>
#include <vector>

namespace prism::graphics::rhi { class RHICommandBuffer; }
namespace prism::graphics { class RenderScene; }

namespace prism::graphics::fluid {

struct OceanGridDesc {
    float minX{-100.0f};
    float maxX{100.0f};
    float minZ{-100.0f};
    float maxZ{100.0f};
    float baseY{0.0f};
    float depthMeters{100.0f};
    float flowX{0.0f};
    float flowZ{0.0f};
    u32 resolution{128}; // cells per side; 2..256
    std::vector<::prism::fluid::OceanWave> waves;
    std::optional<::prism::fluid::OceanFlowMap> flowMap;
};

struct OceanGridVertex {
    std::array<float, 3> position{};
    std::array<float, 3> normal{};
    std::array<float, 2> uv{};
};

struct OceanGridData {
    std::vector<OceanGridVertex> vertices;
    std::vector<u32> indices;
};

// Builds a deterministic finite, world-space grid sampled at `seconds`.
// Invalid inputs fail without changing `out`.
bool BuildOceanGrid(const OceanGridDesc& desc, double seconds, OceanGridData& out);

// CPU mesh publisher for ForwardSceneRenderer's blended ForwardWater pass.
// Create one instance for the lifetime of the renderer. PublishFrame must be
// called for the same frame index used by the renderer; it writes that frame's
// triple-buffer slot and records the Host->draw visibility barrier.
class OceanMesh {
public:
    OceanMesh() = default;
    OceanMesh(const OceanMesh&) = delete;
    OceanMesh& operator=(const OceanMesh&) = delete;
    ~OceanMesh() = default; // call Shutdown explicitly while device/scene live

    bool Initialize(rhi::RHIDeviceBase* device, RenderScene* scene,
                    const OceanGridDesc& desc);
    bool PublishFrame(rhi::RHIDeviceBase* device, RenderScene* scene,
                      rhi::RHICommandBuffer* command, u32 frameIndex,
                      double seconds, std::span<const ::prism::fluid::OceanSample> samples = {});
    // Must be called after the GPU has completed use of all three slots.
    void Shutdown(rhi::RHIDeviceBase* device, RenderScene* scene);

    const OceanGridData& CpuData() const { return cpu_data_; }
    bool IsInitialized() const { return initialized_; }
    bool HasPublishedFrame(u32 frameIndex) const { return published_[frameIndex % 3]; }
    double PublishedSeconds(u32 frameIndex) const { return published_seconds_[frameIndex % 3]; }
    rhi::ResourceHandle VertexBuffer(u32 frameIndex) const { return vertex_buffers_[frameIndex % 3]; }
    rhi::ResourceHandle IndexBuffer(u32 frameIndex) const { return index_buffers_[frameIndex % 3]; }
    u32 IndexCount() const { return index_count_; }

private:
    OceanGridDesc desc_{};
    OceanGridData cpu_data_{};
    rhi::ResourceHandle vertex_buffers_[3]{rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle index_buffers_[3]{rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    bool published_[3]{};
    double published_seconds_[3]{};
    u32 index_count_{0};
    bool initialized_{false};
};

} // namespace prism::graphics::fluid

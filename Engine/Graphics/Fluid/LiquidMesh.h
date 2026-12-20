#pragma once

#include "Engine/Fluid/LiquidSurfaceMesh.h"
#include "Graphics/RHI/Core/RHIDevice.h"

#include <array>
#include <cstdint>

namespace prism::graphics::rhi { class RHICommandBuffer; }

namespace prism::graphics::fluid {

// Triple-buffered GPU publisher for a dynamically reconstructed liquid surface.
// The caller must wait for the selected frame slot before PublishFrame so that
// a growth reallocation cannot retire buffers still in flight.
class LiquidMesh {
public:
    LiquidMesh() = default;
    LiquidMesh(const LiquidMesh&) = delete;
    LiquidMesh& operator=(const LiquidMesh&) = delete;

    bool Initialize(rhi::RHIDeviceBase* device);
    bool PublishFrame(rhi::RHIDeviceBase* device,
                      rhi::RHICommandBuffer* command,
                      std::uint32_t frameIndex,
                      const ::prism::fluid::LiquidSurfaceMeshData& data,
                      double seconds);
    void Shutdown(rhi::RHIDeviceBase* device);

    bool IsInitialized() const { return initialized_; }
    bool HasPublishedFrame(std::uint32_t frameIndex) const {
        const std::size_t slot = frameIndex % kFrameSlots;
        return published_[slot] && index_counts_[slot] != 0;
    }
    rhi::ResourceHandle VertexBuffer(std::uint32_t frameIndex) const {
        return vertex_buffers_[frameIndex % kFrameSlots];
    }
    rhi::ResourceHandle IndexBuffer(std::uint32_t frameIndex) const {
        return index_buffers_[frameIndex % kFrameSlots];
    }
    std::uint32_t IndexCount(std::uint32_t frameIndex) const {
        return index_counts_[frameIndex % kFrameSlots];
    }
    double PublishedSeconds(std::uint32_t frameIndex) const {
        return published_seconds_[frameIndex % kFrameSlots];
    }

private:
    static constexpr std::size_t kFrameSlots = 3;

    bool EnsureCapacity(rhi::RHIDeviceBase* device, std::size_t slot,
                        std::uint32_t vertexCount, std::uint32_t indexCount);

    std::array<rhi::ResourceHandle, kFrameSlots> vertex_buffers_{};
    std::array<rhi::ResourceHandle, kFrameSlots> index_buffers_{};
    std::array<std::uint32_t, kFrameSlots> vertex_capacities_{};
    std::array<std::uint32_t, kFrameSlots> index_capacities_{};
    std::array<std::uint32_t, kFrameSlots> index_counts_{};
    std::array<double, kFrameSlots> published_seconds_{};
    std::array<bool, kFrameSlots> published_{};
    bool initialized_{false};
};

} // namespace prism::graphics::fluid

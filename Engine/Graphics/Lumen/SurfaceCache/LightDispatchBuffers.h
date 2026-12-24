#pragma once

#include "LightDispatchSlots.h"
#include "SurfaceCacheTypes.h"
#include <cstring>

namespace prism::graphics::lumen {

// One allocation for a serialized host, or a distinct pair for every frame
// slot. The pass owns the buffers and drains the graphics queue before release.
class LightDispatchBuffers {
    struct Pair {
        rhi::ResourceHandle lights{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle dispatch{rhi::handles::INVALID_RESOURCE};
    };
    std::array<Pair, rhi::MAX_FRAMES_IN_FLIGHT> buffers_{};
    u32 count_{};

    const Pair& At(u32 slot) const { return buffers_[count_ == 1 ? 0 : slot % buffers_.size()]; }

public:
    LightDispatchBuffers() = default;
    LightDispatchBuffers(const LightDispatchBuffers&) = delete;
    LightDispatchBuffers& operator=(const LightDispatchBuffers&) = delete;

    template<class Device>
    [[nodiscard]] bool Initialize(Device& device, u32 maxCards, bool slotted) {
        if (count_ || !maxCards) return false;
        static_assert(SurfaceCacheFrameData::kSCMaxLights == SurfaceLightUpload::kMaxLights);
        const u32 count = slotted ? rhi::MAX_FRAMES_IN_FLIGHT : 1;
        rhi::BufferDesc desc{};
        desc.type = rhi::BufferType::Structured;
        desc.usage = desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        auto create = [&](auto field, u64 bytes) {
            desc.size = bytes;
            for (u32 i = 0; i < count; ++i) {
                auto& handle = buffers_[i].*field;
                handle = device.CreateBuffer(desc);
                if (handle == rhi::handles::INVALID_RESOURCE) return false;
                // Full-buffer diagnostic copies can precede a first nonempty
                // upload. Initialize the tail once, before the group is published.
                if (slotted) {
                    void* dst = device.MapBuffer(handle, 0, bytes);
                    if (!dst) return false;
                    std::memset(dst, 0, static_cast<size_t>(bytes));
                    device.UnmapBuffer(handle);
                }
            }
            return true;
        };
        if (!create(&Pair::lights, SurfaceLightUpload::kBufferBytes) ||
            !create(&Pair::dispatch, u64(maxCards) * sizeof(CardDispatchInfo))) {
            Shutdown(device);
            return false;
        }
        count_ = count;
        return true;
    }

    template<class Device>
    void Shutdown(Device& device) {
        for (auto& pair : buffers_) {
            if (pair.lights != rhi::handles::INVALID_RESOURCE) device.DestroyBuffer(pair.lights);
            if (pair.dispatch != rhi::handles::INVALID_RESOURCE) device.DestroyBuffer(pair.dispatch);
            pair = {};
        }
        count_ = 0;
    }
    rhi::ResourceHandle Light(u32 slot) const { return At(slot).lights; }
    rhi::ResourceHandle Dispatch(u32 slot) const { return At(slot).dispatch; }
};

} // namespace prism::graphics::lumen

#pragma once

#include "../RHI/Core/RHITypes.h"
#include <array>

namespace prism::graphics::nanite {

// Each level is written once and sampled by the next dispatch. Keep the
// underlying view alive for every frame slot that can still reference it.
// The owner resets the cache after draining and before releasing the parent.
class HZBMipViews {
public:
    static constexpr u32 kCapacity = 17; // mip 0 + 16 downsample dispatches
    HZBMipViews() = default;
    DISABLE_COPY_AND_MOVE(HZBMipViews);

    template<class Device>
    bool Ensure(Device& device, rhi::ResourceHandle parent, u32 levels) {
        if (parent == rhi::handles::INVALID_RESOURCE || !levels || levels > kCapacity)
            return false;
        if (count_) return parent == parent_ && levels == count_;

        rhi::TextureViewDesc desc{};
        desc.texture = parent;
        desc.viewType = rhi::TextureType::Texture2D;
        desc.format = rhi::DataFormat::R32_Float;
        desc.mipCount = 1;
        desc.firstArraySlice = 0;
        desc.arraySize = 1;
        for (; count_ < levels; ++count_) {
            desc.mostDetailedMip = count_;
            views_[count_] = device.CreateTextureView(desc);
            if (views_[count_] == rhi::handles::INVALID_RESOURCE) {
                Reset(device);
                return false;
            }
        }
        parent_ = parent;
        return true;
    }

    template<class Device>
    void Reset(Device& device) {
        while (count_) device.DestroyTexture(views_[--count_]);
        parent_ = rhi::handles::INVALID_RESOURCE;
    }

    u32 Count() const { return count_; }
    rhi::ResourceHandle operator[](u32 mip) const {
        return mip < count_ ? views_[mip] : rhi::handles::INVALID_RESOURCE;
    }

private:
    std::array<rhi::ResourceHandle, kCapacity> views_{};
    rhi::ResourceHandle parent_{rhi::handles::INVALID_RESOURCE};
    u32 count_ = 0;
};

} // namespace prism::graphics::nanite

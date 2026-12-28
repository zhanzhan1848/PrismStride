#pragma once

#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHITypes.h"

#include <cstdlib>
#include <cstring>

namespace primal::graphics::lumen {

inline bool IsSDFHwLinearRequested() {
    const char* sw = std::getenv("PRIMAL_SDF_SW_TRILINEAR");
    if (sw && std::strcmp(sw, "1") == 0) return false;
    const char* hw = std::getenv("PRIMAL_SDF_HW_LINEAR");
    return hw && std::strcmp(hw, "1") == 0;
}

inline bool IsSDFHwLinearForcedUnavailable() {
    const char* forceNo = std::getenv("PRIMAL_SDF_FORCE_NO_HW_LINEAR");
    return forceNo && std::strcmp(forceNo, "1") == 0;
}

// P9C-1: opt-in single-cascade offline SDF AABB entry/exit ray clipping.
inline bool IsSDFAabbClipRequested() {
    const char* clip = std::getenv("PRIMAL_SDF_AABB_CLIP");
    return clip && std::strcmp(clip, "1") == 0;
}

// P9B-1: allow hardware linear 3D filtering only on Vulkan scalar R16_Float
// (offline SDF) and R16_UNorm (detail SDF) after real device format-feature
// verification. RG16_Float evidence fields and R32_Float dynamic cascades
// fail-closed to software trilinear.
inline bool CanHardwareLinearFilterSDF(rhi::RHIDeviceBase* device, rhi::ResourceHandle tex) {
    if (!device || tex == rhi::handles::INVALID_RESOURCE) return false;
    if (device->GetPlatform() != rhi::RHIPlatform::Vulkan) return false;
    if (IsSDFHwLinearForcedUnavailable()) return false;
    const rhi::DataFormat fmt = device->GetTextureFormat(tex);
    if (fmt != rhi::DataFormat::R16_Float && fmt != rhi::DataFormat::R16_UNorm) return false;
    return device->SupportsTexture3DLinearFiltering(fmt);
}

inline rhi::SamplerDesc MakeSDFLinearClampSamplerDesc() {
    rhi::SamplerDesc desc{};
    desc.minFilter = rhi::FilterMode::Linear;
    desc.magFilter = rhi::FilterMode::Linear;
    desc.mipFilter = rhi::FilterMode::Nearest;
    desc.addressU = rhi::TextureAddressMode::Clamp;
    desc.addressV = rhi::TextureAddressMode::Clamp;
    desc.addressW = rhi::TextureAddressMode::Clamp;
    desc.maxAnisotropy = 1;
    desc.minLod = 0.0f;
    desc.maxLod = 0.0f;
    return desc;
}

} // namespace primal::graphics::lumen

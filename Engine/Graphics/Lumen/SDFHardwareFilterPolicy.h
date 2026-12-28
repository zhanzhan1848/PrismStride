#pragma once

#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHITypes.h"

#include <cstdlib>
#include <cstring>

namespace primal::graphics::lumen {

// P9B-1: temporary default ON on Vulkan R16_Float / R16_UNorm offline SDFs.
// Explicit PRIMAL_SDF_HW_LINEAR=0 or PRIMAL_SDF_SW_TRILINEAR=1 rolls back;
// CanHardwareLinearFilterSDF() still fail-closes on R32_Float dynamic cascades
// and devices lacking linear 3D format support.
inline bool IsSDFHwLinearRequested() {
    const char* sw = std::getenv("PRIMAL_SDF_SW_TRILINEAR");
    if (sw && std::strcmp(sw, "1") == 0) return false;
    const char* hw = std::getenv("PRIMAL_SDF_HW_LINEAR");
    if (hw && std::strcmp(hw, "0") == 0) return false;
    return true;
}

inline bool IsSDFHwLinearForcedUnavailable() {
    const char* forceNo = std::getenv("PRIMAL_SDF_FORCE_NO_HW_LINEAR");
    return forceNo && std::strcmp(forceNo, "1") == 0;
}

// P9C-1: temporary default ON for single-cascade offline SDF AABB entry/exit
// ray clipping (PRIMAL_SDF_AABB_CLIP=0 rolls back).
inline bool IsSDFAabbClipRequested() {
    const char* clip = std::getenv("PRIMAL_SDF_AABB_CLIP");
    if (clip && std::strcmp(clip, "0") == 0) return false;
    return true;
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

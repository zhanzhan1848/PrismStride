/**
 * @file VulkanCaptureBridge.cpp
 * @brief RHICaptureBridge 的 Vulkan 特化（F0-11）
 * @details 后端目录内的 static_cast 合法域（F0-12 门禁白名单不适用于
 *          Platforms/* 自身）。查询路径与旧 LumenCompareCapture 直查完全
 *          一致（GetTexture -> GetNativeImage -> GetTextureDesc ->
 *          GetTextureSize），仅搬到本目录执行——Vulkan 行为零变化。
 */

#include "Graphics/RenderGraph/RHICaptureBridge.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN

#include "VulkanDevice.h"
#include "VulkanTexture.h"
#include "third_party/VulkanMemoryAllocator/include/vk_mem_alloc.h"
#include "Graphics/RenderGraph/P0GraphMemory.h"
#include "VulkanBackendLinks.h"

namespace prism::graphics::rhicapture {

namespace {

bool ResolveTextureVulkan(rhi::RHIDeviceBase& base, rhi::ResourceHandle handle,
                          TextureResolve& out) {
    if (base.GetPlatform() != rhi::RHIPlatform::Vulkan) return false;
    auto& device = static_cast<rhi::VulkanDevice&>(base);
    auto* texture = device.GetTexture(handle);
    if (!texture) {
        // 未解析为纹理：调用方按 buffer 路径处理（GetBufferByteSize 虚接口）。
        return false;
    }
    out.isTexture = true;
    out.hasNativeImage = texture->GetNativeImage() != VK_NULL_HANDLE;
    out.desc = texture->GetTextureDesc();
    device.GetTextureSize(handle, out.width, out.height);
    return true;
}

// 静态注册：capture 层经 RHICaptureBridge 分派，无需 include 后端头。
const bool kVulkanTextureResolverRegistered =
    (RegisterTextureResolver(rhi::RHIPlatform::Vulkan, &ResolveTextureVulkan), true);

// Read-only queries, invoked only by the explicit P0 main-graph observer.
bool ResolveGraphMemory(rhi::RHIDeviceBase& base, rhi::ResourceHandle handle,
                        bool isTexture, GraphMemory& out) {
    if (base.GetPlatform() != rhi::RHIPlatform::Vulkan) return false;
    auto& device = static_cast<rhi::VulkanDevice&>(base);
    VmaAllocation allocation{};
    VkMemoryRequirements requirements{};
    if (isTexture) {
        auto* texture = device.GetTexture(handle);
        if (!texture || !texture->GetNativeImage()) return false;
        out.object = (u64)(uintptr_t)texture->GetNativeImage();
        out.layout = static_cast<u32>(texture->GetCurrentLayout());
        out.hasLayout = true; // tracked mip zero at encode end, not a GPU observation
        allocation = texture->GetAllocation();
        if (!allocation || texture->IsView()) return true;
        VkMemoryDedicatedRequirements dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        VkMemoryRequirements2 details{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &dedicated};
        VkImageMemoryRequirementsInfo2 image{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2};
        image.image = texture->GetNativeImage();
        vkGetImageMemoryRequirements2(device.GetNativeDevice(), &image, &details);
        requirements = details.memoryRequirements;
        out.requirementsBytes = requirements.size;
        out.memoryTypeBits = requirements.memoryTypeBits;
        out.dedicatedRequired = dedicated.requiresDedicatedAllocation;
        out.dedicatedPreferred = dedicated.prefersDedicatedAllocation;
    } else {
        if (handle > UINT32_MAX) return false; // Vulkan buffer lookup truncates to u32.
        // The public diagnostic exposes the allocation only. Do not infer
        // VkBuffer or its required alignment from the allocation offset.
        allocation = device.GetBufferAllocation(handle);
        if (!allocation) return false;
    }
    out.allocation = (u64)(uintptr_t)allocation;
    VmaAllocationInfo2 info{};
    vmaGetAllocationInfo2(device.GetVmaAllocator(), allocation, &info);
    out.block = (u64)(uintptr_t)info.allocationInfo.deviceMemory;
    out.offset = info.allocationInfo.offset;
    out.bytes = info.allocationInfo.size;
    out.blockBytes = info.blockSize;
    out.dedicatedAllocation = info.dedicatedMemory;
    out.alignment = requirements.alignment;
    out.memoryType = info.allocationInfo.memoryType;
    return true;
}

const bool kGraphMemoryRegistered =
    (GraphMemorySlot(rhi::RHIPlatform::Vulkan) = &ResolveGraphMemory, true);

} // namespace

} // namespace prism::graphics::rhicapture

namespace prism::graphics::rhi {

/// 链接锚点（见 VulkanBackendLinks.h）：静态注册对象无符号引用时会被
/// 链接器从静态库裁剪，注册静默丢失（2026-11-03 实测）。引用本 TU 的
/// 静态对象即可强制链接器拉入整个翻译单元。幂等。
void EnsureVulkanCaptureBridgeLinked() {
    (void)rhicapture::kVulkanTextureResolverRegistered;
    (void)rhicapture::kGraphMemoryRegistered;
}

} // namespace prism::graphics::rhi

#endif // defined(ENABLE_VULKAN) && ENABLE_VULKAN

#pragma once

#include "Engine/Common/CoreLogStream.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include <cstdint>
#include <vector>

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "Graphics/RHI/Platforms/Vulkan/VulkanDevice.h"
#include "third_party/VulkanMemoryAllocator/include/vk_mem_alloc.h"
#endif
#if defined(__APPLE__)
#include "Graphics/RHI/Platforms/Metal/MetalDevice.h"
#endif
#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12
#include "Graphics/RHI/Platforms/D3D12/D3D12Device.h"
#endif

namespace p6 {
using namespace primal::graphics::rhi;

// Count the independently releasable allocation, including native alignment.
inline std::uint64_t blockBytes(RHIDeviceBase* device, ResourceHandle handle) {
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    if (device->GetPlatform() == RHIPlatform::Vulkan) {
        auto* vk = static_cast<VulkanDevice*>(device);
        auto* texture = vk->GetTexture(handle);
        if (!texture || !texture->OwnsImage() || !texture->GetAllocation()) return 0;
        VmaAllocationInfo2 info{};
        vmaGetAllocationInfo2(vk->GetVmaAllocator(), texture->GetAllocation(), &info);
        return info.dedicatedMemory ? info.blockSize : 0;
    }
#endif
#if defined(__APPLE__)
    if (device->GetPlatform() == RHIPlatform::Metal) {
        auto* texture = static_cast<MetalDevice*>(device)->GetTexture(handle);
        auto* native = texture ? texture->GetNativeTexture() : nullptr;
        return native && !native->heap() && !native->parentTexture() ? native->allocatedSize() : 0;
    }
#endif
#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12
    if (device->GetPlatform() == RHIPlatform::D3D12) {
        auto* texture = static_cast<D3D12Device*>(device)->GetTexture(handle);
        if (!texture) return 0;
        const bool independent = device->GetDesc().enableSparse2D ? texture->IsTiled() : texture->IsCommitted();
        return independent ? texture->AllocSize() : 0;
    }
#endif
    return 0;
}

// Sample immediately before and after retirement. These device/allocator totals
// also include objects outside the VT pool. They are not OS residency counters.
inline std::uint64_t heapBytes(RHIDeviceBase* device) {
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    if (device->GetPlatform() == RHIPlatform::Vulkan) {
        VmaTotalStatistics stats{};
        vmaCalculateStatistics(static_cast<VulkanDevice*>(device)->GetVmaAllocator(), &stats);
        return stats.total.statistics.blockBytes;
    }
#endif
#if defined(__APPLE__)
    if (device->GetPlatform() == RHIPlatform::Metal)
        return static_cast<MetalDevice*>(device)->GetNativeDevice()->currentAllocatedSize();
#endif
#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12
    if (device->GetPlatform() == RHIPlatform::D3D12) {
        D3D12MA::Budget budget{};
        static_cast<D3D12Device*>(device)->GetD3D12MAAllocator()->GetBudget(&budget, nullptr);
        return budget.Stats.BlockBytes;
    }
#endif
    return 0;
}

inline bool capabilities(RHIDeviceBase* device) {
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    if (device->GetPlatform() == RHIPlatform::Vulkan) {
        auto* vk = static_cast<VulkanDevice*>(device);
        const auto physical = vk->GetNativePhysicalDevice();
        VkPhysicalDeviceFeatures features{};
        vkGetPhysicalDeviceFeatures(physical, &features);
        std::uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> queues(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, queues.data());
        const bool queue = (queues[vk->GetGraphicsQueueFamily()].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) != 0;

        constexpr auto format = VK_FORMAT_R8G8B8A8_UNORM;
        constexpr auto usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkImageFormatProperties image{};
        const auto result = vkGetPhysicalDeviceImageFormatProperties(physical, format, VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_OPTIMAL, usage, VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT, &image);
        VkExtent3D tile{};
        if (result == VK_SUCCESS) {
            vkGetPhysicalDeviceSparseImageFormatProperties(physical, format, VK_IMAGE_TYPE_2D,
                VK_SAMPLE_COUNT_1_BIT, usage, VK_IMAGE_TILING_OPTIMAL, &count, nullptr);
            std::vector<VkSparseImageFormatProperties> props(count);
            vkGetPhysicalDeviceSparseImageFormatProperties(physical, format, VK_IMAGE_TYPE_2D,
                VK_SAMPLE_COUNT_1_BIT, usage, VK_IMAGE_TILING_OPTIMAL, &count, props.data());
            for (const auto& prop : props)
                if (prop.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) tile = prop.imageGranularity;
        }
        const bool eligible = features.sparseBinding && features.sparseResidencyImage2D &&
            vk->Sparse2DEnabled() && queue && tile.width && tile.height;
        PRIMAL_LOG_STREAM(Info, "VT") << "[P6Caps] {\"api\":\"vulkan\",\"format\":\"rgba8unorm\""
            << ",\"sparse_binding\":" << features.sparseBinding << ",\"sparse_2d\":" << features.sparseResidencyImage2D
            << ",\"enabled\":" << vk->Sparse2DEnabled() << ",\"graphics_sparse_queue\":" << queue
            << ",\"format_result\":" << int(result) << ",\"tile\":[" << tile.width << ',' << tile.height
            << ',' << tile.depth << "],\"eligible\":" << eligible << "}";
        return eligible;
    }
#endif
#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12
    if (device->GetPlatform() == RHIPlatform::D3D12) {
        auto* dx = static_cast<D3D12Device*>(device);
        auto* native = dx->GetNativeDevice();
        D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
        D3D12_FEATURE_DATA_FORMAT_SUPPORT fmt{DXGI_FORMAT_R8G8B8A8_UNORM};
        const bool queried = SUCCEEDED(native->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options))) &&
            SUCCEEDED(native->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fmt, sizeof(fmt)));
        const bool supported = queried && (fmt.Support2 & D3D12_FORMAT_SUPPORT2_TILED) &&
            (fmt.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) && (fmt.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD);
        const bool direct = dx->GetGraphicsQueue()->GetDesc().Type == D3D12_COMMAND_LIST_TYPE_DIRECT;
        D3D12_TILE_SHAPE tile{};
        UINT tiles = 0;
        // Query the shape of an address reservation. No tile heap is allocated or mapped.
        if (supported && direct && options.TiledResourcesTier != D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED) {
            D3D12_RESOURCE_DESC desc{};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            desc.Width = desc.Height = 544;
            desc.DepthOrArraySize = desc.MipLevels = 1;
            desc.Format = fmt.Format;
            desc.SampleDesc.Count = 1;
            desc.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
            Microsoft::WRL::ComPtr<ID3D12Resource> reserved;
            if (SUCCEEDED(native->CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                         IID_PPV_ARGS(&reserved))))
                native->GetResourceTiling(reserved.Get(), &tiles, nullptr, &tile, nullptr, 0, nullptr);
        }
        PRIMAL_LOG_STREAM(Info, "VT") << "[P6Caps] {\"api\":\"d3d12\",\"format\":\"rgba8unorm\""
            << ",\"queried\":" << queried << ",\"tier\":" << int(options.TiledResourcesTier)
            << ",\"format_tiled\":" << supported << ",\"direct_queue\":" << direct
            << ",\"tile\":[" << tile.WidthInTexels << ',' << tile.HeightInTexels << ',' << tile.DepthInTexels
            << "],\"reserved_tiles\":" << tiles << ",\"eligible\":" << bool(tiles && tile.WidthInTexels && tile.HeightInTexels)
            << "}";
        return tiles && tile.WidthInTexels && tile.HeightInTexels;
    }
#endif
#if defined(__APPLE__)
    if (device->GetPlatform() == RHIPlatform::Metal)
        PRIMAL_LOG_STREAM(Info, "VT") << "[P6Caps] {\"api\":\"metal\",\"format\":\"rgba8unorm\",\"path\":\"software\"}";
#endif
    return false;
}
} // namespace p6

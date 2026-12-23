#pragma once

#include "VTPageBacking.h"
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "Graphics/RHI/Platforms/Vulkan/VulkanHangDiag.h"
#endif

namespace p6 {

// Driver observations in bytes. Keep the pool's committed blocks and actual
// releases separate: a driver sample can lag a completed backend release.
struct BudgetSample {
    const char* source = "unsupported";
    int heap = -1;
    std::uint64_t usage{}, budget{}, nonLocalUsage{}, nonLocalBudget{};
};

class BudgetProbe {
public:
    // Recreate with the pinned root when rebuilding the device or pool.
    BudgetProbe(RHIDeviceBase* device, ResourceHandle pinnedRoot) : device_(device) {
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
        if (device_->GetPlatform() == RHIPlatform::Vulkan) {
            auto* vk = static_cast<VulkanDevice*>(device_);
            if (!vk->MemoryBudgetEnabled()) return;
            auto* texture = vk->GetTexture(pinnedRoot);
            if (!texture || !texture->GetAllocation()) return;
            VmaAllocationInfo info{};
            vmaGetAllocationInfo(vk->GetVmaAllocator(), texture->GetAllocation(), &info);
            const VkPhysicalDeviceMemoryProperties* props = nullptr;
            vmaGetMemoryProperties(vk->GetVmaAllocator(), &props);
            const auto index = props->memoryTypes[info.memoryType].heapIndex;
            if (props->memoryHeaps[index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                heap_ = static_cast<int>(index);
        }
#endif
    }

    BudgetSample read() const {
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
        if (device_->GetPlatform() == RHIPlatform::Vulkan) {
            if (!hangdiag::BudgetDiagEnabled()) return {"disabled"};
            if (heap_ < 0) return {};
            VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
            budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
            VkPhysicalDeviceMemoryProperties2 props{};
            props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
            props.pNext = &budget;
            vkGetPhysicalDeviceMemoryProperties2(static_cast<VulkanDevice*>(device_)->GetNativePhysicalDevice(), &props);
            return {"vk_ext", heap_, budget.heapUsage[heap_], budget.heapBudget[heap_]};
        }
#endif
#if defined(__APPLE__)
        if (device_->GetPlatform() == RHIPlatform::Metal) {
            auto* native = static_cast<MetalDevice*>(device_)->GetNativeDevice();
            return {"metal_hint", -1, native->currentAllocatedSize(), native->recommendedMaxWorkingSetSize()};
        }
#endif
#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12
        if (device_->GetPlatform() == RHIPlatform::D3D12) {
            auto* adapter = static_cast<D3D12Device*>(device_)->GetNativeAdapter();
            DXGI_QUERY_VIDEO_MEMORY_INFO local{}, nonLocal{};
            BudgetSample sample{};
            if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)))
                sample = {"dxgi", DXGI_MEMORY_SEGMENT_GROUP_LOCAL, local.CurrentUsage, local.Budget};
            if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonLocal))) {
                sample.nonLocalUsage = nonLocal.CurrentUsage;
                sample.nonLocalBudget = nonLocal.Budget;
            }
            return sample;
        }
#endif
        return {};
    }

private:
    RHIDeviceBase* device_;
    int heap_ = -1;
};

} // namespace p6

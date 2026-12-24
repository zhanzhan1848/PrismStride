#include "Graphics/RHI/Core/RHIPoolPressure.h"
#include "VulkanDevice.h"
#include <vk_mem_alloc.h>

namespace primal::graphics::rhi {

PoolBudget ReadVulkanPoolBudget(RHIDeviceBase& device, ResourceHandle handle, PoolBudget previous) {
    auto& vk = static_cast<rhi::VulkanDevice&>(device);
    if (!vk.MemoryBudgetEnabled()) return {};
    if (handle != handles::INVALID_RESOURCE) {
        auto allocation = vk.GetBufferAllocation(handle);
        if (!allocation) return {};
        VmaAllocationInfo2 info{};
        vmaGetAllocationInfo2(vk.GetVmaAllocator(), allocation, &info);
        const VkPhysicalDeviceMemoryProperties* props{};
        vmaGetMemoryProperties(vk.GetVmaAllocator(), &props);
        const auto heap = props->memoryTypes[info.allocationInfo.memoryType].heapIndex;
        if (!(props->memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) return {};
        previous.heap = int(heap);
        previous.block = info.dedicatedMemory ? info.blockSize : 0;
    }
    // Keep sampling the same heap after withdrawing the buffer.
    if (previous.heap < 0) return {};
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    props.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(vk.GetNativePhysicalDevice(), &props);
    return {budget.heapUsage[previous.heap], budget.heapBudget[previous.heap], previous.block, previous.heap};
}

bool ReturnVulkanPoolBuffer(RHIDeviceBase& device, ResourceHandle handle, u64 last, u64 completed,
                            int heap, u64& before, u64& after) {
    auto& vk = static_cast<rhi::VulkanDevice&>(device);
    const auto backing = [&]() {
        VmaBudget heaps[VK_MAX_MEMORY_HEAPS]{};
        vmaGetHeapBudgets(vk.GetVmaAllocator(), heaps);
        return heaps[heap].statistics.blockBytes;
    };
    before = backing();
    if (!vk.DestroyBufferAfterCompletion(handle, last, completed)) return false;
    after = backing();
    return true;
}

} // namespace primal::graphics::rhi

#include "VulkanDevice.h"
#include "VulkanBuffer.h"
#include "VulkanHangDiag.h"
#include "Engine/Common/CoreLogStream.h"
#include "Engine/Graphics/RHI/Core/P2GeometryLoadBatch.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include <vk_mem_alloc.h>
#endif

#include <algorithm>
#include <vector>

namespace prism::graphics::rhi::p2_geometry {

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
bool CanStagePagedGeometry(RHIDeviceBase* device) {
    auto* vk = dynamic_cast<VulkanDevice*>(device);
    return vk && !vk->IsFrameRecording() && vk->GetStagingAllocator().GetMaxAvailablePoolSliceBytes() >= 4096ull;
}

bool SubmitDeviceGeometryCopies(RHIDeviceBase* device, const GeometryGpuCopy* copies, u32 count,
                                u64& outTicket) {
    outTicket = 0;
    if (!device || device->GetPlatform() != RHIPlatform::Vulkan || !copies || count == 0) return false;
    auto* vk = static_cast<VulkanDevice*>(device);
    std::vector<VulkanDevice::P2GeometryCopyDesc> native(count);
    for (u32 i = 0; i < count; ++i) {
        native[i].buffer = copies[i].buffer;
        native[i].dstOffset = copies[i].dstOffset;
        native[i].size = copies[i].size;
        native[i].src = copies[i].src;
    }
    return vk->SubmitGeometryCopyBatch(native.data(), count, outTicket);
}
#endif

} // namespace prism::graphics::rhi::p2_geometry

namespace prism::graphics::rhi {

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN

bool VulkanDevice::SubmitGeometryCopyBatch(const P2GeometryCopyDesc* copies, u32 count, u64& outTicket) {
    outTicket = 0;
    if (!copies || count == 0 || device_ == VK_NULL_HANDLE) return false;

    struct Scratch {
        VulkanDevice* device = nullptr;
        VkBuffer staging = VK_NULL_HANDLE;
        VmaAllocation alloc = nullptr;
        bool borrowedFromRing = false;
        u32 borrowedPoolIndex = UINT32_MAX;
        u64 transientBytes = 0;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        bool gpuLive = false;
        void Destroy() {
            if (!device) return;
            VkDevice dev = device->GetNativeDevice();
            bool confirmedIdle = !gpuLive;
            if (gpuLive) {
                confirmedIdle = (vkQueueWaitIdle(device->GetGraphicsQueue()) == VK_SUCCESS);
                gpuLive = !confirmedIdle;
            }
            if (borrowedFromRing) {
                device->GetStagingAllocator().ReleaseIdlePoolSlice(borrowedPoolIndex, confirmedIdle);
                borrowedFromRing = false;
                borrowedPoolIndex = UINT32_MAX;
                staging = VK_NULL_HANDLE;
                alloc = nullptr;
            }
            if (!confirmedIdle) {
                // Never destroy Vulkan objects whose GPU completion is unconfirmed.
                return;
            }
            if (cmd != VK_NULL_HANDLE && pool != VK_NULL_HANDLE) {
                vkFreeCommandBuffers(dev, pool, 1, &cmd);
            }
            cmd = VK_NULL_HANDLE;
            if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(dev, pool, nullptr);
            pool = VK_NULL_HANDLE;
            if (fence != VK_NULL_HANDLE) vkDestroyFence(dev, fence, nullptr);
            fence = VK_NULL_HANDLE;
            if (staging != VK_NULL_HANDLE || alloc) {
                vmaDestroyBuffer(device->GetVmaAllocator(), staging, alloc);
                if (transientBytes > 0) {
                    device->GetStagingAllocator().NoteTransientStagingFree(transientBytes);
                    transientBytes = 0;
                }
            }
            staging = VK_NULL_HANDLE;
            alloc = nullptr;
        }
        ~Scratch() { Destroy(); }
    };

    u64 total = 0;
    std::vector<VulkanBuffer*> targets(count, nullptr);
    for (u32 i = 0; i < count; ++i) {
        const P2GeometryCopyDesc& copy = copies[i];
        if (!copy.src || copy.size == 0 || (copy.size & 3ull) != 0) return false;
        if (total > UINT64_MAX - copy.size) return false;
        total += copy.size;
        VulkanBuffer* buffer = GetBuffer(copy.buffer);
        if (!buffer || !buffer->GetNativeBuffer()) return false;
        if (copy.dstOffset > buffer->GetSize() || copy.size > buffer->GetSize() - copy.dstOffset) return false;
        targets[i] = buffer;
    }

    VmaAllocator allocator = GetVmaAllocator();
    if (allocator == VK_NULL_HANDLE || GetGraphicsQueueFamily() == UINT32_MAX) return false;

    auto submitChunk = [&](const P2GeometryCopyDesc* chunkCopies, VulkanBuffer* const* chunkTargets,
                           u32 chunkCount, u64 chunkBytes, u64& chunkTicket) -> bool {
        chunkTicket = 0;
        Scratch chunkScratch;
        chunkScratch.device = this;
        u64 borrowedOffset = 0;
        void* stagingMapped = nullptr;
        if (stagingAllocator_.BorrowPoolSlice(chunkBytes, chunkScratch.staging, chunkScratch.alloc,
                                              stagingMapped, borrowedOffset,
                                              chunkScratch.borrowedPoolIndex)) {
            chunkScratch.borrowedFromRing = true;
        } else {
            // §3.3 hard staging budget gate: never allocate transient staging that would push
            // resident + active transient bytes over the device physical staging ceiling.
            if (!stagingAllocator_.CanAllocateTransientStaging(chunkBytes)) {
                PRIMAL_LOG_STREAM(Warn, "RHI")
                    << "[P2GeometryBatch] deferred_budget_exhausted requested_bytes=" << chunkBytes
                    << " staging_total_bytes=" << stagingAllocator_.GetTotalAllocatedBytes()
                    << " staging_physical_peak_bytes=" << stagingAllocator_.GetPhysicalPeakBytes()
                    << " staging_budget_bytes=" << stagingAllocator_.GetPhysicalBudgetBytes()
                    << std::endl;
                return false;
            }
            VkBufferCreateInfo stagingCI{};
            stagingCI.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            stagingCI.size = chunkBytes;
            stagingCI.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            stagingCI.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VmaAllocationCreateInfo stagingACI{};
            stagingACI.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                               VMA_ALLOCATION_CREATE_MAPPED_BIT;
            stagingACI.usage = VMA_MEMORY_USAGE_AUTO;
            VmaAllocationInfo stagingInfo{};
            if (vmaCreateBuffer(allocator, &stagingCI, &stagingACI, &chunkScratch.staging,
                                &chunkScratch.alloc, &stagingInfo) != VK_SUCCESS ||
                !stagingInfo.pMappedData) {
                return false;
            }
            stagingMapped = stagingInfo.pMappedData;
            chunkScratch.transientBytes = chunkBytes;
            stagingAllocator_.NoteTransientStagingAlloc(chunkBytes);
        }

        u64 cursor = 0;
        for (u32 i = 0; i < chunkCount; ++i) {
            std::memcpy(static_cast<u8*>(stagingMapped) + cursor, chunkCopies[i].src,
                        static_cast<size_t>(chunkCopies[i].size));
            cursor += chunkCopies[i].size;
        }
        const u64 atom = nonCoherentAtomSize_ ? nonCoherentAtomSize_ : 256u;
        const u64 flushBytes = ((chunkBytes + atom - 1) / atom) * atom;
        if (vmaFlushAllocation(allocator, chunkScratch.alloc, borrowedOffset, flushBytes) != VK_SUCCESS) {
            return false;
        }

        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pci.queueFamilyIndex = GetGraphicsQueueFamily();
        if (vkCreateCommandPool(device_, &pci, nullptr, &chunkScratch.pool) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        allocInfo.commandPool = chunkScratch.pool;
        if (vkAllocateCommandBuffers(device_, &allocInfo, &chunkScratch.cmd) != VK_SUCCESS) return false;

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(chunkScratch.cmd, &beginInfo) != VK_SUCCESS) return false;

        cursor = 0;
        for (u32 i = 0; i < chunkCount; ++i) {
            VkBufferCopy region{};
            region.srcOffset = borrowedOffset + cursor;
            region.dstOffset = chunkCopies[i].dstOffset;
            region.size = chunkCopies[i].size;
            vkCmdCopyBuffer(chunkScratch.cmd, chunkScratch.staging,
                            chunkTargets[i]->GetNativeBuffer(), 1, &region);
            cursor += chunkCopies[i].size;
        }

        std::vector<VkBufferMemoryBarrier> barriers(chunkCount);
        for (u32 i = 0; i < chunkCount; ++i) {
            VkBufferMemoryBarrier& barrier = barriers[i];
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            const auto usage = chunkTargets[i]->UsageFlags();
            barrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
            if (usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) barrier.dstAccessMask |= VK_ACCESS_INDEX_READ_BIT;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = chunkTargets[i]->GetNativeBuffer();
            barrier.offset = chunkCopies[i].dstOffset;
            barrier.size = chunkCopies[i].size;
        }
        vkCmdPipelineBarrier(chunkScratch.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, nullptr,
                             chunkCount, barriers.data(), 0, nullptr);
        if (vkEndCommandBuffer(chunkScratch.cmd) != VK_SUCCESS) return false;

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(device_, &fenceInfo, nullptr, &chunkScratch.fence) != VK_SUCCESS) return false;

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &chunkScratch.cmd;
        u64 ticket = 0;
        if (!SubmitOnGraphicsQueue(submitInfo, chunkScratch.fence, &ticket) || ticket == 0) return false;
        chunkScratch.gpuLive = true;
        // Fence wait is outside the queue mutex (SubmitOnGraphicsQueue releases it before return).
        if (!hangdiag::BoundedWaitFence(device_, "P2GeometryBatch", chunkScratch.fence)) return false;
        chunkScratch.gpuLive = false;
        if (!GraphicsTimeline().CompleteLatest(ticket, true)) {
            PRIMAL_LOG_STREAM(Warn, "RHI")
                << "[P2GeometryBatch] timeline complete skipped ticket=" << ticket
                << " submitted=" << GraphicsTimeline().Submitted() << std::endl;
        }
        PRIMAL_LOG_STREAM(Info, "RHI")
            << "[VulkanStagingAllocator] batch_complete borrowed_ring="
            << (chunkScratch.borrowedFromRing ? 1 : 0)
            << " borrowed_offset=" << borrowedOffset
            << " batch_bytes=" << chunkBytes
            << " staging_total_bytes=" << stagingAllocator_.GetTotalAllocatedBytes()
            << " staging_high_water_bytes=" << stagingAllocator_.GetHighWaterBytes()
            << " staging_physical_peak_bytes=" << stagingAllocator_.GetPhysicalPeakBytes()
            << std::endl;
        chunkTicket = ticket;
        return true;
    };

    const u64 maxSlice = stagingAllocator_.GetMaxAvailablePoolSliceBytes();
    if (maxSlice >= total || maxSlice < 4096ull) {
        return submitChunk(copies, targets.data(), count, total, outTicket);
    }

    // Bounded chunked submission strictly within available resident ring tail space
    // (0 extra transient VMA bytes, physical peak remains <= physicalBudgetBytes_).
    std::vector<P2GeometryCopyDesc> chunkCopies;
    std::vector<VulkanBuffer*> chunkTargets;
    u64 chunkBytes = 0;
    u64 lastTicket = 0;
    const u64 maxAlignedChunk = (maxSlice & ~3ull);
    auto flushChunk = [&]() -> bool {
        if (chunkCopies.empty()) return true;
        u64 ticket = 0;
        if (!submitChunk(chunkCopies.data(), chunkTargets.data(),
                         static_cast<u32>(chunkCopies.size()), chunkBytes, ticket)) {
            return false;
        }
        lastTicket = ticket;
        chunkCopies.clear();
        chunkTargets.clear();
        chunkBytes = 0;
        return true;
    };

    for (u32 i = 0; i < count; ++i) {
        const u8* srcPtr = static_cast<const u8*>(copies[i].src);
        u64 dstOff = copies[i].dstOffset;
        u64 rem = copies[i].size;
        while (rem > 0) {
            if (chunkBytes >= maxAlignedChunk) {
                if (!flushChunk()) return false;
            }
            const u64 space = maxAlignedChunk - chunkBytes;
            const u64 take = std::min(rem, space);
            P2GeometryCopyDesc part = copies[i];
            part.src = srcPtr;
            part.dstOffset = dstOff;
            part.size = take;
            chunkCopies.push_back(part);
            chunkTargets.push_back(targets[i]);
            chunkBytes += take;
            srcPtr += take;
            dstOff += take;
            rem -= take;
        }
    }
    if (!flushChunk()) return false;
    outTicket = lastTicket;
    return outTicket != 0;
}

#endif

} // namespace prism::graphics::rhi

/**
 * @file VulkanStagingAllocator.cpp
 * @brief VulkanStagingAllocator 实现
 * @details P4c-F4:Allocate(pool 耗尽 → FlushBlocking + 一次性上传)+
 *          QueueBlit_Buffer/Texture + EncodePendingBlits(布局统一闭合)+
 *          FlushBlocking(transient cmdbuf + queue wait)。
 *
 * VMA 集成:
 *   - 每 frame pool 用 vmaCreateBuffer + HOST_VISIBLE_SEQUENTIAL_WRITE | MAPPED 分配一块
 *   - Allocate 用线性 bump allocator 取子块,返回 persistent-mapped ptr + offset
 *   - BeginFrame 仅回收无待处理或在途读取的 pool
 *   - Shutdown 走 vmaDestroyBuffer
 *
 * @author GameEngine VulkanCPP Team
 * @date 2026-07-26
 */

#include "VulkanStagingAllocator.h"
#include "VulkanDevice.h"
#include "VulkanTexture.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
// VMA_IMPLEMENTATION 由 VulkanDevice.cpp 单 TU 提供;此处仅用 vk_mem_alloc.h 声明
#include <vk_mem_alloc.h>
#include "VulkanHangDiag.h"
#include "VulkanUploadAudit.h"
#endif

#include <iostream>
#include <algorithm>
#include <limits>
#include <utility>
#include <unordered_map>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::rhi {

VulkanStagingAllocator::~VulkanStagingAllocator() {
    Shutdown();
}

void VulkanStagingAllocator::FlushDirtyRanges(FramePool& pool) const {
    if (!allocator_ || !pool.allocation || pool.hostCoherent || pool.dirtyRanges.empty()) {
        pool.dirtyRanges.clear();
        return;
    }
    const u64 atom = nonCoherentAtomSize_ ? nonCoherentAtomSize_ : 256u;
    const u64 atomMask = ~(atom - 1);
    std::sort(pool.dirtyRanges.begin(), pool.dirtyRanges.end());
    u64 mergedBegin = 0;
    u64 mergedEnd = 0;
    bool have = false;
    for (const auto& range : pool.dirtyRanges) {
        const u64 begin = range.first & atomMask;
        const u64 end = ((range.first + range.second) + atom - 1) & atomMask;
        if (!have) {
            mergedBegin = begin;
            mergedEnd = end;
            have = true;
            continue;
        }
        if (begin <= mergedEnd) {
            if (end > mergedEnd) mergedEnd = end;
        } else {
            vmaFlushAllocation(allocator_, pool.allocation, mergedBegin, mergedEnd - mergedBegin);
            mergedBegin = begin;
            mergedEnd = end;
        }
    }
    if (have) {
        vmaFlushAllocation(allocator_, pool.allocation, mergedBegin, mergedEnd - mergedBegin);
    }
    pool.dirtyRanges.clear();
}

void VulkanStagingAllocator::Initialize(VulkanDevice* owner, VkDevice device, VmaAllocator allocator,
                                        VkQueue queue, u32 queueFamily, u64 poolSize,
                                        u32 nonCoherentAtomSize) {
    if (initialized_) return;
    if (!device || !allocator) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[VulkanStagingAllocator] Initialize: null device or allocator" << std::endl;
        return;
    }

    vkDevice_ = owner;
    device_ = device;
    allocator_ = allocator;
    queue_ = queue;
    queueFamily_ = queueFamily;
    nonCoherentAtomSize_ = nonCoherentAtomSize ? nonCoherentAtomSize : 256u;
    poolCapacity_ = poolSize;
    totalAllocatedBytes_ = 0;
    highWaterBytes_ = 0;
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        transientActiveBytes_ = 0;
        physicalPeakBytes_ = 0;
        quarantinedProbes_.clear();
    }

    for (u32 i = 0; i < FRAME_COUNT; ++i) {
        FramePool& pool = pools_[i];

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = poolSize;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo aci{};
        aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                  | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        aci.usage = VMA_MEMORY_USAGE_AUTO;

        VmaAllocationInfo info{};
        VkResult res = vmaCreateBuffer(allocator_, &bci, &aci,
                                        &pool.buffer, &pool.allocation, &info);
        if (res != VK_SUCCESS) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[VulkanStagingAllocator] vmaCreateBuffer failed for pool " << i
                      << ": " << res << std::endl;
            pool.buffer = VK_NULL_HANDLE;
            pool.allocation = nullptr;
            continue;
        }

        pool.mappedPtr = info.pMappedData;
        pool.capacity = poolSize;
        totalAllocatedBytes_ += poolSize;
        pool.offset = 0;
        pool.hostCoherent = true;
        pool.dirtyRanges.clear();
        pool.readers = 0;
        VkMemoryPropertyFlags memFlags{};
        vmaGetAllocationMemoryProperties(allocator_, pool.allocation, &memFlags);
        pool.hostCoherent = (memFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    }

    currentFrame_ = 0;
    initialized_ = true;
    physicalBudgetBytes_ = totalAllocatedBytes_;
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        physicalPeakBytes_ = totalAllocatedBytes_;
    }
    PRIMAL_LOG_STREAM(Info, "RHI") << "[VulkanStagingAllocator] pool_count=" << FRAME_COUNT
        << " pool_size_bytes=" << poolCapacity_
        << " staging_total_bytes=" << totalAllocatedBytes_
        << " staging_high_water_bytes=" << highWaterBytes_
        << " staging_physical_peak_bytes=" << GetPhysicalPeakBytes() << std::endl;
}

void VulkanStagingAllocator::DestroyQuarantinedProbesLocked() {
    for (auto& q : quarantinedProbes_) {
        if (q.fence != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) vkDestroyFence(device_, q.fence, nullptr);
        if (q.cmd != VK_NULL_HANDLE && q.pool != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(device_, q.pool, 1, &q.cmd);
        }
        if (q.pool != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, q.pool, nullptr);
        if (allocator_) {
            if (q.rbBuf != VK_NULL_HANDLE || q.rbAlloc) vmaDestroyBuffer(allocator_, q.rbBuf, q.rbAlloc);
            if (q.dstBuf != VK_NULL_HANDLE || q.dstAlloc) vmaDestroyBuffer(allocator_, q.dstBuf, q.dstAlloc);
            if (q.stagingBuf != VK_NULL_HANDLE || q.stagingAlloc) {
                vmaDestroyBuffer(allocator_, q.stagingBuf, q.stagingAlloc);
            }
        }
    }
    quarantinedProbes_.clear();
}

void VulkanStagingAllocator::Shutdown() {
    if (!allocator_) return;
    PRIMAL_LOG_STREAM(Info, "RHI") << "[VulkanStagingAllocator] shutdown pool_count=" << FRAME_COUNT
        << " staging_total_bytes=" << totalAllocatedBytes_
        << " staging_high_water_bytes=" << highWaterBytes_
        << " staging_physical_peak_bytes=" << GetPhysicalPeakBytes() << std::endl;
    DrainQuarantinedAfterDeviceIdle();
    for (u32 i = 0; i < FRAME_COUNT; ++i) {
        FramePool& pool = pools_[i];
        if (pool.buffer != VK_NULL_HANDLE && pool.allocation) {
            vmaDestroyBuffer(allocator_, pool.buffer, pool.allocation);
        }
        pool.buffer = VK_NULL_HANDLE;
        pool.allocation = nullptr;
        pool.mappedPtr = nullptr;
        pool.offset = 0;
        pool.capacity = 0;
        pool.borrowed = false;
        pool.quarantined = false;
        pool.readers = 0;
    }
    pending_.clear();
    allocator_ = nullptr;
    device_ = VK_NULL_HANDLE;
    queue_ = VK_NULL_HANDLE;
    initialized_ = false;
}

void VulkanStagingAllocator::BeginFrame() {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    u32 chosen = UINT32_MAX;
    for (u32 step = 1; step <= FRAME_COUNT; ++step) {
        const u32 cand = (currentFrame_ + step) % FRAME_COUNT;
        if (!pools_[cand].borrowed && !pools_[cand].quarantined && !pools_[cand].readers) {
            chosen = cand;
            break;
        }
    }
    if (chosen == UINT32_MAX) {
        // Keep the bump offset. Allocate may still use an untouched tail.
        PRIMAL_LOG_STREAM(Warn, "RHI")
            << "[VulkanStagingAllocator] BeginFrame: all " << FRAME_COUNT
            << " staging slots are busy; deferring slot reuse" << std::endl;
        return;
    }
    currentFrame_ = chosen;
    pools_[currentFrame_].offset = 0;
    pools_[currentFrame_].borrowedBaseOffset = 0;
    pools_[currentFrame_].dirtyRanges.clear();
}

VulkanStagingAllocator::Allocation VulkanStagingAllocator::Allocate(u64 size, u64 alignment) {
    Allocation ret{};
    if (!initialized_) {
        ret.overflow = true;
        return ret;
    }
    if (size == 0) return ret;

    std::lock_guard<std::mutex> lock(telemetryMutex_);
    FramePool& pool = pools_[currentFrame_];
    if (!pool.mappedPtr || pool.capacity == 0 || pool.borrowed || pool.quarantined) {
        ret.overflow = true;
        return ret;
    }

    auto* s = upload_audit::active;
    if (s && s->fixture && !s->capacity) {
        s->capacity = pool.capacity;
        s->ringAllocation = pool.allocation;
        upload_audit::RequireCoherentStaging(allocator_, pool.allocation);
    }
    if (!pool.hostCoherent) alignment = std::max<u64>(alignment, nonCoherentAtomSize_);
    u64 alignedOffset = (pool.offset + alignment - 1) & ~(alignment - 1);
    if (alignedOffset > pool.capacity || size > pool.capacity - alignedOffset) {
        if (s && s->fixture) ++s->overflows;
        // P4c-F4 overflow 约定(同 Metal):pool 耗尽/单次超容量 → overflow=true,
        // 调用方负责 fallback:先 FlushBlocking() 排干已 queue 的数据,再用
        // 一次性 VMA staging 路径完成本次上传(见 VulkanTexture::updateDataImpl)。
        // bump 空间要到 BeginFrame 才回收,这里不重试。
        ret.overflow = true;
        return ret;
    }

    pool.offset = alignedOffset + size;
    if (!pool.hostCoherent) {
        pool.dirtyRanges.push_back({alignedOffset, size});
    }
    u64 activeTotal = 0;
    for (u32 i = 0; i < FRAME_COUNT; ++i) activeTotal += pools_[i].offset;
    if (activeTotal > highWaterBytes_) highWaterBytes_ = activeTotal;
    if (s && s->fixture && s->highWater < pool.offset) s->highWater = pool.offset;
    ret.cpuPtr = static_cast<u8*>(pool.mappedPtr) + alignedOffset;
    ret.stagingBuffer = pool.buffer;
    ret.offset = alignedOffset;
    ret.slot = currentFrame_;
    ret.overflow = false;
    return ret;
}

// ============================================================================
// P4c-F4: pending blit 队列
// ============================================================================
void VulkanStagingAllocator::QueueBlit_Buffer(Allocation alloc,
                                              VkBuffer dstBuffer, u64 dstOffset, u64 size) {
    PendingBlit b{};
    b.srcBuffer = alloc.stagingBuffer;
    b.srcOffset = alloc.offset;
    b.dstBuffer = dstBuffer;
    b.dstBufferOffset = dstOffset;
    b.size = size;
    b.isTexture = false;
    b.slot = alloc.slot;
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    ++pools_[b.slot].readers;
    b.sequence = nextSequence_++;
    pending_.push_back(b);
}

void VulkanStagingAllocator::QueueBlit_Texture(Allocation alloc,
                                               VkImage dstTexture, u32 mipLevel, u32 slice,
                                               u32 originX, u32 originY, u32 originZ,
                                               u32 width, u32 height, u32 depth,
                                               u32 bytesPerRow, u32 bytesPerImage,
                                               VkImageLayout currentLayout,
                                               VkImageLayout backLayout,
                                               VkImageAspectFlags aspect,
                                               u32 texelSize, ResourceHandle texture) {
    PendingBlit b{};
    b.srcBuffer = alloc.stagingBuffer;
    b.srcOffset = alloc.offset;
    b.dstTexture = dstTexture;
    b.mipLevel = mipLevel;
    b.slice = slice;
    b.originX = originX;
    b.originY = originY;
    b.originZ = originZ;
    b.width = width;
    b.height = height;
    b.depth = depth;
    b.bytesPerRow = bytesPerRow;
    b.bytesPerImage = bytesPerImage;
    b.texelSize = texelSize ? texelSize : 4;
    b.currentLayout = currentLayout;
    b.backLayout = backLayout;
    b.aspect = aspect;
    b.isTexture = true;
    b.texture = texture;
    b.slot = alloc.slot;
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    ++pools_[b.slot].readers;
    b.sequence = nextSequence_++;
    pending_.push_back(b);
}

void VulkanStagingAllocator::EncodePendingBlits(VkCommandBuffer cmd, BlitBatch& recorded) {
    // Do not nest the staging mutex with texture resolution or command recording.
    BlitBatch batch;
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        if (!initialized_ || !cmd || pending_.empty()) return;
        for (const auto& b : pending_) FlushDirtyRanges(pools_[b.slot]);
        batch.swap(pending_);
    }

    auto textureBarrier = [&](const PendingBlit& b, VkImageLayout oldL, VkImageLayout newL,
                              VkAccessFlags srcAccess, VkPipelineStageFlags srcStage,
                              VkAccessFlags dstAccess, VkPipelineStageFlags dstStage) {
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.srcAccessMask = srcAccess;
        bar.dstAccessMask = dstAccess;
        bar.oldLayout = oldL;
        bar.newLayout = newL;
        bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.image = b.dstTexture;
        bar.subresourceRange.aspectMask = b.aspect;
        bar.subresourceRange.baseMipLevel = b.mipLevel;
        bar.subresourceRange.levelCount = 1;
        bar.subresourceRange.baseArrayLayer = b.slice;
        bar.subresourceRange.layerCount = 1;
        vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &bar);
    };

    struct BufferDstRange {
        u64 minOffset = std::numeric_limits<u64>::max();
        u64 maxEnd = 0;
    };
    std::unordered_map<VkBuffer, BufferDstRange> bufferBarriers;

    for (auto& b : batch) {
        if (b.texture != handles::INVALID_RESOURCE) {
            auto* texture = vkDevice_->GetTexture(b.texture);
            if (!texture || texture->GetNativeImage() != b.dstTexture) {
                // A cancelled recording may have outlived the original asset.
                std::lock_guard<std::mutex> lock(telemetryMutex_);
                --pools_[b.slot].readers;
                continue;
            }
            b.currentLayout = texture->GetMipLayout(b.mipLevel);
            if (b.currentLayout != VK_IMAGE_LAYOUT_UNDEFINED && b.currentLayout != VK_IMAGE_LAYOUT_PREINITIALIZED)
                b.backLayout = b.currentLayout;
            texture->SetUploadLayout(b.mipLevel, b.backLayout);
        }
        recorded.push_back(b);
        if (!b.isTexture) {
            VkBufferCopy region{};
            region.srcOffset = b.srcOffset;
            region.dstOffset = b.dstBufferOffset;
            region.size = b.size;
            vkCmdCopyBuffer(cmd, b.srcBuffer, b.dstBuffer, 1, &region);
            auto& span = bufferBarriers[b.dstBuffer];
            span.minOffset = std::min(span.minOffset, b.dstBufferOffset);
            span.maxEnd = std::max(span.maxEnd, b.dstBufferOffset + b.size);
            continue;
        }
        // 布局统一在此闭合:cur → TRANSFER_DST → copy → back
        // Tail uploads can follow sampling, attachments or previous transfers.
        const bool initial = b.currentLayout == VK_IMAGE_LAYOUT_UNDEFINED;
        textureBarrier(b, b.currentLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       initial ? 0 : VK_ACCESS_MEMORY_WRITE_BIT,
                       initial ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

        VkBufferImageCopy copy{};
        copy.bufferOffset = b.srcOffset;
        // Vulkan 的 rowLength/imageHeight 单位是 texel/行,不是字节 —
        // 从 Metal 风格的字节参数换算(0 = 紧密布局,直传)。
        copy.bufferRowLength = b.bytesPerRow ? (b.bytesPerRow / b.texelSize) : 0;
        copy.bufferImageHeight = (b.bytesPerImage && b.bytesPerRow)
                                     ? (b.bytesPerImage / b.bytesPerRow) : 0;
        copy.imageSubresource.aspectMask = b.aspect;
        copy.imageSubresource.mipLevel = b.mipLevel;
        copy.imageSubresource.baseArrayLayer = b.slice;
        copy.imageSubresource.layerCount = 1;
        copy.imageOffset = {int32_t(b.originX), int32_t(b.originY), int32_t(b.originZ)};
        copy.imageExtent = {b.width, b.height, b.depth};
        vkCmdCopyBufferToImage(cmd, b.srcBuffer, b.dstTexture,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

        textureBarrier(b, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, b.backLayout,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }

    for (const auto& entry : bufferBarriers) {
        VkBufferMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
        bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.buffer = entry.first;
        bar.offset = entry.second.minOffset;
        bar.size = entry.second.maxEnd > entry.second.minOffset
                       ? (entry.second.maxEnd - entry.second.minOffset) : VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                             0, 0, nullptr, 1, &bar, 0, nullptr);
    }

}

void VulkanStagingAllocator::FinishBlits(BlitBatch& recorded, bool completed) {
    if (recorded.empty()) return;
    if (completed) {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        for (const auto& b : recorded) --pools_[b.slot].readers;
    } else {
        // No work reached the queue. Undo texture state in reverse order and
        // replay these uploads ahead of later writes, retaining their pages.
        for (auto it = recorded.rbegin(); it != recorded.rend(); ++it) {
            // A later upload can preserve a layout first established by an
            // earlier, also cancelled command. Only undo actual transitions.
            if (it->texture == handles::INVALID_RESOURCE || it->currentLayout == it->backLayout) continue;
            auto* texture = vkDevice_->GetTexture(it->texture);
            if (texture && texture->GetNativeImage() == it->dstTexture)
                texture->SetUploadLayout(it->mipLevel, it->currentLayout);
        }
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        pending_.insert(pending_.end(), recorded.begin(), recorded.end());
        std::sort(pending_.begin(), pending_.end(),
                  [](const auto& a, const auto& b) { return a.sequence < b.sequence; });
    }
    recorded.clear();
}

bool VulkanStagingAllocator::FlushBlocking() {
    if (!HasPendingBlits()) return true;
    auto* s = upload_audit::active;
    auto* audit = s && s->fixture ? &s->ring : nullptr;
    if (!queue_ || !device_) {
        if (audit) upload_audit::StopProbe("missing flush queue", VK_ERROR_INITIALIZATION_FAILED);
        return false;
    }

    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pci.queueFamilyIndex = queueFamily_;
    VkCommandPool pool = VK_NULL_HANDLE;
    const auto poolResult = vkCreateCommandPool(device_, &pci, nullptr, &pool);
    if (poolResult != VK_SUCCESS) {
        if (audit) upload_audit::StopProbe("flush command pool", poolResult);
        return false;
    }
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    ai.commandPool = pool;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    const auto allocateResult = vkAllocateCommandBuffers(device_, &ai, &cmd);
    if (allocateResult != VK_SUCCESS) {
        if (audit) upload_audit::StopProbe("flush command buffer", allocateResult);
        vkDestroyCommandPool(device_, pool, nullptr);
        return false;
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const auto result = vkBeginCommandBuffer(cmd, &bi);
    if (result != VK_SUCCESS) {
        if (audit) upload_audit::StopProbe("begin upload", result);
        vkDestroyCommandPool(device_, pool, nullptr);
        return false;
    }
    BlitBatch recorded;
    EncodePendingBlits(cmd, recorded);
    if (audit) s->pending += recorded.size();
    return SubmitBlocking(pool, cmd, VK_NULL_HANDLE, nullptr, false, std::move(recorded));
}

bool VulkanStagingAllocator::SubmitBlocking(VkCommandPool pool, VkCommandBuffer cmd, VkBuffer staging,
                                            VmaAllocation allocation, bool useFence, BlitBatch recorded) {
    auto* s = upload_audit::active;
    auto* audit = s && s->fixture ? (staging ? &s->fallback : &s->ring) : nullptr;
    const auto result = vkEndCommandBuffer(cmd);
    if (result != VK_SUCCESS) {
        if (audit) upload_audit::StopProbe("end upload", result);
        FinishBlits(recorded, false);
        vkDestroyCommandPool(device_, pool, nullptr);
        if (staging) vmaDestroyBuffer(allocator_, staging, allocation);
        return false;
    }
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkFence fence = VK_NULL_HANDLE;
    if (useFence || hangdiag::Enabled()) {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(device_, &fci, nullptr, &fence) != VK_SUCCESS) fence = VK_NULL_HANDLE;
    }

    u64 ticket = 0;
    const auto submitStart = upload_audit::Start(audit);
    const bool submitted = vkDevice_ ? vkDevice_->SubmitOnGraphicsQueue(si, fence, &ticket)
                                     : vkQueueSubmit(queue_, 1, &si, fence) == VK_SUCCESS;
    if (audit) upload_audit::Record(audit->submit, submitStart, submitted ? VK_SUCCESS : VK_ERROR_UNKNOWN);
    if (submitted) {
        bool completed;
        if (fence) {
            completed = hangdiag::Enabled()
                ? hangdiag::BoundedWaitFence(device_, "StagingAllocator::SubmitBlocking", fence)
                : vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
            hangdiag::RetireFence(fence);
        } else {
            const auto waitStart = upload_audit::Start(audit);
            hangdiag::ScopedHangWatch wait("queueWaitIdle", "staging.FlushBlocking");
            const auto waitResult = vkQueueWaitIdle(queue_);
            if (audit) upload_audit::Record(audit->idle, waitStart, waitResult);
            completed = waitResult == VK_SUCCESS;
        }
        if (ticket) vkDevice_->GraphicsTimeline().CompleteLatest(ticket, completed);
        if (!completed) {
            // Keep both the transient command and the source pages until device idle.
            std::lock_guard<std::mutex> lock(telemetryMutex_);
            quarantinedProbes_.push_back({fence, pool, cmd, staging, allocation});
            for (const auto& b : recorded) {
                auto& source = pools_[b.slot];
                if (!source.quarantined) source.borrowedBaseOffset = source.offset;
                source.quarantined = true;
                --source.readers;
            }
            return false;
        }
    }
    FinishBlits(recorded, submitted);
    if (fence) vkDestroyFence(device_, fence, nullptr);
    vkDestroyCommandPool(device_, pool, nullptr);
    if (staging) vmaDestroyBuffer(allocator_, staging, allocation);
    return submitted;
}

bool VulkanStagingAllocator::HasPendingBlits() const {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    return initialized_ && !pending_.empty();
}

u64 VulkanStagingAllocator::GetPhysicalPeakBytes() const {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    return physicalPeakBytes_;
}

u32 VulkanStagingAllocator::GetQuarantinedCount() const {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    u32 count = static_cast<u32>(quarantinedProbes_.size());
    for (u32 i = 0; i < FRAME_COUNT; ++i) {
        if (pools_[i].quarantined) ++count;
    }
    return count;
}

bool VulkanStagingAllocator::CanAllocateTransientStaging(u64 bytes) const {
    if (bytes == 0) return true;
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    if (physicalBudgetBytes_ == 0) return false;
    if (bytes > physicalBudgetBytes_) return false;
    const u64 active = totalAllocatedBytes_ + transientActiveBytes_;
    return active <= physicalBudgetBytes_ && bytes <= (physicalBudgetBytes_ - active);
}

u64 VulkanStagingAllocator::GetMaxAvailablePoolSliceBytes() const {
    if (!initialized_) return 0;
    const bool recording = vkDevice_ && vkDevice_->IsFrameRecording();
    const u64 atom = nonCoherentAtomSize_ ? static_cast<u64>(nonCoherentAtomSize_) : 256ull;
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    u64 best = 0;
    for (u32 i = 0; i < FRAME_COUNT; ++i) {
        if (recording && i == currentFrame_) continue;
        const FramePool& pool = pools_[i];
        if (pool.buffer == VK_NULL_HANDLE || !pool.mappedPtr || pool.borrowed || pool.quarantined) continue;
        if (recording && (pool.offset != 0 || pool.readers)) continue;
        const u64 alignedBase = (pool.offset + atom - 1) & ~(atom - 1);
        if (alignedBase >= pool.capacity) continue;
        // Round usable tail down to a multiple of atom (and 4 bytes) so atom-aligned flush stays inside capacity.
        const u64 avail = ((pool.capacity - alignedBase) / atom) * atom;
        if (avail > best) best = avail;
    }
    return best;
}

void VulkanStagingAllocator::NoteTransientStagingAlloc(u64 bytes) {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    transientActiveBytes_ += bytes;
    const u64 combined = totalAllocatedBytes_ + transientActiveBytes_;
    if (combined > physicalPeakBytes_) physicalPeakBytes_ = combined;
}

void VulkanStagingAllocator::NoteTransientStagingFree(u64 bytes) {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    transientActiveBytes_ = (transientActiveBytes_ >= bytes) ? (transientActiveBytes_ - bytes) : 0;
}

bool VulkanStagingAllocator::BorrowIdlePoolSlice(u64 size, VkBuffer& outBuffer,
                                                 VmaAllocation& outAlloc,
                                                 void*& outMapped, u32& outPoolIndex) {
    outBuffer = VK_NULL_HANDLE;
    outAlloc = nullptr;
    outMapped = nullptr;
    outPoolIndex = UINT32_MAX;
    if (!initialized_ || size == 0 || size > poolCapacity_) return false;
    if (vkDevice_ && vkDevice_->IsFrameRecording()) return false;

    std::lock_guard<std::mutex> lock(telemetryMutex_);
    for (u32 offsetIdx = 0; offsetIdx < FRAME_COUNT; ++offsetIdx) {
        const u32 idx = (currentFrame_ + offsetIdx) % FRAME_COUNT;
        FramePool& pool = pools_[idx];
        if (pool.buffer == VK_NULL_HANDLE || !pool.mappedPtr || pool.capacity < size) continue;
        if (pool.borrowed || pool.quarantined || pool.offset != 0 || pool.readers) continue;
        pool.borrowed = true;
        pool.borrowedBaseOffset = 0;
        pool.offset = size;
        u64 activeTotal = 0;
        for (u32 i = 0; i < FRAME_COUNT; ++i) activeTotal += pools_[i].offset;
        if (activeTotal > highWaterBytes_) highWaterBytes_ = activeTotal;
        outBuffer = pool.buffer;
        outAlloc = pool.allocation;
        outMapped = pool.mappedPtr;
        outPoolIndex = idx;
        return true;
    }
    return false;
}

bool VulkanStagingAllocator::BorrowPoolSlice(u64 size, VkBuffer& outBuffer,
                                             VmaAllocation& outAlloc,
                                             void*& outMapped, u64& outOffset,
                                             u32& outPoolIndex) {
    outBuffer = VK_NULL_HANDLE;
    outAlloc = nullptr;
    outMapped = nullptr;
    outOffset = 0;
    outPoolIndex = UINT32_MAX;
    if (!initialized_ || size == 0 || size > poolCapacity_) return false;
    const bool recording = vkDevice_ && vkDevice_->IsFrameRecording();
    const u64 atom = nonCoherentAtomSize_ ? static_cast<u64>(nonCoherentAtomSize_) : 256ull;
    const u64 flushAlignedSize = ((size + atom - 1) / atom) * atom;
    if (flushAlignedSize > poolCapacity_) return false;

    std::lock_guard<std::mutex> lock(telemetryMutex_);
    // Pass 1: prefer completely idle pools (offset == 0 && pending.empty()).
    // Pass 2 (outside active frame recording): borrow a disjoint atom-aligned tail slice
    // from a partially occupied pool without touching [0, prevOffset) or allocating extra VMA memory.
    for (u32 pass = 0; pass < (recording ? 1u : 2u); ++pass) {
        for (u32 offsetIdx = 0; offsetIdx < FRAME_COUNT; ++offsetIdx) {
            const u32 idx = (currentFrame_ + offsetIdx) % FRAME_COUNT;
            if (recording && idx == currentFrame_) continue;
            FramePool& pool = pools_[idx];
            if (pool.buffer == VK_NULL_HANDLE || !pool.mappedPtr) continue;
            if (pool.borrowed || pool.quarantined) continue;
            if (pass == 0 && (pool.offset != 0 || pool.readers)) continue;
            const u64 baseOffset = (pass == 0) ? 0ull : ((pool.offset + atom - 1) & ~(atom - 1));
            if (baseOffset > pool.capacity || flushAlignedSize > pool.capacity - baseOffset) continue;
            pool.borrowed = true;
            pool.borrowedBaseOffset = pool.offset;
            pool.offset = baseOffset + size;
            u64 activeTotal = 0;
            for (u32 i = 0; i < FRAME_COUNT; ++i) activeTotal += pools_[i].offset;
            if (activeTotal > highWaterBytes_) highWaterBytes_ = activeTotal;
            outBuffer = pool.buffer;
            outAlloc = pool.allocation;
            outMapped = static_cast<u8*>(pool.mappedPtr) + baseOffset;
            outOffset = baseOffset;
            outPoolIndex = idx;
            return true;
        }
    }
    return false;
}

void VulkanStagingAllocator::ReleaseIdlePoolSlice(u32 poolIndex, bool completed) {
    if (poolIndex >= FRAME_COUNT) return;
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    FramePool& pool = pools_[poolIndex];
    pool.borrowed = false;
    if (completed) {
        pool.offset = pool.borrowedBaseOffset;
        pool.borrowedBaseOffset = 0;
        if (pool.offset == 0) {
            pool.dirtyRanges.clear();
        }
    } else {
        // Keep quarantined until confirmed device idle so GPU-in-flight bytes are never overwritten.
        pool.quarantined = true;
    }
}

bool VulkanStagingAllocator::DrainQuarantinedAfterDeviceIdle() {
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        bool anyPoolQuarantined = false;
        for (u32 i = 0; i < FRAME_COUNT; ++i) {
            if (pools_[i].quarantined) anyPoolQuarantined = true;
        }
        if (quarantinedProbes_.empty() && !anyPoolQuarantined) return true;
    }
    if (device_ == VK_NULL_HANDLE || vkDeviceWaitIdle(device_) != VK_SUCCESS) {
        // Unconfirmed idle: keep quarantined resources alive rather than causing UAF.
        return false;
    }
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    DestroyQuarantinedProbesLocked();
    for (u32 i = 0; i < FRAME_COUNT; ++i) {
        if (pools_[i].quarantined) {
            pools_[i].quarantined = false;
            pools_[i].borrowed = false;
            pools_[i].offset = pools_[i].borrowedBaseOffset;
            pools_[i].borrowedBaseOffset = 0;
            pools_[i].dirtyRanges.clear();
        }
    }
    return true;
}

bool VulkanStagingAllocator::RunNonCoherentFlushProbe(VkPhysicalDevice physicalDevice,
                                                      NonCoherentProbeResult& out,
                                                      bool simulateWaitTimeout) {
    out = {};
    if (!initialized_ || !physicalDevice || !allocator_ || !device_ || !vkDevice_) return false;

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);
    for (u32 i = 0; i < memProps.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = memProps.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            ++out.nonCoherentHeapCount;
            if (out.memoryTypeIndex == UINT32_MAX) {
                out.memoryTypeIndex = i;
                out.memoryPropertyFlags = f;
            }
        }
    }
    out.atomSize = nonCoherentAtomSize_ ? nonCoherentAtomSize_ : 256u;
    if (out.nonCoherentHeapCount == 0 && !simulateWaitTimeout) {
        out.unavailable = true;
        return true;
    }

    const u64 atom = out.atomSize;
    constexpr u64 kGuard = 128;
    constexpr u64 kPayload = 4096 + 37; // intentionally non-aligned tail
    constexpr u64 kTotal = kGuard + kPayload + kGuard;
    const u64 kStagingSize = ((kTotal + atom - 1) / atom) * atom;
    out.payloadBytes = kPayload;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = kStagingSize;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
    if (out.nonCoherentHeapCount > 0) {
        aci.memoryTypeBits = (1u << out.memoryTypeIndex);
    } else {
        // Fault-injection mode on unified/coherent-only devices exercises the quarantine path.
        aci.flags |= VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        aci.usage = VMA_MEMORY_USAGE_AUTO;
    }

    VkBuffer ncStaging = VK_NULL_HANDLE;
    VmaAllocation ncAlloc = nullptr;
    VmaAllocationInfo ncInfo{};
    if (vmaCreateBuffer(allocator_, &bci, &aci, &ncStaging, &ncAlloc, &ncInfo) != VK_SUCCESS ||
        !ncInfo.pMappedData) {
        // Allocation failure must NOT be misclassified as unavailable heap type.
        out.allocationFailed = true;
        out.memoryPropertyFlags = 0;
        return false;
    }

    VkMemoryPropertyFlags actualFlags = 0;
    vmaGetAllocationMemoryProperties(allocator_, ncAlloc, &actualFlags);
    out.memoryPropertyFlags = actualFlags;
    if (!simulateWaitTimeout &&
        ((actualFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0 ||
         (actualFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0)) {
        vmaDestroyBuffer(allocator_, ncStaging, ncAlloc);
        return false;
    }

    std::vector<u8> expected(kTotal, 0x5A);
    for (u64 i = 0; i < kPayload; ++i) {
        expected[kGuard + i] = static_cast<u8>((i * 29u + 7u) & 0xFFu);
    }
    std::memcpy(ncInfo.pMappedData, expected.data(), kTotal);
    const u64 flushSize = ((kTotal + atom - 1) / atom) * atom;
    if (vmaFlushAllocation(allocator_, ncAlloc, 0, flushSize) != VK_SUCCESS) {
        vmaDestroyBuffer(allocator_, ncStaging, ncAlloc);
        return false;
    }

    VkBufferCreateInfo dstCI{};
    dstCI.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    dstCI.size = kStagingSize;
    dstCI.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    dstCI.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo dstACI{};
    dstACI.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    VkBuffer dstBuf = VK_NULL_HANDLE;
    VmaAllocation dstAlloc = nullptr;
    if (vmaCreateBuffer(allocator_, &dstCI, &dstACI, &dstBuf, &dstAlloc, nullptr) != VK_SUCCESS) {
        vmaDestroyBuffer(allocator_, ncStaging, ncAlloc);
        out.allocationFailed = true;
        return false;
    }

    VkBufferCreateInfo rbCI{};
    rbCI.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    rbCI.size = kStagingSize;
    rbCI.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    rbCI.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo rbACI{};
    rbACI.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    rbACI.usage = VMA_MEMORY_USAGE_AUTO;
    VkBuffer rbBuf = VK_NULL_HANDLE;
    VmaAllocation rbAlloc = nullptr;
    VmaAllocationInfo rbInfo{};
    if (vmaCreateBuffer(allocator_, &rbCI, &rbACI, &rbBuf, &rbAlloc, &rbInfo) != VK_SUCCESS ||
        !rbInfo.pMappedData) {
        vmaDestroyBuffer(allocator_, dstBuf, dstAlloc);
        vmaDestroyBuffer(allocator_, ncStaging, ncAlloc);
        out.allocationFailed = true;
        return false;
    }
    std::memset(rbInfo.pMappedData, 0xA5, kTotal);
    vmaFlushAllocation(allocator_, rbAlloc, 0, kStagingSize);

    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pci.queueFamilyIndex = queueFamily_;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool submitted = false;
    bool completed = false;
    bool ok = false;

    if (vkCreateCommandPool(device_, &pci, nullptr, &pool) == VK_SUCCESS) {
        VkCommandBufferAllocateInfo cbAI{};
        cbAI.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbAI.commandPool = pool;
        cbAI.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbAI.commandBufferCount = 1;
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkAllocateCommandBuffers(device_, &cbAI, &cmd) == VK_SUCCESS &&
            vkCreateFence(device_, &fci, nullptr, &fence) == VK_SUCCESS) {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            if (vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS) {
                VkBufferCopy c1{0, 0, kTotal};
                vkCmdCopyBuffer(cmd, ncStaging, dstBuf, 1, &c1);
                VkBufferMemoryBarrier b1{};
                b1.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                b1.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                b1.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b1.buffer = dstBuf;
                b1.offset = 0;
                b1.size = kTotal;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 1, &b1, 0, nullptr);
                vkCmdCopyBuffer(cmd, dstBuf, rbBuf, 1, &c1);
                VkBufferMemoryBarrier b2{};
                b2.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                b2.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                b2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b2.buffer = rbBuf;
                b2.offset = 0;
                b2.size = kTotal;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 0, nullptr, 1, &b2, 0, nullptr);
                if (vkEndCommandBuffer(cmd) == VK_SUCCESS) {
                    VkSubmitInfo si{};
                    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.commandBufferCount = 1;
                    si.pCommandBuffers = &cmd;
                    if (vkDevice_->SubmitOnGraphicsQueue(si, fence)) {
                        submitted = true;
                        const VkResult waitRes = simulateWaitTimeout
                            ? VK_TIMEOUT
                            : vkWaitForFences(device_, 1, &fence, VK_TRUE, 5000000000ULL);
                        if (waitRes == VK_SUCCESS) {
                            completed = true;
                            if (vmaInvalidateAllocation(allocator_, rbAlloc, 0, kStagingSize) == VK_SUCCESS) {
                                ok = (std::memcmp(rbInfo.pMappedData, expected.data(), kTotal) == 0);
                            }
                        } else {
                            out.waitTimedOut = true;
                        }
                    }
                }
            }
        }
    }

    if (submitted && !completed) {
        // NEVER destroy potentially GPU-in-flight resources after an unconfirmed/timed-out wait.
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        quarantinedProbes_.push_back(QuarantinedProbe{
            fence, pool, cmd, ncStaging, ncAlloc, dstBuf, dstAlloc, rbBuf, rbAlloc
        });
        out.quarantined = true;
        out.verified = false;
        return false;
    }

    if (fence != VK_NULL_HANDLE) vkDestroyFence(device_, fence, nullptr);
    if (cmd != VK_NULL_HANDLE && pool != VK_NULL_HANDLE) vkFreeCommandBuffers(device_, pool, 1, &cmd);
    if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(device_, pool, nullptr);
    vmaDestroyBuffer(allocator_, rbBuf, rbAlloc);
    vmaDestroyBuffer(allocator_, dstBuf, dstAlloc);
    vmaDestroyBuffer(allocator_, ncStaging, ncAlloc);

    out.verified = ok;
    return ok;
}

} // namespace prism::graphics::rhi

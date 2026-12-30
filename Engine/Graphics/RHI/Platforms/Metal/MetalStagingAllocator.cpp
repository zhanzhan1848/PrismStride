/**
 * @file MetalStagingAllocator.cpp
 */

#include "MetalStagingAllocator.h"
#include "Graphics/Utilities/CommandGpuTiming.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::rhi {

MetalStagingAllocator::~MetalStagingAllocator() {
    Shutdown();
}

MetalStagingAllocator::Page MetalStagingAllocator::NewPage(u64 size) {
    auto* buffer = device_->newBuffer(size, MTL::ResourceStorageModeShared);
    if (!buffer) return {};
    return Page(buffer, [](MTL::Buffer* page) { page->release(); });
}

void MetalStagingAllocator::Initialize(MTL::Device* device,
                                       MTL::CommandQueue* transferQueue,
                                       u64 poolSize) {
    assert(device != nullptr);
    assert(!initialized_ && "MetalStagingAllocator already initialized");

    device_ = device;
    device_->retain();
    transferQueue_ = transferQueue;  // Not retained — MetalDevice owns it

    for (u32 i = 0; i < FRAME_COUNT; ++i) {
        pools_[i].buffer = NewPage(poolSize);
        if (!pools_[i].buffer) {
            // Allocation failure — abort with partial state
            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalStagingAllocator] Failed to allocate pool " << i
                      << " (size=" << poolSize << ")" << std::endl;
            Shutdown();
            return;
        }
        pools_[i].capacity = poolSize;
        pools_[i].offset = 0;
    }

    currentFrame_ = 0;
    initialized_ = true;
    // 运行时可见性：池容量直接进日志（2026-12-09 排查 16MB→64MB 默认实参
    // 未生效时加入——启动日志即可核验实际生效容量）。
    PRIMAL_LOG_STREAM(Info, "RHI") << "[MetalStagingAllocator] initialized: "
                                   << FRAME_COUNT << " pools x " << poolSize
                                   << " bytes/frame" << std::endl;
}

void MetalStagingAllocator::Shutdown() {
    pending_.clear();
    for (auto& pool : pools_) pool = {};

    if (device_) {
        device_->release();
        device_ = nullptr;
    }
    transferQueue_ = nullptr;
    initialized_ = false;
}

void MetalStagingAllocator::BeginFrame() {
    if (!initialized_) return;

    currentFrame_ = (currentFrame_ + 1) % FRAME_COUNT;
    auto& pool = pools_[currentFrame_];
    if (pool.buffer.use_count() == 1) pool.offset = 0;
}

MetalStagingAllocator::Allocation
MetalStagingAllocator::Allocate(u64 size, u64 alignment) {
    Allocation alloc{};

    if (!initialized_) {
        alloc.overflow = true;
        return alloc;
    }

    FramePool& pool = pools_[currentFrame_];

    // Align offset
    u64 alignedOffset = (pool.offset + alignment - 1) & ~(alignment - 1);
    if (alignedOffset > pool.capacity || size > pool.capacity - alignedOffset) {
        // Keep large uploads and overflow off the live page. Never force an
        // unrelated queue to wait or overwrite an unsubmitted command's bytes.
        alloc.stagingBuffer = NewPage(size);
        alloc.overflow = !alloc.stagingBuffer;
        if (!alloc.overflow) alloc.cpuPtr = alloc.stagingBuffer->contents();
        return alloc;
    }

    alloc.stagingBuffer = pool.buffer;
    alloc.offset = alignedOffset;
    alloc.cpuPtr = static_cast<u8*>(pool.buffer->contents()) + alignedOffset;
    alloc.overflow = false;

    pool.offset = alignedOffset + size;
    return alloc;
}

void MetalStagingAllocator::QueueBlit_Buffer(Allocation alloc,
                                              MTL::Buffer* dstBuffer,
                                              u64 dstOffset, u64 size) {
    if (!initialized_ || alloc.overflow || !dstBuffer) return;

    PendingBlit p{};
    p.srcBuffer     = alloc.stagingBuffer;
    p.srcOffset     = alloc.offset;
    p.dstBuffer     = NS::RetainPtr(dstBuffer);
    p.dstBufferOffset = dstOffset;
    p.size          = size;
    p.isTexture     = false;
    p.sequence      = nextSequence_++;

    pending_.push_back(std::move(p));
}

void MetalStagingAllocator::QueueBlit_Texture(Allocation alloc,
                                               MTL::Texture* dstTexture,
                                               u32 mipLevel, u32 slice,
                                               u32 originX, u32 originY, u32 originZ,
                                               u32 width, u32 height, u32 depth,
                                               u32 bytesPerRow, u32 bytesPerImage) {
    if (!initialized_ || alloc.overflow || !dstTexture) return;

    PendingBlit p{};
    p.srcBuffer     = alloc.stagingBuffer;
    p.srcOffset     = alloc.offset;
    p.dstTexture    = NS::RetainPtr(dstTexture);
    p.mipLevel      = mipLevel;
    p.slice         = slice;
    p.originX       = originX;
    p.originY       = originY;
    p.originZ       = originZ;
    p.width         = width;
    p.height        = height;
    p.depth         = depth;
    p.bytesPerRow   = bytesPerRow;
    p.bytesPerImage = bytesPerImage;
    p.isTexture     = true;
    p.sequence      = nextSequence_++;

    pending_.push_back(std::move(p));
}

bool MetalStagingAllocator::EncodePendingBlits(MTL::CommandBuffer* cmd, Batch& recording) {
    if (pending_.empty()) return true;
    if (!cmd) return false;

    MTL::BlitCommandEncoder* enc = cmd->blitCommandEncoder();
    if (!enc) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalStagingAllocator] Failed to create blit encoder" << std::endl;
        return false;
    }

    for (const auto& p : pending_) {
        if (p.isTexture) {
            MTL::Origin origin(p.originX, p.originY, p.originZ);
            MTL::Size  size(p.width, p.height, p.depth);
            // API: copyFromBuffer(srcBuffer, srcOffset, bytesPerRow, bytesPerImage, srcSize,
            //                     dstTexture, dstSlice, dstLevel, dstOrigin)
            enc->copyFromBuffer(p.srcBuffer.get(), p.srcOffset,
                                p.bytesPerRow, p.bytesPerImage,
                                size,
                                p.dstTexture.get(),
                                p.slice, p.mipLevel,
                                origin);
        } else {
            enc->copyFromBuffer(p.srcBuffer.get(), p.srcOffset,
                                p.dstBuffer.get(), p.dstBufferOffset,
                                p.size);
        }
    }

    enc->endEncoding();
    if (recording.empty()) recording.swap(pending_);
    else {
        recording.insert(recording.end(), std::make_move_iterator(pending_.begin()),
                         std::make_move_iterator(pending_.end()));
        pending_.clear();
    }
    return true;
}

void MetalStagingAllocator::Cancel(Batch& recording) {
    if (recording.empty()) return;
    // Several recordings may be cancelled in any order. Replay writes in
    // the order the caller issued them, including overlapping subregions.
    pending_.insert(pending_.end(), std::make_move_iterator(recording.begin()),
                    std::make_move_iterator(recording.end()));
    std::sort(pending_.begin(), pending_.end(),
              [](const auto& a, const auto& b) { return a.sequence < b.sequence; });
    recording.clear();
}

void MetalStagingAllocator::FlushBlocking() {
    if (!initialized_) return;
    if (!transferQueue_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalStagingAllocator] FlushBlocking: no transfer queue" << std::endl;
        return;
    }

    if (pending_.empty()) return;

    MTL::CommandBuffer* cmd = transferQueue_->commandBuffer();
    if (!cmd) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalStagingAllocator] FlushBlocking: commandBuffer() failed" << std::endl;
        return;
    }

    Batch uploads;
    if (!EncodePendingBlits(cmd, uploads)) return;
    CommandGpuTiming::NextMetalTicket();
    cmd->commit();
    cmd->waitUntilCompleted();
    if (cmd->status() != MTL::CommandBufferStatusCompleted) Cancel(uploads);
    uploads.clear();
    auto& pool = pools_[currentFrame_];
    if (pool.buffer.use_count() == 1) pool.offset = 0;
}

} // namespace prism::graphics::rhi

/**
 * @file MetalCommandBuffer.cpp
 * @brief Metal 命令缓冲区实现
 * @author GameEngine VulkanCPP Team
 * @date 2026-01-07
 * @version 0.1.0
 */

#include "MetalCommandBuffer.h"
#include "../../Core/EncoderTimestamps.h"
#include <cstdlib>
#include "MetalDevice.h"
#include "MetalBuffer.h"
#include "MetalSync.h"
#include "MetalDescriptorSet.h"
#include "MetalTexture.h"
#include "MetalShader.h"
#include "MetalQuery.h"
#include "Engine/Common/CoreDiag.h"
#include <iostream>
#include <set>
#include <thread>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::rhi {

namespace {
const auto registerEncoderTiming = (EncoderTimestamps::bindMetal = MetalCommandBuffer::BindEncoderTimestamps);
}

void MetalCommandBuffer::BindEncoderTimestamps(RHICommandBuffer* cmd, EncoderTimestamps* timing) {
    auto& metal = *static_cast<MetalCommandBuffer*>(cmd);
    // Never split an encoder just for profiling. A live encoder crossing a
    // graph boundary cannot be attributed to either pass individually.
    if (timing && metal.currentEncoder_) timing->complete = false;
    metal.encoderTimestamps_ = timing;
}

void MetalCommandBuffer::trackEncoder(PendingEncoderTimestamp& pending, const char* stage) {
    auto& timing = *encoderTimestamps_;
    if (pending.active) {
        timing.complete = false;
        return;
    }
    const u32 base = timing.next;
    if (!timing.Allocate(2)) return;
    pending = {timing.pool, base, base + 1, true};
    timing.ranges.push_back({timing.pass, timing.encoder++, stage, base, base + 1});
}

MetalCommandBuffer::MetalCommandBuffer(MetalDevice& device, CommandQueueType type)
    : RHICommandBuffer(device, type) {}

MetalCommandBuffer::MetalCommandBuffer(MetalDevice& device, CommandQueueType type, MTL::RenderCommandEncoder* encoder)
    : RHICommandBuffer(device, type), isSecondary_(true) {
    currentEncoder_ = encoder;
    currentEncoderType_ = EncoderType::Render;
    renderPSOBound_ = false;
    currentGraphicsPipeline_ = handles::INVALID_PIPELINE;
    // Secondary buffer starts in Recording state
    state_ = CommandBufferState::Recording;
}

MetalCommandBuffer::~MetalCommandBuffer() {
    Destroy();
}

bool MetalCommandBuffer::Initialize() {
    if (state_ != CommandBufferState::Invalid) return true;
    
    if (isSecondary_) return true;

    // Create Guard Event for synchronization
    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    guardEventHandle_ = metalDevice.CreateSync();
    if (guardEventHandle_ == handles::INVALID_SYNC) return false;
    
    state_ = CommandBufferState::Reset;
    return true;
}

void MetalCommandBuffer::destroyImpl() {
    if (!uploads_.empty()) static_cast<MetalDevice&>(device_).GetStagingAllocator().Cancel(uploads_);
    if (isSecondary_) {
        // Secondary buffers don't own the encoder or command buffer
        currentEncoder_ = nullptr;
        currentEncoderType_ = EncoderType::None;
        return;
    }

    endCurrentEncoder();

    if (mtlCommandBuffer_) {
        auto mtlCmdBuf = mtlCommandBuffer_;
        device_.GetGarbageCollector().DeferredDestroy([mtlCmdBuf]() {
            mtlCmdBuf->release();
        });
        mtlCommandBuffer_ = nullptr;
    }
    
    if (pool_) {
        if (std::this_thread::get_id() == recordingThreadId_) {
            pool_->release();
        } else {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Warning: destroyImpl called on wrong thread (" 
                      << std::this_thread::get_id() << "), expected " << recordingThreadId_ 
                      << ". Leaking pool." << std::endl;
        }
        pool_ = nullptr;
    }

    if (guardEventHandle_ != handles::INVALID_SYNC) {
        MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
        metalDevice.DestroySync(guardEventHandle_);
        guardEventHandle_ = handles::INVALID_SYNC;
    }
}

bool MetalCommandBuffer::resetImpl() {
    if (!uploads_.empty()) static_cast<MetalDevice&>(device_).GetStagingAllocator().Cancel(uploads_);
    // Release existing resources but keep the object ready for Begin()
    // Do NOT call destroyImpl() as it destroys the guardEventHandle_ which is needed for reuse
    
    // Reset state tracking
    waitSemaphores_.clear();
    signalSemaphores_.clear();
    signalFence_ = handles::INVALID_SYNC;
    currentPrimitiveType_ = MTL::PrimitiveTypeTriangle;
    currentIndexType_ = MTL::IndexTypeUInt32;
    currentIndexBuffer_ = nullptr;
    currentIndexBufferOffset_ = 0;
    currentThreadGroupSize_ = MTL::Size::Make(1, 1, 1);
    
    if (isSecondary_) {
        // Secondary buffers don't own the encoder or command buffer
        currentEncoder_ = nullptr;
        currentEncoderType_ = EncoderType::None;
        return true;
    }

    endCurrentEncoder();

    if (mtlCommandBuffer_) {
        auto mtlCmdBuf = mtlCommandBuffer_;
        device_.GetGarbageCollector().DeferredDestroy([mtlCmdBuf]() {
            mtlCmdBuf->release();
        });
        mtlCommandBuffer_ = nullptr;
    }
    
    if (pool_) {
        if (std::this_thread::get_id() == recordingThreadId_) {
            pool_->release();
        } else {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Warning: resetImpl called on wrong thread (" 
                      << std::this_thread::get_id() << "), expected " << recordingThreadId_ 
                      << ". Leaking pool." << std::endl;
        }
        pool_ = nullptr;
    }

    return true;
}

bool MetalCommandBuffer::beginImpl() {
    if (mtlCommandBuffer_) {
        return false; // Already recording or recorded
    }

    recordingThreadId_ = std::this_thread::get_id();
    // std::cout << "[MetalCommandBuffer] BeginImpl: " << this << " Thread: " << recordingThreadId_ << std::endl;

    // Create autorelease pool for the recording session
    pool_ = NS::AutoreleasePool::alloc()->init();

    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    MTL::CommandQueue* queue = nullptr;
    
    switch (type_) {
        case CommandQueueType::Graphics:
            queue = metalDevice.GetGraphicsQueue();
            break;
        case CommandQueueType::Compute:
            queue = metalDevice.GetComputeQueue();
            break;
        case CommandQueueType::Transfer:
            queue = metalDevice.GetTransferQueue();
            break;
        default:
            queue = metalDevice.GetGraphicsQueue();
            break;
    }
    
    if (!queue) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Queue not found for type " << (int)type_ << std::endl;
        return false;
    }

    if (metalDevice.GetDesc().enableDebug) {
        auto* desc = MTL::CommandBufferDescriptor::alloc()->init();
        desc->setRetainedReferences(true);
        desc->setErrorOptions(MTL::CommandBufferErrorOptionEncoderExecutionStatus);
        mtlCommandBuffer_ = queue->commandBuffer(desc);
        desc->release();
    } else {
        mtlCommandBuffer_ = queue->commandBuffer();
    }
    if (!mtlCommandBuffer_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Failed to create command buffer" << std::endl;
        return false;
    }

    // Keep reference
    mtlCommandBuffer_->retain();

    // VT M0: 与 Vulkan 契约对齐(VulkanCommandBuffer::Begin 同款)— Begin 时
    // 先编码当前 pending staging blits,使 Begin 之前排队的上传(如加载期
    // updateData/updateRegion)先于本 cmdbuf 的用户 pass 执行。录制期间
    // 排队的 blits 仍由 submitImpl 在提交时编码(下一 cmdbuf 可见,同 Vulkan)。
    return metalDevice.GetStagingAllocator().EncodePendingBlits(mtlCommandBuffer_, uploads_);
}

bool MetalCommandBuffer::endImpl() {
    endCurrentEncoder();
    
    // std::cout << "[MetalCommandBuffer] EndImpl: " << this << " Thread: " << std::this_thread::get_id() << std::endl;

    // Release the autorelease pool created in Begin()
    // This MUST be done on the same thread that called Begin()
    if (pool_) {
        if (std::this_thread::get_id() == recordingThreadId_) {
            pool_->release();
        } else {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Error: EndImpl called on wrong thread (" 
                      << std::this_thread::get_id() << "), expected " << recordingThreadId_ 
                      << ". Leaking pool." << std::endl;
        }
        pool_ = nullptr;
    }
    
    return true;
}

bool MetalCommandBuffer::submitImpl(u32 waitFlags) {
    if (!mtlCommandBuffer_) return false;

    // Defensive: ensure no encoder is active before commit
    endCurrentEncoder();

    auto& metalDevice = static_cast<MetalDevice&>(device_);
    auto* fence = metalDevice.GetSync(signalFence_);
    if (signalFence_ != handles::INVALID_SYNC && (!fence || !fence->GetNativeEvent())) return false;
    for (const auto& semInfo : signalSemaphores_) {
        auto* sync = metalDevice.GetSync(semInfo.semaphore);
        if (!sync || !sync->GetNativeEvent()) return false;
    }

    // The work is already encoded. A wait appended to it would let the
    // earlier draws run first. Precede it on this queue only for unsatisfied waits.
    MTL::CommandBuffer* waits = nullptr;
    for (const auto& semInfo : waitSemaphores_) {
        auto* sync = metalDevice.GetSync(semInfo.semaphore);
        if (!sync || !sync->GetNativeEvent()) return false;
        if (sync->GetSignaledValue() >= semInfo.value) continue;
        if (!waits) waits = mtlCommandBuffer_->commandQueue()->commandBuffer();
        if (!waits) return false;
        waits->encodeWait(sync->GetNativeEvent(), semInfo.value);
    }

    // Uploads queued since Begin belong to this submission. Its completion
    // fence must cover these blits as well as all GPU semaphore signals.
    if (!metalDevice.GetStagingAllocator().EncodePendingBlits(mtlCommandBuffer_, uploads_)) return false;
    if (!uploads_.empty()) {
        // The RHI command may be reset or destroyed before GPU completion.
        auto batch = std::make_shared<MetalStagingAllocator::Batch>();
        batch->swap(uploads_);
        mtlCommandBuffer_->addCompletedHandler([batch](MTL::CommandBuffer*) { batch->clear(); });
    }
    for (const auto& semInfo : signalSemaphores_) {
        auto* sync = metalDevice.GetSync(semInfo.semaphore);
        mtlCommandBuffer_->encodeSignalEvent(sync->GetNativeEvent(), semInfo.value);
    }
    if (fence) {
        fence->TrackFenceSubmission(mtlCommandBuffer_);
        mtlCommandBuffer_->encodeSignalEvent(fence->GetNativeEvent(), fence->AcquireNextSignalValue());
    }

    // Add completion handler for GPU timing - REMOVED due to Use-After-Free risk
    // Accessing 'this' in the completion handler is unsafe because the CommandBuffer object
    // might be destroyed/pooled before the GPU finishes execution.
    // Timing stats will be updated in WaitForCompletion() instead.
    /*
    if (mtlCommandBuffer_) {
        MetalCommandBuffer* self = this;
         mtlCommandBuffer_->addCompletedHandler([self](MTL::CommandBuffer* buffer) {
             CFTimeInterval start = buffer->GPUStartTime();
             CFTimeInterval end = buffer->GPUEndTime();
             if (start != 0 && end != 0) {
                  self->stats_.commandExecutionTime = (float)((end - start) * 1000.0);
             }
         });
     }
    */

    // TEMP diagnosis (T8.13 two-state flip / system instability): log any
    // command buffer that does NOT complete cleanly. An errored buffer never
    // executes its encoded event signals, which would leave the frame fence
    // target permanently unreachable (every later frame times out). No 'this'
    // capture — safe against the pooled-command-buffer use-after-free noted
    // above.
    mtlCommandBuffer_->addCompletedHandler([](MTL::CommandBuffer* buffer) {
        MTL::CommandBufferStatus st = buffer->status();
        if (st != MTL::CommandBufferStatusCompleted) {
            NS::Error* err = buffer->error();
            // 命令缓冲失败重定向进 diag 通道（CLI 规划 §11.3 轨道 B）——历史 Metal
            // 取证（fence 超时/indirect args 撕裂）全靠这行 cerr，装了回调后
            // 宿主面板与黑匣子也能看到。
            std::string msg = std::string("[MetalCB] buffer finished status=") + std::to_string((int)st)
                + " error=" + (err ? err->localizedDescription()->utf8String() : "none");
            prism::diag::Emit(prism::diag::kLevelError, "RHI", msg.c_str());
            PRIMAL_LOG_STREAM(Error, "RHI") << msg << std::endl;
            if (err && err->userInfo()) {
                auto* infos = err->userInfo()->object<NS::Array>(MTL::CommandBufferEncoderInfoErrorKey);
                if (infos) {
                    for (NS::UInteger i = 0; i < infos->count(); ++i) {
                        auto* info = infos->object<MTL::CommandBufferEncoderInfo>(i);
                        auto* label = info->label();
                        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalEncoderError] label="
                            << (label ? label->utf8String() : "<unlabeled>")
                            << " state=" << static_cast<int>(info->errorState()) << std::endl;
                        auto* signs = info->debugSignposts();
                        if (signs) {
                            for (NS::UInteger j = 0; j < signs->count(); ++j)
                                PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalEncoderSignpost] "
                                    << signs->object<NS::String>(j)->utf8String() << std::endl;
                        }
                    }
                }
            }
        }
    });

    if (waits) waits->commit();
    mtlCommandBuffer_->commit();
    
    return true;
}

bool MetalCommandBuffer::waitForCompletionImpl() {
    if (!mtlCommandBuffer_) return false;
    
    mtlCommandBuffer_->waitUntilCompleted();
    
    // waitUntilCompleted also returns for a failed submission. Do not
    // publish page contents or advance a completion ticket in that case.
    if (mtlCommandBuffer_->status() != MTL::CommandBufferStatusCompleted) {
        lastGpuDurationMs_ = 0.0;
        return false;
    }

    // Update execution time stats safely here
    CFTimeInterval start = mtlCommandBuffer_->GPUStartTime();
    CFTimeInterval end = mtlCommandBuffer_->GPUEndTime();
    stats_.gpuStartSeconds = start;
    stats_.gpuEndSeconds = end;
    stats_.commandExecutionTime = 0.0f;
    if (start > 0.0 && end >= start) {
        lastGpuDurationMs_ = (end - start) * 1000.0;
        stats_.commandExecutionTime = static_cast<float>(lastGpuDurationMs_);
    } else {
        lastGpuDurationMs_ = 0.0;
    }
    
    return true;
}

void MetalCommandBuffer::endCurrentEncoder() {
    if (currentEncoder_) {
        currentEncoder_->endEncoding();
        currentEncoder_ = nullptr;
    }
    currentEncoderType_ = EncoderType::None;
}

void MetalCommandBuffer::BeginComputePassWithTimestamps(QueryPoolHandle queryPool, u32 beginIndex, u32 endIndex) {
    endCurrentEncoder();
    pendingComputeTimestamp_ = {queryPool, beginIndex, endIndex, queryPool != handles::INVALID_QUERY_POOL};
}

void MetalCommandBuffer::BeginBlitPassWithTimestamps(QueryPoolHandle queryPool, u32 beginIndex, u32 endIndex) {
    endCurrentEncoder();
    pendingBlitTimestamp_ = {queryPool, beginIndex, endIndex, queryPool != handles::INVALID_QUERY_POOL};
}

MTL::BlitCommandEncoder* MetalCommandBuffer::getBlitEncoder() {
    if (currentEncoderType_ == EncoderType::Blit && !pendingBlitTimestamp_.active) {
        return static_cast<MTL::BlitCommandEncoder*>(currentEncoder_);
    }
    
    endCurrentEncoder();
    
    if (!mtlCommandBuffer_) return nullptr;
    
    MTL::BlitCommandEncoder* encoder = nullptr;
    if (encoderTimestamps_) trackEncoder(pendingBlitTimestamp_, "blit");
    if (pendingBlitTimestamp_.active) {
        MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
        MetalQueryPool* pool = metalDevice.GetQueryPool(pendingBlitTimestamp_.pool);
        if (pool && pool->GetType() == MetalQueryType::Timestamp &&
            pool->GetNativeBuffer() && pool->GetCapabilities().atStageBoundary) {
            MTL::BlitPassDescriptor* blitDesc = MTL::BlitPassDescriptor::blitPassDescriptor();
            auto* att = blitDesc->sampleBufferAttachments()->object(0);
            att->setSampleBuffer(pool->GetNativeBuffer());
            att->setStartOfEncoderSampleIndex(pendingBlitTimestamp_.beginIndex);
            att->setEndOfEncoderSampleIndex(pendingBlitTimestamp_.endIndex);
            encoder = mtlCommandBuffer_->blitCommandEncoder(blitDesc);
        }
        pendingBlitTimestamp_.active = false;
        if (!encoder && encoderTimestamps_) encoderTimestamps_->complete = false;
    }
    if (!encoder) {
        encoder = mtlCommandBuffer_->blitCommandEncoder();
    }
    currentEncoder_ = encoder;
    currentEncoderType_ = EncoderType::Blit;
    return encoder;
}

MTL::ComputeCommandEncoder* MetalCommandBuffer::getComputeEncoder() {
    if (currentEncoderType_ == EncoderType::Compute && !pendingComputeTimestamp_.active) {
        return static_cast<MTL::ComputeCommandEncoder*>(currentEncoder_);
    }

    endCurrentEncoder();

    if (!mtlCommandBuffer_) return nullptr;

    MTL::ComputeCommandEncoder* encoder = nullptr;
    if (encoderTimestamps_) trackEncoder(pendingComputeTimestamp_, "compute");
    if (pendingComputeTimestamp_.active) {
        MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
        MetalQueryPool* pool = metalDevice.GetQueryPool(pendingComputeTimestamp_.pool);
        if (pool && pool->GetType() == MetalQueryType::Timestamp &&
            pool->GetNativeBuffer() && pool->GetCapabilities().atStageBoundary) {
            MTL::ComputePassDescriptor* compDesc = MTL::ComputePassDescriptor::computePassDescriptor();
            auto* att = compDesc->sampleBufferAttachments()->object(0);
            att->setSampleBuffer(pool->GetNativeBuffer());
            att->setStartOfEncoderSampleIndex(pendingComputeTimestamp_.beginIndex);
            att->setEndOfEncoderSampleIndex(pendingComputeTimestamp_.endIndex);
            encoder = mtlCommandBuffer_->computeCommandEncoder(compDesc);
        }
        pendingComputeTimestamp_.active = false;
        if (!encoder && encoderTimestamps_) encoderTimestamps_->complete = false;
    }
    if (!encoder) {
        encoder = mtlCommandBuffer_->computeCommandEncoder();
    }
    currentEncoder_ = encoder;
    currentEncoderType_ = EncoderType::Compute;
    // Metal pipeline state is per-encoder: a bind that succeeded on a previous
    // encoder must not validate this one's dispatches — BUT re-bind the last
    // compute pipeline so "bind → encoder-ending barrier → dispatch" passes
    // keep working (否则每个 barrier 后的新 encoder 上 Dispatch 全被跳过，
    // 表现为整条 pass 的帧间丢失/暗部移动)。
    if (lastComputePipelineState_) {
        encoder->setComputePipelineState(lastComputePipelineState_);
        computePipelineBoundEncoder_ = encoder;
        // 重放最后一个 descriptor set——只重放 pipeline 会让 Dispatch 以
        // 缺绑定执行（blurCS2D "missing Buffer binding at index 2" 实证）。
        if (lastComputeSetHandle_ != rhi::handles::INVALID_DESCRIPTOR_SET) {
            BindDescriptorSets(PipelineBindPoint::Compute,
                               rhi::handles::INVALID_PIPELINE_LAYOUT, 0, 1,
                               &lastComputeSetHandle_, 0, nullptr);
        }
    } else {
        computePipelineBoundEncoder_ = nullptr;
    }
    return encoder;
}

// === Render Commands ===

void MetalCommandBuffer::trackRenderEncoder(MTL::RenderPassDescriptor* passDesc, const RenderPassDesc& desc) {
    auto& t = *encoderTimestamps_;
    MetalQueryPool* pool = static_cast<MetalDevice&>(device_).GetQueryPool(t.pool);
    const bool shared = desc.enableTimestamp;
    const u32 base = t.next;
    if (!pool || !pool->GetNativeBuffer() || !pool->GetCapabilities().atStageBoundary ||
        (shared && desc.timestampQueryPool != t.pool)) {
        t.complete = false;
    } else if (t.Allocate(shared ? 2 : 4)) {
        // Reuse the graph's outer samples when this is an automatic pass.
        const u32 start = shared ? desc.beginTimestampIndex : base + 2;
        const u32 end = shared ? desc.endTimestampIndex : base + 3;
        auto* att = passDesc->sampleBufferAttachments()->object(0);
        att->setSampleBuffer(pool->GetNativeBuffer());
        att->setStartOfVertexSampleIndex(start);
        att->setEndOfVertexSampleIndex(base);
        att->setStartOfFragmentSampleIndex(base + 1);
        att->setEndOfFragmentSampleIndex(end);
        t.ranges.push_back({t.pass, t.encoder, "vertex", start, base});
        t.ranges.push_back({t.pass, t.encoder++, "fragment", base + 1, end});
    }
}

void MetalCommandBuffer::BeginRenderPass(const RenderPassDesc& desc) {
    static int passCount = 0;
    passCount++;
    
    // Log first 5 render passes with texture details
    if (passCount <= 5) {
        PRIMAL_LOG_STREAM(Info, "RHI") << "[Metal] BeginRenderPass #" << passCount << ": colorAttachments=" << desc.colorAttachments.size();
        if (!desc.colorAttachments.empty()) {
            PRIMAL_LOG_STREAM(Info, "RHI") << " texture[0]=" << desc.colorAttachments[0].texture
                      << " loadOp=" << (int)desc.colorAttachments[0].loadOp;
        }
        PRIMAL_LOG_STREAM(Info, "RHI") << std::endl;
    }
    
    if (isSecondary_) return;

    endCurrentEncoder();
    
    // Construct MTLRenderPassDescriptor
    MTL::RenderPassDescriptor* passDesc = MTL::RenderPassDescriptor::renderPassDescriptor();
    
    // Setup color attachments
    for (size_t i = 0; i < desc.colorAttachments.size(); ++i) {
        const auto& attachment = desc.colorAttachments[i];
        if (attachment.texture != handles::INVALID_RESOURCE) {
            MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
            MetalTexture* texture = metalDevice.GetTexture(attachment.texture);
            
            if (texture && texture->GetNativeTexture()) {
                MTL::RenderPassColorAttachmentDescriptor* ca = passDesc->colorAttachments()->object(i);
                ca->setTexture(texture->GetNativeTexture());
                // std::cout << "[MetalCommandBuffer] Bound color attachment " << i << " to texture " << texture->GetNativeTexture() << std::endl;
                ca->setSlice(attachment.arrayLayer);
                ca->setLevel(attachment.mipLevel);

                MTL::LoadAction metalLoadAction = MTL::LoadActionDontCare;
                switch (attachment.loadOp) {
                    case LoadAction::Load: metalLoadAction = MTL::LoadActionLoad; break;
                    case LoadAction::Clear: metalLoadAction = MTL::LoadActionClear; break;
                    case LoadAction::DontCare: metalLoadAction = MTL::LoadActionDontCare; break;
                }
                ca->setLoadAction(metalLoadAction);

                MTL::StoreAction metalStoreAction = MTL::StoreActionDontCare;
                switch (attachment.storeOp) {
                    case StoreAction::Store: metalStoreAction = MTL::StoreActionStore; break;
                    case StoreAction::DontCare: metalStoreAction = MTL::StoreActionDontCare; break;
                }
                ca->setStoreAction(metalStoreAction);
                
                if (attachment.loadOp == LoadAction::Clear) {
                    ca->setClearColor(MTL::ClearColor(
                        attachment.clearValue.color.r,
                        attachment.clearValue.color.g,
                        attachment.clearValue.color.b,
                        attachment.clearValue.color.a
                    ));
                }
            } else {
                 PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Failed to bind color attachment " << i << ": Texture or NativeTexture is null" << std::endl;
            }
        }
    }
    
    // Setup depth/stencil attachments
    if (desc.depthAttachment.texture != handles::INVALID_RESOURCE) {
        MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
        MetalTexture* texture = metalDevice.GetTexture(desc.depthAttachment.texture);
        
        if (texture && texture->GetNativeTexture()) {
            MTL::RenderPassDepthAttachmentDescriptor* da = passDesc->depthAttachment();
            da->setTexture(texture->GetNativeTexture());
            da->setSlice(desc.depthAttachment.arrayLayer);
            da->setLevel(desc.depthAttachment.mipLevel);
            
            MTL::LoadAction metalLoadAction = MTL::LoadActionDontCare;
            switch (desc.depthAttachment.loadOp) {
                case LoadAction::Load: metalLoadAction = MTL::LoadActionLoad; break;
                case LoadAction::Clear: metalLoadAction = MTL::LoadActionClear; break;
                case LoadAction::DontCare: metalLoadAction = MTL::LoadActionDontCare; break;
            }
            da->setLoadAction(metalLoadAction);
            da->setClearDepth(desc.depthAttachment.clearValue.depth);
            
            MTL::StoreAction metalStoreAction = MTL::StoreActionDontCare;
            switch (desc.depthAttachment.storeOp) {
                case StoreAction::Store: metalStoreAction = MTL::StoreActionStore; break;
                case StoreAction::DontCare: metalStoreAction = MTL::StoreActionDontCare; break;
            }
            da->setStoreAction(metalStoreAction);
        }
    }

    // Set Render Target Array Length (For Layered Rendering)
    if (desc.renderTargetArrayLength > 1) {
        passDesc->setRenderTargetArrayLength(desc.renderTargetArrayLength);
    }

    // Setup Timestamp Query
    if (desc.enableTimestamp && desc.timestampQueryPool != handles::INVALID_QUERY_POOL) {
        MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
        MetalQueryPool* pool = metalDevice.GetQueryPool(desc.timestampQueryPool);
        
        if (pool && pool->GetType() == MetalQueryType::Timestamp &&
            pool->GetCapabilities().atStageBoundary) {
            MTL::CounterSampleBuffer* buffer = pool->GetNativeBuffer();
            if (buffer) {
                MTL::RenderPassSampleBufferAttachmentDescriptor* attachment = passDesc->sampleBufferAttachments()->object(0);
                attachment->setSampleBuffer(buffer);
                attachment->setStartOfVertexSampleIndex(desc.beginTimestampIndex);
                attachment->setEndOfFragmentSampleIndex(desc.endTimestampIndex);
            }
        }
    }
    
    if (encoderTimestamps_) trackRenderEncoder(passDesc, desc);

    if (mtlCommandBuffer_) {
                MTL::RenderCommandEncoder* encoder = mtlCommandBuffer_->renderCommandEncoder(passDesc);
                if (!encoder) {
                    if (encoderTimestamps_) encoderTimestamps_->complete = false;
                    PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Failed to create render command encoder!" << std::endl;
                    if (passDesc->colorAttachments()->object(0)->texture() == nullptr) {
                         PRIMAL_LOG_STREAM(Error, "RHI") << "  Color Attachment 0 texture is null" << std::endl;
                    }
                }
                currentEncoder_ = encoder;
                currentEncoderType_ = EncoderType::Render;
    renderPSOBound_ = false;
    currentGraphicsPipeline_ = handles::INVALID_PIPELINE;
                
                // Initial state setup (viewport, scissor)
                SetViewport(desc.viewport);
                SetScissor(desc.scissor);
            } else {
                PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] mtlCommandBuffer_ is null in BeginRenderPass!" << std::endl;
            }
    
    // Descriptor is autoreleased
}

void MetalCommandBuffer::BeginRenderPass(RenderPassHandle renderPass) {
    if (isSecondary_) return;

    endCurrentEncoder();
    
    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    MetalRenderPass* pass = metalDevice.GetRenderPass(renderPass);
    if (!pass) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Invalid RenderPass handle" << std::endl;
        return;
    }

    MTL::RenderPassDescriptor* passDesc = pass->GetNativeRenderPassDescriptor();
    if (!passDesc) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Failed to get native RenderPass descriptor" << std::endl;
        return;
    }

    if (mtlCommandBuffer_) {
        // The cached descriptor outlives the frame slot and its query pool.
        if (encoderTimestamps_) {
            passDesc = passDesc->copy();
            trackRenderEncoder(passDesc, pass->GetDesc());
        }
        MTL::RenderCommandEncoder* encoder = mtlCommandBuffer_->renderCommandEncoder(passDesc);
        if (encoderTimestamps_) {
            passDesc->release();
            if (!encoder) encoderTimestamps_->complete = false;
        }
        currentEncoder_ = encoder;
        currentEncoderType_ = EncoderType::Render;
    renderPSOBound_ = false;
    currentGraphicsPipeline_ = handles::INVALID_PIPELINE;

        if (!encoder) {
            static int nullEncoderCount = 0;
            nullEncoderCount++;
            if (nullEncoderCount <= 3) {
                PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] CRITICAL: renderCommandEncoder returned nilULL!" << std::endl;
                PRIMAL_LOG_STREAM(Error, "RHI") << "  This means the render pass will be completely silent (no draws, no depth writes)." << std::endl;
            }
        } else {
            // DIAGNOSTIC: Check ALL attachments in the descriptor
            static int okCount = 0;
            okCount++;
            if (okCount <= 3) {
                auto* colorAttachments = passDesc->colorAttachments();
                int colorCount = 0;
                for (int i = 0; i < 8; ++i) {
                    auto* ca = colorAttachments->object(i);
                    if (ca && ca->texture()) colorCount++;
                }
                auto* depthDesc = passDesc->depthAttachment();
                PRIMAL_LOG_STREAM(Info, "RHI") << "[MetalCMD] BeginRenderPass OK: colorAttachments=" << colorCount
                          << " depthTex=" << (void*)(depthDesc ? depthDesc->texture() : nullptr)
                          << " depthLoad=" << (depthDesc ? (int)depthDesc->loadAction() : -1)
                          << " descColors=" << pass->GetDesc().colorAttachments.size()
                          << std::endl;
                // Print each color attachment texture pointer
                for (size_t i = 0; i < pass->GetDesc().colorAttachments.size() && i < 4; ++i) {
                    auto* ca = colorAttachments->object(i);
                    PRIMAL_LOG_STREAM(Info, "RHI") << "  color[" << i << "] tex=" << (void*)(ca ? ca->texture() : nullptr)
                              << " loadAction=" << (ca ? (int)ca->loadAction() : -1)
                              << " storeAction=" << (ca ? (int)ca->storeAction() : -1) << std::endl;
                }
            }
        }

        // Initial state setup (viewport, scissor)
        const auto& desc = pass->GetDesc();
        SetViewport(desc.viewport);
        SetScissor(desc.scissor);
    }
}

void MetalCommandBuffer::BeginParallelRenderPass(const RenderPassDesc& desc) {
    if (encoderTimestamps_) encoderTimestamps_->complete = false;
    if (isSecondary_) return;
    
    endCurrentEncoder();
    
    // Construct MTLRenderPassDescriptor
    MTL::RenderPassDescriptor* passDesc = MTL::RenderPassDescriptor::renderPassDescriptor();
    
    // Setup color attachments
    for (size_t i = 0; i < desc.colorAttachments.size(); ++i) {
        const auto& attachment = desc.colorAttachments[i];
        if (attachment.texture != handles::INVALID_RESOURCE) {
            MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
            MetalTexture* texture = metalDevice.GetTexture(attachment.texture);
            
            if (texture && texture->GetNativeTexture()) {
                MTL::RenderPassColorAttachmentDescriptor* ca = passDesc->colorAttachments()->object(i);
                ca->setTexture(texture->GetNativeTexture());
                MTL::LoadAction metalLoadAction = MTL::LoadActionDontCare;
                switch (attachment.loadOp) {
                    case LoadAction::Load: metalLoadAction = MTL::LoadActionLoad; break;
                    case LoadAction::Clear: metalLoadAction = MTL::LoadActionClear; break;
                    case LoadAction::DontCare: metalLoadAction = MTL::LoadActionDontCare; break;
                }
                ca->setLoadAction(metalLoadAction);

                MTL::StoreAction metalStoreAction = MTL::StoreActionDontCare;
                switch (attachment.storeOp) {
                    case StoreAction::Store: metalStoreAction = MTL::StoreActionStore; break;
                    case StoreAction::DontCare: metalStoreAction = MTL::StoreActionDontCare; break;
                }
                ca->setStoreAction(metalStoreAction);
                
                if (attachment.loadOp == LoadAction::Clear) {
                    ca->setClearColor(MTL::ClearColor(
                        attachment.clearValue.color.r,
                        attachment.clearValue.color.g,
                        attachment.clearValue.color.b,
                        attachment.clearValue.color.a
                    ));
                }
                
                // Mip/Layer setup if needed
                ca->setLevel(attachment.mipLevel);
                ca->setSlice(attachment.arrayLayer);
            }
        }
    }
    
    // Setup depth/stencil attachments
    if (desc.depthAttachment.texture != handles::INVALID_RESOURCE) {
        MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
        MetalTexture* texture = metalDevice.GetTexture(desc.depthAttachment.texture);
        
        if (texture && texture->GetNativeTexture()) {
            MTL::RenderPassDepthAttachmentDescriptor* da = passDesc->depthAttachment();
            da->setTexture(texture->GetNativeTexture());
            da->setSlice(desc.depthAttachment.arrayLayer);
            da->setLevel(desc.depthAttachment.mipLevel);
            
            MTL::LoadAction metalLoadAction = MTL::LoadActionDontCare;
            switch (desc.depthAttachment.loadOp) {
                case LoadAction::Load: metalLoadAction = MTL::LoadActionLoad; break;
                case LoadAction::Clear: metalLoadAction = MTL::LoadActionClear; break;
                case LoadAction::DontCare: metalLoadAction = MTL::LoadActionDontCare; break;
            }
            da->setLoadAction(metalLoadAction);
            da->setClearDepth(desc.depthAttachment.clearValue.depth);
            
            MTL::StoreAction metalStoreAction = MTL::StoreActionDontCare;
            switch (desc.depthAttachment.storeOp) {
                case StoreAction::Store: metalStoreAction = MTL::StoreActionStore; break;
                case StoreAction::DontCare: metalStoreAction = MTL::StoreActionDontCare; break;
            }
            da->setStoreAction(metalStoreAction);
        }
    }

    if (mtlCommandBuffer_) {
        parallelRenderEncoder_ = mtlCommandBuffer_->parallelRenderCommandEncoder(passDesc);
        currentEncoderType_ = EncoderType::Render;
    renderPSOBound_ = false;
    currentGraphicsPipeline_ = handles::INVALID_PIPELINE;
        currentEncoder_ = nullptr;
    }
}

void MetalCommandBuffer::BeginParallelRenderPass(RenderPassHandle renderPass) {
    if (encoderTimestamps_) encoderTimestamps_->complete = false;
    if (isSecondary_) return;

    endCurrentEncoder();
    
    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    MetalRenderPass* pass = metalDevice.GetRenderPass(renderPass);
    if (!pass) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Invalid RenderPass handle" << std::endl;
        return;
    }

    MTL::RenderPassDescriptor* passDesc = pass->GetNativeRenderPassDescriptor();
    if (!passDesc) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Failed to get native RenderPass descriptor" << std::endl;
        return;
    }

    if (mtlCommandBuffer_) {
        parallelRenderEncoder_ = mtlCommandBuffer_->parallelRenderCommandEncoder(passDesc);
        currentEncoderType_ = EncoderType::Render;
    renderPSOBound_ = false;
    currentGraphicsPipeline_ = handles::INVALID_PIPELINE;
        currentEncoder_ = nullptr;
    }
}

// ============================================================================
// P4c-F7: Secondary CommandBuffer / 并行录制(Core 统一虚函数对接)
// ============================================================================
CommandBufferHandle MetalCommandBuffer::BeginSecondaryCommandBuffer(
    const SecondaryCommandBufferDesc& desc) {
    (void)desc;  // Metal parallel 子 encoder 自动继承 parallel encoder 的目标
    if (isSecondary_ || !parallelRenderEncoder_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] BeginSecondaryCommandBuffer requires an "
                     "active parallel render pass on a primary" << std::endl;
        return handles::INVALID_COMMAND_BUFFER;
    }
    MTL::RenderCommandEncoder* subEncoder = parallelRenderEncoder_->renderCommandEncoder();
    if (!subEncoder) return handles::INVALID_COMMAND_BUFFER;

    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    u32 id = metalDevice.commandBufferAllocator_.Allocate(metalDevice, type_, subEncoder);
    return static_cast<CommandBufferHandle>(id);
}

void MetalCommandBuffer::ExecuteSecondaryCommandBuffers(u32 count,
                                                         CommandBufferHandle* secondaries) {
    // Metal:子 encoder 的命令自动并行汇入 parallel encoder — 无需显式
    // execute 调用;这里只把各 secondary 的 encoder 结束(等同 EndRenderPass
    // 的 secondary 分支),保证 End 前编码闭合。
    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    for (u32 i = 0; i < count; ++i) {
        MetalCommandBuffer* sec =
            metalDevice.commandBufferAllocator_.Get(static_cast<u32>(secondaries[i]));
        if (sec && sec->isSecondary_) {
            sec->EndRenderPass();  // secondary 分支:endEncoding
        }
    }
}

MetalCommandBuffer* MetalCommandBuffer::CreateSecondaryCommandBuffer() {
    if (!parallelRenderEncoder_) return nullptr;
    
    MTL::RenderCommandEncoder* subEncoder = parallelRenderEncoder_->renderCommandEncoder();
    if (!subEncoder) return nullptr;
    
    return new MetalCommandBuffer(static_cast<MetalDevice&>(device_), type_, subEncoder);
}

void MetalCommandBuffer::EndRenderPass() {
    if (isSecondary_) {
        if (currentEncoder_) {
            currentEncoder_->endEncoding();
            currentEncoder_ = nullptr;
        }
        return;
    }

    if (parallelRenderEncoder_) {
        parallelRenderEncoder_->endEncoding();
        parallelRenderEncoder_ = nullptr;
        currentEncoderType_ = EncoderType::None;
    } else if (currentEncoderType_ == EncoderType::Render) {
        endCurrentEncoder();
    }
}

void MetalCommandBuffer::SetViewport(const ViewportDesc& viewport) {
    // DEBUG: Log viewport settings for debug pass
    static int viewportCount = 0;
    viewportCount++;
    if (viewportCount > 100 && viewportCount <= 105) {
        PRIMAL_LOG_STREAM(Info, "RHI") << "[Metal] SetViewport #" << viewportCount 
                  << " x=" << viewport.topLeft.x 
                  << " y=" << viewport.topLeft.y
                  << " w=" << viewport.size.x 
                  << " h=" << viewport.size.y << std::endl;
    }
    
    if (currentEncoderType_ == EncoderType::Render) {
        MTL::Viewport vp;
        vp.originX = viewport.topLeft.x;
        vp.originY = viewport.topLeft.y;
        vp.width = viewport.size.x;
        vp.height = viewport.size.y;
        vp.znear = viewport.minDepth;
        vp.zfar = viewport.maxDepth;
        
        static_cast<MTL::RenderCommandEncoder*>(currentEncoder_)->setViewport(vp);
    }
}

void MetalCommandBuffer::SetScissor(const Rect& scissor) {
    if (currentEncoderType_ == EncoderType::Render) {
        MTL::ScissorRect rect;
        rect.x = static_cast<NS::UInteger>(scissor.offset.x);
        rect.y = static_cast<NS::UInteger>(scissor.offset.y);
        rect.width = static_cast<NS::UInteger>(scissor.extent.x);
        rect.height = static_cast<NS::UInteger>(scissor.extent.y);
        
        static_cast<MTL::RenderCommandEncoder*>(currentEncoder_)->setScissorRect(rect);
    }
}

void MetalCommandBuffer::ClearDepthAttachmentRect(u32 x, u32 y, u32 width, u32 height) {
    if (currentEncoderType_ != EncoderType::Render || !currentEncoder_ || width == 0 || height == 0) return;
    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    MTL::RenderPipelineState* pso = metalDevice.GetDepthRectClearPipeline();
    MTL::DepthStencilState* dss = metalDevice.GetDepthRectClearDepthState();
    if (!pso || !dss) return;
    auto* encoder = static_cast<MTL::RenderCommandEncoder*>(currentEncoder_);
    MTL::Viewport vp{static_cast<double>(x), static_cast<double>(y),
                     static_cast<double>(width), static_cast<double>(height), 0.0, 1.0};
    MTL::ScissorRect sc{static_cast<NS::UInteger>(x), static_cast<NS::UInteger>(y),
                        static_cast<NS::UInteger>(width), static_cast<NS::UInteger>(height)};
    encoder->setViewport(vp);
    encoder->setScissorRect(sc);
    encoder->setCullMode(MTL::CullModeNone);
    encoder->setDepthBias(0.0f, 0.0f, 0.0f);
    encoder->setRenderPipelineState(pso);
    encoder->setDepthStencilState(dss);
    encoder->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
    if (currentGraphicsPipeline_ != handles::INVALID_PIPELINE) {
        BindGraphicsPipeline(currentGraphicsPipeline_);
    }
}

void MetalCommandBuffer::BindGraphicsPipeline(PipelineHandle pipeline) {
    if (currentEncoderType_ != EncoderType::Render) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "BindGraphicsPipeline: Not in render pass!" << std::endl;
        return;
    }
    
    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    MetalPipeline* mtlPipeline = metalDevice.GetPipeline(pipeline);
    
    // DEBUG: Log pipeline binding for meshlet debug
    static int bindCount = 0;
    bindCount++;
    if (bindCount > 10000 && bindCount <= 10010) {
        PRIMAL_LOG_STREAM(Info, "RHI") << "[Metal] BindGraphicsPipeline #" << bindCount 
                  << " pipeline=" << (mtlPipeline ? "valid" : "NULL")
                  << " encoder=" << (currentEncoder_ ? "valid" : "NULL") << std::endl;
    }
    
    if (mtlPipeline && mtlPipeline->GetRenderPipelineState()) {
        MTL::RenderCommandEncoder* encoder = static_cast<MTL::RenderCommandEncoder*>(currentEncoder_);
        encoder->setRenderPipelineState(mtlPipeline->GetRenderPipelineState());
        if (metalDevice.GetDesc().enableDebug) {
            if (auto* name = mtlPipeline->GetRenderPipelineState()->label()) {
                encoder->setLabel(name);
                encoder->insertDebugSignpost(name);
            }
        }
        renderPSOBound_ = true;
        currentGraphicsPipeline_ = pipeline;
        
        // 更新图元类型
        currentPrimitiveType_ = MetalPipeline::ToMTLPrimitiveType(mtlPipeline->GetGraphicsDesc().topology);
        
        // 设置深度模板状态
        if (mtlPipeline->GetDepthStencilState()) {
            encoder->setDepthStencilState(mtlPipeline->GetDepthStencilState());
        }

        // Set Depth Bias
        encoder->setDepthBias(mtlPipeline->GetDepthBias(), mtlPipeline->GetSlopeScaledDepthBias(), mtlPipeline->GetDepthBiasClamp());
        
        // 设置光栅化状态
        const auto& desc = mtlPipeline->GetGraphicsDesc();
        
        MTL::CullMode cullMode = MTL::CullModeNone;
        if (desc.cullMode == CullMode::Front) cullMode = MTL::CullModeFront;
        else if (desc.cullMode == CullMode::Back) cullMode = MTL::CullModeBack;
        encoder->setCullMode(cullMode);
        
        // 默认逆时针为正面，符合Vulkan/OpenGL习惯
        encoder->setFrontFacingWinding(MTL::WindingCounterClockwise);
        
        MTL::TriangleFillMode fillMode = (desc.fillMode == FillMode::Wireframe) ? MTL::TriangleFillModeLines : MTL::TriangleFillModeFill;
        encoder->setTriangleFillMode(fillMode);

        // Depth Clip Mode (Default to Clip)
        // encoder->setDepthClipMode(MTL::DepthClipModeClip);
    } else {
        PRIMAL_LOG_STREAM(Error, "RHI") << "BindGraphicsPipeline: Failed to get PSO! Pipeline: " << pipeline << " Ptr: " << mtlPipeline << std::endl;
    }
}

void MetalCommandBuffer::BindVertexBuffers(u32 firstSlot, u32 slotCount, const ResourceHandle* buffers, const u64* offsets) {
    if (currentEncoderType_ != EncoderType::Render) return;
    
    // std::cout << "[MetalCommandBuffer] BindVertexBuffers: first=" << firstSlot << " count=" << slotCount << std::endl;

    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);

    for (u32 i = 0; i < slotCount; ++i) {
        if (buffers[i] != handles::INVALID_RESOURCE) {
            MetalBuffer* buffer = metalDevice.GetBuffer(buffers[i]);
            if (buffer && buffer->GetNativeBuffer()) {
                u64 offset = offsets ? offsets[i] : 0;
                static_cast<MTL::RenderCommandEncoder*>(currentEncoder_)->setVertexBuffer(
                    buffer->GetNativeBuffer(),
                    offset,
                    firstSlot + i
                );
                if (firstSlot + i == 0) {
                    diagLastSlot0Native_ = buffer->GetNativeBuffer();
                    diagLastSlot0Offset_ = offset;
                    diagLastSlot0Length_ = buffer->GetNativeBuffer()->length();
                }
                if (firstSlot + i == 3) {
                    diagLastSlot3Native_ = buffer->GetNativeBuffer();
                    diagLastSlot3Offset_ = offset;
                    diagLastSlot3Length_ = buffer->GetNativeBuffer()->length();
                }
    // std::cout << "[MetalCommandBuffer] Bound vertex buffer " << (firstSlot + i) << " (Size: " << buffer->GetDesc().size << ")" << std::endl;
            } else {
                 PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Failed to bind vertex buffer " << (firstSlot + i) << ": Buffer is null" << std::endl;
            }
        }
    }
}

void MetalCommandBuffer::BindIndexBuffer(ResourceHandle buffer, DataFormat format, u64 offset) {
    if (currentEncoderType_ != EncoderType::Render) return;
    
    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    MetalBuffer* metalBuffer = metalDevice.GetBuffer(buffer);
    
    if (metalBuffer && metalBuffer->GetNativeBuffer()) {
        currentIndexBuffer_ = metalBuffer->GetNativeBuffer();
        currentIndexBufferOffset_ = offset;
        currentIndexType_ = (format == DataFormat::R16_UInt) ? MTL::IndexTypeUInt16 : MTL::IndexTypeUInt32;
    // std::cout << "[MetalCommandBuffer] Bound index buffer (Offset: " << offset << ")" << std::endl;
    } else {
         PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Failed to bind index buffer: Buffer is null" << std::endl;
         currentIndexBuffer_ = nullptr;
    }
}

void MetalCommandBuffer::BindDescriptorSets(PipelineBindPoint bindPoint,
                                           PipelineLayoutHandle pipelineLayout,
                                           u32 firstSet,
                                           u32 setCount,
                                           const DescriptorSetHandle* descriptorSets,
                                           u32 dynamicOffsetCount,
                                           const u32* dynamicOffsets) {
    if (setCount == 0 || !descriptorSets) return;

    if (std::this_thread::get_id() != recordingThreadId_) {
         PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Error: BindDescriptorSets called on wrong thread (" 
                   << std::this_thread::get_id() << "), expected " << recordingThreadId_ << std::endl;
    }

    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    
    // Determine encoder based on bindPoint
    MTL::RenderCommandEncoder* renderEncoder = nullptr;
    MTL::ComputeCommandEncoder* computeEncoder = nullptr;
    
    if (bindPoint == PipelineBindPoint::Graphics) {
        if (currentEncoderType_ != EncoderType::Render) return;
        renderEncoder = static_cast<MTL::RenderCommandEncoder*>(currentEncoder_);
    } else {
        if (currentEncoderType_ != EncoderType::Compute) return;
        computeEncoder = static_cast<MTL::ComputeCommandEncoder*>(currentEncoder_);
    }

    u32 currentDynamicOffsetIndex = 0;

    for (u32 i = 0; i < setCount; ++i) {
        MetalDescriptorSet* set = metalDevice.GetDescriptorSet(descriptorSets[i]);
        if (!set) continue;
        if (computeEncoder) lastComputeSetHandle_ = descriptorSets[i];
        
        const auto& bindings = set->GetBindings();
        for (const auto& binding : bindings) {
            // Simple mapping: binding index = slot index
            // In a real engine, we might remap this based on PipelineLayout or SPIR-V reflection
            u32 slot = binding.binding; 
            
            // Apply dynamic offset if needed
            u32 dynamicOffset = 0;
             if ((binding.type == DescriptorType::UniformBufferDynamic || 
                  binding.type == DescriptorType::StorageBufferDynamic) && 
                 currentDynamicOffsetIndex < dynamicOffsetCount) {
                 if (dynamicOffsets) {
                    dynamicOffset = dynamicOffsets[currentDynamicOffsetIndex];
                 }
                 currentDynamicOffsetIndex++;
             }

            switch (binding.type) {
                case DescriptorType::UniformBuffer:
                case DescriptorType::UniformBufferDynamic:
                case DescriptorType::StorageBuffer:
                case DescriptorType::StorageBufferDynamic: {
                    if (binding.resources.empty()) break;
                    // INVALID_RESOURCE is the engine's documented "not provided"
                    // sentinel for optional bindings (e.g. the T1.3 SC grid pair).
                    // Leave the shader argument unbound; shaders guard reads with
                    // the 0xFFFFFFFF cell sentinel. Only a non-INVALID handle that
                    // fails to resolve indicates a real (stale handle) bug.
                    if (binding.resources[0] == handles::INVALID_RESOURCE) break;
                    MetalBuffer* buffer = metalDevice.GetBuffer(binding.resources[0]);
                    if (buffer && buffer->GetNativeBuffer()) {
                                u64 offset = (binding.bufferOffsets.empty() ? 0 : binding.bufferOffsets[0]) + dynamicOffset;

                                // DEBUG: Log uniform buffer binding
                                if (binding.type == DescriptorType::UniformBuffer && slot == 3) {
                                    // std::cout << "[MetalCommandBuffer] DEBUG - Binding uniform buffer to slot 3:" << std::endl;
                                    // std::cout << "  Buffer native pointer: " << buffer->GetNativeBuffer() << std::endl;
                                    // std::cout << "  Offset: " << offset << std::endl;
                                    // std::cout << "  Buffer contents address: " << buffer->GetNativeBuffer()->contents() << std::endl;

                                    // Debug: Check data at different offsets
                                    float* testData = static_cast<float*>(buffer->GetNativeBuffer()->contents());
                                    // std::cout << "  Offset 0 (view_matrix[0]): " << testData[0] << ", " << testData[1] << ", " << testData[2] << ", " << testData[3] << std::endl;
                                    // std::cout << "  Offset 16 (view_matrix[1]): " << testData[4] << ", " << testData[5] << ", " << testData[6] << ", " << testData[7] << std::endl;

                                    // Check camera_position at offset 192 bytes = 48 floats
                                    // std::cout << "  Offset 192 (camera_position): " << testData[48] << ", " << testData[49] << ", " << testData[50] << std::endl;

                                    // Check frame_index at offset 216 bytes = 54 floats
                                    u32* uintData = reinterpret_cast<u32*>(testData);
                                    // std::cout << "  Offset 216 (frame_index): " << uintData[54] << std::endl;
                                }

                                if (renderEncoder) {
                                    if (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Vertex))
                                        renderEncoder->setVertexBuffer(buffer->GetNativeBuffer(), offset, slot);
                                    if (slot == 0 &&
                                        (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Vertex))) {
                                        diagLastSlot0Native_ = buffer->GetNativeBuffer();
                                        diagLastSlot0Offset_ = offset;
                                        diagLastSlot0Length_ = buffer->GetNativeBuffer()->length();
                                    }
                            if (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Pixel))
                                renderEncoder->setFragmentBuffer(buffer->GetNativeBuffer(), offset, slot);
                        } else if (computeEncoder) {
                            if (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Compute))
                                computeEncoder->setBuffer(buffer->GetNativeBuffer(), offset, slot);
                        }
                        // TEMP diagnosis: one-shot log of compute buffer bindings
                        // at slots 6-8 (DDGI conf/irradiance/depth) — verify the
                        // native pointer + length the kernel will actually see.
                        if (computeEncoder && slot == 7) {
                            // Log the first bindings of a >=1MB buffer at slot 7
                            // (the probe irradiance buffer the gather reads).
                            static int s_b7big = 0;
                            if (buffer->GetNativeBuffer()->length() > (1ull << 20) && s_b7big < 6) {
                                ++s_b7big;
                                PRIMAL_LOG_STREAM(Error, "RHI") << "[BIND7BIG] slot=7 native=" << (const void*)buffer->GetNativeBuffer()
                                          << " length=" << buffer->GetNativeBuffer()->length()
                                          << " handle=" << binding.resources[0] << std::endl;
                            }
                        }
                    } else {
                        if (!buffer) {
                            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Buffer binding slot " << slot
                                      << " resolves to no MetalBuffer (handle=" << binding.resources[0]
                                      << ", type=" << (int)binding.type << ")" << std::endl;
                        } else if (!buffer->GetNativeBuffer()) {
                            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Buffer binding slot " << slot
                                      << " has null native buffer (handle=" << binding.resources[0]
                                      << ", type=" << (int)binding.type << ")" << std::endl;
                        }
                    }
                    break;
                }
                case DescriptorType::SampledImage:
                case DescriptorType::SampledDepthImage:
                case DescriptorType::StorageImage:
                case DescriptorType::CombinedImageSampler:
                case DescriptorType::InputAttachment: {
                    if (binding.resources.empty()) break;

                    // Support for Descriptor Arrays
                    utl::vector<MTL::Texture*> mtlTextures;
                    mtlTextures.reserve(binding.resources.size());

                    const bool isDepth = binding.type == DescriptorType::SampledDepthImage;
                    for (auto handle : binding.resources) {
                         MetalTexture* texture = metalDevice.GetTexture(handle);
                         if (!texture || !texture->GetNativeTexture()) {
                             // 2026-09-22：null 绑定会触发 Metal validation
                             // "Null texture access" 中止。统一替换为设备级
                             // 中性回退纹理（来源诊断日志保留在下方）。
                             mtlTextures.push_back(isDepth
                                 ? metalDevice.GetNullDepthFallback()
                                 : metalDevice.GetNullTextureFallback());
                         } else {
                             mtlTextures.push_back(texture->GetNativeTexture());
                         }
                    }
                    
                    utl::vector<MTL::SamplerState*> mtlSamplers;
                    if (binding.type == DescriptorType::CombinedImageSampler && !binding.samplers.empty()) {
                        mtlSamplers.reserve(binding.samplers.size());
                        for (auto handle : binding.samplers) {
                             MetalSampler* sampler = metalDevice.GetSampler(handle);
                             mtlSamplers.push_back((sampler && sampler->GetSamplerState()) ? sampler->GetSamplerState() : nullptr);
                        }
                    }
                    
                    NS::Range range(slot, mtlTextures.size());
                    
                    if (renderEncoder) {
                        if (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Vertex))
                            renderEncoder->setVertexTextures(mtlTextures.data(), range);
                        if (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Pixel)) {
                            // 诊断：fragment 槽位解析为 null 会触发 Metal
                            // validation "Null texture access" 中止（2026-09-22
                            // SPGI 配排障）。按 (槽位, 句柄) 去重打印——同一
                            // 空洞只报一次，不同空洞各报一次。
                            for (size_t ti = 0; ti < mtlTextures.size(); ++ti) {
                                if (!mtlTextures[ti]) {
                                    static std::set<std::pair<u32, u64>> nullLogged;
                                    const auto key = std::make_pair(
                                        u32(slot + ti), u64(binding.resources[ti]));
                                    if (nullLogged.insert(key).second) {
                                        auto lbl = renderEncoder->label();
                                        PRIMAL_LOG_STREAM(Error, "RHI")
                                            << "[MetalCommandBuffer] NULL fragment texture: slot="
                                            << (slot + ti) << " handle=" << binding.resources[ti]
                                            << " type=" << (int)binding.type
                                            << " set=" << descriptorSets[i]
                                            << " enc=" << (lbl ? lbl->utf8String() : "?")
                                            << std::endl;
                                    }
                                }
                            }
                            renderEncoder->setFragmentTextures(mtlTextures.data(), range);
                        }
                    } else if (computeEncoder) {
                        if (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Compute))
                            computeEncoder->setTextures(mtlTextures.data(), range);
                        static int texBindDbg = 0;
                        if (texBindDbg < 4000 && slot == 1 && mtlTextures.size() == 1 && mtlTextures[0]) {
                            ++texBindDbg;
                            auto lbl = computeEncoder->label();
                            PRIMAL_LOG_STREAM(Error, "RHI") << "[TEXBIND] slot=" << slot
                                      << " handle=" << binding.resources[0]
                                      << " mtlUsage=" << (int)mtlTextures[0]->usage()
                                      << " size=" << mtlTextures[0]->width() << "x" << mtlTextures[0]->height()
                                      << " enc=" << (lbl ? lbl->utf8String() : "?")
                                      << std::endl;
                        }
                    }
                    
                    // Bind Samplers (Array)
                    if (!mtlSamplers.empty()) {
                        NS::Range samplerRange(slot, mtlSamplers.size());
                        if (renderEncoder) {
                             if (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Vertex))
                                renderEncoder->setVertexSamplerStates(mtlSamplers.data(), samplerRange);
                             if (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Pixel))
                                renderEncoder->setFragmentSamplerStates(mtlSamplers.data(), samplerRange);
                        } else if (computeEncoder) {
                             if (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Compute))
                                computeEncoder->setSamplerStates(mtlSamplers.data(), samplerRange);
                        }
                    }
                    
                    break;
                }
                case DescriptorType::Sampler: {
                     if (binding.samplers.empty()) break;
                     
                     utl::vector<MTL::SamplerState*> mtlSamplers;
                     mtlSamplers.reserve(binding.samplers.size());
                     
                     for (auto handle : binding.samplers) {
                         MetalSampler* sampler = metalDevice.GetSampler(handle);
                         mtlSamplers.push_back((sampler && sampler->GetSamplerState()) ? sampler->GetSamplerState() : nullptr);
                     }
                     
                     if (!mtlSamplers.empty()) {
                         NS::Range range(slot, mtlSamplers.size());
                         if (renderEncoder) {
                            if (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Vertex))
                                renderEncoder->setVertexSamplerStates(mtlSamplers.data(), range);
                            if (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Pixel))
                                renderEncoder->setFragmentSamplerStates(mtlSamplers.data(), range);
                        } else if (computeEncoder) {
                            if (static_cast<u8>(binding.stageFlags) & static_cast<u8>(ShaderStage::Compute))
                                computeEncoder->setSamplerStates(mtlSamplers.data(), range);
                        }
                    }
                    break;
                }
                default:
                    break;
            }
        }
    }
}

void MetalCommandBuffer::WriteTimestamp(QueryPoolHandle queryPool, u32 queryIndex) {
    if (!mtlCommandBuffer_ || queryPool == handles::INVALID_QUERY_POOL) return;
    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    MetalQueryPool* pool = metalDevice.GetQueryPool(queryPool);
    if (!pool || pool->GetType() != MetalQueryType::Timestamp) return;
    if (queryIndex >= pool->GetCount()) return;

    MTL::CounterSampleBuffer* buffer = pool->GetNativeBuffer();
    if (!buffer) return;

    const auto& caps = pool->GetCapabilities();
    if (currentEncoderType_ == EncoderType::Render && caps.atDrawBoundary) {
        auto* encoder = static_cast<MTL::RenderCommandEncoder*>(currentEncoder_);
        encoder->sampleCountersInBuffer(buffer, queryIndex, true);
        return;
    }
    if (currentEncoderType_ == EncoderType::Compute && caps.atDispatchBoundary) {
        auto* encoder = static_cast<MTL::ComputeCommandEncoder*>(currentEncoder_);
        encoder->sampleCountersInBuffer(buffer, queryIndex, true);
        return;
    }
    if (currentEncoderType_ == EncoderType::Blit && caps.atBlitBoundary) {
        auto* encoder = static_cast<MTL::BlitCommandEncoder*>(currentEncoder_);
        encoder->sampleCountersInBuffer(buffer, queryIndex, true);
        return;
    }

    // Apple Silicon 等仅支持 AtStageBoundary 的设备：通过轻量 BlitPassDescriptor
    // 在 encoder 起点采样单个时间戳，并执行 1 字节 private fillBuffer 防止驱动裁剪空 encoder。
    if (caps.atStageBoundary && currentEncoderType_ != EncoderType::Render) {
        endCurrentEncoder();
        MTL::BlitPassDescriptor* blitDesc = MTL::BlitPassDescriptor::blitPassDescriptor();
        auto* att = blitDesc->sampleBufferAttachments()->object(0);
        att->setSampleBuffer(buffer);
        att->setStartOfEncoderSampleIndex(queryIndex);
        att->setEndOfEncoderSampleIndex(MTL::CounterDontSample);
        if (MTL::BlitCommandEncoder* enc = mtlCommandBuffer_->blitCommandEncoder(blitDesc)) {
            if (MTL::Buffer* scratch = pool->GetTimestampScratchBuffer()) {
                enc->fillBuffer(scratch, NS::Range(0, 1), 0);
            }
            enc->endEncoding();
        }
    }
}

void MetalCommandBuffer::Draw(u32 vertexCount, u32 startVertex, u32 instanceCount, u32 startInstance) {
    // 管线创建失败（INVALID_SHADER 等）的模块发起的 Draw：跳过而非撞 Metal
    // 校验断言（"renderPipelineState must be set" 终止进程，2026-11-27 真机
    // GPU 捕获实测）。软降级：该模块输出缺失，进程存活。
    if (!renderPSOBound_) {
        static bool drawSkipLogged = false;
        if (!drawSkipLogged) {
            drawSkipLogged = true;
            PRIMAL_LOG_STREAM(Error, "RHI") << "[Metal] Draw skipped: no valid render PSO bound" << std::endl;
        }
        return;
    }
    // DEBUG: Log ALL draw calls for first 10 calls
    static int totalDrawCount = 0;
    totalDrawCount++;
    if (totalDrawCount <= 10) {
        PRIMAL_LOG_STREAM(Info, "RHI") << "[Metal] DRAW #" << totalDrawCount << ": vertexCount=" << vertexCount 
                  << " instanceCount=" << instanceCount 
                  << " encoderType=" << (int)currentEncoderType_ << std::endl;
    }
    
    if (currentEncoderType_ == EncoderType::Render) {
        static_cast<MTL::RenderCommandEncoder*>(currentEncoder_)->drawPrimitives(
                currentPrimitiveType_,
                (NS::UInteger)startVertex,
                (NS::UInteger)vertexCount,
                (NS::UInteger)instanceCount,
                (NS::UInteger)startInstance
            );
        UpdateStats(CommandType::Draw);
    } else {
        PRIMAL_LOG_STREAM(Error, "RHI") << "MetalCommandBuffer::Draw: Not in render pass! Type: " << (int)currentEncoderType_ << std::endl;
    }
}

void MetalCommandBuffer::DrawIndexed(u32 indexCount, u32 startIndex, u32 baseVertex, u32 instanceCount, u32 startInstance) {
    if (!renderPSOBound_) {
        static bool idxSkipLogged = false;
        if (!idxSkipLogged) {
            idxSkipLogged = true;
            PRIMAL_LOG_STREAM(Error, "RHI") << "[Metal] DrawIndexed skipped: no valid render PSO bound" << std::endl;
        }
        return;
    }
    static int indexedDrawCount = 0;
    indexedDrawCount++;
    // 绑定/绘制诊断整块挂 PRIMAL_IOS_SHADOW_DUMP 门控（shadow 排障专用，
    // 平时零输出）。
    static const bool drawDiagArmed = std::getenv("PRIMAL_IOS_SHADOW_DUMP") != nullptr;
    if (drawDiagArmed && indexedDrawCount <= 20) {
        PRIMAL_LOG_STREAM(Info, "RHI") << "[Metal] DRAW_IDX #" << indexedDrawCount
                  << ": indexCount=" << indexCount
                  << " startIndex=" << startIndex
                  << " baseVertex=" << baseVertex
                  << " instanceCount=" << instanceCount
                  << " startInstance=" << startInstance
                  << " idxBufBound=" << (currentIndexBuffer_ ? "yes" : "no")
                  << " encoderType=" << (int)currentEncoderType_
                  << std::endl;
        // TEMP DIAG (shadow layer-④): what the VS will read at [[buffer(0)]].
        if (diagLastSlot0Native_) {
            MTL::Buffer* b = static_cast<MTL::Buffer*>(const_cast<void*>(diagLastSlot0Native_));
            const float* f = static_cast<const float*>(b->contents());
            if (f) {
                const u64 skip = diagLastSlot0Offset_ / 4;
                PRIMAL_LOG_STREAM(Info, "RHI") << "[SLOT0] native=" << diagLastSlot0Native_
                          << " off=" << diagLastSlot0Offset_
                          << " f[" << skip << "..+3]=(" << f[skip + 0] << "," << f[skip + 1]
                          << "," << f[skip + 2] << "," << f[skip + 3] << ")"
                          << " len=" << diagLastSlot0Length_ << std::endl;
            }
        } else {
            PRIMAL_LOG_STREAM(Info, "RHI") << "[SLOT0] nothing bound at vertex slot 0" << std::endl;
        }
        // TEMP DIAG: what the VS will read at [[buffer(3)]] (instanceModels).
        if (diagLastSlot3Native_) {
            MTL::Buffer* b3 = static_cast<MTL::Buffer*>(const_cast<void*>(diagLastSlot3Native_));
            const float* f3 = static_cast<const float*>(b3->contents());
            if (f3 && diagLastSlot3Offset_ + 16 <= diagLastSlot3Length_) {
                const u64 skip3 = diagLastSlot3Offset_ / 4;
                PRIMAL_LOG_STREAM(Info, "RHI") << "[SLOT3] native=" << diagLastSlot3Native_
                          << " off=" << diagLastSlot3Offset_
                          << " f[" << skip3 << "..+3]=(" << f3[skip3 + 0] << "," << f3[skip3 + 1]
                          << "," << f3[skip3 + 2] << "," << f3[skip3 + 3] << ")"
                          << " len=" << diagLastSlot3Length_ << std::endl;
            }
        } else {
            PRIMAL_LOG_STREAM(Info, "RHI") << "[SLOT3] nothing bound at vertex slot 3" << std::endl;
        }
    }
    if (currentEncoderType_ == EncoderType::Render && currentIndexBuffer_) {
        NS::UInteger indexStride = (currentIndexType_ == MTL::IndexTypeUInt16) ? 2 : 4;
        NS::UInteger offset = currentIndexBufferOffset_ + startIndex * indexStride;
        
        static_cast<MTL::RenderCommandEncoder*>(currentEncoder_)->drawIndexedPrimitives(
            currentPrimitiveType_,
            (NS::UInteger)indexCount,
            currentIndexType_,
            currentIndexBuffer_,
            offset,
            (NS::UInteger)instanceCount,
            (NS::UInteger)baseVertex,
            (NS::UInteger)startInstance
        );
        UpdateStats(CommandType::DrawIndexed);
    } else {
        if (currentEncoderType_ != EncoderType::Render) {
             PRIMAL_LOG_STREAM(Error, "RHI") << "MetalCommandBuffer::DrawIndexed: Not in render pass! Type: " << (int)currentEncoderType_ << std::endl;
        } else if (!currentIndexBuffer_) {
             PRIMAL_LOG_STREAM(Error, "RHI") << "MetalCommandBuffer::DrawIndexed: No Index Buffer Bound!" << std::endl;
        }
    }
}

void MetalCommandBuffer::DrawIndirect(ResourceHandle buffer, u64 offset, u32 drawCount) {
    if (currentEncoderType_ == EncoderType::Render) {
        MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
        MetalBuffer* mtlBuffer = metalDevice.GetBuffer(buffer);

        if (mtlBuffer && mtlBuffer->GetNativeBuffer()) {
            MTL::RenderCommandEncoder* encoder = static_cast<MTL::RenderCommandEncoder*>(currentEncoder_);

            // DIAGNOSTIC: Check if encoder is valid
            if (!encoder) {
                static int nullEncoderDrawCount = 0;
                nullEncoderDrawCount++;
                if (nullEncoderDrawCount <= 3) {
                    PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCMD] DrawIndirect ERROR: encoder is NULL! Draws will be silently dropped." << std::endl;
                }
                return;
            }

            MTL::Buffer* nativeBuffer = mtlBuffer->GetNativeBuffer();

            // Use Metal's proper indirect drawing API
            for (u32 i = 0; i < drawCount; ++i) {
                encoder->drawPrimitives(
                    currentPrimitiveType_,
                    nativeBuffer,
                    offset + i * sizeof(MTL::DrawPrimitivesIndirectArguments)
                );
                UpdateStats(CommandType::DrawIndirect);
            }

            // DIAGNOSTIC: Verify draw call on first few frames
            {
                static u32 drawDiagCount = 0;
                drawDiagCount++;
                if (drawDiagCount <= 5) {
                    // Read indirect args from CPU (this is the buffer from 2 frames ago)
                    void* mapped = nativeBuffer->contents();
                    if (mapped) {
                        u32* args = reinterpret_cast<u32*>((u8*)mapped + offset);
                        PRIMAL_LOG_STREAM(Info, "RHI") << "[MetalCMD] DrawIndirect #" << drawDiagCount
                                  << " vertexStart=" << args[0]
                                  << " vertexCount=" << args[1]
                                  << " instanceCount=" << args[2]
                                  << " instanceStart=" << args[3] << std::endl;
                    }
                }
            }
        } else {
            // std::cerr << "[Metal] DrawIndirect ERROR: Invalid buffer or native buffer is null!" << std::endl;
            if (!mtlBuffer) {
                PRIMAL_LOG_STREAM(Error, "RHI") << "  MetalBuffer is null" << std::endl;
            } else {
                PRIMAL_LOG_STREAM(Error, "RHI") << "  NativeBuffer is null" << std::endl;
            }
        }
    } else {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[Metal] DrawIndirect ERROR: Not in render encoder! Current encoder type: " << (int)currentEncoderType_ << std::endl;
    }
}

// === Compute Commands ===

void MetalCommandBuffer::BindComputePipeline(PipelineHandle pipeline) {
    MTL::ComputeCommandEncoder* encoder = getComputeEncoder();
    if (!encoder) {
        // No encoder available: a later Dispatch on THIS buffer must not trust
        // a bind flag from some earlier encoder instance.
        computePipelineBoundEncoder_ = nullptr;
        return;
    }

    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    MetalPipeline* mtlPipeline = metalDevice.GetPipeline(pipeline);

    if (mtlPipeline && mtlPipeline->GetComputePipelineState()) {
        encoder->setComputePipelineState(mtlPipeline->GetComputePipelineState());
        if (metalDevice.GetDesc().enableDebug) {
            auto* shader = metalDevice.GetShader(mtlPipeline->GetComputeDesc().computeShader);
            if (shader && shader->GetFunction()) {
                auto* name = shader->GetFunction()->name();
                encoder->setLabel(name);
                encoder->insertDebugSignpost(name);
            }
        }
        currentThreadGroupSize_ = mtlPipeline->GetThreadGroupSize();
        lastComputePipelineState_ = mtlPipeline->GetComputePipelineState();
        computePipelineBoundEncoder_ = encoder;
    } else {
        // Binding used to fail SILENTLY here: the following Dispatch then
        // encoded with no pipeline bound — a GPU page fault in release builds
        // (magenta screen / device-wide hang) and a validation assert in
        // debug. Fail loudly instead; Dispatch skips while this encoder has
        // no verified bind.
        computePipelineBoundEncoder_ = nullptr;
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[MetalCommandBuffer] BindComputePipeline: handle " << (unsigned long long)pipeline
            << " resolves to no valid compute pipeline state — subsequent Dispatch"
            << " calls on this encoder are skipped." << std::endl;
    }
}

void MetalCommandBuffer::PushConstants(PipelineLayoutHandle layout, ShaderStage stageFlags,
                                     u32 offset, u32 size, const void* pValues) {
    // Metal assumes push constants are passed as bytes at a reserved index (e.g. 0 or based on reflection)
    // Since MetalPipelineLayout doesn't currently store this info, we'll try a convention or just warn.
    // For now, let's assume index 0 for push constants if they are small enough (< 4KB).
    // Note: This might conflict with other buffers if not managed carefully.
    
    // Convention: Push constants often mapped to buffer index 0 or a high index. 
    // Without reflection data, we can't be sure.
    // However, to satisfy the linker and provide basic functionality:
    
    // Only support max 4KB as per Metal set*Bytes limit
    if (size > 4096) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "MetalCommandBuffer::PushConstants: Size too large (" << size << ")" << std::endl;
        return;
    }
    
    if (currentEncoderType_ == EncoderType::Render) {
        auto encoder = static_cast<MTL::RenderCommandEncoder*>(currentEncoder_);
        if (static_cast<u32>(stageFlags) & static_cast<u32>(ShaderStage::Vertex)) {
            // Assuming index 2 for now to avoid conflict with SceneData(0) and ViewData(1)
             encoder->setVertexBytes(pValues, size, 2); 
        }
        if (static_cast<u32>(stageFlags) & static_cast<u32>(ShaderStage::Pixel)) {
             encoder->setFragmentBytes(pValues, size, 2);
        }
    } else if (currentEncoderType_ == EncoderType::Compute) {
        auto encoder = static_cast<MTL::ComputeCommandEncoder*>(currentEncoder_);
        encoder->setBytes(pValues, size, 2);
    }
}

void MetalCommandBuffer::SetComputeBytes(u32 index, const void* data, u32 size) {
    auto encoder = getComputeEncoder();
    if (encoder) {
        encoder->setBytes(data, size, index);
    }
}

void MetalCommandBuffer::Dispatch(u32 groupCountX, u32 groupCountY, u32 groupCountZ) {
    MTL::ComputeCommandEncoder* encoder = getComputeEncoder();
    if (!encoder) return;
    if (groupCountX == 0 || groupCountY == 0 || groupCountZ == 0) {
        // Vulkan no-ops a zero-group dispatch; Metal validation asserts and a
        // raw dispatch faults. Skip with the same semantics (happens when a
        // pass computes its grid from a disabled feature's zero counts).
        static bool s_warnedZeroDispatch = false;
        if (!s_warnedZeroDispatch) {
            s_warnedZeroDispatch = true;
            PRIMAL_LOG_STREAM(Error, "RHI")
                << "[MetalCommandBuffer] Dispatch skipped — zero threadgroups ("
                << groupCountX << "," << groupCountY << "," << groupCountZ << ")" << std::endl;
        }
        return;
    }
    if (computePipelineBoundEncoder_ != encoder) {
        // The current encoder has no verified BindComputePipeline (never bound,
        // or the bind failed, or the encoder was recreated after the last
        // bind). Encoding a dispatch with no pipeline bound faults the GPU
        // (magenta device hang); skipping keeps the frame alive — the failed
        // bind, if any, is already named in the log.
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[MetalCommandBuffer] Dispatch skipped — no verified compute pipeline bind on this encoder ("
            << groupCountX << "," << groupCountY << "," << groupCountZ << ")" << std::endl;
        return;
    }
    encoder->dispatchThreadgroups(
        MTL::Size::Make(groupCountX, groupCountY, groupCountZ),
        currentThreadGroupSize_
    );
}

void MetalCommandBuffer::DispatchIndirect(ResourceHandle buffer, u64 offset) {
    MTL::ComputeCommandEncoder* encoder = getComputeEncoder();
    if (!encoder) return;
    
    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    MetalBuffer* mtlBuffer = metalDevice.GetBuffer(buffer);
    
    if (mtlBuffer && mtlBuffer->GetNativeBuffer()) {
        encoder->dispatchThreadgroups(
            mtlBuffer->GetNativeBuffer(),
            offset,
            currentThreadGroupSize_
        );
    }
}

void MetalCommandBuffer::BindComputeBuffers(u32 firstSlot, u32 slotCount, const ResourceHandle* buffers, const u64* offsets) {
    MTL::ComputeCommandEncoder* encoder = getComputeEncoder();
    if (!encoder) return;
    
    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    
    for (u32 i = 0; i < slotCount; ++i) {
        if (buffers[i] != handles::INVALID_RESOURCE) {
            MetalBuffer* buffer = metalDevice.GetBuffer(buffers[i]);
            if (buffer && buffer->GetNativeBuffer()) {
                NS::UInteger offset = offsets ? offsets[i] : 0;
                encoder->setBuffer(buffer->GetNativeBuffer(), offset, firstSlot + i);
            }
        }
    }
}

// === Resource Commands ===

void MetalCommandBuffer::CopyBuffer(ResourceHandle src, ResourceHandle dst, u64 srcOffset, u64 dstOffset, u64 size) {
    if (size == 0) {
        // Metal validation asserts on zero-size blit copies; upstream callers
        // (disabled GI features) emit them where Vulkan tolerates a no-op.
        static bool s_warnedZeroCopy = false;
        if (!s_warnedZeroCopy) {
            s_warnedZeroCopy = true;
            PRIMAL_LOG_STREAM(Error, "RHI")
                << "[MetalCommandBuffer] CopyBuffer skipped — size 0" << std::endl;
        }
        return;
    }
    MTL::BlitCommandEncoder* encoder = getBlitEncoder();
    if (!encoder) return;
    
    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    MetalBuffer* srcBuf = metalDevice.GetBuffer(src);
    MetalBuffer* dstBuf = metalDevice.GetBuffer(dst);
    
    if (srcBuf && dstBuf && srcBuf->GetNativeBuffer() && dstBuf->GetNativeBuffer()) {
        encoder->copyFromBuffer(
            srcBuf->GetNativeBuffer(),
            srcOffset,
            dstBuf->GetNativeBuffer(),
            dstOffset,
            size
        );
    }
}

void MetalCommandBuffer::InsertBarrier(const ResourceBarrier* barriers, u32 barrierCount) {
    if (!currentEncoder_ || barrierCount == 0) return;

    switch (currentEncoderType_) {
        case EncoderType::Compute: {
            auto* computeEncoder = static_cast<MTL::ComputeCommandEncoder*>(currentEncoder_);

            // Accumulate barrier scope based on actual resource types
            MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
            MTL::BarrierScope scope = 0;
            for (u32 i = 0; i < barrierCount; ++i) {
                auto handle = barriers[i].resource;
                if (handle == handles::INVALID_RESOURCE) continue;
                // ResourceHandle has no type tag. The independent allocators
                // can both contain this numeric ID, so include both matches.
                if (metalDevice.GetTexture(handle) != nullptr) {
                    scope |= MTL::BarrierScopeTextures;
                }
                if (metalDevice.GetBuffer(handle) != nullptr) {
                    scope |= MTL::BarrierScopeBuffers;
                }
            }

            // Fallback: if no specific resources matched, barrier both scopes
            if (scope == 0) {
                scope = MTL::BarrierScopeTextures | MTL::BarrierScopeBuffers;
            }

            computeEncoder->memoryBarrier(scope);

            // 写准备（SRV→UAV 类转移）必须拆 encoder：实测（2026-09-02 Bloom
            // blur H/V 二分）本代 AGX 上 encoder 内 memoryBarrier(Textures)
            // 不能保证跨 dispatch 的 texture 写-读排序，第二个 dispatch 读到
            // 未完成写入 → GPU 挂死（dispatch_semaphore 永不返回、WindowServer
            // 连带崩溃）。拆 encoder 后由 Metal 编码器边界 + 自动 hazard
            // tracking 保证顺序——严格更强的同步。
            for (u32 i = 0; i < barrierCount; ++i) {
                if (barriers[i].afterState == ResourceState::UnorderedAccess) {
                    endCurrentEncoder();
                    break;
                }
            }
            break;
        }
        case EncoderType::Render: {
            // Render encoder doesn't have memoryBarrier; handled implicitly by Metal.
            break;
        }
        case EncoderType::Blit:
            // Blit operations are serialized within the encoder; no explicit barrier needed.
            break;
        default:
            break;
    }
}

void MetalCommandBuffer::MemoryBarrier(PipelineStage srcStageMask, PipelineStage dstStageMask,
                                      AccessFlag srcAccessMask, AccessFlag dstAccessMask) {
    // SPIKE-VALIDATED (2026-07-02, TestMetalEncoderBarrierSpike):
    //   For pure Compute→Compute transitions on the same compute encoder,
    //   `computeEncoder->memoryBarrier(scope)` ALONE is sufficient — the
    //   subsequent dispatch sees all prior writes. No encoder end needed.
    //
    //   We still must endCurrentEncoder() when:
    //     - dst includes non-Compute bits (DrawIndirect / VertexInput / Transfer / Host)
    //       → next call needs a different encoder type
    //     - src includes Host/Transfer → producer lived in a different encoder type
    //     - current encoder is not Compute (Render/Blit barriers handled by Metal implicitly
    //       via encoder boundaries, but we still need to end to switch types)

    if (currentEncoder_ == nullptr) return;

    if (currentEncoderType_ == EncoderType::Compute) {
        auto computeEncoder = static_cast<MTL::ComputeCommandEncoder*>(currentEncoder_);
        computeEncoder->memoryBarrier(
            MTL::BarrierScopeBuffers | MTL::BarrierScopeTextures);

        static int barrierCount = 0;
        if (barrierCount < 30) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalBarrier] Compute memoryBarrier(scope) #" << barrierCount
                      << std::endl;
            ++barrierCount;
        }

        // 2026-09-04 闪烁修复：ALWAYS end encoder。旧逻辑 compute→compute 时
        // 不结束 encoder，依赖 memoryBarrier(scope)——但 Apple Silicon 上
        // memoryBarrier 可能不刷 GPU L2 cache（line 1744 自己的注释），
        // 导致后续 dispatch 读到旧数据 → GI 闪烁/不稳定。
        // encoder 边界是硬件级同步点，保证全部写入对后续 dispatch 可见。
        endCurrentEncoder();
    }
    else {
        // Render / Blit / other: end encoder to switch types
        endCurrentEncoder();
    }
}

    // Helper to get pixel format info for block-based calculation
    struct PixelFormatInfo {
        u32 bytesPerBlock;
        u32 blockWidth;
        u32 blockHeight;
    };

    static PixelFormatInfo GetPixelFormatInfo(MTL::PixelFormat format) {
        // Debug print to ensure we are running the new version
        u64 fmt = (u64)format;
        // std::cout << "DEBUG: GetPixelFormatInfo(" << fmt << ")" << std::endl;
        switch (fmt) {
            // Uncompressed formats
            case 10: // MTL::PixelFormatR8Unorm
            case 13: // MTL::PixelFormatR8Uint
            case 14: // MTL::PixelFormatR8Sint
                // std::cout << "DEBUG: Hit case 10/13/14" << std::endl;
                return {1, 1, 1};
            case 25: // MTL::PixelFormatR16Float
            case 26: // MTL::PixelFormatR16Uint
            case 27: // MTL::PixelFormatR16Sint
            case 20: // MTL::PixelFormatR16Unorm
                // std::cout << "DEBUG: Hit case 25/26/27/20" << std::endl;
                return {2, 1, 1};
            case 65: // MTL::PixelFormatRG16Float
            case 66: // MTL::PixelFormatRG16Uint
            case 67: // MTL::PixelFormatRG16Sint
            case 60: // MTL::PixelFormatRG16Unorm
                return {4, 1, 1};
            case MTL::PixelFormatRGBA8Unorm:
            case MTL::PixelFormatRGBA8Unorm_sRGB:
            case MTL::PixelFormatBGRA8Unorm:
            case MTL::PixelFormatBGRA8Unorm_sRGB:
                return {4, 1, 1};
            case MTL::PixelFormatRGBA16Float:
                return {8, 1, 1};
            case MTL::PixelFormatRGBA32Float:
                return {16, 1, 1};
            case MTL::PixelFormatR32Float:
                return {4, 1, 1};

            // P4c-F1: F1 格式补全带出的 16/32 位变体(此前缺 case 会落到
            // {0,0,0} → bytesPerRow=0 → blit 读回全零)
            // (R16Unorm=20 已由上方数字 case 覆盖)
            case MTL::PixelFormatR16Snorm:
            case MTL::PixelFormatR16Uint:
            case MTL::PixelFormatR16Sint:
                return {2, 1, 1};
            // (RG16Unorm=60 已由上方数字 case 覆盖)
            case MTL::PixelFormatRG16Snorm:
            case MTL::PixelFormatRG16Uint:
            case MTL::PixelFormatRG16Sint:
                return {4, 1, 1};
            case MTL::PixelFormatRGBA16Unorm:
            case MTL::PixelFormatRGBA16Snorm:
            case MTL::PixelFormatRGBA16Uint:
            case MTL::PixelFormatRGBA16Sint:
                return {8, 1, 1};
            case MTL::PixelFormatR32Uint:
            case MTL::PixelFormatR32Sint:
                return {4, 1, 1};
            case MTL::PixelFormatRG32Float:
            case MTL::PixelFormatRG32Uint:
            case MTL::PixelFormatRG32Sint:
                return {8, 1, 1};
            case MTL::PixelFormatRGBA32Uint:
            case MTL::PixelFormatRGBA32Sint:
                return {16, 1, 1};

            // Depth formats (bytes-per-pixel matches the raw depth data layout
            // for blit copies). Stencil8 shares byte size with R8.
            // P4c-F1: Depth16Unorm 的历史数值是 100,当前 SDK 枚举值为 250 —
            // 用枚举名避免再漂移
            case MTL::PixelFormatDepth16Unorm:
                return {2, 1, 1};
            case 252: // MTL::PixelFormatDepth32Float
                return {4, 1, 1};
            case 253: // MTL::PixelFormatStencil8
                return {1, 1, 1};
            case 255: // MTL::PixelFormatDepth24Unorm_Stencil8 (32bpp, packed)
                return {4, 1, 1};
            case 260: // MTL::PixelFormatDepth32Float_Stencil8 (8bpp: 4 depth + 4 stencil pad)
                return {8, 1, 1};

            // Compressed formats (BC/DXT)
            case MTL::PixelFormatBC1_RGBA:
            case MTL::PixelFormatBC1_RGBA_sRGB:
            case MTL::PixelFormatBC4_RUnorm:
            case MTL::PixelFormatBC4_RSnorm:
                return {8, 4, 4};
            case MTL::PixelFormatBC2_RGBA:
            case MTL::PixelFormatBC2_RGBA_sRGB:
            case MTL::PixelFormatBC3_RGBA:
            case MTL::PixelFormatBC3_RGBA_sRGB:
            case MTL::PixelFormatBC5_RGUnorm:
            case MTL::PixelFormatBC5_RGSnorm:
            case MTL::PixelFormatBC6H_RGBFloat:
            case MTL::PixelFormatBC6H_RGBUfloat:
            case MTL::PixelFormatBC7_RGBAUnorm:
            case MTL::PixelFormatBC7_RGBAUnorm_sRGB:
                return {16, 4, 4};
            
            // ETC2 / EAC
            case MTL::PixelFormatEAC_R11Unorm:
            case MTL::PixelFormatEAC_R11Snorm:
            case MTL::PixelFormatETC2_RGB8:
            case MTL::PixelFormatETC2_RGB8_sRGB:
            case MTL::PixelFormatETC2_RGB8A1:
            case MTL::PixelFormatETC2_RGB8A1_sRGB:
                return {8, 4, 4};
            case MTL::PixelFormatEAC_RG11Unorm:
            case MTL::PixelFormatEAC_RG11Snorm:
            case MTL::PixelFormatEAC_RGBA8:
            case MTL::PixelFormatEAC_RGBA8_sRGB:
                return {16, 4, 4};
            
            // ASTC (4x4)
            case MTL::PixelFormatASTC_4x4_sRGB:
            case MTL::PixelFormatASTC_4x4_LDR:
                return {16, 4, 4};
            
            // Add more as needed
            default:
                return {0, 0, 0};
        }
    }

    void MetalCommandBuffer::CopyBufferToTexture(ResourceHandle srcBuffer, ResourceHandle dstTexture, const BufferTextureCopyRegion* regions, u32 regionCount) {
        MTL::BlitCommandEncoder* encoder = getBlitEncoder();
        if (!encoder) return;

        MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
        MetalBuffer* buffer = metalDevice.GetBuffer(srcBuffer);
        MetalTexture* texture = metalDevice.GetTexture(dstTexture);

        if (!buffer || !texture) return;

        PixelFormatInfo info = GetPixelFormatInfo(texture->GetNativeTexture()->pixelFormat());
        if (info.bytesPerBlock == 0) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] SUPER UNIQUE ERROR: Unsupported pixel format for copy: " 
                      << (u64)texture->GetNativeTexture()->pixelFormat() << std::endl;
            return;
        }

        for (u32 i = 0; i < regionCount; ++i) {
            const auto& region = regions[i];
            
            MTL::Origin origin(region.imageOffset.x, region.imageOffset.y, region.imageOffset.z);
            MTL::Size size(region.imageExtent.width, region.imageExtent.height, region.imageExtent.depth);

            // Calculate bytesPerRow and bytesPerImage using block-based logic
            NS::UInteger rowLength = region.bufferRowLength ? region.bufferRowLength : region.imageExtent.width;
            NS::UInteger imageHeight = region.bufferImageHeight ? region.bufferImageHeight : region.imageExtent.height;

            NS::UInteger rowLengthInBlocks = (rowLength + info.blockWidth - 1) / info.blockWidth;
            NS::UInteger bytesPerRow = rowLengthInBlocks * info.bytesPerBlock;
            
            NS::UInteger imageHeightInBlocks = (imageHeight + info.blockHeight - 1) / info.blockHeight;
            NS::UInteger bytesPerImage = imageHeightInBlocks * bytesPerRow;

            for (u32 layer = 0; layer < region.imageSubresource.layerCount; ++layer) {
                encoder->copyFromBuffer(
                    buffer->GetNativeBuffer(),
                    region.bufferOffset + layer * bytesPerImage,
                    bytesPerRow,
                    bytesPerImage,
                    size,
                    texture->GetNativeTexture(),
                    region.imageSubresource.baseArrayLayer + layer,
                    region.imageSubresource.mipLevel,
                    origin
                );
            }
        }
    }

    void MetalCommandBuffer::CopyTextureToBuffer(ResourceHandle srcTexture, ResourceHandle dstBuffer, const BufferTextureCopyRegion* regions, u32 regionCount) {
        MTL::BlitCommandEncoder* encoder = getBlitEncoder();
        if (!encoder) return;

        MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
        MetalTexture* texture = metalDevice.GetTexture(srcTexture);
        MetalBuffer* buffer = metalDevice.GetBuffer(dstBuffer);

        if (!texture || !buffer) return;

        PixelFormatInfo info = GetPixelFormatInfo(texture->GetNativeTexture()->pixelFormat());
        if (info.bytesPerBlock == 0) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] Unsupported pixel format for copy: " 
                      << (u64)texture->GetNativeTexture()->pixelFormat() << std::endl;
            return;
        }

        for (u32 i = 0; i < regionCount; ++i) {
            const auto& region = regions[i];
            
            MTL::Origin origin(region.imageOffset.x, region.imageOffset.y, region.imageOffset.z);
            MTL::Size size(region.imageExtent.width, region.imageExtent.height, region.imageExtent.depth);

            // Calculate bytesPerRow and bytesPerImage using block-based logic
            NS::UInteger rowLength = region.bufferRowLength ? region.bufferRowLength : region.imageExtent.width;
            NS::UInteger imageHeight = region.bufferImageHeight ? region.bufferImageHeight : region.imageExtent.height;

            NS::UInteger rowLengthInBlocks = (rowLength + info.blockWidth - 1) / info.blockWidth;
            NS::UInteger bytesPerRow = rowLengthInBlocks * info.bytesPerBlock;
            
            NS::UInteger imageHeightInBlocks = (imageHeight + info.blockHeight - 1) / info.blockHeight;
            NS::UInteger bytesPerImage = imageHeightInBlocks * bytesPerRow;

            for (u32 layer = 0; layer < region.imageSubresource.layerCount; ++layer) {
                encoder->copyFromTexture(
                    texture->GetNativeTexture(),
                    region.imageSubresource.baseArrayLayer + layer,
                    region.imageSubresource.mipLevel,
                    origin,
                    size,
                    buffer->GetNativeBuffer(),
                    region.bufferOffset + layer * bytesPerImage,
                    bytesPerRow,
                    bytesPerImage
                );
            }
        }
    }

void MetalCommandBuffer::BlitTexture(ResourceHandle src, ResourceHandle dst,
                                     const TextureBlitRegion* regions, u32 regionCount,
                                     FilterMode filter) {
    // Metal's BlitCommandEncoder has limitations - use render pass for proper blitting
    // For now, use a simple copy approach which should work better

    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    MetalTexture* srcTex = metalDevice.GetTexture(src);
    MetalTexture* dstTex = metalDevice.GetTexture(dst);

    if (!srcTex || !dstTex || !srcTex->GetNativeTexture() || !dstTex->GetNativeTexture()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] BlitTexture: Invalid textures" << std::endl;
        return;
    }

    // For Metal, we need to use a render pass approach for proper blitting
    // But for now, let's try using the blit encoder with proper format checking
    MTL::BlitCommandEncoder* encoder = getBlitEncoder();
    if (!encoder) return;

    for (u32 i = 0; i < regionCount; ++i) {
        const auto& region = regions[i];

        MTL::Origin srcOrigin(region.srcOffsets[0].x, region.srcOffsets[0].y, region.srcOffsets[0].z);
        MTL::Size srcSize(
            region.srcOffsets[1].x - region.srcOffsets[0].x,
            region.srcOffsets[1].y - region.srcOffsets[0].y,
            region.srcOffsets[1].z - region.srcOffsets[0].z
        );

        MTL::Origin dstOrigin(region.dstOffsets[0].x, region.dstOffsets[0].y, region.dstOffsets[0].z);

        // Metal's blit encoder can copy between formats as long as the block size matches.
        // Depth32Float (32-bit) <-> R32Float (32-bit) is a common cross-format copy needed
        // for sampling depth in shaders (Metal TBDR cannot sample D32 directly).
        auto srcFmt = srcTex->GetNativeTexture()->pixelFormat();
        auto dstFmt = dstTex->GetNativeTexture()->pixelFormat();

        // Metal docs: "Depth and stencil pixel formats are not compatible with color pixel formats."
        // D32_Float -> R32_Float requires a compute shader (e.g. ShadowBlit.metal), NOT the blit encoder.
        if (srcFmt == dstFmt) {
            encoder->copyFromTexture(
                srcTex->GetNativeTexture(),
                region.srcSubresource.baseArrayLayer,
                region.srcSubresource.mipLevel,
                srcOrigin,
                srcSize,
                dstTex->GetNativeTexture(),
                region.dstSubresource.baseArrayLayer,
                region.dstSubresource.mipLevel,
                dstOrigin
            );
        } else {
            // CRITICAL: Metal blit encoder does NOT support depth<->color format copies
            // even when byte sizes match (D32_Float <-> R32_Float).
            // Use ExecuteGBufferDepthBlit() compute shader instead.
            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalCommandBuffer] BlitTexture: Incompatible formats src="
                      << (int)srcFmt << " dst=" << (int)dstFmt
                      << " — Metal does not support depth<->color copies via blit encoder. "
                      << "Use compute shader (ShadowBlit.metal) instead." << std::endl;
        }
    }

}

void MetalCommandBuffer::GenerateMipmaps(ResourceHandle texture) {
    MTL::BlitCommandEncoder* encoder = getBlitEncoder();
    if (!encoder) return;
    
    MetalDevice& metalDevice = static_cast<MetalDevice&>(device_);
    MetalTexture* tex = metalDevice.GetTexture(texture);
    
    if (tex && tex->GetNativeTexture()) {
        encoder->generateMipmaps(tex->GetNativeTexture());
    }
}

} // namespace prism::graphics::rhi

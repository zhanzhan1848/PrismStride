#include "DawnCommandBuffer.h"
#include "Engine/Common/CoreLogStream.h"

#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU

#include "DawnDevice.h"
#include "DawnTexture.h"
#include "DawnPipeline.h"
#include "DawnTextureCopyLayout.h"
#include <iostream>
#include <cstring>
#include <chrono>
#include <memory>
#include <thread>
#include <atomic>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

namespace prism::graphics::rhi {

// === Helper: index format conversion ===

static WGPUIndexFormat ToWGPUIndexFormat(DataFormat format) {
    switch (format) {
        case DataFormat::R16_UNorm:
        case DataFormat::R16_UInt:  return WGPUIndexFormat_Uint16;
        case DataFormat::R32_UInt:  return WGPUIndexFormat_Uint32;
        default:                    return WGPUIndexFormat_Uint32;
    }
}

// === Constructor / Destructor ===

DawnCommandBuffer::DawnCommandBuffer(DawnDevice& device, CommandQueueType type)
    : RHICommandBuffer(static_cast<RHIDeviceBase&>(device), type)
    , device_(device) {
}

DawnCommandBuffer::~DawnCommandBuffer() {
    destroyImpl();
}

bool DawnCommandBuffer::Initialize() {
    // Nothing to do at init time. The encoder is created in Begin().
    return true;
}

// === Lifecycle (override the public API to manage state directly) ===

bool DawnCommandBuffer::Reset() {
    if (GetState() == CommandBufferState::Invalid) {
        return false;
    }

    bool result = resetImpl();
    if (result) {
        SetState(CommandBufferState::Reset);
    }
    return result;
}

bool DawnCommandBuffer::Begin() {
    auto state = GetState();
    if (state != CommandBufferState::Reset && state != CommandBufferState::Executed) {
        return false;
    }

    bool result = beginImpl();
    if (result) {
        SetState(CommandBufferState::Recording);
    }
    return result;
}

bool DawnCommandBuffer::End() {
    if (GetState() != CommandBufferState::Recording) {
        return false;
    }

    bool result = endImpl();
    if (result) {
        SetState(CommandBufferState::RecordingEnded);
    }
    return result;
}

bool DawnCommandBuffer::Submit(u32 waitFlags) {
    if (GetState() != CommandBufferState::RecordingEnded) {
        return false;
    }

    bool result = submitImpl(waitFlags);
    if (result) {
        SetState(CommandBufferState::Submitted);
    }
    return result;
}

bool DawnCommandBuffer::WaitForCompletion() {
    if (GetState() != CommandBufferState::Submitted) {
        return false;
    }

    bool result = waitForCompletionImpl();
    if (result) {
        SetState(CommandBufferState::Executed);
    }
    return result;
}

bool DawnCommandBuffer::WaitForCompletionWithTimeout(u32 timeoutMs) {
    if (GetState() != CommandBufferState::Submitted) {
        return false;
    }

    bool result = waitForCompletionWithTimeoutImpl(timeoutMs);
    if (result) {
        SetState(CommandBufferState::Executed);
    }
    return result;
}

// === Lifecycle (private impl) ===

void DawnCommandBuffer::destroyImpl() {
    EndCurrentEncoder();

    if (wgpuCommandBuffer_) {
        wgpuCommandBufferRelease(wgpuCommandBuffer_);
        wgpuCommandBuffer_ = nullptr;
    }
    if (wgpuEncoder_) {
        wgpuCommandEncoderRelease(wgpuEncoder_);
        wgpuEncoder_ = nullptr;
    }
}

bool DawnCommandBuffer::resetImpl() {
    EndCurrentEncoder();

    if (wgpuCommandBuffer_) {
        wgpuCommandBufferRelease(wgpuCommandBuffer_);
        wgpuCommandBuffer_ = nullptr;
    }
    if (wgpuEncoder_) {
        wgpuCommandEncoderRelease(wgpuEncoder_);
        wgpuEncoder_ = nullptr;
    }

    currentEncoderType_ = EncoderType::None;
    return true;
}

bool DawnCommandBuffer::beginImpl() {
    // Release any previous encoder / command buffer
    if (wgpuCommandBuffer_) {
        wgpuCommandBufferRelease(wgpuCommandBuffer_);
        wgpuCommandBuffer_ = nullptr;
    }
    if (wgpuEncoder_) {
        wgpuCommandEncoderRelease(wgpuEncoder_);
        wgpuEncoder_ = nullptr;
    }

    WGPUCommandEncoderDescriptor encoderDesc{};
    encoderDesc.nextInChain = nullptr;
    encoderDesc.label = ToWGPUStringView("DawnCommandEncoder");

    wgpuEncoder_ = wgpuDeviceCreateCommandEncoder(device_.GetNativeDevice(), &encoderDesc);
    if (!wgpuEncoder_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] Failed to create command encoder" << std::endl;
        return false;
    }

    currentEncoderType_ = EncoderType::None;
    return true;
}

bool DawnCommandBuffer::endImpl() {
    // End any active render/compute pass
    EndCurrentEncoder();

    if (!wgpuEncoder_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] End() called without encoder" << std::endl;
        return false;
    }

    WGPUCommandBufferDescriptor cbDesc{};
    cbDesc.nextInChain = nullptr;
    cbDesc.label = ToWGPUStringView("DawnCommandBuffer");

    wgpuCommandBuffer_ = wgpuCommandEncoderFinish(wgpuEncoder_, &cbDesc);
    if (!wgpuCommandBuffer_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] Failed to finish command encoder" << std::endl;
        return false;
    }

    // The encoder is consumed by Finish; release our reference.
    wgpuCommandEncoderRelease(wgpuEncoder_);
    wgpuEncoder_ = nullptr;

    return true;
}

bool DawnCommandBuffer::submitImpl(u32 waitFlags) {
    (void)waitFlags;

    if (!wgpuCommandBuffer_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] Submit() called without command buffer" << std::endl;
        return false;
    }

    // Submit via the device queue
    WGPUCommandBuffer cmdBufs[] = { wgpuCommandBuffer_ };
    wgpuQueueSubmit(device_.GetQueue(), 1, cmdBufs);

    return true;
}

bool DawnCommandBuffer::waitForCompletionImpl() {
    return waitForCompletionWithTimeoutImpl(0u);
}

bool DawnCommandBuffer::waitForCompletionWithTimeoutImpl(u32 minTimeoutMs) {
    WGPUInstance wgpuInstance = device_.GetInstance();
    if (!wgpuInstance) return false;
    if (device_.IsDeviceLost()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] WaitForCompletion aborted: device already lost" << std::endl;
        return false;
    }
    // Processing events is not a completion fence. Wait for the queue's
    // callback covering the work submitted before this request.
    struct Completion { std::atomic<bool> done{false}; bool success = false; };
    auto completion = std::make_shared<Completion>();
    WGPUQueueWorkDoneCallbackInfo callback{};
    callback.mode = WGPUCallbackMode_AllowProcessEvents;
    // The callback owns a reference even if the caller times out. Never pass
    // stack storage that can be reclaimed before a late callback arrives.
    callback.userdata1 = new std::shared_ptr<Completion>(completion);
    callback.callback = [](WGPUQueueWorkDoneStatus status, WGPUStringView, void* data, void*) {
        std::unique_ptr<std::shared_ptr<Completion>> owner(static_cast<std::shared_ptr<Completion>*>(data));
        (*owner)->success = status == WGPUQueueWorkDoneStatus_Success;
        (*owner)->done = true;
    };
    wgpuQueueOnSubmittedWorkDone(device_.GetQueue(), callback);
    auto startTime = std::chrono::steady_clock::now();
#ifdef __EMSCRIPTEN__
    constexpr bool kIsEmscripten = true;
#else
    constexpr bool kIsEmscripten = false;
#endif
    DawnQueueWaitPolicy policy = SelectDawnQueueWaitPolicy(kIsEmscripten, device_.IsSoftwareAdapter());
    if (minTimeoutMs > 0u) {
        policy.timeoutMs = std::max(policy.timeoutMs, minTimeoutMs);
    }
    while (!completion->done) {
        if (device_.IsDeviceLost()) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] WaitForCompletion aborted: device lost" << std::endl;
            return false;
        }
        wgpuInstanceProcessEvents(wgpuInstance);
        if (completion->done) break;
        const auto elapsedMs = static_cast<uint32_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - startTime).count());
        if (elapsedMs > policy.timeoutMs) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] WaitForCompletion timed out after "
                      << elapsedMs << "ms (budget=" << policy.timeoutMs
                      << "ms, softwareAdapter=" << (device_.IsSoftwareAdapter() ? "true" : "false")
                      << ")" << std::endl;
            return false;
        }
        const uint32_t sleepMs = policy.SleepMsForElapsed(elapsedMs);
#ifdef __EMSCRIPTEN__
        emscripten_sleep(sleepMs);
#else
        std::this_thread::sleep_for(std::chrono::milliseconds(sleepMs));
#endif
    }
    if (!completion->success)
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] GPU queue completion failed" << std::endl;
    return completion->success;
}

// === Render Pass ===

void DawnCommandBuffer::BeginRenderPass(const RenderPassDesc& desc) {
    // End any currently active encoder/pass
    EndCurrentEncoder();

    // Ensure we have a command encoder
    EnsureCommandEncoder();
    if (!wgpuEncoder_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BeginRenderPass: no command encoder" << std::endl;
        return;
    }

    // Build color attachments
    WGPURenderPassColorAttachment colorAttachments[constants::MAX_RENDER_TARGETS]{};
    u32 colorCount = 0;

    for (u32 i = 0; i < desc.colorAttachments.size() && i < constants::MAX_RENDER_TARGETS; ++i) {
        const auto& src = desc.colorAttachments[i];
        if (src.texture == handles::INVALID_RESOURCE) continue;

        DawnTexture* tex = device_.GetTexture(src.texture);
        if (!tex) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BeginRenderPass: invalid color attachment " << i << std::endl;
            continue;
        }

        WGPUTextureView view = tex->GetDefaultView();
        if (!view) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BeginRenderPass: no texture view for attachment " << i << std::endl;
            continue;
        }

        auto& dst = colorAttachments[colorCount];
        dst.nextInChain = nullptr;
        dst.view = view;
        dst.resolveTarget = nullptr;
        dst.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
        dst.loadOp = ToWGPULoadOp(src.loadOp);
        dst.storeOp = ToWGPUStoreOp(src.storeOp);
        dst.clearValue = WGPUColor{
            static_cast<double>(src.clearValue.color.x),
            static_cast<double>(src.clearValue.color.y),
            static_cast<double>(src.clearValue.color.z),
            static_cast<double>(src.clearValue.color.w)
        };

        ++colorCount;
    }

    // Build depth-stencil attachment if present
    WGPURenderPassDepthStencilAttachment depthStencilAttachment{};
    bool hasDepthStencil = false;

    if (desc.depthAttachment.texture != handles::INVALID_RESOURCE) {
        DawnTexture* depthTex = device_.GetTexture(desc.depthAttachment.texture);
        if (depthTex) {
            WGPUTextureView depthView = depthTex->GetDefaultView();
            auto& texDesc = depthTex->GetTextureDesc();
            // For array textures, always create a single-layer 2D view
            // (default view covers all layers, which WebGPU rejects as depth attachment)
            if (texDesc.type == rhi::TextureType::Texture2DArray && texDesc.arraySize > 1) {
                rhi::TextureViewDesc viewDesc{};
                viewDesc.texture = desc.depthAttachment.texture;
                viewDesc.viewType = rhi::TextureType::Texture2D;
                viewDesc.firstArraySlice = desc.depthAttachment.arrayLayer;
                viewDesc.arraySize = 1;
                viewDesc.format = texDesc.format;
                depthView = depthTex->CreateView(viewDesc);
            } else if (desc.depthAttachment.arrayLayer > 0) {
                rhi::TextureViewDesc viewDesc{};
                viewDesc.texture = desc.depthAttachment.texture;
                viewDesc.viewType = rhi::TextureType::Texture2D;
                viewDesc.firstArraySlice = desc.depthAttachment.arrayLayer;
                viewDesc.arraySize = 1;
                viewDesc.format = texDesc.format;
                depthView = depthTex->CreateView(viewDesc);
            }

            depthStencilAttachment.nextInChain = nullptr;
            depthStencilAttachment.view = depthView;
            depthStencilAttachment.depthLoadOp = ToWGPULoadOp(desc.depthAttachment.loadOp);
            depthStencilAttachment.depthStoreOp = ToWGPUStoreOp(desc.depthAttachment.storeOp);
            depthStencilAttachment.depthClearValue = desc.depthAttachment.clearValue.depth;
            depthStencilAttachment.depthReadOnly = false;
            // Only set stencil fields if the format has a stencil aspect
            DataFormat dsFormat = depthTex->GetTextureDesc().format;
            bool hasStencil = (dsFormat == DataFormat::D24_UNorm_S8_UInt ||
                               dsFormat == DataFormat::D32_Float_S8X24_UInt);
            if (hasStencil) {
                depthStencilAttachment.stencilLoadOp = ToWGPULoadOp(desc.stencilAttachment.loadOp);
                depthStencilAttachment.stencilStoreOp = ToWGPUStoreOp(desc.stencilAttachment.storeOp);
                depthStencilAttachment.stencilClearValue = desc.stencilAttachment.clearValue.stencil;
                depthStencilAttachment.stencilReadOnly = false;
            } else {
                depthStencilAttachment.stencilLoadOp = WGPULoadOp_Undefined;
                depthStencilAttachment.stencilStoreOp = WGPUStoreOp_Undefined;
                depthStencilAttachment.stencilClearValue = 0;
                depthStencilAttachment.stencilReadOnly = true;
            }
            hasDepthStencil = true;
        }
    }

    // Assemble the render pass descriptor
    WGPURenderPassDescriptor rpDesc{};
    rpDesc.nextInChain = nullptr;
    rpDesc.colorAttachmentCount = colorCount;
    rpDesc.colorAttachments = colorAttachments;
    rpDesc.depthStencilAttachment = hasDepthStencil ? &depthStencilAttachment : nullptr;
    rpDesc.occlusionQuerySet = nullptr;
    rpDesc.timestampWrites = nullptr;

    wgpuRenderPass_ = wgpuCommandEncoderBeginRenderPass(wgpuEncoder_, &rpDesc);
    if (!wgpuRenderPass_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] Failed to begin render pass" << std::endl;
        return;
    }

    currentEncoderType_ = EncoderType::Render;
    UpdateStats(CommandType::BeginRenderPass);

    // Apply viewport and scissor if specified in the desc
    if (desc.viewport.size.x > 0.0f && desc.viewport.size.y > 0.0f) {
        SetViewport(desc.viewport);
    }
    if (desc.scissor.extent.x > 0 && desc.scissor.extent.y > 0) {
        SetScissor(desc.scissor);
    }
}

void DawnCommandBuffer::BeginRenderPass(RenderPassHandle renderPass) {
    // Look up the cached DawnRenderPass and delegate to the RenderPassDesc
    // overload — WebGPU has no pre-built render pass object, the descriptor
    // is encoded inline.
    auto* pass = device_.GetRenderPass(renderPass);
    if (!pass) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BeginRenderPass(handle): invalid handle " << renderPass << std::endl;
        return;
    }
    BeginRenderPass(pass->GetDesc());
}

void DawnCommandBuffer::EndRenderPass() {
    if (wgpuRenderPass_) {
        wgpuRenderPassEncoderEnd(wgpuRenderPass_);
        wgpuRenderPassEncoderRelease(wgpuRenderPass_);
        wgpuRenderPass_ = nullptr;
    }
    currentEncoderType_ = EncoderType::None;
}

// === Viewport / Scissor ===

void DawnCommandBuffer::SetViewport(const ViewportDesc& viewport) {
    if (wgpuRenderPass_) {
        wgpuRenderPassEncoderSetViewport(
            wgpuRenderPass_,
            viewport.topLeft.x,
            viewport.topLeft.y,
            viewport.size.x,
            viewport.size.y,
            viewport.minDepth,
            viewport.maxDepth);
    }
}

void DawnCommandBuffer::SetScissor(const Rect& scissor) {
    if (wgpuRenderPass_) {
        wgpuRenderPassEncoderSetScissorRect(
            wgpuRenderPass_,
            static_cast<u32>(scissor.offset.x),
            static_cast<u32>(scissor.offset.y),
            scissor.extent.x,
            scissor.extent.y);
    }
}

// === Pipeline Binding ===

void DawnCommandBuffer::BindGraphicsPipeline(PipelineHandle pipeline) {
    if (!wgpuRenderPass_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BindGraphicsPipeline called outside render pass" << std::endl;
        return;
    }

    DawnPipeline* dawnPipeline = device_.GetPipeline(pipeline);
    if (!dawnPipeline) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BindGraphicsPipeline: invalid pipeline handle" << std::endl;
        return;
    }

    WGPURenderPipeline renderPipeline = dawnPipeline->GetRenderPipeline();
    if (!renderPipeline) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BindGraphicsPipeline: null render pipeline" << std::endl;
        return;
    }

    wgpuRenderPassEncoderSetPipeline(wgpuRenderPass_, renderPipeline);
    UpdateStats(CommandType::BindGraphicsPipeline);
}

void DawnCommandBuffer::BindComputePipeline(PipelineHandle pipeline) {
    DawnPipeline* dawnPipeline = device_.GetPipeline(pipeline);
    if (!dawnPipeline) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BindComputePipeline: invalid pipeline handle" << std::endl;
        return;
    }

    WGPUComputePipeline computePipeline = dawnPipeline->GetComputePipeline();
    if (!computePipeline) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BindComputePipeline: null compute pipeline" << std::endl;
        return;
    }

    // End any current pass and start a fresh compute pass for each pipeline
    // bind. This creates proper WebGPU sync scope boundaries so that buffer
    // usage validation doesn't flag cross-dispatch conflicts.
    EndCurrentEncoder();
    EnsureCommandEncoder();

    WGPUComputePassDescriptor cpDesc{};
    cpDesc.nextInChain = nullptr;
    cpDesc.label = ToWGPUStringView("DawnComputePass");
    cpDesc.timestampWrites = nullptr;

    wgpuComputePass_ = wgpuCommandEncoderBeginComputePass(wgpuEncoder_, &cpDesc);
    if (!wgpuComputePass_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] Failed to begin compute pass" << std::endl;
        return;
    }
    currentEncoderType_ = EncoderType::Compute;

    wgpuComputePassEncoderSetPipeline(wgpuComputePass_, computePipeline);
    UpdateStats(CommandType::BindComputePipeline);
}

// === Resource Binding ===

void DawnCommandBuffer::BindVertexBuffers(u32 firstSlot, u32 slotCount,
                                           const ResourceHandle* buffers,
                                           const u64* offsets) {
    if (!wgpuRenderPass_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BindVertexBuffers called outside render pass" << std::endl;
        return;
    }

    for (u32 i = 0; i < slotCount; ++i) {
        if (buffers[i] == handles::INVALID_RESOURCE) continue;

        DawnBuffer* buf = device_.GetBuffer(buffers[i]);
        if (!buf) continue;

        WGPUBuffer wgpuBuf = buf->GetNativeBuffer();
        if (!wgpuBuf) continue;

        u64 offset = offsets ? offsets[i] : 0;
        wgpuRenderPassEncoderSetVertexBuffer(wgpuRenderPass_, firstSlot + i, wgpuBuf, offset, WGPU_WHOLE_SIZE);
    }

    UpdateStats(CommandType::BindVertexBuffers);
}

void DawnCommandBuffer::BindIndexBuffer(ResourceHandle buffer, DataFormat format, u64 offset) {
    if (!wgpuRenderPass_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BindIndexBuffer called outside render pass" << std::endl;
        return;
    }

    DawnBuffer* buf = device_.GetBuffer(buffer);
    if (!buf) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BindIndexBuffer: invalid buffer handle" << std::endl;
        return;
    }

    WGPUBuffer wgpuBuf = buf->GetNativeBuffer();
    if (!wgpuBuf) return;

    WGPUIndexFormat indexFormat = ToWGPUIndexFormat(format);
    wgpuRenderPassEncoderSetIndexBuffer(wgpuRenderPass_, wgpuBuf, indexFormat, offset, WGPU_WHOLE_SIZE);

    UpdateStats(CommandType::BindIndexBuffer);
}

void DawnCommandBuffer::BindDescriptorSets(PipelineBindPoint bindPoint,
                                            PipelineLayoutHandle pipelineLayout,
                                            u32 firstSet,
                                            u32 setCount,
                                            const DescriptorSetHandle* descriptorSets,
                                            u32 dynamicOffsetCount,
                                            const u32* dynamicOffsets) {
    (void)pipelineLayout;

    u32 dynOffsetCursor = 0;

    for (u32 i = 0; i < setCount; ++i) {
        if (descriptorSets[i] == static_cast<DescriptorSetHandle>(handles::INVALID_RESOURCE)) {
            // Still advance cursor by this set's dynamic binding count
            if (dynamicOffsets && dynOffsetCursor < dynamicOffsetCount) {
                // Can't determine count without the set — skip (shouldn't happen in practice)
            }
            continue;
        }

        DawnDescriptorSet* ds = device_.GetDescriptorSet(descriptorSets[i]);
        if (!ds) continue;

        WGPUBindGroup bindGroup = ds->GetBindGroup();
        if (!bindGroup) continue;

        // Query this set's layout for its dynamic binding count
        u32 setDynCount = 0;
        const u32* setDynOffsets = nullptr;
        if (dynamicOffsets && dynamicOffsetCount > 0 && dynOffsetCursor < dynamicOffsetCount) {
            auto* layout = device_.GetDescriptorSetLayout(ds->GetLayout());
            setDynCount = layout ? layout->GetDynamicBindingCount() : 0;
            if (setDynCount > 0 && (dynOffsetCursor + setDynCount) <= dynamicOffsetCount) {
                setDynOffsets = dynamicOffsets + dynOffsetCursor;
            } else {
                setDynCount = 0;
            }
            dynOffsetCursor += setDynCount;
        }

        u32 groupIndex = firstSet + i;

        if (bindPoint == PipelineBindPoint::Graphics && wgpuRenderPass_) {
            wgpuRenderPassEncoderSetBindGroup(wgpuRenderPass_, groupIndex, bindGroup,
                                              setDynCount, setDynOffsets);
        } else if (bindPoint == PipelineBindPoint::Compute && wgpuComputePass_) {
            wgpuComputePassEncoderSetBindGroup(wgpuComputePass_, groupIndex, bindGroup,
                                               setDynCount, setDynOffsets);
        }
    }

    UpdateStats(CommandType::BindDescriptorSets);
}

void DawnCommandBuffer::PushConstants(PipelineLayoutHandle layout,
                                       ShaderStage stageFlags,
                                       u32 offset,
                                       u32 size,
                                       const void* pValues) {
    (void)stageFlags;
    (void)offset;

    if (!pValues || size == 0) return;

    DawnPipelineLayout* pipelineLayout = device_.GetPipelineLayout(layout);
    if (!pipelineLayout || !pipelineLayout->HasPushConstants()) return;

    WGPUBindGroupLayout pcBGL = pipelineLayout->GetPushConstantBindGroupLayout();
    if (!pcBGL) return;

    // WebGPU has no native push constants. We emulate via a ring buffer.
    // 1. Allocate a slot from the device's push constant ring buffer
    u32 ringOffset = device_.AllocatePushConstantSlot();

    // 2. Write data to the push constant buffer via the queue
    WGPUBuffer pushConstantBuf = device_.GetPushConstantBuffer();
    if (!pushConstantBuf) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] PushConstants: no push constant buffer" << std::endl;
        return;
    }

    wgpuQueueWriteBuffer(device_.GetQueue(), pushConstantBuf, ringOffset, pValues, size);

    // 3. Create a bind group pointing at the ring buffer slot
    WGPUBindGroupEntry entry{};
    entry.nextInChain = nullptr;
    entry.binding = 0;
    entry.buffer = pushConstantBuf;
    entry.offset = ringOffset;
    entry.size = constants::MAX_PUSH_CONSTANTS_SIZE;

    WGPUBindGroupDescriptor bgDesc{};
    bgDesc.nextInChain = nullptr;
    bgDesc.label = ToWGPUStringView("Push Constant Bind Group");
    bgDesc.layout = pcBGL;
    bgDesc.entryCount = 1;
    bgDesc.entries = &entry;

    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(device_.GetNativeDevice(), &bgDesc);
    if (!bg) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] PushConstants: failed to create bind group" << std::endl;
        return;
    }

    // 4. Bind at the push constant group index (= setLayoutCount, last group)
    u32 groupIndex = pipelineLayout->GetPushConstantBindGroupIndex();
    if (wgpuRenderPass_) {
        wgpuRenderPassEncoderSetBindGroup(wgpuRenderPass_, groupIndex, bg, 0, nullptr);
    } else if (wgpuComputePass_) {
        wgpuComputePassEncoderSetBindGroup(wgpuComputePass_, groupIndex, bg, 0, nullptr);
    }

    // Release immediately — the bind group is referenced by the encoder until submit
    wgpuBindGroupRelease(bg);
}

// === Draw Commands ===

void DawnCommandBuffer::Draw(u32 vertexCount, u32 startVertex,
                              u32 instanceCount, u32 startInstance) {
    if (!wgpuRenderPass_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] Draw called outside render pass" << std::endl;
        return;
    }

    wgpuRenderPassEncoderDraw(wgpuRenderPass_, vertexCount, instanceCount, startVertex, startInstance);
    UpdateStats(CommandType::Draw);
}

void DawnCommandBuffer::DrawIndexed(u32 indexCount, u32 startIndex,
                                     u32 baseVertex,
                                     u32 instanceCount, u32 startInstance) {
    if (!wgpuRenderPass_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] DrawIndexed called outside render pass" << std::endl;
        return;
    }

    wgpuRenderPassEncoderDrawIndexed(wgpuRenderPass_, indexCount, instanceCount,
                                     startIndex, baseVertex, startInstance);
    UpdateStats(CommandType::DrawIndexed);
}

void DawnCommandBuffer::DrawIndirect(ResourceHandle buffer, u64 offset, u32 drawCount) {
    (void)drawCount;

    if (!wgpuRenderPass_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] DrawIndirect called outside render pass" << std::endl;
        return;
    }

    DawnBuffer* buf = device_.GetBuffer(buffer);
    if (!buf) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] DrawIndirect: invalid buffer handle" << std::endl;
        return;
    }

    WGPUBuffer wgpuBuf = buf->GetNativeBuffer();
    if (!wgpuBuf) return;

    wgpuRenderPassEncoderDrawIndirect(wgpuRenderPass_, wgpuBuf, offset);
    UpdateStats(CommandType::DrawIndirect);
}

// === Compute ===

void DawnCommandBuffer::Dispatch(u32 groupCountX, u32 groupCountY, u32 groupCountZ) {
    if (currentEncoderType_ != EncoderType::Compute || !wgpuComputePass_) {
        // Auto-start a compute pass if needed
        EndCurrentEncoder();
        EnsureCommandEncoder();

        WGPUComputePassDescriptor cpDesc{};
        cpDesc.nextInChain = nullptr;
        cpDesc.label = ToWGPUStringView("DawnComputePass");
        cpDesc.timestampWrites = nullptr;

        wgpuComputePass_ = wgpuCommandEncoderBeginComputePass(wgpuEncoder_, &cpDesc);
        if (!wgpuComputePass_) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] Failed to begin compute pass for Dispatch" << std::endl;
            return;
        }
        currentEncoderType_ = EncoderType::Compute;
    }

    wgpuComputePassEncoderDispatchWorkgroups(wgpuComputePass_, groupCountX, groupCountY, groupCountZ);
    UpdateStats(CommandType::Dispatch);
}

void DawnCommandBuffer::DispatchIndirect(ResourceHandle buffer, u64 offset) {
    if (currentEncoderType_ != EncoderType::Compute || !wgpuComputePass_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] DispatchIndirect called without compute pass" << std::endl;
        return;
    }

    DawnBuffer* buf = device_.GetBuffer(buffer);
    if (!buf) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] DispatchIndirect: invalid buffer handle" << std::endl;
        return;
    }

    WGPUBuffer wgpuBuf = buf->GetNativeBuffer();
    if (!wgpuBuf) return;

    wgpuComputePassEncoderDispatchWorkgroupsIndirect(wgpuComputePass_, wgpuBuf, offset);
    UpdateStats(CommandType::DispatchIndirect);
}

void DawnCommandBuffer::SetComputeBytes(u32 index, const void* data, u32 size) {
    // WebGPU has no direct setBytes equivalent — small constants must go through a
    // uniform buffer + BindDescriptorSets. This stub exists to satisfy the RHI pure-virtual
    // contract; Metal-only call sites (Lumen ScreenProbes, PCGScatterCompute) are not
    // exercised on WASM. If a WASM-visible caller is added later, route through a
    // per-frame scratch uniform buffer instead.
    static bool warned = false;
    if (!warned) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] SetComputeBytes(" << index << ", " << size
                  << "B) called — WebGPU stub, data ignored. (future callers need a uniform buffer)"
                  << std::endl;
        warned = true;
    }
    (void)index;
    (void)data;
    (void)size;
}

// === Barriers (NO-OP in WebGPU) ===

void DawnCommandBuffer::MemoryBarrier(PipelineStage srcStageMask,
                                       PipelineStage dstStageMask,
                                       AccessFlag srcAccessMask,
                                       AccessFlag dstAccessMask) {
    // WebGPU handles synchronization internally. No explicit barriers needed.
    (void)srcStageMask;
    (void)dstStageMask;
    (void)srcAccessMask;
    (void)dstAccessMask;
}

void DawnCommandBuffer::InsertBarrier(const ResourceBarrier* barriers, u32 barrierCount) {
    // WebGPU handles synchronization internally. No explicit barriers needed.
    (void)barriers;
    (void)barrierCount;
}

// === Resource Copies ===

void DawnCommandBuffer::CopyBuffer(ResourceHandle src, ResourceHandle dst,
                                    u64 srcOffset, u64 dstOffset, u64 size) {
    EnsureCommandEncoder();
    if (!wgpuEncoder_) return;

    // Dawn rejects encoder-level copies while a compute/render pass is open
    // ("Recording in CommandEncoder which is locked while ComputePassEncoder
    // is open"). Auto-end any open pass before issuing the copy.
    EndCurrentEncoder();

    DawnBuffer* srcBuf = device_.GetBuffer(src);
    DawnBuffer* dstBuf = device_.GetBuffer(dst);
    if (!srcBuf || !dstBuf) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] CopyBuffer: invalid buffer handles" << std::endl;
        return;
    }

    WGPUBuffer wgpuSrc = srcBuf->GetNativeBuffer();
    WGPUBuffer wgpuDst = dstBuf->GetNativeBuffer();
    if (!wgpuSrc || !wgpuDst) return;

    // wgpuCommandEncoderCopyBufferToBuffer requires offset AND size to be
    // multiples of 4. Both source and destination WGPUBuffers were created
    // with size rounded up to a multiple of 4 (see DawnBuffer::Initialize),
    // so padding the copy size up never overruns either allocation.
    u64 alignedSrcOffset = (srcOffset + 3ull) & ~3ull;
    u64 alignedDstOffset = (dstOffset + 3ull) & ~3ull;
    u64 alignedSize = (size + 3ull) & ~3ull;

    wgpuCommandEncoderCopyBufferToBuffer(wgpuEncoder_, wgpuSrc, alignedSrcOffset,
                                         wgpuDst, alignedDstOffset, alignedSize);
    UpdateStats(CommandType::CopyBuffer);
}

void DawnCommandBuffer::CopyBufferToTexture(ResourceHandle srcBuffer,
                                             ResourceHandle dstTexture,
                                             const BufferTextureCopyRegion* regions,
                                             u32 regionCount) {
    EnsureCommandEncoder();
    if (!wgpuEncoder_) return;

    // Dawn rejects encoder-level copies while a compute/render pass is open.
    EndCurrentEncoder();

    DawnBuffer* srcBuf = device_.GetBuffer(srcBuffer);
    DawnTexture* dstTex = device_.GetTexture(dstTexture);
    if (!srcBuf || !dstTex) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] CopyBufferToTexture: invalid handles" << std::endl;
        return;
    }

    WGPUBuffer wgpuSrc = srcBuf->GetNativeBuffer();
    WGPUTexture wgpuDst = dstTex->GetNativeTexture();
    if (!wgpuSrc || !wgpuDst) return;

    for (u32 i = 0; i < regionCount; ++i) {
        const auto& r = regions[i];

        if (!ForEachDawnTextureCopy(dstTex->GetTextureDesc(), r,
            [&](const WGPUTexelCopyBufferLayout& layout, WGPUOrigin3D origin, WGPUExtent3D size) {
                WGPUTexelCopyBufferInfo srcCopy{};
                srcCopy.layout = layout;
                srcCopy.buffer = wgpuSrc;
                WGPUTexelCopyTextureInfo dstCopy{};
                dstCopy.texture = wgpuDst;
                dstCopy.mipLevel = r.imageSubresource.mipLevel;
                dstCopy.origin = origin;
                dstCopy.aspect = WGPUTextureAspect_All;
                wgpuCommandEncoderCopyBufferToTexture(wgpuEncoder_, &srcCopy, &dstCopy, &size);
            })) return;
    }

    UpdateStats(CommandType::CopyBufferToTexture);
}

void DawnCommandBuffer::CopyTextureToBuffer(ResourceHandle srcTexture,
                                             ResourceHandle dstBuffer,
                                             const BufferTextureCopyRegion* regions,
                                             u32 regionCount) {
    EnsureCommandEncoder();
    if (!wgpuEncoder_) return;

    // Dawn rejects encoder-level copies while a compute/render pass is open.
    EndCurrentEncoder();

    DawnTexture* srcTex = device_.GetTexture(srcTexture);
    DawnBuffer* dstBuf = device_.GetBuffer(dstBuffer);
    if (!srcTex || !dstBuf) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] CopyTextureToBuffer: invalid handles" << std::endl;
        return;
    }

    WGPUTexture wgpuSrc = srcTex->GetNativeTexture();
    WGPUBuffer wgpuDst = dstBuf->GetNativeBuffer();
    if (!wgpuSrc || !wgpuDst) return;

    for (u32 i = 0; i < regionCount; ++i) {
        const auto& r = regions[i];

        if (!ForEachDawnTextureCopy(srcTex->GetTextureDesc(), r,
            [&](const WGPUTexelCopyBufferLayout& layout, WGPUOrigin3D origin, WGPUExtent3D size) {
                WGPUTexelCopyTextureInfo srcCopy{};
                srcCopy.texture = wgpuSrc;
                srcCopy.mipLevel = r.imageSubresource.mipLevel;
                srcCopy.origin = origin;
                srcCopy.aspect = WGPUTextureAspect_All;
                WGPUTexelCopyBufferInfo dstCopy{};
                dstCopy.layout = layout;
                dstCopy.buffer = wgpuDst;
                wgpuCommandEncoderCopyTextureToBuffer(wgpuEncoder_, &srcCopy, &dstCopy, &size);
            })) return;
    }

    UpdateStats(CommandType::CopyTextureToBuffer);
}

void DawnCommandBuffer::BlitTexture(ResourceHandle src, ResourceHandle dst,
                                     const TextureBlitRegion* regions,
                                     u32 regionCount, FilterMode filter) {
    // CopyTextureToTexture is a command-encoder-level operation — must close any
    // open compute/render pass before issuing the copy.
    EndCurrentEncoder();
    EnsureCommandEncoder();
    if (!wgpuEncoder_) return;

    DawnTexture* srcTex = device_.GetTexture(src);
    DawnTexture* dstTex = device_.GetTexture(dst);
    if (!srcTex || !dstTex) return;

    WGPUTexture wgpuSrc = srcTex->GetNativeTexture();
    WGPUTexture wgpuDst = dstTex->GetNativeTexture();
    if (!wgpuSrc || !wgpuDst) return;

    for (u32 i = 0; i < regionCount; ++i) {
        const auto& r = regions[i];

        // Compute src/dst region sizes
        s32 srcW = r.srcOffsets[1].x - r.srcOffsets[0].x;
        s32 srcH = r.srcOffsets[1].y - r.srcOffsets[0].y;
        s32 dstW = r.dstOffsets[1].x - r.dstOffsets[0].x;
        s32 dstH = r.dstOffsets[1].y - r.dstOffsets[0].y;

        // Scaled blits need a shader pass — only handle 1:1 copies here.
        if (srcW != dstW || srcH != dstH) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[DawnCommandBuffer] BlitTexture: scaled blits unsupported ("
                      << srcW << "x" << srcH << " → " << dstW << "x" << dstH
                      << "). Skipping." << std::endl;
            continue;
        }

        WGPUTexelCopyTextureInfo srcCopy{};
        srcCopy.texture = wgpuSrc;
        srcCopy.mipLevel = r.srcSubresource.mipLevel;
        // WebGPU encodes 2D-texture array layer as origin.z for copy ops.
        // Without this, every layer-0 source overwrites dst layer 0.
        srcCopy.origin = WGPUOrigin3D{
            static_cast<u32>(r.srcOffsets[0].x),
            static_cast<u32>(r.srcOffsets[0].y),
            r.srcSubresource.baseArrayLayer
        };
        srcCopy.aspect = WGPUTextureAspect_All;

        WGPUTexelCopyTextureInfo dstCopy{};
        dstCopy.texture = wgpuDst;
        dstCopy.mipLevel = r.dstSubresource.mipLevel;
        // Same fix on the dst side — baseArrayLayer goes into origin.z.
        dstCopy.origin = WGPUOrigin3D{
            static_cast<u32>(r.dstOffsets[0].x),
            static_cast<u32>(r.dstOffsets[0].y),
            r.dstSubresource.baseArrayLayer
        };
        dstCopy.aspect = WGPUTextureAspect_All;

        WGPUExtent3D copySize{};
        copySize.width = static_cast<u32>(srcW > 0 ? srcW : 0);
        copySize.height = static_cast<u32>(srcH > 0 ? srcH : 0);
        copySize.depthOrArrayLayers = 1;

        wgpuCommandEncoderCopyTextureToTexture(wgpuEncoder_, &srcCopy, &dstCopy, &copySize);
    }

    (void)filter; // Nearest/Linear distinction irrelevant for 1:1 copies
    UpdateStats(CommandType::BlitTexture);
}

// GenerateMipmaps is implemented in DawnDevice.cpp to access blit pipeline internals

// === Queries ===

void DawnCommandBuffer::WriteTimestamp(QueryPoolHandle queryPool, u32 queryIndex) {
    // Close any open pass — WriteTimestamp is an encoder-level command and
    // Dawn locks the encoder while a pass is open.
    EndCurrentEncoder();
    EnsureCommandEncoder();
    if (!wgpuEncoder_) return;

    // WebGPU timestamp queries require feature + allow_unsafe_apis toggle.
    // Skip silently if not available to avoid invalidating the command buffer.
    if (!wgpuDeviceHasFeature(device_.GetNativeDevice(), WGPUFeatureName_TimestampQuery)) {
        return;
    }

    DawnQueryPool* pool = device_.GetQueryPool(queryPool);
    if (!pool) return;

    WGPUQuerySet querySet = pool->GetNativeQuerySet();
    if (!querySet) return;

    wgpuCommandEncoderWriteTimestamp(wgpuEncoder_, querySet, queryIndex);
}

// === Helper Methods ===

void DawnCommandBuffer::EnsureCommandEncoder() {
    if (!wgpuEncoder_) {
        // Re-create encoder if needed (e.g. after submit/reset).
        // This is a safety net; normally Begin() creates the encoder.
        WGPUCommandEncoderDescriptor encoderDesc{};
        encoderDesc.nextInChain = nullptr;
        encoderDesc.label = ToWGPUStringView("DawnCommandEncoder (auto)");
        wgpuEncoder_ = wgpuDeviceCreateCommandEncoder(device_.GetNativeDevice(), &encoderDesc);
    }
}

void DawnCommandBuffer::EndCurrentEncoder() {
    if (currentEncoderType_ == EncoderType::Render && wgpuRenderPass_) {
        wgpuRenderPassEncoderEnd(wgpuRenderPass_);
        wgpuRenderPassEncoderRelease(wgpuRenderPass_);
        wgpuRenderPass_ = nullptr;
    } else if (currentEncoderType_ == EncoderType::Compute && wgpuComputePass_) {
        wgpuComputePassEncoderEnd(wgpuComputePass_);
        wgpuComputePassEncoderRelease(wgpuComputePass_);
        wgpuComputePass_ = nullptr;
    }
    currentEncoderType_ = EncoderType::None;
}

} // namespace prism::graphics::rhi

#endif // ENABLE_WEBGPU

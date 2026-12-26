/**
 * @file RenderSystem.cpp
 * @brief 渲染系统核心实现
 * @details 实现渲染循环、Command Buffer 录制和 Draw Call 提交
 * @author GameEngine VulkanCPP Team
 * @date 2026-01-12
 */

#include "RenderSystem.h"
#include "Graphics/RenderMesh.h"
#include "Graphics/RenderView.h"
#include "Graphics/RenderScene.h"
#include "Graphics/MaterialInstance.h"
#include "Graphics/Material.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include <iostream>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics {

RenderSystem::RenderSystem() = default;
RenderSystem::~RenderSystem() = default;

bool RenderSystem::Initialize(const RenderSystemInitInfo& info) {
    if (!info.device) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem::Initialize failed: Device is null." << std::endl;
        return false;
    }
    if (device_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem already owns a device";
        return false;
    }
    device_ = info.device;
    currentFrameIndex_ = currentImageIndex_ = 0;
    frameTiming_ = {};

    // Create SwapChain
    rhi::SwapChainDesc swapChainDesc;
    swapChainDesc.window = info.window;
    swapChainDesc.width = info.width;
    swapChainDesc.height = info.height;
    swapChainDesc.format = rhi::DataFormat::BGRA8_UNorm; // Or appropriate format
    swapChainDesc.bufferCount = 3;
    swapChainDesc.presentMode = rhi::PresentMode::FIFO;

    swapChain_ = device_->CreateSwapChain(swapChainDesc);
    if (!swapChain_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem::Initialize failed: Could not create swap chain." << std::endl;
        return false;
    }
    
    if (!swapChain_->Initialize()) {
         PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem::Initialize failed: Could not initialize swap chain." << std::endl;
         return false;
    }

    if (info.enableForwardRenderer) {
        // Update dimensions from initialized SwapChain (handles High DPI)
        const auto& scDesc = swapChain_->GetDesc();
        u32 width = scDesc.width;
        u32 height = scDesc.height;

        // Create Depth Stencil Texture
        rhi::TextureDesc depthDesc{};
        depthDesc.size.x = width;
        depthDesc.size.y = height;
        depthDesc.size.z = 1;
        depthDesc.format = rhi::DataFormat::D32_Float; // Assume D32 support for Metal
        depthDesc.type = rhi::TextureType::Texture2D;
        depthDesc.usage = rhi::TextureUsage::DepthStencil;
        depthDesc.memoryUsage = rhi::GPUMemoryUsage::Static;

        depthStencilTexture_ = device_->CreateTexture(depthDesc);
        if (depthStencilTexture_ == rhi::handles::INVALID_RESOURCE) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem::Initialize failed: Could not create depth stencil texture." << std::endl;
            return false;
        }
    }

    // Create Command Buffers for Multi-Buffering
    cmdBufferHandles_.resize(rhi::MAX_FRAMES_IN_FLIGHT, rhi::handles::INVALID_COMMAND_BUFFER);
    cmdBuffers_.resize(rhi::MAX_FRAMES_IN_FLIGHT, nullptr);
    frameFences_.resize(rhi::MAX_FRAMES_IN_FLIGHT, rhi::handles::INVALID_SYNC);
    imageSemaphores_.resize(rhi::MAX_FRAMES_IN_FLIGHT, rhi::handles::INVALID_SYNC);

    for (u32 i = 0; i < rhi::MAX_FRAMES_IN_FLIGHT; ++i) {
        cmdBufferHandles_[i] = device_->CreateCommandBuffer(rhi::CommandQueueType::Graphics);
        if (cmdBufferHandles_[i] == rhi::handles::INVALID_COMMAND_BUFFER) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem::Initialize failed: Could not create command buffer " << i << std::endl;
            return false;
        }
        cmdBuffers_[i] = rhi::GetCommandBuffer(cmdBufferHandles_[i]);
        if (!cmdBuffers_[i]) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem::Initialize failed: Could not retrieve command buffer pointer for " << i << std::endl;
            return false;
        }

        frameFences_[i] = device_->CreateSync();
        if (frameFences_[i] == rhi::handles::INVALID_SYNC) {
             PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem::Initialize failed: Could not create fence " << i << std::endl;
             return false;
        }
        // T4.6.5 part 30.5 (Bug A): per-frame acquire semaphore. Vulkan spec
        // requires at least one of (semaphore, fence) be non-NULL on
        // vkAcquireNextImageKHR. Passing the fence would work but lacks GPU-GPU
        // sync between acquire→draw — caller would have to CPU-wait before
        // recording. Semaphore lets the draw cmd buffer queue immediately,
        // GPU blocks on semaphore until acquire completes.
        imageSemaphores_[i] = device_->CreateSync();
        if (imageSemaphores_[i] == rhi::handles::INVALID_SYNC) {
             PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem::Initialize failed: Could not create image semaphore " << i << std::endl;
             return false;
        }
    }

    if (info.enableForwardRenderer) {
        if (!forwardRenderer_.Initialize(device_)) {
            forwardRenderer_.Shutdown();
            PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem::Initialize failed: ForwardRenderer initialization failed." << std::endl;
            return false;
        }
        forward_ready_ = true;
    }

    RHISystem::Initialize(info.entityManager, info.device);

    return true;
}

void RenderSystem::Shutdown() { (void)TryShutdown(); }

bool RenderSystem::TryShutdown() {
    // R10-B 幂等守卫：device_ 为空 = 从未初始化（Initialize 第一步即失败）
    // 或已完成过一次 Shutdown（末尾置空 device_）——两种状态都没有待清理
    // 资源，直接返回。二次 Shutdown 不再空跑 forwardRenderer_/容器循环；
    // 成功路径首次 Shutdown 的行为不变。
    if (!device_) {
        PRIMAL_LOG_STREAM(Info, "RHI")
            << "[RenderSystem] Shutdown skipped (no device — already shut down or never initialized)"
            << std::endl;
        return true;
    }
    PRIMAL_LOG_STREAM(Info, "RHI") << "[RenderSystem] Shutdown Start" << std::endl;

    // Keep the command's fence alive until the last use of its attachments.
    // A D3D12 ExecuteCommandLists can succeed even when Signal fails.
    bool needsIdle = false;
    const bool d3d12 = device_->GetPlatform() == rhi::RHIPlatform::D3D12;
    for (u32 i = 0; i < cmdBuffers_.size(); ++i) {
        const auto* cmd = cmdBuffers_[i];
        if (d3d12 &&
            ((!cmd && forward_ready_) || (cmd && cmd->GetState() == rhi::CommandBufferState::RecordingEnded)))
            needsIdle = true;
        if (cmd && cmd->GetState() == rhi::CommandBufferState::Submitted &&
            !device_->WaitForSync(frameFences_[i], 5000)) {
            if (d3d12) {
                // The queue's internal fence can succeed before the host fence fails.
                needsIdle = true;
                continue;
            }
            PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem shutdown waiting for frame slot " << i;
            return false;
        }
    }
    if (needsIdle && !device_->WaitIdleConfirmed()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem shutdown deferred until graphics completion";
        return false;
    }
    if (forward_ready_) {
        forwardRenderer_.Shutdown();
        forward_ready_ = false;
        PRIMAL_LOG_STREAM(Info, "RHI") << "[RenderSystem] ForwardRenderer Shutdown Done" << std::endl;
    }

    if (depthStencilTexture_ != rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Info, "RHI") << "[RenderSystem] Destroying DepthStencilTexture" << std::endl;
        device_->DestroyTexture(depthStencilTexture_);
        depthStencilTexture_ = rhi::handles::INVALID_RESOURCE;
    }

    if (swapChain_) {
        PRIMAL_LOG_STREAM(Info, "RHI") << "[RenderSystem] Destroying SwapChain" << std::endl;
        device_->DestroySwapChain(swapChain_);
        swapChain_ = nullptr;
    }
    
    PRIMAL_LOG_STREAM(Info, "RHI") << "[RenderSystem] Destroying CommandBuffers" << std::endl;
    // The device owns both the command registry entry and its allocator slot.
    for (auto handle : cmdBufferHandles_)
        if (handle != rhi::handles::INVALID_COMMAND_BUFFER) device_->DestroyCommandBuffer(handle);
    cmdBufferHandles_.clear();
    cmdBuffers_.clear();

    PRIMAL_LOG_STREAM(Info, "RHI") << "[RenderSystem] Destroying Fences" << std::endl;
    for (auto fence : frameFences_) {
        // R10-B：部分初始化路径（fence 创建循环中途失败）残留 INVALID_SYNC，
        // 与下方 imageSemaphores 循环同款守卫；成功路径句柄全有效，行为不变。
        if (fence != rhi::handles::INVALID_SYNC) device_->DestroySync(fence);
    }
    frameFences_.clear();

    for (auto sem : imageSemaphores_) {
        if (sem != rhi::handles::INVALID_SYNC) device_->DestroySync(sem);
    }
    imageSemaphores_.clear();

    currentFrameIndex_ = currentImageIndex_ = 0;
    acquiredForRetry_ = false;
    frameTiming_ = {};
    device_ = nullptr;
    PRIMAL_LOG_STREAM(Info, "RHI") << "[RenderSystem] Shutdown End" << std::endl;
    return true;
}

void RenderSystem::RegisterMaterialInstance(id::id_type id, std::shared_ptr<MaterialInstance> materialInstance) {
    if (materialInstance) {
        materialInstances_[id] = materialInstance;
    }
}

std::shared_ptr<MaterialInstance> RenderSystem::GetMaterialInstance(id::id_type id) const {
    auto it = materialInstances_.find(id);
    if (it != materialInstances_.end()) {
        return it->second;
    }
    return nullptr;
}

void RenderSystem::Wait(u32 frameIndex) {
    if (!device_ || frameFences_.empty()) return;
    
    u32 idx = frameIndex % rhi::MAX_FRAMES_IN_FLIGHT;
    rhi::SyncHandle fence = frameFences_[idx];
    if (fence != rhi::handles::INVALID_SYNC) {
        auto waitStart = std::chrono::high_resolution_clock::now();
        // T8.13 fix (Metal two-state GI flip): the old single 1s wait TIMED
        // OUT AND PROCEEDED whenever a frame took >1s GPU (High preset at
        // render_scale 2.0 on Debug) — the CPU then rewrote the triple-
        // buffered CBs/UBOs of a slot the GPU was still executing, and the
        // GI chain read transient garbage (SDF extents, light color, volume
        // params), flipping the whole frame between two illumination states.
        // Retry until signaled OR a 30s safety bound — a wedged Metal command
        // buffer must not wedge this process while it holds its full GPU
        // allocation pool (08-30/31 overnight system instability). High-preset
        // Debug frames take 1-2s GPU. A timeout leaves the slot unavailable.
        u32 waitRetries = 0;
        bool completed=true;
        while (!device_->WaitForSync(fence, 1000)) {
            ++waitRetries;
            if (waitRetries == 1 || waitRetries % 5 == 0) {
                PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem: frame fence not signaled after "
                          << waitRetries << "s (frame " << frameIndex
                          << ") — GPU-bound, still waiting" << std::endl;
            }
            if (waitRetries >= 30 || device_->IsDeviceRemoved()) {
                completed=false;
                PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem: skipping frame with unconfirmed fence for slot "
                          << idx << std::endl;
                break;
            }
        }
        if(completed)device_->FrameSlotCompletions().Publish(idx);
        auto waitEnd = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> waitTime = waitEnd - waitStart;
        if (waitTime.count() > 5.0) {
            PRIMAL_LOG_STREAM(Info, "RHI") << "[Performance] RenderSystem::Wait blocked: " << waitTime.count() << " ms (Frame " << frameIndex << ")" << std::endl;
        }
    }
}

void RenderSystem::Resize(u32 width, u32 height) {
    if (swapChain_) {
        const auto& current = swapChain_->GetDesc();
        // A no-op resize keeps the acquired image and its pending semaphore wait.
        if (acquiredForRetry_ && current.width == width && current.height == height) return;
        device_->WaitIdle();
        if (acquiredForRetry_) {
            // Resizing drops the held image. Its binary semaphore was never
            // consumed by Submit and cannot be passed to Acquire again.
            const auto replacement = device_->CreateSync();
            if (replacement == rhi::handles::INVALID_SYNC) return;
            device_->DestroySync(imageSemaphores_[currentFrameIndex_]);
            imageSemaphores_[currentFrameIndex_] = replacement;
            acquiredForRetry_ = false;
        }
        swapChain_->Resize(width, height);
        if (!forward_ready_) return;
        
        // Resize Depth Buffer
        if (depthStencilTexture_ != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyTexture(depthStencilTexture_);
        }
        
        rhi::TextureDesc depthDesc{};
        depthDesc.size.x = width;
        depthDesc.size.y = height;
        depthDesc.size.z = 1;
        depthDesc.format = rhi::DataFormat::D32_Float;
        depthDesc.type = rhi::TextureType::Texture2D;
        depthDesc.usage = rhi::TextureUsage::DepthStencil;
        depthDesc.memoryUsage = rhi::GPUMemoryUsage::Static;
        
        depthStencilTexture_ = device_->CreateTexture(depthDesc);
    }
}

bool RenderSystem::BeginFrame(rhi::ResourceHandle& outBackBuffer, rhi::SyncHandle& outSignalFence) {
    outBackBuffer = rhi::handles::INVALID_RESOURCE;
    outSignalFence = rhi::handles::INVALID_SYNC;
    if (!device_ || !swapChain_ || cmdBuffers_.empty() || !cmdBuffers_[currentFrameIndex_]) return false;
    static const bool timingEnabled = [] { const char* e=std::getenv("PRIMAL_FRAME_TIMING");return e && std::strcmp(e,"1")==0; }();
    frameTiming_ = {};
    frameTiming_.enabled = timingEnabled;

    // An unsuccessful wait must not rotate a staging pool, age the GC or
    // acquire a swapchain image. Reuse requires this attempt's publication.
    auto& completions = device_->FrameSlotCompletions();
    completions.Invalidate();
    const u64 priorSerial = completions.Serial(currentFrameIndex_);
    const auto waitStart = timingEnabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    Wait(currentFrameIndex_);
    const bool completed = completions.CanReuse(currentFrameIndex_, priorSerial);
    if (timingEnabled) {
        frameTiming_.fenceWaitMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-waitStart).count();
        frameTiming_.fenceCompleted = completed;
        frameTiming_.completionSerial = completions.Serial(currentFrameIndex_);
    }
    if (!completed) return false;

    // Acquire Next Image — T4.6.5 part 30.5 (Bug A): pass GPU-GPU acquire
    // semaphore. Vulkan spec requires semaphore OR fence be non-NULL.
    // Without this, validation fires VUID-vkAcquireNextImageKHR-semaphore-01780
    // every frame, and the swapchain image is never properly acquired (which
    // cascades into "image has not been acquired" errors on Submit/Present).
    const rhi::SyncHandle imageSem = imageSemaphores_[currentFrameIndex_];
    const auto acquireStart = timingEnabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool acquired = acquiredForRetry_ || swapChain_->AcquireNextImage(&currentImageIndex_, imageSem);
    if (timingEnabled) {
        frameTiming_.acquireMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-acquireStart).count();
        frameTiming_.acquireSucceeded = acquired;
    }
    if (!acquired) {
        completions.Invalidate();
        PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem: Failed to acquire next image." << std::endl;
        return false;
    }

    // Advance the device frame exactly once for an acquired frame. A failed
    // acquisition will retry this slot without consuming another ring page.
    if (!device_->TryBeginFrame()) {
        // A second pool may still be in flight even though this frame fence
        // completed. Keep the acquired image and its unconsumed semaphore.
        acquiredForRetry_ = true;
        completions.Invalidate();
        return false;
    }
    acquiredForRetry_ = false;
    outBackBuffer = swapChain_->GetBackBuffer(currentImageIndex_);
    outSignalFence = frameFences_[currentFrameIndex_];
    return true;
}

void RenderSystem::EndFrame() {
    if (swapChain_) {
        swapChain_->Present(rhi::handles::INVALID_SYNC);
        // Advance frame index
        currentFrameIndex_ = (currentFrameIndex_ + 1) % rhi::MAX_FRAMES_IN_FLIGHT;
    }
    // T4.6.5 part 35.6: drive GC update so deferred descriptor set destroys
    // actually fire. Otherwise pools exhaust within ~20 frames.
    device_->EndFrame();
}

void RenderSystem::EndFrame(rhi::SyncHandle renderDoneSemaphore) {
    if (swapChain_) {
        // T4.6.5 part 30.12 (X1 fix): Present waits on the render-done semaphore
        // signaled by Submit. The prior Present(INVALID_SYNC) skipped GPU-GPU
        // sync, so the next AcquireNextImage could fire while the previous
        // frame's draws were still pending (validation VUID-vkQueuePresentKHR
        // semaphores chain broken).
        swapChain_->Present(renderDoneSemaphore);
        currentFrameIndex_ = (currentFrameIndex_ + 1) % rhi::MAX_FRAMES_IN_FLIGHT;
    }
    // T4.6.5 part 35.6: drive GC update so deferred descriptor set destroys
    // actually fire. Otherwise pools exhaust within ~20 frames.
    device_->EndFrame();
}

rhi::TextureDesc RenderSystem::GetBackBufferDesc() const {
    rhi::TextureDesc desc{};
    if (swapChain_) {
        const auto& scDesc = swapChain_->GetDesc();
        desc.size.x = scDesc.width;
        desc.size.y = scDesc.height;
        desc.size.z = 1;
        desc.format = scDesc.format;
        desc.type = rhi::TextureType::Texture2D;
        desc.usage = rhi::TextureUsage::RenderTarget;
        desc.arraySize = 1;
        desc.mipLevels = 1;
    }
    return desc;
}

void RenderSystem::Render(RenderScene& scene, RenderView& view) {
    if (!forward_ready_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem::Render requires the built-in forward renderer";
        return;
    }
    // Note: frameIndex argument is now effectively ignored for sync purposes 
    // as RenderSystem manages it internally via BeginFrame/EndFrame, 
    // but we can still use it for passed-in state if needed.
    // Ideally, we should deprecate the frameIndex argument or verify it matches.
    
    static u64 frameCount = 0;
    auto renderStart = std::chrono::high_resolution_clock::now();

    rhi::ResourceHandle backBuffer;
    rhi::SyncHandle signalFence;
    if (!BeginFrame(backBuffer, signalFence)) {
        return;
    }
    ++frameCount;

    rhi::RHICommandBuffer* cmdBuffer = cmdBuffers_[currentFrameIndex_];
    rhi::CommandBufferHandle cmdBufferHandle = cmdBufferHandles_[currentFrameIndex_];
    // The image has been acquired. Neither a fresh acquire on its semaphore
    // nor a wait on a potentially reset, unsignaled fence is safe. Retain the
    // owning handle for Shutdown and stop this swapchain until reinitialized.
    auto abandonFrame = [&](const char* operation) {
        cmdBuffers_[currentFrameIndex_] = nullptr;
        device_->FrameSlotCompletions().Invalidate();
        device_->EndFrame();
        PRIMAL_LOG_STREAM(Error, "RHI") << "RenderSystem " << operation << " failed, recreate frame host";
    };

    // 0. Update GC
    auto gcStart = std::chrono::high_resolution_clock::now();
    {
        auto& gc = device_->GetGarbageCollector();
        gc.SetCurrentFrame(frameCount);
        
        if (frameCount >= rhi::MAX_FRAMES_IN_FLIGHT) {
            gc.Update(frameCount - rhi::MAX_FRAMES_IN_FLIGHT, 2.0);
        }
    }
    auto gcEnd = std::chrono::high_resolution_clock::now();

    // 2. Update View & 3. Cull
    auto cullStart = std::chrono::high_resolution_clock::now();
    view.UpdateFrustum();
    view.Cull(scene);
    auto cullEnd = std::chrono::high_resolution_clock::now();

    // 4. Command Buffer Recording
    auto recordStart = std::chrono::high_resolution_clock::now();
    
    if (!cmdBuffer->Reset()) return abandonFrame("Reset");
    if (!cmdBuffer->Begin()) return abandonFrame("Begin");

    // Forward Rendering
    const auto& swapDesc = swapChain_->GetDesc();
    forwardRenderer_.Render(cmdBuffer, scene, view, backBuffer, rhi::handles::INVALID_RESOURCE, depthStencilTexture_, materialInstances_, currentFrameIndex_, swapDesc.width, swapDesc.height);
    if (!cmdBuffer->End()) return abandonFrame("End");
    auto recordEnd = std::chrono::high_resolution_clock::now();
    
    // Submit
    rhi::QueueSubmitInfo submitInfo{};
    submitInfo.cmdBuffer = cmdBufferHandle;
    submitInfo.waitSemaphore = GetCurrentImageAvailableSemaphore();
    submitInfo.signalFence = signalFence;
    auto submitStart = std::chrono::high_resolution_clock::now();
    if (!device_->Submit(submitInfo)) return abandonFrame("Submit");
    auto submitEnd = std::chrono::high_resolution_clock::now();
    
    // 5. Present
    auto presentStart = std::chrono::high_resolution_clock::now();
    EndFrame();
    auto presentEnd = std::chrono::high_resolution_clock::now();

    auto renderEnd = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> renderTime = renderEnd - renderStart;
}

void RenderSystem::Update(float deltaTime) {
    // 可以在这里更新 RHI 实体状态，例如动画、物理模拟同步等
}

void RenderSystem::Render(rhi::RHICommandBuffer* cmdBuffer) {
    if (!entityManager || !cmdBuffer) return;

    // 检查是否有有效的 RenderPass，这对于获取 Pipeline 是必须的
    if (currentRenderPass_ == rhi::handles::INVALID_RESOURCE) {
        // 在开发阶段，可能有些测试没有设置 RenderPass，这里暂时允许继续，
        // 但实际渲染时 Material::GetPipeline 可能会失败或使用缓存
        // std::cerr << "RenderSystem::Render Warning: No current render pass set." << std::endl;
    }

    // 获取所有活动实体
    u32 maxEntities = entityManager->GetMaxEntityIndex();
    
    struct DrawCall {
        rhi::RHIEntityID entity;
        u32 layer;
        u32 priority;
        rhi::MaterialComponent* material;
        rhi::GPUBufferComponent* buffer;
        rhi::RenderLayerComponent* renderLayer;
        rhi::RHITransformComponent* transform;
    };

    // 使用 vector 存储 DrawCall，避免频繁分配
    // 可以考虑将其作为成员变量以重用内存
    static utl::vector<DrawCall> drawCalls;
    drawCalls.clear();
    drawCalls.reserve(maxEntities);

    // 1. 遍历实体，收集 DrawCall
    for (u32 i = 0; i < maxEntities; ++i) {
        // 检查实体是否存在且具有必要组件
        if (!entityManager->IsAlive(i)) continue;

        auto* renderLayer = entityManager->GetComponent<rhi::RenderLayerComponent>(i);
        if (!renderLayer) continue;

        auto* material = entityManager->GetComponent<rhi::MaterialComponent>(i);
        if (!material || !material->materialInstance) continue;

        auto* buffer = entityManager->GetComponent<rhi::GPUBufferComponent>(i);
        if (!buffer || buffer->vertexBuffer == rhi::handles::INVALID_RESOURCE) continue;

        auto* transform = entityManager->GetComponent<rhi::RHITransformComponent>(i);
        // Transform is optional but highly recommended. If missing, use Identity?
        // For now, let's require it or just pass nullptr and handle later.
        
        // TODO: 可见性剔除 (Culling)
        // 需要传入 RenderView 或 ViewFrustum
        // 目前简单的根据 layerMask 进行过滤 (假设 viewMask 全 1)
        // if ((renderLayer->layerMask & viewMask) == 0) continue;

        drawCalls.push_back({
            i, 
            renderLayer->layerMask, 
            static_cast<u32>(renderLayer->priority), 
            material, 
            buffer, 
            renderLayer,
            transform
        });
    }

    if (drawCalls.empty()) return;

    // 2. 排序 (Layer -> Priority -> Material -> Mesh)
    std::sort(drawCalls.begin(), drawCalls.end(), [](const DrawCall& a, const DrawCall& b) {
        if (a.layer != b.layer) return a.layer < b.layer;
        if (a.priority != b.priority) return a.priority < b.priority;
        // 简单按材质指针排序以减少状态切换
        if (a.material->materialInstance.get() != b.material->materialInstance.get()) 
            return a.material->materialInstance.get() < b.material->materialInstance.get();
        return a.entity < b.entity;
    });

    // 3. 执行绘制
    prism::graphics::MaterialInstance* currentMaterialInst = nullptr;
    prism::graphics::Material* currentMaterial = nullptr;
    rhi::PipelineHandle currentPipeline = rhi::handles::INVALID_PIPELINE;

    for (const auto& dc : drawCalls) {
        auto* matInst = dc.material->materialInstance.get();
        auto* mat = matInst->GetMaterial();

        if (!mat) continue;

        // 绑定材质（Pipeline 和 DescriptorSet）
        if (matInst != currentMaterialInst) {
            currentMaterialInst = matInst;
            
            // 绑定 Pipeline
            if (mat != currentMaterial) {
                currentMaterial = mat;
                
                // 获取 Pipeline
                // 需要 RenderPassHandle，如果 currentRenderPass_ 无效，这里可能无法创建正确的 Pipeline
                // PipelineFlags 暂时设为 None，后续应根据 RenderLayer 或 Pass 类型设置 (如 Shadow, DepthOnly)
                currentPipeline = mat->GetPipeline(device_, currentRenderPass_, 0, PipelineFlags::None);
                
                if (currentPipeline != rhi::handles::INVALID_PIPELINE) {
                    cmdBuffer->BindGraphicsPipeline(currentPipeline);
                }
            }

            // 绑定 DescriptorSet
            // Material 对应的 Set 索引通常是 2 (0: Global, 1: Pass, 2: Material, 3: Object)
            // 需要从 Material 获取 PipelineLayout
            rhi::PipelineLayoutHandle pipelineLayout = mat->GetPipelineLayout();
            rhi::DescriptorSetHandle set = matInst->GetDescriptorSet();
            
            if (pipelineLayout != rhi::handles::INVALID_RESOURCE && set != rhi::handles::INVALID_RESOURCE) {
                // 绑定 Set 2
                rhi::DescriptorSetHandle sets[] = { set };
                cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Graphics, pipelineLayout, 2, 1, sets, 0, nullptr);
            }
        }

        // 绑定顶点缓冲
        rhi::ResourceHandle vbs[] = { dc.buffer->vertexBuffer };
        u64 offsets[] = { dc.buffer->offset };
        // 假设 Binding 0 是 Vertex Buffer
        cmdBuffer->BindVertexBuffers(0, 1, vbs, offsets);

        // 绑定索引缓冲并绘制
        if (dc.buffer->indexBuffer != rhi::handles::INVALID_RESOURCE) {
            cmdBuffer->BindIndexBuffer(dc.buffer->indexBuffer, dc.buffer->indexType, dc.buffer->indexOffset);
            cmdBuffer->DrawIndexed(dc.buffer->indexCount, 0, 0, 1, 0);
        } else {
            cmdBuffer->Draw(dc.buffer->vertexCount, 0, 1, 0);
        }
    }
}

} // namespace prism::graphics

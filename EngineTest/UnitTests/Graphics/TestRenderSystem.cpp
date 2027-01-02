#include "TestFramework.h"
#include <array>
#include <memory>
#include <unordered_set>
#include "MockBufferStorage.h"
#include "../../Utils/TestEnv.h"
#include "Graphics/RHI/Systems/RenderSystem.h" // Updated include path
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RenderProxy.h"
#include "Graphics/RenderScene.h"
#include "Graphics/RenderView.h"
#include "Graphics/RHI/Core/RHIGeometry.h"
#include "Graphics/RHI/Core/RHISwapChain.h"
#include "Graphics/RHI/Core/FenceWait.h"
#include "Graphics/RenderMesh.h"
#include "Common/Id.h"
// stale-test port: the render loop resolves proxies through the ECS transform
// registry (SceneExtractionSystem::QueryDirtyTransforms →
// transform::get_updated_components_flags), so proxies must carry a real
// entity id — fabricated ids fail the entity.is_valid() assert.
#include "Components/Entity.h"
#include "Components/Transform.h"

using namespace prism::graphics;
using namespace prism::graphics::rhi;

class MockRHISwapChain : public RHISwapChain {
public:
    MockRHISwapChain(RHIDeviceBase& device, const SwapChainDesc& desc)
        : RHISwapChain(device, desc) {}

    bool Initialize() override { return true; }
    void Destroy() override {}
    bool AcquireNextImage(uint32_t* imageIndex, SyncHandle semaphore, SyncHandle) override {
        lastAcquire = semaphore;
        ++acquireCalls;
        if (!acquireSucceeds) return false;
        *imageIndex = 0;
        return true;
    }
    void Present(SyncHandle semaphore) override {
        ++presentCalls;
        lastPresent = semaphore;
        presentCalled = true;
    }
    uint32_t GetCurrentBackBufferIndex() const override { return 0; }
    ResourceHandle GetBackBuffer(uint32_t) const override { return (ResourceHandle)999; }
    
    // Implement RHIResource pure virtuals
    void* mapImpl(uint64_t, uint64_t) override { return nullptr; }
    void unmapImpl() override {}
    bool updateDataImpl(const void*, uint64_t, uint64_t) override { return true; }
    
    bool presentCalled = false;
    bool acquireSucceeds = true;
    u32 acquireCalls{}, presentCalls{};
    SyncHandle lastAcquire{handles::INVALID_SYNC}, lastPresent{handles::INVALID_SYNC};
};

using namespace prism::graphics::rhi;

// Mock CommandBuffer
class MockCommandBuffer : public RHICommandBuffer {
public:
    MockCommandBuffer(RHIDeviceBase& device) 
        : RHICommandBuffer(device, CommandQueueType::Graphics) {
        // Assign a mock handle
        handle_ = (CommandBufferHandle)12345; 
    }
    
    bool Initialize() override { return true; }
    void Destroy() override {} // No-op for mock
    
    bool resetCalled = false;
    bool beginCalled = false;
    bool endCalled = false;
    bool submitCalled = false;
    bool endSucceeds = true;
    bool submitSucceeds = true;

    // Implement pure virtuals
    bool resetImpl() override { resetCalled = true; return true; }
    bool beginImpl() override { beginCalled = true; return true; }
    bool endImpl() override { endCalled = true; return endSucceeds; }
    bool submitImpl(uint32_t) override { submitCalled = true; return submitSucceeds; }
    bool waitForCompletionImpl() override { return true; }
    
    void BeginRenderPass(const RenderPassDesc&) override { beginRenderPassCount++; }
    void BeginRenderPass(RenderPassHandle) override { beginRenderPassCount++; }
    void EndRenderPass() override { endRenderPassCount++; }
    void SetViewport(const ViewportDesc&) override {}
    void SetScissor(const Rect&) override {}
    void BindGraphicsPipeline(PipelineHandle) override {}
    void BindVertexBuffers(uint32_t, uint32_t, const ResourceHandle*, const uint64_t*) override {}
    void BindIndexBuffer(ResourceHandle, DataFormat, uint64_t) override {}
    void BindDescriptorSets(PipelineBindPoint, PipelineLayoutHandle, uint32_t, uint32_t, const DescriptorSetHandle*, uint32_t, const uint32_t*) override {}
    void Draw(uint32_t vertexCount, uint32_t startVertex, uint32_t instanceCount, uint32_t startInstance) override {
        drawCalled = true;
        drawCallCount++;
        lastDrawVertexCount = vertexCount;
    }
    void DrawIndexed(uint32_t indexCount, uint32_t startIndex, uint32_t baseVertex, uint32_t instanceCount, uint32_t startInstance) override {
        drawIndexedCalled = true;
        lastDrawIndexCount = indexCount;
    }
    void DrawIndirect(ResourceHandle, uint64_t, uint32_t) override {}
    void BindComputePipeline(PipelineHandle) override {}

    void WriteTimestamp(QueryPoolHandle queryPool, uint32_t queryIndex) override {}

    // stale-test port: pure virtuals added to RHICommandBuffer after the Dawn era
    void PushConstants(PipelineLayoutHandle, ShaderStage, uint32_t, uint32_t, const void*) override {}
    void SetComputeBytes(uint32_t, const void*, uint32_t) override {}
    void MemoryBarrier(PipelineStage, PipelineStage, AccessFlag, AccessFlag) override {}

    // Tracking flags
    bool drawCalled = false;
    uint32_t drawCallCount = 0;
    uint32_t lastDrawVertexCount = 0;
    bool drawIndexedCalled = false;
    uint32_t lastDrawIndexCount = 0;

    uint32_t beginRenderPassCount = 0;
    uint32_t endRenderPassCount = 0;

    void Dispatch(uint32_t, uint32_t, uint32_t) override {}
    void DispatchIndirect(ResourceHandle, uint64_t) override {}
    void CopyBuffer(ResourceHandle, ResourceHandle, uint64_t, uint64_t, uint64_t) override {}
    void CopyBufferToTexture(ResourceHandle, ResourceHandle, const BufferTextureCopyRegion*, uint32_t) override {}
    void CopyTextureToBuffer(ResourceHandle, ResourceHandle, const BufferTextureCopyRegion*, uint32_t) override {}
    void BlitTexture(ResourceHandle, ResourceHandle, const TextureBlitRegion*, uint32_t, FilterMode) override {}
    void GenerateMipmaps(ResourceHandle) override {}
    void InsertBarrier(const ResourceBarrier*, uint32_t) override {}
};

// Mock RHIDevice implementation
class MockRHIDevice : public RHIDevice<MockRHIDevice> {
public:
    MockCommandBuffer* mockCmdBuffer{nullptr};
    u32 waitsToFail{}, waitCalls{}, beginCalls{}, endCalls{};
    bool poolsReady = true;
    bool TryBeginFrame() override { return poolsReady && RHIDeviceBase::TryBeginFrame(); }
    u64 FrameCount() const { return frameCount_; }

    MockRHIDevice() : RHIDevice(DeviceDesc()) {
        isValid_ = true; // Force valid for mock
    }

    virtual ~MockRHIDevice() {
        if (mockCmdBuffer) {
            // Unregister before delete to avoid stale pointer in global map
            // Assuming UnregisterCommandBuffer exists or we just rely on RHICommandBuffer destructor
            // RHICommandBuffer destructor doesn't unregister automatically?
            // Let's manually unregister if possible, or just rely on RHICommand system cleanup if any
            // RHICommand.h: UnregisterCommandBuffer(CommandBufferHandle handle);
            if (mockCmdBuffer->GetHandle() != handles::INVALID_COMMAND_BUFFER) {
                UnregisterCommandBuffer(mockCmdBuffer->GetHandle());
            }
            delete mockCmdBuffer;
        }
    }
    
    // Implement required methods for RHIDevice<Derived>
    bool initializeImpl() { return true; }
    void shutdownImpl() {}
    double getTimestampPeriodImpl() const { return 1.0; }
    void waitIdleImpl() const {}
    void beginFrameImpl() { ++beginCalls; }
    void endFrameImpl() { ++endCalls; }
    void presentImpl() {}
    void queryDeviceInfo(DeviceInfo&) {}
    
    bool submitImpl(const QueueSubmitInfo& info) {
        if (mockCmdBuffer && mockCmdBuffer->GetHandle() == info.cmdBuffer) {
            return mockCmdBuffer->Submit();
        }
        return false;
    }
    SyncHandle createSyncImpl() { return (SyncHandle)54321; }
    bool waitForSyncImpl(SyncHandle, u32) {
        ++waitCalls;
        if (!waitsToFail) return true;
        --waitsToFail;
        return false;
    }
    void destroySyncImpl(SyncHandle) {}
    
    QueryPoolHandle createQueryPoolImpl(const QueryPoolDesc&) { return handles::INVALID_QUERY_POOL; }
    void destroyQueryPoolImpl(QueryPoolHandle) {}
    bool getQueryPoolResultsImpl(QueryPoolHandle handle, uint32_t firstQuery, uint32_t queryCount, void* data, size_t stride) { return false; }
    SamplerHandle createSamplerImpl(const SamplerDesc&) { return (SamplerHandle)7001; }
    void destroySamplerImpl(SamplerHandle) {}
    DescriptorSetLayoutHandle createDescriptorSetLayoutImpl(const DescriptorSetLayoutDesc&) { return (DescriptorSetLayoutHandle)4001; }
    void destroyDescriptorSetLayoutImpl(DescriptorSetLayoutHandle) {}
    PipelineLayoutHandle createPipelineLayoutImpl(const PipelineLayoutDesc&) { return (PipelineLayoutHandle)8001; }
    void destroyPipelineLayoutImpl(PipelineLayoutHandle) {}
    DescriptorSetHandle createDescriptorSetImpl(const DescriptorSetDesc&) { return (DescriptorSetHandle)6001; }
    void destroyDescriptorSetImpl(DescriptorSetHandle) {}
    void updateDescriptorSetsImpl(uint32_t, const WriteDescriptorSet*) {}
    Engine::Test::MockBufferStorage buffers;
    ResourceHandle createBufferImpl(const BufferDesc& desc) { return buffers.Create(desc.size); }
    void destroyBufferImpl(ResourceHandle handle) { buffers.Destroy(handle); }
    void* mapBufferImpl(ResourceHandle handle, u64 offset, u64 size) {
        return buffers.Map(handle, offset, size);
    }
    bool UpdateBufferData(ResourceHandle handle, const void* data, u64 size, u64 offset) override {
        return buffers.Update(handle, data, size, offset);
    }
    void unmapBufferImpl(ResourceHandle) {}

    ResourceHandle createTextureImpl(const TextureDesc&) { return (ResourceHandle)2002; }
    ShaderHandle createShaderImpl(const void*, size_t, ShaderStage, const char*) { return (ShaderHandle)3001; }
    PipelineHandle createGraphicsPipelineImpl(const GraphicsPipelineDesc&) { return (PipelineHandle)666; }
    PipelineHandle createComputePipelineImpl(const ComputePipelineDesc&) { return (PipelineHandle)5001; }
    RenderPassHandle createRenderPassImpl(const RenderPassDesc&) { return handles::INVALID_RESOURCE; }
    void destroyRenderPassImpl(RenderPassHandle) {}
    
    MockRHISwapChain* mockSwapChain = nullptr;

    RHISwapChain* createSwapChainImpl(const SwapChainDesc& desc) {
        mockSwapChain = new MockRHISwapChain(*this, desc);
        return mockSwapChain;
    }
    
    void destroySwapChainImpl(RHISwapChain* swapChain) {
        if (swapChain == mockSwapChain) {
            delete mockSwapChain;
            mockSwapChain = nullptr;
        } else {
            delete swapChain;
        }
    }

    CommandBufferHandle createCommandBufferImpl(CommandQueueType) {
        if (!mockCmdBuffer) {
            mockCmdBuffer = new MockCommandBuffer(*this);
            RegisterCommandBuffer(mockCmdBuffer);
        }
        return mockCmdBuffer->GetHandle();
    }

    void destroyCommandBufferImpl(CommandBufferHandle handle) {
        if (mockCmdBuffer && mockCmdBuffer->GetHandle() == handle) {
            if (handle != handles::INVALID_COMMAND_BUFFER) {
                UnregisterCommandBuffer(handle);
            }
            delete mockCmdBuffer;
            mockCmdBuffer = nullptr;
        }
    }
    
    // void destroyBufferImpl(ResourceHandle) {} // Removed as it is now implemented above
    void destroyTextureImpl(ResourceHandle) {}
    void destroyShaderImpl(ShaderHandle) {}
    void destroyPipelineImpl(PipelineHandle) {}

    // stale-test port: Impl hooks added to the RHIDevice CRTP base after the Dawn era
    ResourceHandle createTextureViewImpl(const TextureViewDesc&) { return handles::INVALID_RESOURCE; }
    void setBufferDirtySizeImpl(ResourceHandle, u64) {}
    u32 getCurrentFrameIndexImpl() const { return 0; }
    
    // void* mapBufferImpl(ResourceHandle, u64, u64) { return nullptr; } // Removed as it is now implemented above
    // void unmapBufferImpl(ResourceHandle) {} // Removed as it is now implemented above

    // Base class overrides if any needed
};

using TestResult = Engine::Test::TestResult;

TestResult TestForwardPerObjectDescriptors() {
    // Stop after the real renderer has written each frame's set. This CPU
    // fixture does not need the later backend-specific blur or SSR binaries.
    struct SetsWritten {};
    struct Probe final : MockRHIDevice {
        explicit Probe(RHIPlatform api) : platform(api) {}
        RHIPlatform GetPlatform() const override { return platform; }

        RHIPlatform platform;
        DescriptorSetLayoutBinding declared{};
        DescriptorSetLayoutHandle layout{handles::INVALID_DESCRIPTOR_SET_LAYOUT};
        u32 layouts{}, sets{}, writes{};
        bool matched{true};

        DescriptorSetLayoutHandle CreateDescriptorSetLayout(const DescriptorSetLayoutDesc& desc) override {
            if (desc.bindingCount != 1 || desc.bindings[0].descriptorType != DescriptorType::UniformBufferDynamic)
                return MockRHIDevice::CreateDescriptorSetLayout(desc);
            ++layouts;
            declared = desc.bindings[0];
            layout = 4002; // distinct from the base mock's global layout
            return layout;
        }
        DescriptorSetHandle CreateDescriptorSet(const DescriptorSetDesc& desc) override {
            if (desc.layout != layout) return MockRHIDevice::CreateDescriptorSet(desc);
            return 6100 + sets++;
        }
        void UpdateDescriptorSets(u32 count, const WriteDescriptorSet* items) override {
            for (u32 i = 0; i < count; ++i) {
                const auto& write = items[i];
                if (write.descriptorType != DescriptorType::UniformBufferDynamic) continue;
                matched &= write.dstSet == 6100 + writes && write.dstBinding == declared.binding &&
                           write.descriptorCount == 1 && write.dstArrayElement == 0 && write.bufferInfo &&
                           write.bufferInfo->buffer != handles::INVALID_RESOURCE && write.bufferInfo->offset == 0 &&
                           write.bufferInfo->range == sizeof(rhi::PerObjectData);
                if (++writes == rhi::MAX_FRAMES_IN_FLIGHT) throw SetsWritten{};
            }
        }
    };

    for (const auto platform : {RHIPlatform::D3D12, RHIPlatform::Metal, RHIPlatform::Vulkan, RHIPlatform::Dawn}) {
        Probe probe(platform);
        ForwardRenderer renderer;
        try {
            renderer.Initialize(&probe);
        } catch (const SetsWritten&) {}
        const bool rendererLayout = renderer.GetPerObjectDescriptorSetLayout() == probe.layout;
        renderer.Shutdown();
        TEST_ASSERT(rendererLayout && probe.layouts == 1 && probe.declared.descriptorCount == 1 &&
                    probe.declared.stageFlags == ShaderStage::Vertex &&
                    probe.declared.binding == (platform == RHIPlatform::Metal ? 10u : 0u),
                    "Set 1 must match the backend's per-object vertex uniform");
        TEST_ASSERT(probe.matched && probe.sets == rhi::MAX_FRAMES_IN_FLIGHT && probe.writes == probe.sets,
                    "Every per-object descriptor write must resolve to its declared set and binding");
    }
    return TestResult::Passed;
}

TestResult TestFenceTargetConfirmation() {
    u32 waits = 0;
    auto check = [&](u64 before, u64 after, bool eventSignaled, u64 target = 5) {
        return WaitForFenceTarget(target, [&] { return before; }, [&] {
            ++waits;
            before = after;
            return eventSignaled;
        });
    };
    TEST_ASSERT(check(0, 0, false, 0) && check(6, 0, false), "initial and already completed fences");
    TEST_ASSERT(!check(UINT64_MAX, 5, true) && !check(0, UINT64_MAX, true, UINT64_MAX) && !waits,
                "removed device and invalid target must fail before waiting");
    TEST_ASSERT(!check(2, 3, true), "late signal from an earlier target");
    TEST_ASSERT(!check(2, 5, false), "timeout does not prove completion");
    TEST_ASSERT(!check(2, UINT64_MAX, true), "device removal while waiting");
    TEST_ASSERT(check(2, 5, true) && waits == 4, "one bounded wait and target recheck");
    return TestResult::Passed;
}

TestResult TestFrameHostWithoutForwardRenderer() {
    // Give each slot distinct handles. The general render fixture intentionally
    // reuses a single mock command, which cannot detect wrong-slot submissions.
    struct Command final : MockCommandBuffer {
        Command(RHIDeviceBase& device, CommandBufferHandle h) : MockCommandBuffer(device) {
            handle_ = h;
            RegisterCommandBuffer(this);
        }
        ~Command() override { Destroy(); }
        void Destroy() override {
            if (handle_ != handles::INVALID_COMMAND_BUFFER) UnregisterCommandBuffer(handle_);
            handle_ = handles::INVALID_COMMAND_BUFFER;
        }
    };
    struct Probe final : MockRHIDevice {
        std::array<std::unique_ptr<Command>, MAX_FRAMES_IN_FLIGHT> commands;
        std::unordered_set<SyncHandle> live;
        u32 commandsCreated{}, commandsReleased{};
        u32 syncAttempts{}, failAt{}, submissions{}, textures{}, depth{}, shadows{}, buffersCreated{}, layouts{};
        SyncHandle waited{handles::INVALID_SYNC};
        bool badRelease{}, tempShadowLive{}, rejectShadowCube{};
        enum : ResourceHandle { TempShadow = 9001 };

        CommandBufferHandle CreateCommandBuffer(CommandQueueType queue) override {
            if (queue != CommandQueueType::Graphics) return handles::INVALID_COMMAND_BUFFER;
            for (u32 i = 0; i < commands.size(); ++i) {
                auto& cmd = commands[i];
                if (!cmd || cmd->GetHandle() == handles::INVALID_COMMAND_BUFFER) {
                    cmd = std::make_unique<Command>(*this, 70000 + i);
                    ++commandsCreated;
                    return cmd->GetHandle();
                }
            }
            return handles::INVALID_COMMAND_BUFFER;
        }
        void DestroyCommandBuffer(CommandBufferHandle h) override {
            ++commandsReleased;
            if (auto* command = rhi::GetCommandBuffer(h)) command->Destroy();
            else badRelease = true;
        }
        SyncHandle CreateSync() override {
            if (++syncAttempts == failAt) return handles::INVALID_SYNC;
            const auto h = SyncHandle{80000} + syncAttempts;
            live.insert(h);
            return h;
        }
        void DestroySync(SyncHandle h) override { if (!live.erase(h)) badRelease = true; }
        bool WaitForSync(SyncHandle h, u32 timeout) override {
            waited = h;
            return live.count(h) && MockRHIDevice::WaitForSync(h, timeout);
        }
        bool Submit(const QueueSubmitInfo& info) override {
            ++submissions;
            auto* cmd = rhi::GetCommandBuffer(info.cmdBuffer);
            return cmd && waited == info.signalFence && live.count(info.signalFence) &&
                   info.waitSemaphore == mockSwapChain->lastAcquire && cmd->Submit();
        }
        ResourceHandle CreateTexture(const TextureDesc& desc) override {
            ++textures;
            if (desc.format == DataFormat::D32_Float && desc.size.x == 800 && desc.size.y == 600) ++depth;
            if (desc.name == "ShadowDepthBuffer") ++shadows;
            if (desc.name == "ShadowMapTempArray") {
                badRelease |= tempShadowLive;
                tempShadowLive = true;
                return TempShadow;
            }
            if (rejectShadowCube && desc.name == "ShadowCubeMapArray") return handles::INVALID_RESOURCE;
            return MockRHIDevice::CreateTexture(desc);
        }
        void DestroyTexture(ResourceHandle h) override {
            if (h == TempShadow) {
                badRelease |= !tempShadowLive;
                tempShadowLive = false;
            }
            MockRHIDevice::DestroyTexture(h);
        }
        ResourceHandle CreateBuffer(const BufferDesc& desc) override {
            ++buffersCreated;
            return MockRHIDevice::CreateBuffer(desc);
        }
        DescriptorSetLayoutHandle CreateDescriptorSetLayout(const DescriptorSetLayoutDesc& desc) override {
            ++layouts;
            return MockRHIDevice::CreateDescriptorSetLayout(desc);
        }
        bool Drained() const {
            for (const auto& cmd : commands)
                if (cmd && cmd->GetHandle() != handles::INVALID_COMMAND_BUFFER) return false;
            return commandsReleased == commandsCreated && !badRelease && !mockSwapChain && live.empty() && !tempShadowLive;
        }
    } device;
    RenderSystem system;
    RenderSystemInitInfo defaults{};
    defaults.device = &device;
    defaults.window = (primal::platform::window_handle)1;
    defaults.width = 800;
    defaults.height = 600;
    TEST_ASSERT(defaults.enableForwardRenderer && !system.HasForwardRenderer(), "Forward defaults and cold ownership");
    auto info = defaults;
    info.enableForwardRenderer = false;
    device.failAt = 4; // second slot's acquire semaphore
    TEST_ASSERT(!system.Initialize(info) && !system.HasForwardRenderer(), "Reject partial frame host");
    system.Shutdown();
    TEST_ASSERT(device.Drained() && device.syncAttempts == 4, "Partial host released all successfully created handles");

    device.failAt = 0;
    TEST_ASSERT(system.Initialize(info) && !system.HasForwardRenderer() && device.mockSwapChain &&
                device.live.size() == 2 * MAX_FRAMES_IN_FLIGHT, "Frame host needs a fence and acquire semaphore per slot");
    auto* const firstSwapChain = device.mockSwapChain;
    TEST_ASSERT(!system.Initialize(defaults) && !system.HasForwardRenderer() && device.mockSwapChain == firstSwapChain,
                "Changing modes requires releasing the current generation");
    RenderScene scene;
    RenderView view;
    system.Render(scene, view);
    TEST_ASSERT(!device.waitCalls && !device.beginCalls && !device.submissions && !device.mockSwapChain->acquireCalls &&
                !device.mockSwapChain->presentCalled && !system.GetCurrentFrameIndex(),
                "Disabled forward entry must return before acquiring or submitting");
    system.Resize(960, 540);
    const auto size = system.GetBackBufferDesc().size;
    TEST_ASSERT(size.x == 960 && size.y == 540 && !device.textures && !device.buffersCreated && !device.layouts,
                "Only the swapchain resizes when the host serves an external pipeline");

    auto& slots = device.FrameSlotCompletions();
    ResourceHandle image{};
    SyncHandle fence{};
    device.mockSwapChain->acquireSucceeds = false;
    TEST_ASSERT(!system.BeginFrame(image, fence) && image == handles::INVALID_RESOURCE && fence == handles::INVALID_SYNC &&
                !system.GetCurrentFrameIndex() && !device.beginCalls && system.GetFrameTiming().fenceCompleted &&
                !system.GetFrameTiming().acquireSucceeded && !slots.CanReuse(0, 0),
                "Rejected acquisition cannot publish a reusable slot");
    device.mockSwapChain->acquireSucceeds = true;
    std::array<SyncHandle, MAX_FRAMES_IN_FLIGHT> acquire{};
    for (u32 frame = 0; frame <= MAX_FRAMES_IN_FLIGHT; ++frame) {
        const auto slot = frame % MAX_FRAMES_IN_FLIGHT;
        const auto prior = slots.Serial(slot);
        TEST_ASSERT(system.GetCurrentFrameIndex() == slot && system.BeginFrame(image, fence), "Acquire all slots and wrap");
        const auto& timing = system.GetFrameTiming();
        TEST_ASSERT(timing.enabled && timing.fenceCompleted && timing.acquireSucceeded && timing.fenceWaitMs >= 0 &&
                    timing.acquireMs >= 0 && timing.completionSerial == prior + 1 && slots.CanReuse(slot, prior),
                    "Frame timing must match this slot's actual fence completion");
        const auto semaphore = system.GetCurrentImageAvailableSemaphore();
        TEST_ASSERT(image == 999 && device.waited == fence && system.GetFrameFence(slot) == fence &&
                    device.live.count(semaphore) && semaphore == device.mockSwapChain->lastAcquire,
                    "Acquire semaphore and signal fence belong to the current slot");
        if (frame < MAX_FRAMES_IN_FLIGHT) {
            acquire[slot] = semaphore;
            for (u32 i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
                TEST_ASSERT(semaphore != system.GetFrameFence(i) && (i == slot || fence != system.GetFrameFence(i)) &&
                            (i >= slot || acquire[i] != semaphore), "Frame synchronization handles must be distinct");
            }
        } else TEST_ASSERT(acquire[slot] == semaphore, "Reuse the same semaphore when wrapping");
        auto* cmd = system.GetCurrentCommandBuffer();
        TEST_ASSERT(cmd && cmd == device.commands[slot].get() && cmd->GetHandle() == system.GetCurrentCommandBufferHandle() &&
                    cmd->Reset() && cmd->Begin() && cmd->End(), "External owner records into the current command");
        QueueSubmitInfo submit{};
        submit.cmdBuffer = cmd->GetHandle();
        submit.waitSemaphore = semaphore;
        submit.signalSemaphore = frame ? SyncHandle{90000} + frame : handles::INVALID_SYNC;
        submit.signalFence = fence;
        TEST_ASSERT(device.Submit(submit), "Submit through external pipeline");
        if (frame) system.EndFrame(submit.signalSemaphore);
        else system.EndFrame();
        TEST_ASSERT(device.mockSwapChain->presentCalls == frame + 1 && device.mockSwapChain->lastPresent == submit.signalSemaphore &&
                    system.GetCurrentFrameIndex() == (slot + 1) % MAX_FRAMES_IN_FLIGHT && device.FrameCount() == frame + 1,
                    "Present uses the caller's semaphore and advances exactly once");
    }
    device.waitsToFail = 1;
    TEST_ASSERT(!system.TryShutdown() && device.mockSwapChain && device.live.size() == 2 * MAX_FRAMES_IN_FLIGHT,
                "An unconfirmed submission retains the commands, fences and acquired targets");
    TEST_ASSERT(system.TryShutdown(), "Retry shutdown after slot fences complete");
    system.Shutdown();
    TEST_ASSERT(device.Drained() && !system.HasForwardRenderer() && !device.textures && !device.buffersCreated &&
                !device.layouts && system.GetFrameFence(0) == handles::INVALID_SYNC, "No forward allocations or frame leaks");
    TEST_ASSERT(system.Initialize(defaults) && system.HasForwardRenderer() && !system.GetCurrentFrameIndex() &&
                !system.GetFrameTiming().completionSerial && device.depth && device.shadows && device.tempShadowLive &&
                device.buffersCreated && device.layouts, "Fresh default initialization restores depth, shadows and renderer");
    system.Shutdown();
    TEST_ASSERT(!system.HasForwardRenderer() && device.Drained(), "The restored host also drains on shutdown");

    device.rejectShadowCube = true;
    TEST_ASSERT(!system.Initialize(defaults) && !system.HasForwardRenderer() && device.shadows == 2,
                "Failed forward initialization must not expose a partially built renderer");
    system.Shutdown();
    TEST_ASSERT(device.Drained(), "A later shadow failure must release the temporary array");
    return TestResult::Passed;
}

TestResult TestFrameFenceTimeout() {
    MockRHIDevice device;
    RenderSystem system;
    RenderSystemInitInfo info{};
    info.device = &device;
    info.window = (primal::platform::window_handle)1;
    info.width = 800;
    info.height = 600;
    TEST_ASSERT(system.Initialize(info), "initialize mock frame loop");
    auto& slots = device.FrameSlotCompletions();
    TEST_ASSERT(slots.Publish(0), "previous completion");
    const u64 prior = slots.Serial(0);
    ResourceHandle image = 1;
    SyncHandle fence = 1;
    device.waitsToFail = 30;
    TEST_ASSERT(!system.BeginFrame(image, fence) && image == handles::INVALID_RESOURCE &&
                fence == handles::INVALID_SYNC, "timeout returns no recording or presentation targets");
    TEST_ASSERT(device.waitCalls == 30 && !device.beginCalls && !device.mockSwapChain->acquireCalls &&
                !slots.CanReuse(0, 0) && slots.Serial(0) == prior && !system.GetCurrentFrameIndex(),
                "no ring rotation, image acquisition or stale completion after timeout");
    device.mockSwapChain->acquireSucceeds = false;
    TEST_ASSERT(!system.BeginFrame(image, fence) && !device.beginCalls && !slots.CanReuse(0, 0) &&
                device.mockSwapChain->acquireCalls == 1, "failed acquisition cannot age the ring");
    device.mockSwapChain->acquireSucceeds = true;
    device.poolsReady = false;
    image = 1;
    fence = 1;
    TEST_ASSERT(!system.BeginFrame(image, fence) && image == handles::INVALID_RESOURCE &&
                fence == handles::INVALID_SYNC, "unconfirmed pool reuse withholds recording targets");
    TEST_ASSERT(!device.beginCalls && !device.FrameCount() && !system.GetCurrentFrameIndex() &&
                device.mockSwapChain->acquireCalls == 2 && !device.mockSwapChain->presentCalled &&
                !slots.CanReuse(0, 0), "pool rejection cannot advance frames or publish slot completion");
    const auto rejectedSerial = slots.Serial(0);
    system.Resize(info.width, info.height);
    device.poolsReady = true;
    device.waitsToFail = 1;
    TEST_ASSERT(system.BeginFrame(image, fence) && device.beginCalls == 1 && device.FrameCount() == 1 &&
                device.mockSwapChain->acquireCalls == 2 && slots.CanReuse(0, rejectedSerial) &&
                fence == system.GetFrameFence(0) && image == 999, "retry consumes the original acquired image");
    system.EndFrame();
    TEST_ASSERT(system.GetCurrentFrameIndex() == 1, "advance only the acquired frame");
    system.Shutdown();
    return TestResult::Passed;
}

TestResult TestRenderSystemInit() {
    MockRHIDevice mockDevice;
    RenderSystem system;
    
    RenderSystemInitInfo initInfo;
    initInfo.device = &mockDevice;
    initInfo.window = (prism::platform::window_handle)1; // Mock window
    initInfo.width = 800;
    initInfo.height = 600;

    TEST_ASSERT(system.Initialize(initInfo), "RenderSystem initialize failed");
    
    system.Shutdown();
    
    return TestResult::Passed;
}

TestResult TestForwardFrameFailure() {
    for (bool failSubmit : {false, true}) {
        MockRHIDevice device;
        RenderSystem system;
        RenderSystemInitInfo info{};
        info.device = &device;
        info.window = (prism::platform::window_handle)1;
        info.width = 800;
        info.height = 600;
        TEST_ASSERT(system.Initialize(info), "Initialize built-in frame host");
        auto* cmd = device.mockCmdBuffer;
        cmd->endSucceeds = failSubmit;
        cmd->submitSucceeds = false;
        RenderScene scene;
        RenderView view;
        system.Render(scene, view);
        system.Render(scene, view);
        TEST_ASSERT(cmd->endCalled && cmd->submitCalled == failSubmit && !device.mockSwapChain->presentCalls &&
                    !system.GetCurrentFrameIndex() && !device.FrameSlotCompletions().CanReuse(0, 0),
                    "No presentation or slot publication after End or Submit fails");
        TEST_ASSERT(device.waitCalls == 1 && device.mockSwapChain->acquireCalls == 1 &&
                    device.beginCalls == 1 && device.endCalls == 1,
                    "Close the device frame once, without reusing a failed fence or acquired image");
        system.Shutdown();
        TEST_ASSERT(!device.mockCmdBuffer && !device.mockSwapChain, "Retire the failed slot on shutdown");
    }
    return TestResult::Passed;
}

TestResult TestRenderSystemRender() {
    MockRHIDevice mockDevice;
    RenderSystem system;
    
    RenderSystemInitInfo initInfo;
    initInfo.device = &mockDevice;
    initInfo.window = (prism::platform::window_handle)1;
    initInfo.width = 800;
    initInfo.height = 600;

    if (!system.Initialize(initInfo)) {
        return TestResult::Failed;
    }
    std::cout << "TestRenderSystem: System Initialized" << std::endl;
    
    RenderScene scene;
    RenderView view;
    
    // Create a mesh
    RenderMesh mesh;
    float vertices[] = { 0.0f, 0.5f, 0.0f, 0.5f, -0.5f, 0.0f, -0.5f, -0.5f, 0.0f };
    prism::id::id_type meshEntityId = (prism::id::id_type)100;
    if (!mesh.Create(&mockDevice, meshEntityId, vertices, 3, sizeof(float) * 3)) {
        return TestResult::Failed;
    }
    std::cout << "TestRenderSystem: Mesh Created" << std::endl;

    // Setup Material
    Material material;
    rhi::BlendState blendState{};
    blendState.enableBlend = false;
    material.SetBlendState(blendState);
    
    MaterialInstance materialInstance(&material);
    materialInstance.Initialize(&mockDevice);
    std::cout << "TestRenderSystem: Material Initialized" << std::endl;
    
    // Register Material
    prism::id::id_type materialId = (prism::id::id_type)300;
    // stale-test port: RegisterMaterialInstance now owns via shared_ptr
    system.RegisterMaterialInstance(materialId, std::make_shared<MaterialInstance>(&material));
    
    // Add proxy pointing to this mesh
    // stale-test port: create a real ECS entity (identity transform) instead
    // of a fabricated id — QueryDirtyTransforms indexes the transform
    // component registry with the proxy's entity id and asserts validity.
    prism::transform::init_info tfInfo{};
    tfInfo.rotation[3] = 1.0f;  // identity quaternion {x,y,z,w}
    prism::game_entity::entity_info entInfo{};
    entInfo.transform = &tfInfo;
    prism::game_entity::entity renderEntity = prism::game_entity::create(entInfo);
    if (!renderEntity.is_valid()) {
        return TestResult::Failed;
    }
    RenderProxy proxy = RenderProxy::Create(renderEntity.get_id(), meshEntityId, materialId);
    scene.AddProxy(proxy);
    std::cout << "TestRenderSystem: Proxy Added" << std::endl;

    // Render
    // This should not crash and should internally cull and iterate
    system.Render(scene, view);
    std::cout << "TestRenderSystem: Render Completed" << std::endl;
    prism::game_entity::remove(renderEntity.get_id());
    
    // Verify command buffer calls
    if (mockDevice.mockCmdBuffer) {
        TEST_ASSERT(mockDevice.mockCmdBuffer->resetCalled, "CommandBuffer Reset should be called");
        TEST_ASSERT(mockDevice.mockCmdBuffer->beginCalled, "CommandBuffer Begin should be called");
        TEST_ASSERT(mockDevice.mockCmdBuffer->endCalled, "CommandBuffer End should be called");
        // Submit is called on the command buffer object in RenderSystem::Render
        TEST_ASSERT(mockDevice.mockCmdBuffer->submitCalled, "CommandBuffer Submit should be called");
        
        // Verify Draw calls
        // Since we didn't setup a full scene with visible objects that pass culling, draw might not be called
        // But we added a proxy, so if culling passes, it should draw.
        // We need to ensure culling passes. The default view frustum and proxy AABB should overlap.
        // Proxy AABB is derived from Mesh AABB.
        // Mesh vertices: (0,0.5,0), (0.5,-0.5,0), (-0.5,-0.5,0). Z=0.
        // View is default. Default view matrix?
        // RenderView initializes with default camera at (0,0,0) looking at -Z?
        // We need to check RenderView implementation or just check if drawCalled is true/false and adjust expectation.
        
        // For now, just print the stats
        std::cout << "Draw calls: " << mockDevice.mockCmdBuffer->drawCallCount << std::endl;
    }
    
    system.Shutdown();
    
    return TestResult::Passed;
}

int main() {
    // R9（Windows 八测）：RenderSystem→ForwardRenderer→SSR/Blur/Particle 诸 pass
    // 经 ShaderRegistry 加载源码树相对路径的 shader 文件；MockRHIDevice 平台为
    // DeviceDesc 默认（Unknown）→ registry 映射到 Metal 目录+.metal（资产在
    // git 内两平台 checkout 均有）。macOS 靠 cwd/exe 上溯定位源码根；Windows
    // 测试机 build 树不在源码树内时上溯跨不过去 → "SSRPass.metal" 加载失败 →
    // ForwardRenderer init 失败。锚定 PRIMAL_SHADER_ROOT（ResolveShaderPath
    // 第一优先级，CMake 注入编译期源码根）解除 cwd 依赖；macOS 上指向同一
    // 源码根，行为零变化。
    prism::test::SetEnv("PRIMAL_SHADER_ROOT", PRIMAL_TEST_SHADER_ROOT);
    // BeginFrame caches the timing mode on the first call in this process.
    if (prism::test::SetEnv("PRIMAL_FRAME_TIMING", "1")) return 1;
    Engine::Test::TestSuite suite("RenderSystem Tests");
    suite.AddTestCase(Engine::Test::TestCase("ForwardPerObjectDescriptors", TestForwardPerObjectDescriptors));
    suite.AddTestCase(Engine::Test::TestCase("FenceTargetConfirmation", TestFenceTargetConfirmation));
    suite.AddTestCase(Engine::Test::TestCase("FrameFenceTimeout", TestFrameFenceTimeout));
    suite.AddTestCase(Engine::Test::TestCase("FrameHostWithoutForwardRenderer", TestFrameHostWithoutForwardRenderer));
    
    suite.AddTestCase(Engine::Test::TestCase("TestRenderSystemInit", TestRenderSystemInit));
    suite.AddTestCase(Engine::Test::TestCase("ForwardFrameFailure", TestForwardFrameFailure));
    suite.AddTestCase(Engine::Test::TestCase("TestRenderSystemRender", TestRenderSystemRender));
    
    const auto runStats = suite.RunAllTests();
    
    return runStats.failedTests == 0 ? 0 : 1;
}

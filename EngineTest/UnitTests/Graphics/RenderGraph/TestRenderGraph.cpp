#include "../../TestFramework.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderGraph/LumenCompareCapture.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "EngineTest/Utils/TestEnv.h"   // R4: portable setenv/unsetenv (MSVC lacks POSIX ones)
#include <iostream>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <bit>

using namespace prism::graphics::rendergraph;
using namespace prism::graphics::rhi;
namespace lumencompare = prism::graphics::lumencompare;

// Mock RHI Device
class MockRHICommandBuffer : public RHICommandBuffer {
public:
    u32 timestampWrites=0,timestampResets=0,dispatches=0;
    u32 renderPassBegins=0,renderPassEnds=0,timestampedRenderPasses=0;
    MockRHICommandBuffer(RHIDeviceBase& device) : RHICommandBuffer(device, CommandQueueType::Graphics) {}

    virtual void BeginRenderPass(const RenderPassDesc& desc) override {
        ++renderPassBegins;
        if (desc.enableTimestamp) ++timestampedRenderPasses;
    }
    virtual void BeginRenderPass(RenderPassHandle renderPass) override {}
    virtual void EndRenderPass() override { ++renderPassEnds; }
    
    virtual void SetViewport(const ViewportDesc& viewport) override {}
    virtual void SetScissor(const Rect& scissor) override {}
    
    virtual void BindGraphicsPipeline(PipelineHandle pipeline) override {}
    virtual void BindVertexBuffers(uint32_t firstSlot, uint32_t slotCount, const ResourceHandle* buffers, const uint64_t* offsets) override {}
    virtual void BindIndexBuffer(ResourceHandle buffer, DataFormat format, uint64_t offset = 0) override {}
    virtual void BindDescriptorSets(PipelineBindPoint bindPoint, PipelineLayoutHandle pipelineLayout, uint32_t firstSet, uint32_t setCount, const DescriptorSetHandle* descriptorSets, uint32_t dynamicOffsetCount, const uint32_t* dynamicOffsets) override {}
    
    virtual void Draw(uint32_t vertexCount, uint32_t startVertex = 0, uint32_t instanceCount = 1, uint32_t startInstance = 0) override {}
    virtual void DrawIndexed(uint32_t indexCount, uint32_t startIndex = 0, uint32_t baseVertex = 0, uint32_t instanceCount = 1, uint32_t startInstance = 0) override {}
    virtual void DrawIndirect(ResourceHandle buffer, uint64_t offset = 0, uint32_t drawCount = 1) override {}
    
    virtual void BindComputePipeline(PipelineHandle pipeline) override {}
    virtual void Dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) override {++dispatches;}
    virtual void DispatchIndirect(ResourceHandle buffer, uint64_t offset = 0) override {}
    
    virtual void CopyBuffer(ResourceHandle src, ResourceHandle dst, uint64_t srcOffset = 0, uint64_t dstOffset = 0, uint64_t size = 0) override {}
    virtual void CopyBufferToTexture(ResourceHandle srcBuffer, ResourceHandle dstTexture, const BufferTextureCopyRegion* regions, uint32_t regionCount) override {}
    virtual void CopyTextureToBuffer(ResourceHandle srcTexture, ResourceHandle dstBuffer, const BufferTextureCopyRegion* regions, uint32_t regionCount) override {}
    virtual void BlitTexture(ResourceHandle src, ResourceHandle dst, const TextureBlitRegion* regions, uint32_t regionCount, FilterMode filter) override {}
    virtual void GenerateMipmaps(ResourceHandle texture) override {}
    
    virtual void InsertBarrier(const ResourceBarrier* barriers, uint32_t barrierCount) override {}

    virtual void WriteTimestamp(QueryPoolHandle queryPool, uint32_t queryIndex) override {++timestampWrites;}
    virtual void ResetQueryPool(QueryPoolHandle,uint32_t,uint32_t) override {++timestampResets;}

    // stale-test port: pure virtuals added to RHICommandBuffer after the Dawn era
    virtual void PushConstants(PipelineLayoutHandle layout, ShaderStage stageFlags,
                               uint32_t offset, uint32_t size, const void* pValues) override {}
    virtual void SetComputeBytes(uint32_t index, const void* data, uint32_t size) override {}
    virtual void MemoryBarrier(PipelineStage srcStageMask, PipelineStage dstStageMask,
                               AccessFlag srcAccessMask, AccessFlag dstAccessMask) override {}

    virtual bool Initialize() override { return true; }

protected:
    virtual bool resetImpl() override { return true; }
    virtual bool beginImpl() override { return true; }
    virtual bool endImpl() override { return true; }
    virtual bool submitImpl(uint32_t waitFlags) override { return true; }
    virtual bool waitForCompletionImpl() override { return true; }
};

class MockRHIDevice : public RHIDeviceBase {
public:
    bool timestampsAvailable=false;u32 queryCreates=0,queryDestroys=0,queryReads=0;
    bool timestampReadOk = false;
    std::vector<u64> timestampValues;
    u32 bufferDestroys=0,commandBufferDestroys=0;
    // 最小化实现，仅用于测试 RenderGraph
    virtual bool IsValid() const override { return true; }
    virtual const DeviceInfo& GetDeviceInfo() const override { static DeviceInfo info; return info; }
    virtual const DeviceDesc& GetDesc() const override { static DeviceDesc desc; return desc; }
    u64 periodBits = std::bit_cast<u64>(1.0);
    virtual double GetTimestampPeriod() const override { return std::bit_cast<double>(periodBits); }
    virtual void WaitIdle() const override {}
    virtual void Shutdown() override {}
    virtual bool Submit(const QueueSubmitInfo& info) override { return true; }
    virtual SyncHandle CreateSync() override { return handles::INVALID_SYNC; }
    virtual bool WaitForSync(SyncHandle handle, u32 timeoutMs) override { return true; }
    virtual void DestroySync(SyncHandle handle) override {}
    virtual QueryPoolHandle CreateQueryPool(const QueryPoolDesc& desc) override { ++queryCreates;return timestampsAvailable?QueryPoolHandle(42+queryCreates):handles::INVALID_QUERY_POOL; }
    virtual void DestroyQueryPool(QueryPoolHandle handle) override {++queryDestroys;}
    virtual SamplerHandle CreateSampler(const SamplerDesc& desc) override { return handles::INVALID_SAMPLER; }
    virtual void DestroySampler(SamplerHandle handle) override {}
    virtual DescriptorSetLayoutHandle CreateDescriptorSetLayout(const DescriptorSetLayoutDesc& desc) override { return handles::INVALID_DESCRIPTOR_SET_LAYOUT; }
    virtual void DestroyDescriptorSetLayout(DescriptorSetLayoutHandle handle) override {}
    virtual PipelineLayoutHandle CreatePipelineLayout(const PipelineLayoutDesc& desc) override { return handles::INVALID_PIPELINE_LAYOUT; }
    virtual void DestroyPipelineLayout(PipelineLayoutHandle handle) override {}
    virtual DescriptorSetHandle CreateDescriptorSet(const DescriptorSetDesc& desc) override { return handles::INVALID_DESCRIPTOR_SET; }
    virtual void DestroyDescriptorSet(DescriptorSetHandle handle) override {}
    virtual void UpdateDescriptorSets(uint32_t writeCount, const WriteDescriptorSet* writes) override {}
    virtual RHISwapChain* CreateSwapChain(const SwapChainDesc& desc) override { return nullptr; }
    virtual void DestroySwapChain(RHISwapChain* swapChain) override {}

    virtual RenderPassHandle CreateRenderPass(const RenderPassDesc& desc) override { return handles::INVALID_RENDER_PASS; }
    virtual void DestroyRenderPass(RenderPassHandle handle) override {}
    
    virtual ResourceHandle CreateBuffer(const BufferDesc& desc) override { 
        return {static_cast<uint32_t>(bufferCounter_++)}; 
    }
    
    virtual ResourceHandle CreateTexture(const TextureDesc& desc) override { 
        return {static_cast<uint32_t>(textureCounter_++)}; 
    }
    
    virtual ShaderHandle CreateShader(const void* data, size_t size, ShaderStage stage, const char* entryPoint = "main") override { return handles::INVALID_SHADER; }
    virtual PipelineHandle CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) override { return handles::INVALID_PIPELINE; }
    virtual PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc) override { return handles::INVALID_PIPELINE; }
    virtual CommandBufferHandle CreateCommandBuffer(CommandQueueType type) override { return handles::INVALID_COMMAND_BUFFER; }
    virtual void DestroyCommandBuffer(CommandBufferHandle handle) override {++commandBufferDestroys;}
    virtual void DestroyBuffer(ResourceHandle handle) override {++bufferDestroys;}
    virtual void DestroyTexture(ResourceHandle handle) override {}
    virtual void DestroyShader(ShaderHandle) override {}
    virtual void DestroyPipeline(PipelineHandle) override {}
    virtual void* MapBuffer(ResourceHandle, u64 = 0, u64 = 0) override { return nullptr; }
    virtual void UnmapBuffer(ResourceHandle) override {}
    virtual bool GetQueryPoolResults(QueryPoolHandle handle, uint32_t firstQuery, uint32_t queryCount, void* data, size_t stride) override {
        ++queryReads;
        if (firstQuery + queryCount > timestampValues.size()) return false;
        for (u32 i = 0; i < queryCount; ++i)
            std::memcpy(static_cast<char*>(data) + i * stride, &timestampValues[firstQuery + i], sizeof(u64));
        return timestampReadOk;
    }
    virtual RHIGarbageCollector& GetGarbageCollector() override { static RHIGarbageCollector gc; return gc; }

    // stale-test port: pure virtuals added to RHIDeviceBase after the Dawn era
    virtual ResourceHandle CreateTextureView(const TextureViewDesc& desc) override { return handles::INVALID_RESOURCE; }
    virtual void SetBufferDirtySize(ResourceHandle handle, uint64_t size) override {}
    RHIPlatform platform = RHIPlatform::Unknown;
    virtual RHIPlatform GetPlatform() const override { return platform; }

private:
    uint64_t bufferCounter_ = 1;
    uint64_t textureCounter_ = 1;
};

// 测试用例 1: 基础图构建与资源创建
Engine::Test::TestResult TestBasicGraphBuild() {
    MockRHIDevice device;
    RenderGraph graph(device);
    MockRHICommandBuffer cmdBuffer(device);

    struct PassData {
        RGResourceHandle outputTex;
    };

    bool executed = false;

    graph.AddPass<PassData>("TestPass", RGPassType::Graphics,
        [&](PassData& data, RenderGraphBuilder& builder) {
            TextureDesc desc;
            desc.size = {1024, 1024, 1};
            data.outputTex = builder.CreateTexture("OutputTex", desc);
            builder.SideEffect(); // Ensure pass is not culled
        },
        [&](const PassData& data, RenderGraphContext&) {
            executed = true;
            // 验证资源是否已分配 (Handle index > 0)
            if (data.outputTex.index == 0) {
                std::cerr << "Error: Output texture handle is invalid." << std::endl;
            }
        }
    );

    graph.Compile();
    graph.Execute(&cmdBuffer);

    if (!executed) {
        std::cerr << "Error: Pass was not executed." << std::endl;
        return Engine::Test::TestResult::Failed;
    }

    return Engine::Test::TestResult::Passed;
}

// 测试用例 2: 资源依赖
Engine::Test::TestResult TestResourceDependency() {
    MockRHIDevice device;
    RenderGraph graph(device);
    MockRHICommandBuffer cmdBuffer(device);


    struct Pass1Data {
        RGResourceHandle tex;
    };

    struct Pass2Data {
        RGResourceHandle inputTex;
    };

    RGResourceHandle sharedTex;

    graph.AddPass<Pass1Data>("Pass1", RGPassType::Graphics,
        [&](Pass1Data& data, RenderGraphBuilder& builder) {
            TextureDesc desc;
            data.tex = builder.CreateTexture("SharedTex", desc);
            sharedTex = data.tex;
        },
        [](const Pass1Data&, RenderGraphContext&) {}
    );

    graph.AddPass<Pass2Data>("Pass2", RGPassType::Graphics,
        [&](Pass2Data& data, RenderGraphBuilder& builder) {
            data.inputTex = builder.Read(sharedTex);
        },
        [](const Pass2Data&, RenderGraphContext&) {}
    );

    graph.Compile();
    
    // 验证资源生命周期 (需访问内部状态，或通过行为验证)
    // 这里简单验证是否能正常运行
    graph.Execute(&cmdBuffer);

    return Engine::Test::TestResult::Passed;
}

// 测试用例 3: Pass 剔除
Engine::Test::TestResult TestPassCulling() {
    MockRHIDevice device;
    RenderGraph graph(device);
    MockRHICommandBuffer cmdBuffer(device);

    struct Data {
        RGResourceHandle res;
    };

    bool passA_Executed = false;
    bool passB_Executed = false;
    bool passC_Executed = false; // Should be culled
    bool passD_Executed = false;

    RGResourceHandle resX;
    RGResourceHandle resY;
    RGResourceHandle resZ;

    // Pass A: Produces X
    graph.AddPass<Data>("PassA", RGPassType::Graphics,
        [&](Data& data, RenderGraphBuilder& builder) {
            TextureDesc desc;
            desc.size = {1024, 1024, 1};
            data.res = builder.CreateTexture("ResX", desc);
            resX = data.res;
        },
        [&](const Data&, RenderGraphContext&) { passA_Executed = true; }
    );

    // Pass B: Reads X, Produces Y
    graph.AddPass<Data>("PassB", RGPassType::Graphics,
        [&](Data& data, RenderGraphBuilder& builder) {
            builder.Read(resX);
            TextureDesc desc;
            desc.size = {1024, 1024, 1};
            data.res = builder.CreateTexture("ResY", desc);
            resY = data.res;
        },
        [&](const Data&, RenderGraphContext&) { passB_Executed = true; }
    );

    // Pass C: Reads X, Produces Z (Unused)
    graph.AddPass<Data>("PassC", RGPassType::Graphics,
        [&](Data& data, RenderGraphBuilder& builder) {
            builder.Read(resX);
            TextureDesc desc;
            desc.size = {1024, 1024, 1};
            data.res = builder.CreateTexture("ResZ", desc);
            resZ = data.res;
        },
        [&](const Data&, RenderGraphContext&) { passC_Executed = true; }
    );

    // Pass D: Reads Y, Output to BackBuffer
    RGResourceHandle backBuffer = graph.ImportResource("BackBuffer", 100); // Fake handle
    
    graph.AddPass<Data>("PassD", RGPassType::Graphics,
        [&](Data& /*data*/, RenderGraphBuilder& builder) {
             builder.Read(resY);
             builder.Write(backBuffer);
        },
        [&](const Data&, RenderGraphContext&) { passD_Executed = true; }
    );

    graph.Compile();
    graph.Execute(&cmdBuffer);

    if (!passA_Executed) std::cerr << "Pass A should be executed" << std::endl;
    if (!passB_Executed) std::cerr << "Pass B should be executed" << std::endl;
    if (passC_Executed) std::cerr << "Pass C should be culled" << std::endl;
    if (!passD_Executed) std::cerr << "Pass E should be executed" << std::endl;

    if (passA_Executed && passB_Executed && !passC_Executed && passD_Executed) {
        return Engine::Test::TestResult::Passed;
    }
    return Engine::Test::TestResult::Failed;
}


// 测试用例 4: 内存复用 (Aliasing)
Engine::Test::TestResult TestMemoryAliasing() {
    MockRHIDevice device;
    RenderGraph graph(device);
    MockRHICommandBuffer cmdBuffer(device);

    struct PassData {
        RGResourceHandle tex;
    };

    RGResourceHandle tex1;
    RGResourceHandle tex2;

    // Pass 1: Creates tex1
    graph.AddPass<PassData>("Pass1", RGPassType::Graphics,
        [&](PassData& data, RenderGraphBuilder& builder) {
            TextureDesc desc;
            desc.size = {1024, 1024, 1};
            data.tex = builder.CreateTexture("Tex1", desc);
            builder.Write(data.tex);
            tex1 = data.tex;
        },
        [&](const PassData&, RenderGraphContext&) {}
    );


    // Pass 2: Reads tex1 (End of tex1 lifetime)
    graph.AddPass<PassData>("Pass2", RGPassType::Graphics,
        [&](PassData& /*data*/, RenderGraphBuilder& builder) {
            builder.Read(tex1);
            builder.SideEffect(); // Ensure Pass 2 is not culled
        },
        [&](const PassData&, RenderGraphContext&) {}
    );

    // Pass 3: Creates tex2 (Start of tex2 lifetime)
    // Should reuse tex1's memory because tex1 is done after Pass 2
    graph.AddPass<PassData>("Pass3", RGPassType::Graphics,
        [&](PassData& data, RenderGraphBuilder& builder) {
            TextureDesc desc;
            desc.size = {1024, 1024, 1}; // Same desc
            data.tex = builder.CreateTexture("Tex2", desc);
            builder.Write(data.tex);
            builder.SideEffect(); // Force execution
            tex2 = data.tex;
        },
        [&](const PassData&, RenderGraphContext&) {}
    );

    graph.Compile();
    graph.Execute(&cmdBuffer);


    // Verify physical handles
    auto* r1 = graph.GetResource(tex1);
    auto* r2 = graph.GetResource(tex2);

    if (r1->GetPhysicalHandle() == 0 || r2->GetPhysicalHandle() == 0) {
        std::cerr << "Error: Resources not allocated." << std::endl;
        return Engine::Test::TestResult::Failed;
    }

    if (r1->GetPhysicalHandle() != r2->GetPhysicalHandle()) {
        std::cerr << "Error: Memory aliasing failed. Handles should be same." << std::endl;
        std::cerr << "Tex1: " << r1->GetPhysicalHandle() << ", Tex2: " << r2->GetPhysicalHandle() << std::endl;
        return Engine::Test::TestResult::Failed;
    }

    return Engine::Test::TestResult::Passed;
}

Engine::Test::TestResult TestResourceHandleNamespaces() {
    using Engine::Test::TestResult;
    MockRHIDevice device;
    RenderGraph graph(device);
    struct Data { RGResourceHandle texture, buffer; };
    TextureDesc texture{};
    texture.size = {32, 32, 1};
    BufferDesc buffer{};
    buffer.size = 64;

    const auto external = graph.ImportResource("LegacyTexture", 1, ResourceState::ShaderResource);
    const auto& first = graph.AddPass<Data>("First", RGPassType::Compute,
        [&](Data& data, RenderGraphBuilder& builder) {
            data.texture = builder.CreateTexture("LiveTexture", texture);
            data.buffer = builder.CreateBuffer("OnePassBuffer", buffer);
        }, [](const Data&, RenderGraphContext&) {});
    const auto& second = graph.AddPass<Data>("Second", RGPassType::Compute,
        [&](Data& data, RenderGraphBuilder& builder) {
            builder.Read(first.texture, ResourceState::ShaderResource);
            builder.Read(external, ResourceState::ShaderResource);
            data.texture = builder.CreateTexture("IndependentTexture", texture);
            data.buffer = builder.CreateBuffer("NextBuffer", buffer);
            builder.SideEffect();
        }, [](const Data&, RenderGraphContext&) {});

    graph.Compile();
    const auto physical = [&](auto handle) { return graph.GetResource(handle)->GetPhysicalHandle(); };
    if (physical(first.texture) != physical(first.buffer) || physical(first.buffer) != physical(second.buffer) ||
        physical(first.texture) == physical(second.texture)) return TestResult::Failed;
    for (const auto& barrier : graph.GetPasses()[0]->GetBarriers()) {
        if (barrier.beforeState != ResourceState::Unknown) return TestResult::Failed;
    }
    const auto& barriers = graph.GetPasses()[1]->GetBarriers();
    return barriers.size() == 3 ? TestResult::Passed : TestResult::Failed;
}

Engine::Test::TestResult TestTrackedTextureCompletion() {
    using Engine::Test::TestResult;
    MockRHIDevice device;
    RenderGraph graph(device);
    MockRHICommandBuffer cmd(device);

    struct Data { RGResourceHandle texture; };
    const auto writer = [&](const char* name) {
        return graph.AddPass<Data>(name, RGPassType::Compute,
            [&](Data& data, RenderGraphBuilder& builder) {
                TextureDesc desc{};
                desc.size = {32, 32, 1};
                data.texture = builder.CreateTexture(name, desc, ResourceState::UnorderedAccess);
                graph.GetResource(data.texture)->AddFlag(RGResourceFlags::SubmissionTracked);
                builder.SideEffect();
            }, [](const Data&, RenderGraphContext&) {}).texture;
    };

    graph.SetTrackedRecordingSlot(0);
    const auto old = writer("old");
    const auto next = writer("next");
    graph.Compile();
    const auto original = graph.GetResource(old)->GetPhysicalHandle();
    const auto& barriers = graph.GetPasses()[1]->GetBarriers();
    if (graph.GetResource(next)->GetPhysicalHandle() != original || barriers.size() != 1 ||
        barriers[0].resource != original || barriers[0].beforeState != ResourceState::UnorderedAccess ||
        barriers[0].afterState != ResourceState::UnorderedAccess || !graph.ExecuteChecked(&cmd))
        return TestResult::Failed;
    if (!graph.SubmitTrackedResources(0)) return TestResult::Failed;

    graph.Clear();
    graph.SetTrackedRecordingSlot(1);
    const auto pending = writer("different_slot");
    graph.Compile();
    if (graph.GetResource(pending)->GetPhysicalHandle() == original || !graph.ExecuteChecked(&cmd))
        return TestResult::Failed;
    if (!graph.SubmitTrackedResources(1)) return TestResult::Failed;

    graph.Clear();
    graph.SetTrackedRecordingSlot(0);
    if (graph.ExecuteChecked(&cmd)) return TestResult::Failed;
    for (int i = 0; i < 5; ++i) graph.Clear();
    if (graph.GetPoolSize() != 2) return TestResult::Failed;
    device.FrameSlotCompletions().Publish(0);
    graph.PollTrackedResources(0);
    graph.Clear();
    if (graph.GetPoolSize() != 1) return TestResult::Failed;

    writer("discarded");
    graph.Compile();
    if (!graph.ExecuteChecked(&cmd)) return TestResult::Failed;
    graph.CancelTrackedResources();
    graph.Clear();
    if (graph.GetPoolSize() != 1) return TestResult::Failed;

    device.FrameSlotCompletions().Publish(1);
    graph.PollTrackedResources(1);
    graph.Clear();
    if (graph.GetPoolSize() != 0) return TestResult::Failed;

    graph.SetTrackedRecordingSlot(0);
    writer("lost_receipt");
    graph.Compile();
    if (!graph.ExecuteChecked(&cmd) || graph.SubmitTrackedResources(1)) return TestResult::Failed;
    for (int i = 0; i < 5; ++i) graph.Clear();
    if (graph.GetPoolSize() != 1 || graph.CanRetireTrackedTexture()) return TestResult::Failed;
    graph.CompleteTrackedResourcesAfterWait(false);
    graph.Clear();
    return graph.GetPoolSize() == 0 && graph.CanRetireTrackedTexture() ? TestResult::Passed : TestResult::Failed;
}

Engine::Test::TestResult TestTimestampPolicy() {
    const char* old=std::getenv("PRIMAL_RG_TIMESTAMPS");const bool hadOld=old!=nullptr;const std::string oldValue=old?old:"";
    bool passed=true;
    for(const char* value:{static_cast<const char*>(nullptr),"1","0","00","false",""}) {
        if(value)prism::test::SetEnv("PRIMAL_RG_TIMESTAMPS",value);else prism::test::UnsetEnv("PRIMAL_RG_TIMESTAMPS");
        const bool expected=!(value&&std::strcmp(value,"0")==0);
        MockRHIDevice device;device.timestampsAvailable=true;MockRHICommandBuffer cmd(device);
        {
            RenderGraph graph(device);passed=passed&&(graph.AreTimestampsEnabled()==expected);
            for(u32 frame=0;frame<4;++frame) {
                graph.Clear();struct Data{};
                graph.AddPass<Data>("ProductionDispatch",RGPassType::Compute,RGPassCategory::Main,
                    [](Data&,RenderGraphBuilder& b){b.SideEffect();},
                    [](const Data&,RenderGraphContext& c){c.cmdBuffer->Dispatch(1,1,1);});
                graph.Compile();graph.Execute(&cmd);
            }
            graph.Clear();graph.Clear();
            passed=passed&&cmd.dispatches==4;
            if(expected)passed=passed&&device.queryCreates>0&&device.queryReads>0&&cmd.timestampResets==4&&cmd.timestampWrites==8;
            else passed=passed&&device.queryCreates==0&&device.queryReads==0&&cmd.timestampResets==0&&cmd.timestampWrites==0&&
                graph.GetTimestampRecordingSequence()==0&&graph.GetTimestampResolvedSequence()==0&&!graph.HasFreshTimestampResults()&&
                !graph.WasTimestampQueryReadSuccessful()&&graph.GetTimestampQueryReadCpuMs()==-1.0&&graph.GetPassExecutionTimes().empty();
        }
        passed=passed&&(device.queryCreates==device.queryDestroys);
    }
    if(hadOld)prism::test::SetEnv("PRIMAL_RG_TIMESTAMPS",oldValue.c_str());else prism::test::UnsetEnv("PRIMAL_RG_TIMESTAMPS");
    return passed?Engine::Test::TestResult::Passed:Engine::Test::TestResult::Failed;
}

Engine::Test::TestResult TestTimestampReadValidation() {
    const char* old = std::getenv("PRIMAL_RG_TIMESTAMPS");
    const bool hadOld = old != nullptr;
    const std::string oldValue = old ? old : "";
    prism::test::SetEnv("PRIMAL_RG_TIMESTAMPS", "1");
    MockRHIDevice device;
    device.timestampsAvailable = true;
    MockRHICommandBuffer cmd(device);
    bool passed = true;
    {
        RenderGraph graph(device);
        auto run = [&](bool readOk, std::vector<u64> values, bool idleFirst = false) {
            device.timestampReadOk = readOk;
            device.timestampValues = std::move(values);
            struct Data {};
            for (int i = 0; i < 2; ++i) {
                const bool idle = idleFirst && i == 0;
                graph.AddPass<Data>(idle ? "Idle" : "Repeated", RGPassType::Compute, RGPassCategory::Main,
                    [](Data&, RenderGraphBuilder& b) { b.SideEffect(); },
                    [idle](const Data&, RenderGraphContext& c) {
                        if (idle) c.MarkNoDispatch();
                        else c.cmdBuffer->Dispatch(1, 1, 1);
                    });
            }
            graph.Compile();
            graph.Execute(&cmd);
            // Two clears rotate the query ring and resolve this recording.
            graph.Clear();
            graph.Clear();
        };
        run(true, {10, 20, 30, 50});
        passed = passed && graph.HasFreshTimestampResults() && graph.WasTimestampQueryReadSuccessful();
        const auto sequence = graph.GetTimestampResolvedSequence();
        const auto& times = graph.GetPassExecutionTimes();
        passed = passed && sequence != 0 && times.size() == 1 && times.count("Repeated") &&
                 std::abs(times.at("Repeated") - 0.00003) < 1e-10;
        run(false, {60, 70, 80, 90}); // A failed read may still write valid-looking values.
        passed = passed && !graph.HasFreshTimestampResults() && !graph.WasTimestampQueryReadSuccessful() &&
                 graph.GetTimestampResolvedSequence() == sequence;
        device.periodBits = 0x7ff8000000000000ULL; // Inject quiet NaN even under fast-math.
        run(true, {60, 70, 80, 90});
        passed = passed && !graph.HasFreshTimestampResults();
        device.periodBits = std::bit_cast<u64>(1.0);
        run(true, {60, 70, 0, 0}); // Partial result.
        passed = passed && !graph.HasFreshTimestampResults() && graph.GetTimestampResolvedSequence() == sequence;
        run(true, {10, 20, 30, 50}); // Stale complete result.
        passed = passed && !graph.HasFreshTimestampResults() && graph.GetTimestampResolvedSequence() == sequence;
        run(true, {60, 70, 80, 90});
        passed = passed && graph.HasFreshTimestampResults() && graph.GetTimestampResolvedSequence() > sequence;
        run(true, {91, 91, 94, 98});
        passed = passed && !graph.HasFreshTimestampResults();
        run(true, {91, 91, 94, 98}, true);
        passed = passed && graph.HasFreshTimestampResults() &&
                 graph.GetPassesWithoutDispatch().size() == 1 && graph.GetPassesWithoutDispatch()[0] == "Idle" &&
                 graph.GetPassExecutionTimes().size() == 1 && graph.GetPassExecutionTimes().count("Repeated");

        // The graphics scope on Vulkan must write both timestamps itself.
        // Neither a repeated slot nor a discarded recording grants a read.
        device.platform = RHIPlatform::Vulkan;
        auto& fences = device.FrameSlotCompletions();
        auto draw = [&] {
            struct Data {};
            graph.AddPass<Data>("Graphics", RGPassType::Graphics, RGPassCategory::Main,
                [](Data&, RenderGraphBuilder& b) { b.SideEffect(); b.DeclareRenderPass(RGRenderPassDesc{}); },
                [](const Data&, RenderGraphContext&) {});
            graph.Compile();
            graph.Execute(&cmd);
        };
        const auto reads = device.queryReads;
        const auto writes = cmd.timestampWrites;
        fences.Publish(0);
        graph.Clear(0);
        draw();
        graph.CancelTrackedResources();
        fences.Publish(0);
        graph.Clear(0);
        passed = passed && device.queryReads == reads && cmd.timestampWrites == writes + 2;
        draw();
        passed = passed && graph.SubmitTrackedResources(0);
        graph.Clear(0);
        passed = passed && !graph.HasFreshTimestampResults() && device.queryReads == reads;
        device.timestampValues = {100, 110};
        fences.Publish(0);
        graph.Clear(0);
        passed = passed && graph.HasFreshTimestampResults() && device.queryReads == reads + 1;
        // Overlap between distinct fence-backed slots is legal. A repeated
        // interval, even from another slot, is stale.
        for (u32 slot : {1u, 2u}) {
            fences.Publish(slot);
            graph.Clear(slot);
            draw();
            passed = passed && graph.SubmitTrackedResources(slot);
            device.timestampValues = {105, 115};
            fences.Publish(slot);
            graph.Clear(slot);
            passed = passed && graph.HasFreshTimestampResults() == (slot == 1);
        }
    }
    if (hadOld) prism::test::SetEnv("PRIMAL_RG_TIMESTAMPS", oldValue.c_str());
    else prism::test::UnsetEnv("PRIMAL_RG_TIMESTAMPS");
    return passed ? Engine::Test::TestResult::Passed : Engine::Test::TestResult::Failed;
}

Engine::Test::TestResult TestCheckedExecutionFailureAndRecovery() {
    const char* old = std::getenv("PRIMAL_RG_TIMESTAMPS");
    const bool hadOld = old != nullptr;
    const std::string oldValue = old ? old : "";
    prism::test::SetEnv("PRIMAL_RG_TIMESTAMPS", "1");

    MockRHIDevice device;
    device.timestampsAvailable = true;
    MockRHICommandBuffer cmd(device);
    bool downstreamExecuted = false;
    bool passed = true;
    auto savedItems = std::move(lumencompare::items);
    const bool savedCaptureEnabled = lumencompare::enabled;
    const u32 savedPassIndex = lumencompare::passIndex;
    lumencompare::items.clear();
    lumencompare::enabled = true;
    lumencompare::passIndex = 0;
    lumencompare::Item pendingCapture;
    pendingCapture.staging = ResourceHandle{91};
    lumencompare::items.push_back(std::move(pendingCapture));
    {
        RenderGraph graph(device);
        struct Data {};
        graph.AddPass<Data>("FailedProducer", RGPassType::Graphics, RGPassCategory::Main,
            [](Data&, RenderGraphBuilder& builder) {
                builder.SideEffect();
                builder.DeclareRenderPass(RGRenderPassDesc{});
            },
            [](const Data&, RenderGraphContext& context) {
                context.cmdBuffer->Dispatch(1, 1, 1);
                context.Fail();
            });
        graph.AddPass<Data>("StaleConsumer", RGPassType::Compute, RGPassCategory::Main,
            [](Data&, RenderGraphBuilder& builder) { builder.SideEffect(); },
            [&](const Data&, RenderGraphContext&) { downstreamExecuted = true; });
        graph.Compile();
        passed = passed && !graph.ExecuteChecked(&cmd);
        passed = passed && !downstreamExecuted && cmd.dispatches == 1;
        passed = passed && cmd.renderPassBegins == 1 && cmd.renderPassEnds == 1 &&
                 cmd.timestampedRenderPasses == 1;

        // The host owns staging cleanup after destroying the failed,
        // unsubmitted command buffer that could reference these allocations.
        passed = passed && lumencompare::items.size() == 1 && device.bufferDestroys == 0;
        device.DestroyCommandBuffer(CommandBufferHandle{1});
        passed = passed && lumencompare::DiscardPending(&device);
        passed = passed && lumencompare::items.empty() && !lumencompare::enabled &&
                 device.bufferDestroys == 1 && device.commandBufferDestroys == 1;

        // The failed recording is not timestamp-ready. Rotating past its
        // query frame must not ask the device to publish its partial results.
        graph.Clear();
        passed = passed && device.queryReads == 0;

        graph.AddPass<Data>("Recovery", RGPassType::Compute, RGPassCategory::Main,
            [](Data&, RenderGraphBuilder& builder) { builder.SideEffect(); },
            [](const Data&, RenderGraphContext& context) { context.cmdBuffer->Dispatch(1, 1, 1); });
        graph.Compile();
        passed = passed && graph.ExecuteChecked(&cmd);
        passed = passed && cmd.dispatches == 2 && cmd.timestampWrites == 2;
        graph.Clear(); // Resolves the failed frame's query slot.
        passed = passed && device.queryReads == 0;
        graph.Clear(); // Resolves only the subsequent successful frame.
        passed = passed && device.queryReads == 1;
    }
    passed = passed && device.queryCreates == device.queryDestroys;
    lumencompare::items = std::move(savedItems);
    lumencompare::enabled = savedCaptureEnabled;
    lumencompare::passIndex = savedPassIndex;

    if (hadOld) prism::test::SetEnv("PRIMAL_RG_TIMESTAMPS", oldValue.c_str());
    else prism::test::UnsetEnv("PRIMAL_RG_TIMESTAMPS");
    return passed ? Engine::Test::TestResult::Passed : Engine::Test::TestResult::Failed;
}

Engine::Test::TestResult TestFullWidthImportIdentity() {
    MockRHIDevice device;
    RenderGraph graph(device);
    constexpr ResourceHandle slot = 17;
    constexpr ResourceHandle texture = (ResourceHandle{1} << 32) | slot;
    constexpr ResourceHandle replacement = (ResourceHandle{2} << 32) | slot;
    const auto bufferRG = graph.ImportBuffer("Constants", slot, BufferDesc{});
    // Independent pools may issue the same full handle (e.g. Metal slots).
    const auto sameSlot = graph.ImportTexture("ToneMapping_Output", slot, TextureDesc{});
    const auto sameSlotAlias = graph.ImportResource("FinalColor", slot);
    const auto sameBuffer = graph.ImportBuffer("ProbeLookup", slot, BufferDesc{});
    const auto textureRG = graph.ImportTexture("Lighting", texture, TextureDesc{});
    const auto aliasRG = graph.ImportResource("LightingForFusion", texture);
    const auto newRG = graph.ImportTexture("Replacement", replacement, TextureDesc{});
    const bool correct = sameSlot.index != bufferRG.index && sameSlotAlias.index == sameSlot.index &&
        sameBuffer.index == bufferRG.index && graph.GetResource(sameSlot)->GetType() == RGResourceType::Texture &&
        textureRG.index != bufferRG.index && aliasRG.index == textureRG.index &&
        newRG.index != textureRG.index && newRG.index != bufferRG.index &&
        graph.GetResource(textureRG)->GetPhysicalHandle() == texture;
    struct Data {};
    graph.AddPass<Data>("UseBothPools", RGPassType::Compute,
        [&](Data&, RenderGraphBuilder& builder) {
            builder.Read(sameSlot, ResourceState::ShaderResource);
            builder.Write(bufferRG, ResourceState::UnorderedAccess);
            builder.SideEffect();
        }, [](const Data&, RenderGraphContext&) {});
    graph.Compile();
    const auto& barriers = graph.GetPasses()[0]->GetBarriers();
    const bool typed = barriers.size() == 2 &&
        barriers[0].resource == slot && barriers[0].resourceType == ResourceType::Texture &&
        barriers[1].resource == slot && barriers[1].resourceType == ResourceType::Buffer;
    return correct && typed ? Engine::Test::TestResult::Passed : Engine::Test::TestResult::Failed;
}

Engine::Test::TestResult TestCommandBoundary() {
    const char* old = std::getenv("PRIMAL_RG_TIMESTAMPS");
    const std::string previous = old ? old : "";
    const bool hadOld = old != nullptr;
    prism::test::SetEnv("PRIMAL_RG_TIMESTAMPS", "1");
    bool passed = true;
    enum class Outcome { Success, ProducerFailure, SubmitFailure, ConsumerFailure };
    for (auto outcome : {Outcome::Success, Outcome::ProducerFailure, Outcome::SubmitFailure, Outcome::ConsumerFailure}) {
        MockRHIDevice device;
        device.timestampsAvailable = true;
        MockRHICommandBuffer first(device), second(device);
        RenderGraph graph(device);
        struct Data {};
        auto setup = [](Data&, RenderGraphBuilder& builder) { builder.SideEffect(); };
        graph.AddPass<Data>("Producer", RGPassType::Compute, setup, [&](const Data&, RenderGraphContext& ctx) {
            passed &= ctx.cmdBuffer == &first;
            ctx.cmdBuffer->Dispatch(1, 1, 1);
            if (outcome == Outcome::ProducerFailure) ctx.Fail();
        });
        graph.AddPass<Data>("Consumer", RGPassType::Compute, setup, [&](const Data&, RenderGraphContext& ctx) {
            passed &= ctx.cmdBuffer == &second;
            ctx.cmdBuffer->Dispatch(1, 1, 1);
            if (outcome == Outcome::ConsumerFailure) ctx.Fail();
        });
        graph.Compile();
        unsigned boundaries = 0;
        const auto next = [&]() -> RHICommandBuffer* {
            ++boundaries;
            passed &= first.dispatches == 1 && first.timestampWrites == 2 && second.dispatches == 0;
            return outcome == Outcome::SubmitFailure ? nullptr : &second;
        };
        passed &= !graph.ExecuteChecked(&first, 2, next) && !graph.ExecuteChecked(&first, 1, {});
        passed &= graph.ExecuteChecked(&first, 1, next) == (outcome == Outcome::Success);
        passed &= boundaries == unsigned(outcome != Outcome::ProducerFailure);
        passed &= first.timestampResets == 1 && second.timestampResets == 0;
        passed &= first.dispatches == 1;
        passed &= second.dispatches == unsigned(outcome == Outcome::Success || outcome == Outcome::ConsumerFailure);
        if (outcome == Outcome::Success) passed &= second.timestampWrites == 2;
    }
    if (hadOld) prism::test::SetEnv("PRIMAL_RG_TIMESTAMPS", previous.c_str());
    else prism::test::UnsetEnv("PRIMAL_RG_TIMESTAMPS");
    return passed ? Engine::Test::TestResult::Passed : Engine::Test::TestResult::Failed;
}

int main() {
    std::vector<Engine::Test::TestCase> tests = {
        {"CommandBoundary", TestCommandBoundary, "One query sequence across two commands, including failed continuations"},
        {"FullWidthImportIdentity", TestFullWidthImportIdentity, "Buffer and texture pool slots have distinct physical identities"},
        {"BasicGraphBuild", TestBasicGraphBuild, "Tests basic render graph construction and execution"},
        {"ResourceDependency", TestResourceDependency, "Tests resource dependency between passes"},
        {"PassCulling", TestPassCulling, "Tests pass culling logic"},
        {"MemoryAliasing", TestMemoryAliasing, "Tests resource memory aliasing"},
        {"ResourceHandleNamespaces", TestResourceHandleNamespaces,
         "Tests pooling and barrier state when texture and buffer handles have the same value"},
        {"TrackedTextureCompletion", TestTrackedTextureCompletion,
         "Same-layout reuse and slot-specific completion govern transient retirement"},
        {"TimestampPolicy", TestTimestampPolicy, "Exact-0 disables every query operation and preserves dispatches"},
        {"TimestampReadValidation", TestTimestampReadValidation, "Reject failed, partial and stale reads; sum repeated pass timings"},
        {"CheckedExecutionFailureAndRecovery", TestCheckedExecutionFailureAndRecovery,
         "A failed producer closes its render pass, blocks consumers and recovers on the next graph"}
    };

    Engine::Test::TestStats stats;
    std::cout << "Running RenderGraph Tests..." << std::endl;

    for (const auto& test : tests) {
        std::cout << "[RUNNING] " << test.name << "..." << std::endl;
        auto result = test.func();
        if (result == Engine::Test::TestResult::Passed) {
            std::cout << "[PASSED] " << test.name << std::endl;
            stats.passedTests++;
        } else {
            std::cout << "[FAILED] " << test.name << std::endl;
            stats.failedTests++;
        }
        stats.totalTests++;
    }

    std::cout << "Test Summary: " << stats.passedTests << " passed, " << stats.failedTests << " failed." << std::endl;
    return stats.failedTests == 0 ? 0 : 1;
}

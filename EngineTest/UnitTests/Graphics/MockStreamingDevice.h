#pragma once

#include "Engine/Graphics/RHI/Core/RHIDevice.h"
#include "Engine/Graphics/RHI/Core/RHICommand.h"
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace prism::graphics {

// CPU-backed streaming mock. Derived lifetime tests also track non-buffer handles.
class MockRHIDeviceForStreaming : public rhi::RHIDeviceBase {
public:
    std::unordered_map<uint64_t, std::vector<uint8_t>> bufferStorage_;
    uint64_t nextBufferHandle_ = 2000;
    rhi::DeviceInfo deviceInfo_;
    bool valid_ = true;
    u32 failAt{}, createCalls{};
    bool failUpload{}, doubleDestroy{};
    rhi::RHIGarbageCollector gc_;

    MockRHIDeviceForStreaming() {
        std::strncpy(deviceInfo_.deviceName, "MockStreamingDevice", sizeof(deviceInfo_.deviceName) - 1);
    }

    ~MockRHIDeviceForStreaming() override = default;

    bool IsValid() const override { return valid_; }
    const rhi::DeviceInfo& GetDeviceInfo() const override { return deviceInfo_; }
    const rhi::DeviceDesc& GetDesc() const override { static rhi::DeviceDesc desc; return desc; }

    void WaitIdle() const override {}
    void Shutdown() override { valid_ = false; }
    bool Submit(const rhi::QueueSubmitInfo&) override { return true; }
    rhi::SyncHandle CreateSync() override { return (rhi::SyncHandle)1; }
    bool WaitForSync(rhi::SyncHandle, u32) override { return true; }
    void DestroySync(rhi::SyncHandle) override {}
    rhi::QueryPoolHandle CreateQueryPool(const rhi::QueryPoolDesc&) override { return rhi::handles::INVALID_QUERY_POOL; }
    void DestroyQueryPool(rhi::QueryPoolHandle) override {}
    bool GetQueryPoolResults(rhi::QueryPoolHandle, u32, u32, void*, size_t) override { return false; }
    rhi::SamplerHandle CreateSampler(const rhi::SamplerDesc&) override { return (rhi::SamplerHandle)1; }
    void DestroySampler(rhi::SamplerHandle) override {}
    rhi::DescriptorSetLayoutHandle CreateDescriptorSetLayout(const rhi::DescriptorSetLayoutDesc&) override { return (rhi::DescriptorSetLayoutHandle)1; }
    void DestroyDescriptorSetLayout(rhi::DescriptorSetLayoutHandle) override {}
    rhi::PipelineLayoutHandle CreatePipelineLayout(const rhi::PipelineLayoutDesc&) override { return (rhi::PipelineLayoutHandle)1; }
    void DestroyPipelineLayout(rhi::PipelineLayoutHandle) override {}
    rhi::DescriptorSetHandle CreateDescriptorSet(const rhi::DescriptorSetDesc&) override { return (rhi::DescriptorSetHandle)1; }
    void DestroyDescriptorSet(rhi::DescriptorSetHandle) override {}
    void UpdateDescriptorSets(u32, const rhi::WriteDescriptorSet*) override {}
    rhi::RHISwapChain* CreateSwapChain(const rhi::SwapChainDesc&) override { return nullptr; }
    void DestroySwapChain(rhi::RHISwapChain*) override {}
    rhi::ResourceHandle CreateBuffer(const rhi::BufferDesc& desc) override {
        if (++createCalls == failAt) return rhi::handles::INVALID_RESOURCE;
        rhi::ResourceHandle handle = (rhi::ResourceHandle)++nextBufferHandle_;
        bufferStorage_[(uint64_t)handle].resize(desc.size);
        return handle;
    }
    rhi::ResourceHandle CreateTexture(const rhi::TextureDesc&) override { return (rhi::ResourceHandle)1; }
    rhi::ResourceHandle CreateTextureView(const rhi::TextureViewDesc&) override { return (rhi::ResourceHandle)1; }
    rhi::ShaderHandle CreateShader(const void*, size_t, rhi::ShaderStage, const char*) override { return (rhi::ShaderHandle)1; }
    rhi::PipelineHandle CreateGraphicsPipeline(const rhi::GraphicsPipelineDesc&) override { return (rhi::PipelineHandle)1; }
    rhi::PipelineHandle CreateComputePipeline(const rhi::ComputePipelineDesc&) override { return (rhi::PipelineHandle)1; }
    rhi::RenderPassHandle CreateRenderPass(const rhi::RenderPassDesc&) override { return rhi::handles::INVALID_RENDER_PASS; }
    void DestroyRenderPass(rhi::RenderPassHandle) override {}
    rhi::CommandBufferHandle CreateCommandBuffer(rhi::CommandQueueType) override { return rhi::handles::INVALID_COMMAND_BUFFER; }
    void DestroyCommandBuffer(rhi::CommandBufferHandle) override {}
    void DestroyBuffer(rhi::ResourceHandle handle) override {
        if (!bufferStorage_.erase((uint64_t)handle)) doubleDestroy = true;
    }
    void DestroyTexture(rhi::ResourceHandle) override {}
    void DestroyShader(rhi::ShaderHandle) override {}
    void DestroyPipeline(rhi::PipelineHandle) override {}
    void* MapBuffer(rhi::ResourceHandle handle, u64 offset, u64 size) override {
        auto it = bufferStorage_.find((uint64_t)handle);
        if (it != bufferStorage_.end() && offset + size <= it->second.size()) {
            return it->second.data() + offset;
        }
        return nullptr;
    }
    void UnmapBuffer(rhi::ResourceHandle) override {}
    bool UpdateBufferData(rhi::ResourceHandle h, const void* data, u64 size, u64 offset) override {
        auto* dst = MapBuffer(h, offset, size);
        if (!dst || failUpload) return false;
        std::memcpy(dst, data, size);
        return true;
    }
    double GetTimestampPeriod() const override { return 1.0; }
    rhi::RHIGarbageCollector& GetGarbageCollector() override { return gc_; }
    // stale-test port: pure virtuals added to RHIDeviceBase after the Dawn era
    void SetBufferDirtySize(rhi::ResourceHandle, u64) override {}
    rhi::RHIPlatform GetPlatform() const override { return rhi::RHIPlatform::Unknown; }
};

} // namespace prism::graphics

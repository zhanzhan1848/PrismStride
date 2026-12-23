#pragma once

#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace p6 {
using namespace primal::graphics::rhi;

// One immutable table + descriptor snapshot per outstanding submission.
// Each invocation reads an actual texel, including the fallback for a missing page.
struct PageSample {
    using Table = std::array<uint32_t, 85 * 2>;
    using Results = std::array<uint32_t, 85 * 4>;

    bool init(RHIDeviceBase* device, const char* shaderDir) {
        device_ = device;
        if (device->GetPlatform() == RHIPlatform::Metal) {
            shader_ = device->CreateShader(msl_, sizeof(msl_) - 1, ShaderStage::Compute, "samplePages");
        } else {
            const char* file = device->GetPlatform() == RHIPlatform::Vulkan
                ? "/VTPageSample.spv" : "/VTPageSample.dxil";
            std::ifstream stream(std::string(shaderDir) + file, std::ios::binary | std::ios::ate);
            if (!stream || stream.tellg() <= 0) return false;
            std::vector<char> bytes(static_cast<size_t>(stream.tellg()));
            if (!stream.seekg(0).read(bytes.data(), bytes.size())) return false;
            shader_ = device->CreateShader(bytes.data(), bytes.size(), ShaderStage::Compute, "main");
        }
        if (shader_ == handles::INVALID_SHADER) return false;

        DescriptorSetLayoutBinding bindings[6]{};
        for (uint32_t i = 0; i < 4; ++i)
            bindings[i] = {i, DescriptorType::SampledImage, 1, ShaderStage::Compute};
        bindings[4] = {4, DescriptorType::UniformBuffer, 1, ShaderStage::Compute};
        bindings[5] = {5, DescriptorType::StorageBuffer, 1, ShaderStage::Compute};
        setLayout_ = device->CreateDescriptorSetLayout({6, bindings});
        if (setLayout_ == handles::INVALID_DESCRIPTOR_SET_LAYOUT) return false;
        layout_ = device->CreatePipelineLayout({1, &setLayout_});
        if (layout_ == handles::INVALID_PIPELINE_LAYOUT) return false;
        ComputePipelineDesc pipeline{};
        pipeline.computeShader = shader_;
        pipeline.layout = layout_;
        pipeline.threadGroupSize = {32, 1, 1};
        pipeline_ = device->CreateComputePipeline(pipeline);
        set_ = device->CreateDescriptorSet({setLayout_});
        cmd_ = device->CreateCommandBuffer(CommandQueueType::Graphics);

        BufferDesc desc{};
        desc.type = BufferType::Constant;
        desc.size = tableBytes;
        desc.usage = desc.memoryUsage = GPUMemoryUsage::Dynamic;
        desc.bindFlags = uint32_t(BufferUsageFlags::Uniform);
        desc.name = "VT.SampleTable";
        table_ = device->CreateBuffer(desc);
        desc.type = BufferType::Raw;
        desc.size = sizeof(Results);
        desc.usage = desc.memoryUsage = GPUMemoryUsage::Static;
        desc.bindFlags = uint32_t(BufferUsageFlags::Storage | BufferUsageFlags::TransferSrc);
        desc.name = "VT.SampleResults";
        result_ = device->CreateBuffer(desc);
        desc.usage = desc.memoryUsage = GPUMemoryUsage::Readback;
        desc.bindFlags = uint32_t(BufferUsageFlags::TransferDst);
        desc.name = "VT.SampleReadback";
        readback_ = device->CreateBuffer(desc);
        return pipeline_ != handles::INVALID_PIPELINE && set_ != handles::INVALID_DESCRIPTOR_SET &&
               cmd_ != handles::INVALID_COMMAND_BUFFER && table_ != handles::INVALID_RESOURCE &&
               result_ != handles::INVALID_RESOURCE && readback_ != handles::INVALID_RESOURCE;
    }

    bool submit(const std::array<ResourceHandle,4>& blocks, const Table& table) {
        if (pending_) return false;
        // std140 and HLSL constant buffers pack two (slot+1,generation) pairs per uint4.
        std::array<uint32_t, 43 * 4> packed{};
        std::memcpy(packed.data(), table.data(), sizeof(table));
        if (!device_->UpdateBufferData(table_, packed.data(), tableBytes, 0)) return false;
        DescriptorImageInfo images[4]{};
        DescriptorBufferInfo mapping{table_, 0, tableBytes};
        DescriptorBufferInfo results{result_, 0, sizeof(Results)};
        WriteDescriptorSet writes[6]{};
        for (uint32_t i = 0; i < 4; ++i) {
            images[i].imageView = blocks[i];
            images[i].imageLayout = ResourceState::ShaderResource;
            writes[i] = {set_, i, 0, 1, DescriptorType::SampledImage, &images[i], nullptr};
        }
        writes[4] = {set_, 4, 0, 1, DescriptorType::UniformBuffer, nullptr, &mapping};
        writes[5] = {set_, 5, 0, 1, DescriptorType::StorageBuffer, nullptr, &results};
        device_->UpdateDescriptorSets(6, writes);

        auto* cb = GetCommandBuffer(cmd_);
        if (!cb || !cb->Reset() || !cb->Begin()) return false;
        cb->MemoryBarrier(PipelineStage::Host | PipelineStage::Transfer, PipelineStage::ComputeShader,
                          AccessFlag::HostWrite | AccessFlag::TransferWrite,
                          AccessFlag::UniformRead | AccessFlag::ShaderRead);
        if (device_->GetPlatform() == RHIPlatform::D3D12) {
            // Register the UAV state so CopyBuffer transitions to COPY_SOURCE.
            ResourceBarrier barrier;
            barrier.resource = result_;
            barrier.afterState = ResourceState::UnorderedAccess;
            cb->InsertBarrier(&barrier, 1);
        }
        cb->BindComputePipeline(pipeline_);
        cb->BindDescriptorSets(PipelineBindPoint::Compute, layout_, 0, 1, &set_, 0, nullptr);
        cb->Dispatch((85 + 31) / 32, 1, 1);
        cb->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                          AccessFlag::ShaderWrite, AccessFlag::TransferRead);
        cb->CopyBuffer(result_, readback_, 0, 0, sizeof(Results));
        cb->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                          AccessFlag::TransferWrite, AccessFlag::HostRead);
        pending_ = cb->End() && cb->Submit();
        return pending_;
    }

    bool finish(Results& out) {
        if (!pending_ || !GetCommandBuffer(cmd_)->WaitForCompletion()) return false;
        pending_ = false;
        auto* mapped = device_->MapBuffer(readback_, 0, sizeof(out));
        if (!mapped) return false;
        std::memcpy(out.data(), mapped, sizeof(out));
        device_->UnmapBuffer(readback_);
        return true;
    }

    void shutdown() {
        if (!device_) return;
        if (pending_) GetCommandBuffer(cmd_)->WaitForCompletion();
        device_->DestroyCommandBuffer(cmd_);
        device_->DestroyDescriptorSet(set_);
        device_->DestroyBuffer(readback_);
        device_->DestroyBuffer(result_);
        device_->DestroyBuffer(table_);
        device_->DestroyPipeline(pipeline_);
        device_->DestroyPipelineLayout(layout_);
        device_->DestroyDescriptorSetLayout(setLayout_);
        device_->DestroyShader(shader_);
        device_ = nullptr;
    }

private:
    static constexpr uint32_t tableBytes = 43 * 4 * sizeof(uint32_t);
    RHIDeviceBase* device_ = nullptr;
    ShaderHandle shader_ = handles::INVALID_SHADER;
    PipelineHandle pipeline_ = handles::INVALID_PIPELINE;
    PipelineLayoutHandle layout_ = handles::INVALID_PIPELINE_LAYOUT;
    DescriptorSetLayoutHandle setLayout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    DescriptorSetHandle set_ = handles::INVALID_DESCRIPTOR_SET;
    CommandBufferHandle cmd_ = handles::INVALID_COMMAND_BUFFER;
    ResourceHandle table_ = handles::INVALID_RESOURCE;
    ResourceHandle result_ = handles::INVALID_RESOURCE;
    ResourceHandle readback_ = handles::INVALID_RESOURCE;
    bool pending_ = false;

    static constexpr char msl_[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void samplePages(texture2d<float, access::read> atlas0 [[texture(0)]],
                        texture2d<float, access::read> atlas1 [[texture(1)]],
                        texture2d<float, access::read> atlas2 [[texture(2)]],
                        texture2d<float, access::read> atlas3 [[texture(3)]],
                        constant uint2* mapping [[buffer(4)]],
                        device uint4* samples [[buffer(5)]],
                        uint page [[thread_position_in_grid]]) {
    if (page >= 85u) return;
    uint side = page < 64u ? 8u : page < 80u ? 4u : page < 84u ? 2u : 1u;
    uint base = page < 64u ? 0u : page < 80u ? 64u : page < 84u ? 80u : 84u;
    uint2 xy = uint2((page-base) % side, (page-base) / side);
    uint2 pixel = uint2(37u,83u);
    uint id = page;
    uint2 entry = mapping[id];
    while (entry.x == 0u && side > 1u) {
        pixel = (pixel + (xy & 1u) * 128u) >> 1u;
        xy >>= 1u;
        base += side * side;
        side >>= 1u;
        id = base + xy.y * side + xy.x;
        entry = mapping[id];
    }
    uint slot = entry.x - 1u;
    uint2 texel = uint2(slot & 3u, (slot >> 2u) & 3u) * 136u + 4u + pixel;
    float4 rgba = 0.0f;
    switch (slot >> 4u) {
        case 0u: rgba = atlas0.read(texel); break;
        case 1u: rgba = atlas1.read(texel); break;
        case 2u: rgba = atlas2.read(texel); break;
        case 3u: rgba = atlas3.read(texel); break;
    }
    uint4 q = uint4(round(rgba * 255.0f));
    uint color = q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
    samples[page] = uint4(color, id, slot, entry.y);
}
)MSL";
};

} // namespace p6

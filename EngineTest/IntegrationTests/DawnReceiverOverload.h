#pragma once
#include "Engine/Graphics/RHI/Platforms/Dawn/DawnCommandBuffer.h"
#include "Engine/Graphics/RHI/Platforms/Dawn/DawnDevice.h"
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace primal::tests::dawn_sponza {

// Limited-tier P5B coverage. The normal integration needs eight storage
// buffers. Only the opt-in, single-slot replay needs a ninth binding.
class DawnReceiverOverload {
    using Words = std::array<u32, 16>; // counters, padding, ReceiverHistory
    graphics::rhi::ResourceHandle table_ = graphics::rhi::handles::INVALID_RESOURCE;
    graphics::rhi::PipelineHandle passes_[2] = {
        graphics::rhi::handles::INVALID_PIPELINE, graphics::rhi::handles::INVALID_PIPELINE};
    bool armed_ = false;

    bool Read(graphics::rhi::DawnDevice& device, Words& words) const {
        using namespace graphics::rhi;
        BufferDesc desc{};
        desc.size = sizeof(words);
        desc.memoryUsage = GPUMemoryUsage::Readback;
        auto staging = device.CreateBuffer(desc);
        auto handle = device.CreateCommandBuffer(CommandQueueType::Graphics);
        auto* cmd = device.GetCommandBuffer(handle);
        cmd->Begin();
        cmd->CopyBuffer(table_, staging, 0, 0, sizeof(words));
        cmd->End();
        QueueSubmitInfo submission{};
        submission.cmdBuffer = handle;
        device.Submit(submission);
        const bool done = cmd->WaitForCompletion();
        device.DestroyCommandBuffer(handle);
        const auto* src = done ? device.MapBuffer(staging, 0, sizeof(words)) : nullptr;
        if (src) {
            std::memcpy(words.data(), src, sizeof(words));
            device.UnmapBuffer(staging);
        }
        device.DestroyBuffer(staging);
        return src != nullptr;
    }

public:
    static bool Requested() {
        const char* mode = std::getenv("PRIMAL_P5B_FALLBACK");
        return mode && !std::strcmp(mode, "1");
    }

    bool Initialize(graphics::rhi::DawnDevice& device, const std::string& src,
                    graphics::rhi::ComputePipelineDesc desc) {
        using namespace graphics::rhi;
        BufferDesc buffer{};
        buffer.size = sizeof(Words);
        buffer.type = BufferType::Raw;
        buffer.memoryUsage = GPUMemoryUsage::Static;
        buffer.bindFlags = static_cast<u32>(BufferUsageFlags::Storage | BufferUsageFlags::TransferSrc |
                                            BufferUsageFlags::TransferDst);
        table_ = device.CreateBuffer(buffer);
        if (table_ == handles::INVALID_RESOURCE) return false;
        for (u32 i = 0; i < 2; ++i) {
            desc.computeShader = device.CreateShader(src.data(), src.size(), ShaderStage::Compute,
                                                    i ? "publish_receiver" : "request_receiver");
            if (desc.computeShader == handles::INVALID_SHADER) return false;
            desc.threadGroupSize = {i ? 1u : 64u, 1, 1};
            passes_[i] = device.CreateComputePipeline(desc);
            device.DestroyShader(desc.computeShader);
            if (passes_[i] == handles::INVALID_PIPELINE) return false;
        }
        return true;
    }

    void Shutdown(graphics::rhi::DawnDevice& device) {
        using namespace graphics::rhi;
        for (auto pass : passes_) if (pass != handles::INVALID_PIPELINE) device.DestroyPipeline(pass);
        if (table_ != handles::INVALID_RESOURCE) device.DestroyBuffer(table_);
    }

    void Bind(graphics::rhi::DawnDevice& device, graphics::rhi::WriteDescriptorSet (&writes)[11]) const {
        using namespace graphics::rhi;
        DescriptorBufferInfo buffer{table_, 0, sizeof(Words)};
        const bool active = table_ != handles::INVALID_RESOURCE;
        if (active) writes[10] = {writes[0].dstSet, 10, 0, 1, DescriptorType::StorageBuffer, nullptr, &buffer};
        device.UpdateDescriptorSets(active ? 11 : 10, writes);
    }

    bool Armed() const { return armed_; }
    void Record(graphics::rhi::DawnCommandBuffer& cmd, graphics::rhi::PipelineLayoutHandle layout,
                graphics::rhi::DescriptorSetHandle* sets, u32 tiles) {
        using namespace graphics::rhi;
        // Dawn starts a fresh compute pass on BindComputePipeline.
        for (u32 i = 0; i < 2; ++i) {
            cmd.BindComputePipeline(passes_[i]);
            cmd.BindDescriptorSets(PipelineBindPoint::Compute, layout, 0, 2, sets, 0, nullptr);
            cmd.Dispatch(i ? 1u : tiles, 1, 1);
        }
        armed_ = false;
    }

    template<class GI, class Render>
    bool Verify(GI& gi, graphics::rhi::DawnDevice& device, Render render, std::ostringstream& json) {
        const auto& tier = gi.Tier();
        const bool limited = tier.maxStorageBuffersPerStage == 8;
        gi.InvalidateBounceHistory();
        const auto control = render();
        gi.InvalidateBounceHistory(); // same phase, same rays, no automatic history reuse
        Words words{};
        bool ok = limited || device.UpdateBufferData(table_, words.data(), sizeof(words));
        armed_ = !limited && ok;
        const auto replay = render();
        if (!limited) {
            ok &= Read(device, words) && words[0] > 1 && words[1] && words[2] == 1 &&
                  words[3] == 1 && words[4] == words[0] - 1;
        }
        ok &= control.indirectRadiance[0] > 0.f && !device.IsDeviceLost() &&
              !device.GetValidationErrorCount() && !device.IsSoftwareAdapter();
        for (u32 i = 0; i < 3; ++i) {
            ok &= std::abs(control.direct[i] - replay.direct[i]) <= 1.e-6f &&
                  std::abs(control.indirectRadiance[i] - replay.indirectRadiance[i]) <= 1.e-6f;
        }
        json << "{\"passed\":" << (ok ? "true" : "false") << ",\"tier\":\"" << tier.name
             << "\",\"config\":{\"bounceSamples\":" << tier.bounceSamples
             << "},\"limits\":{\"maxStorageBuffersPerShaderStage\":" << tier.maxStorageBuffersPerStage
             << "},\"p5b\":{\"route\":\"" << (limited ? "binding-limit" : "table-full")
             << "\",\"capacity\":" << (limited ? 0 : 1) << ",\"requests\":" << words[0]
             << ",\"published\":" << words[2] << ",\"hits\":" << words[3] << ",\"full\":" << words[4]
             << ",\"directR\":" << control.direct[0] << ",\"fallbackDirectR\":" << replay.direct[0]
             << ",\"oneBounceR\":" << control.indirectRadiance[0]
             << ",\"fallbackR\":" << replay.indirectRadiance[0]
             << ",\"validationErrors\":" << device.GetValidationErrorCount() << "}}";
        return ok;
    }
};

} // namespace primal::tests::dawn_sponza

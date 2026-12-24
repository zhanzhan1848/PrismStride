#pragma once

#include "Engine/Graphics/RHI/Core/RHITypes.h"

namespace prism::test::sponza {
struct ImmediateResult {
    const char* failure{};
    bool unconfirmed{};
};

// All resources referenced by record must stay alive until successful completion
// or a confirmed drain. Signal can fail after D3D12 executed the command list.
template<class Device, class Lookup, class Record, class Track>
[[nodiscard]] ImmediateResult RunImmediate(Device& device, Lookup lookup, graphics::rhi::CommandQueueType queue,
                                           Record record, Track track) {
    using namespace graphics::rhi;
    const auto handle = device.CreateCommandBuffer(queue);
    if (handle == handles::INVALID_COMMAND_BUFFER) return {"CreateCommandBuffer"};
    auto finish = [&](const char* stage) {
        device.DestroyCommandBuffer(handle);
        return ImmediateResult{stage};
    };
    auto* cmd = lookup(handle);
    if (!cmd) return finish("GetCommandBuffer");
    if (!cmd->Reset()) return finish("Reset");
    if (!cmd->Begin()) return finish("Begin");
    record(cmd);
    if (!cmd->End()) return finish("End");
    track(true);
    const bool submitted = cmd->Submit(0);
    const bool completed = submitted && cmd->WaitForCompletion();
    track(false);
    if (completed && device.IsDeviceRemoved()) return {"DeviceRemoved", true};
    if (completed) return finish(nullptr);
    const auto* stage = submitted ? "WaitForCompletion" : "Submit";
    if (!device.WaitIdleConfirmed() || device.IsDeviceRemoved()) return {stage, true};
    return finish(stage);
}

struct TextureUploadResult {
    graphics::rhi::ResourceHandle texture;
    const char* failure{};
    bool unconfirmed{};
};

// The CPU fixture injects failures through the same narrow RHI calls as the
// native Sponza host. Never expose the texture before all mips are complete.
template<class Device, class Lookup, class Audit>
[[nodiscard]] TextureUploadResult UploadRgba8(Device& device, Lookup lookup, Audit* audit,
                                             int width, int height, const unsigned char* pixels,
                                             graphics::rhi::DataFormat format) {
    using namespace graphics::rhi;
    ResourceHandle texture = handles::INVALID_RESOURCE;
    ResourceHandle staging = handles::INVALID_RESOURCE;
    const auto release = [&] {
        if (staging != handles::INVALID_RESOURCE) device.DestroyBuffer(staging);
    };
    const auto fail = [&](const char* stage, bool unconfirmed = false) {
        if (audit) ++audit->errors;
        if (!unconfirmed) {
            release();
            if (texture != handles::INVALID_RESOURCE) device.DestroyTexture(texture);
        }
        return TextureUploadResult{handles::INVALID_RESOURCE, stage, unconfirmed};
    };
    if (!pixels || width <= 0 || height <= 0 ||
        (format != DataFormat::RGBA8_UNorm && format != DataFormat::RGBA8_sRGB))
        return fail("input");

    TextureDesc desc{};
    desc.size = {u32(width), u32(height), 1};
    desc.format = format;
    desc.type = TextureType::Texture2D;
    for (auto side = (std::max)(width, height); side > 1; side /= 2) ++desc.mipLevels;
    desc.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest | TextureUsage::CopySource;
    if (audit) {
        ++audit->textureCalls;
        audit->textureDestination = true;
    }
    texture = device.CreateTexture(desc);
    if (audit) audit->textureDestination = false;
    if (texture == handles::INVALID_RESOURCE) return fail("CreateTexture");

    BufferDesc buffer{};
    buffer.size = u64(width) * u64(height) * 4;
    buffer.type = BufferType::Raw;
    buffer.memoryUsage = GPUMemoryUsage::Dynamic;
    buffer.name = "TexStaging";
    if (audit) audit->textureStaging = true;
    staging = device.CreateBuffer(buffer);
    const bool updated = staging != handles::INVALID_RESOURCE &&
                         device.UpdateBufferData(staging, pixels, buffer.size, 0);
    if (audit) audit->textureStaging = false;
    if (staging == handles::INVALID_RESOURCE) return fail("CreateBuffer");
    if (!updated) return fail("UpdateBufferData");

    const auto result = RunImmediate(device, lookup, CommandQueueType::Graphics, [&](auto* cmd) {
        BufferTextureCopyRegion region{};
        region.imageExtent = {u32(width), u32(height), 1};
        cmd->CopyBufferToTexture(staging, texture, &region, 1);
        if (desc.mipLevels > 1) cmd->GenerateMipmaps(texture);
    }, [&](bool active) {
        if (audit) audit->command = active ? &audit->texture : nullptr;
    });
    if (result.failure) return fail(result.failure, result.unconfirmed);
    release();
    return {texture};
}
} // namespace prism::test::sponza

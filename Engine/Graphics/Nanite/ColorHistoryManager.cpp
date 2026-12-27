#include "ColorHistoryManager.h"
#include "../RHI/Core/RHIDevice.h"
#include "../RHI/Core/RHICommand.h"
#include <iostream>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::nanite {

ColorHistoryManager::~ColorHistoryManager() {
    Shutdown();
}

bool ColorHistoryManager::Initialize(rhi::RHIDeviceBase* device, const Config& config) {
    if (initialized_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ColorHistoryManager] Already initialized" << std::endl;
        return false;
    }

    if (!device) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ColorHistoryManager] Invalid device pointer" << std::endl;
        return false;
    }

    device_ = device;
    config_ = config;

    // Validate configuration
    if (config_.buffer_count < 2 || config_.buffer_count > color_buffers_.size()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ColorHistoryManager] Invalid buffer count: " << config_.buffer_count
                  << " (must be 2-" << color_buffers_.size() << ")" << std::endl;
        return false;
    }

//    std::cout << "[ColorHistoryManager] Initializing..." << std::endl;
//    std::cout << "  Resolution: " << config_.width << "x" << config_.height << std::endl;
//    std::cout << "  Format: " << static_cast<int>(config_.format) << std::endl;
//    std::cout << "  Buffer Count: " << config_.buffer_count << std::endl;

    if (!CreateColorResources()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ColorHistoryManager] Failed to create color resources" << std::endl;
        return false;
    }

    initialized_ = true;
//    std::cout << "[ColorHistoryManager] Initialized successfully" << std::endl;

    return true;
}

void ColorHistoryManager::ReleaseTextures() {
    for (auto& buffer : color_buffers_) {
        if (buffer.texture != rhi::handles::INVALID_RESOURCE) device_->DestroyTexture(buffer.texture);
        buffer = {};
    }
    current_write_index_ = 0;
}

bool ColorHistoryManager::Resize(u32 width, u32 height) {
    std::lock_guard<std::mutex> lock(mutex_);
    ReleaseTextures();
    config_.width = width;
    config_.height = height;
    return CreateColorResources();
}

void ColorHistoryManager::Shutdown() {
    if (!device_) return;

    std::lock_guard<std::mutex> lock(mutex_);

    ReleaseTextures();
    initialized_ = false;
    device_ = nullptr;
}

bool ColorHistoryManager::CreateColorResources() {
//    std::cout << "[ColorHistoryManager] Creating color resources..." << std::endl;

    // Create color textures for each buffer
    for (size_t i = 0; i < config_.buffer_count; ++i) {
        rhi::TextureDesc colorDesc{};
        colorDesc.size = { config_.width, config_.height, 1 };
        colorDesc.format = config_.format;
        colorDesc.type = rhi::TextureType::Texture2D;
        colorDesc.mipLevels = 1; // Single mip level for color history
        colorDesc.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::ShaderResource | rhi::TextureUsage::CopyDest;

        color_buffers_[i].texture = device_->CreateTexture(colorDesc);
        if (color_buffers_[i].texture == rhi::handles::INVALID_RESOURCE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[ColorHistoryManager] Failed to create color texture " << i << std::endl;
            return false;
        }

        color_buffers_[i].frame_index = 0xFFFFFFFF;
        color_buffers_[i].is_valid = false;

//        std::cout << "  Created color buffer " << i << std::endl;
    }

    return true;
}

bool ColorHistoryManager::StoreCurrentFrameColor(rhi::ResourceHandle color_texture,
                                                rhi::RHICommandBuffer* cmd_buffer,
                                                u32 frame_index) {
    if (!initialized_ || !cmd_buffer) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ColorHistoryManager] Not initialized or invalid command buffer" << std::endl;
        return false;
    }

    if (color_texture == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ColorHistoryManager] Invalid source color texture" << std::endl;
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    // Determine which buffer to write to (round-robin through buffers)
    u32 write_index = frame_index % config_.buffer_count;

    // Copy current color to history buffer
    if (!CopyColorTexture(color_texture, color_buffers_[write_index].texture, cmd_buffer)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ColorHistoryManager] Failed to copy color texture to buffer " << write_index << std::endl;
        return false;
    }

    // Update buffer metadata
    color_buffers_[write_index].frame_index = frame_index;
    color_buffers_[write_index].is_valid = true;
    current_write_index_ = write_index;

    return true;
}

ColorHistoryManager::ColorBuffer ColorHistoryManager::GetPreviousFrameColor(u32 frame_index) const {
    std::lock_guard<std::mutex> lock(mutex_);

    if (!initialized_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ColorHistoryManager] Not initialized" << std::endl;
        return {};
    }

    // CRITICAL: Use 2-frame delay for triple-buffer safety.
    // In a triple-buffered GPU pipeline, Frame N-1's StoreCurrentFrameColor
    // GPU command may still be in-flight when Frame N reads it.
    // Reading from Frame N-2 guarantees the GPU copy has completed
    // (the buffer is no longer being written to by any in-flight frame).
    u32 prev_frame_index = (frame_index >= 2) ? frame_index - 2 : 0;
    u32 prev_buffer_index = prev_frame_index % config_.buffer_count;

    const auto& buffer = color_buffers_[prev_buffer_index];

    // Validate that this buffer actually contains the target frame
    if (buffer.frame_index != prev_frame_index || !buffer.is_valid) {
        // Fallback: try 1-frame delay if 2-frame data isn't available yet (warmup)
        if (frame_index >= 1) {
            u32 fallback_index = (frame_index - 1) % config_.buffer_count;
            const auto& fallback_buffer = color_buffers_[fallback_index];
            if (fallback_buffer.is_valid) {
                return fallback_buffer;
            }
        }
        return {};
    }

    return buffer;
}

ColorHistoryManager::ColorBuffer ColorHistoryManager::GetCurrentFrameColor(u32 frame_index) const {
    std::lock_guard<std::mutex> lock(mutex_);

    if (!initialized_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ColorHistoryManager] Not initialized" << std::endl;
        return {};
    }

    u32 current_buffer_index = frame_index % config_.buffer_count;
    return color_buffers_[current_buffer_index];
}

bool ColorHistoryManager::IsPreviousFrameColorAvailable(u32 frame_index) const {
    auto prev_color = GetPreviousFrameColor(frame_index);
    return prev_color.is_valid && prev_color.texture != rhi::handles::INVALID_RESOURCE;
}

bool ColorHistoryManager::CopyColorTexture(rhi::ResourceHandle source,
                                          rhi::ResourceHandle destination,
                                          rhi::RHICommandBuffer* cmd_buffer) {
    if (!device_ || !cmd_buffer) {
        return false;
    }

    if (source == rhi::handles::INVALID_RESOURCE || destination == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ColorHistoryManager] CopyColorTexture: invalid texture handles" << std::endl;
        return false;
    }

    // T4.6.5 part 36: removed the explicit InsertBarrier here. The previous
    // code hardcoded `beforeState = RenderTarget` for the source, but the
    // texture's actual layout at this point is SHADER_READ_ONLY_OPTIMAL
    // (DeferredLighting output is read by FinalBlit as a SampledImage).
    // The mismatch fired VUID-VkImageMemoryBarrier-oldLayout-01197.
    // BlitTexture already calls TransitionImageLayout on both src and dst,
    // querying tex->GetCurrentLayout() for oldLayout — so the barriers
    // here were both wrong AND redundant.

    // Blit copy from source to destination
    rhi::TextureBlitRegion region{};
    region.srcSubresource = {0, 0, 1};
    region.srcOffsets[0] = {0, 0, 0};
    region.srcOffsets[1] = {static_cast<s32>(config_.width), static_cast<s32>(config_.height), 1};
    region.dstSubresource = {0, 0, 1};
    region.dstOffsets[0] = {0, 0, 0};
    region.dstOffsets[1] = {static_cast<s32>(config_.width), static_cast<s32>(config_.height), 1};

//    std::cout << "[ColorHistoryManager] CopyColorTexture: src=" << source
//              << " dst=" << destination
//              << " size=" << config_.width << "x" << config_.height << std::endl;

    cmd_buffer->BlitTexture(source, destination, &region, 1, rhi::FilterMode::Nearest);

    // P0-B（queue-submit 09600 定位）: BlitTexture 把 src 停在 TRANSFER_SRC、
    // dst 停在 TRANSFER_DST 且不回置。两者随后都被绑成 SampledImage（
    // 承诺 SHADER_READ_ONLY）——deferred 输出被下游反复采样，history 槽
    // 下帧被 TAA/SSGI/SPGI 读。补回置 barrier：后端按 tracked 解析，
    // 恰好各发一次 XFER_SRC→SRO / XFER_DST→SRO。
    {
        rhi::ResourceBarrier rb[2]{};
        rb[0].resource = source;
        rb[0].beforeState = rhi::ResourceState::ShaderResource;
        rb[0].afterState  = rhi::ResourceState::ShaderResource;
        rb[0].subresource = 0xFFFFFFFF;
        rb[0].queueFamily = 0xFFFFFFFF;
        rb[1].resource = destination;
        rb[1].beforeState = rhi::ResourceState::CopyDest;
        rb[1].afterState  = rhi::ResourceState::ShaderResource;
        rb[1].subresource = 0xFFFFFFFF;
        rb[1].queueFamily = 0xFFFFFFFF;
        cmd_buffer->InsertBarrier(rb, 2);
    }

    return true;
}

} // namespace prism::graphics::nanite

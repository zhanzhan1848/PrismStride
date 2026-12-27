#pragma once

#include "CommonHeaders.h"
#include "../RHI/Core/RHITypes.h"
#include <array>
#include <mutex>

namespace prism::graphics::rhi {
    class RHIDeviceBase;
    class RHICommandBuffer;
}

namespace prism::graphics::nanite {

/**
 * @brief Depth History Manager for Triple-Buffered Depth Management
 * @details Manages three frame buffers for depth history to support temporal HZB occlusion culling
 *
 * Architecture:
 * - Frame N: Current frame rendering (writes to current depth)
 * - Frame N-1: Previous frame depth (used for HZB testing)
 * - Frame N-2: Two frames ago (being prepared for next cycle)
 *
 * This triple-buffering ensures that we always have valid previous frame depth data
 * while avoiding synchronization issues between rendering and HZB generation.
 */
class DepthHistoryManager {
public:
    /**
     * @brief Configuration for depth history management
     */
    struct Config {
        u32 width;           // Depth buffer width
        u32 height;          // Depth buffer height
        rhi::DataFormat format;  // Depth format (default: R32_Float for HZB compatibility)
        u32 buffer_count;    // Number of buffers (default: 3 for triple buffering)

        Config() : width(1920), height(1080), format(rhi::DataFormat::R32_Float), buffer_count(3) {}
    };

    /**
     * @brief Depth buffer handle with frame metadata
     */
    struct DepthBuffer {
        rhi::ResourceHandle texture{ rhi::handles::INVALID_RESOURCE };
        u32 frame_index{ 0xFFFFFFFF };     // Frame this buffer represents
        bool is_valid{ false };            // Whether data is valid
    };

    DepthHistoryManager() = default;
    ~DepthHistoryManager();

    /**
     * @brief Initialize the depth history manager
     */
    bool Initialize(rhi::RHIDeviceBase* device, const Config& config);

    /**
     * @brief Shutdown and cleanup resources
     */
    void Shutdown();
    bool Resize(u32 width, u32 height);

    /**
     * @brief Store current frame depth buffer
     * @param depth_texture Current frame depth texture
     * @param cmd_buffer Command buffer for copy operations
     * @param frame_index Current frame index
     */
    bool StoreCurrentFrameDepth(rhi::ResourceHandle depth_texture,
                                rhi::RHICommandBuffer* cmd_buffer,
                                u32 frame_index);

    /**
     * @brief Get previous frame depth buffer for HZB testing
     * @param frame_index Current frame index (used to determine which buffer is "previous")
     */
    DepthBuffer GetPreviousFrameDepth(u32 frame_index) const;

    /**
     * @brief Get current frame depth buffer (for debugging)
     */
    DepthBuffer GetCurrentFrameDepth(u32 frame_index) const;

    /**
     * @brief Check if previous frame depth is available
     */
    bool IsPreviousFrameDepthAvailable(u32 frame_index) const;

    /**
     * @brief Get current configuration
     */
    const Config& GetConfig() const { return config_; }

    /**
     * @brief Check if manager is initialized
     */
    bool IsInitialized() const { return initialized_; }

    /**
     * @brief Get buffer count
     */
    u32 GetBufferCount() const { return static_cast<u32>(depth_buffers_.size()); }

    // Retract only the CPU frame stamps. The textures never left this ring.
    struct FrameHistory {
        struct Stamp { u32 frame; bool valid; };
        std::array<Stamp, 3> stamps{};
        u32 writeIndex{};
    };
    FrameHistory CaptureFrameHistory() const {
        std::lock_guard lock(mutex_);
        FrameHistory history;
        history.writeIndex = current_write_index_;
        for (u32 i = 0; i < depth_buffers_.size(); ++i)
            history.stamps[i] = {depth_buffers_[i].frame_index, depth_buffers_[i].is_valid};
        return history;
    }
    void RestoreFrameHistory(const FrameHistory& history) {
        std::lock_guard lock(mutex_);
        current_write_index_ = history.writeIndex;
        for (u32 i = 0; i < depth_buffers_.size(); ++i) {
            depth_buffers_[i].frame_index = history.stamps[i].frame;
            depth_buffers_[i].is_valid = history.stamps[i].valid;
        }
    }

private:
    bool CreateDepthResources();
    void ReleaseTextures();
    bool CopyDepthTexture(rhi::ResourceHandle source, rhi::ResourceHandle destination,
                          rhi::RHICommandBuffer* cmd_buffer, u32 frame_slot);

    rhi::RHIDeviceBase* device_{ nullptr };
    Config config_;
    std::array<DepthBuffer, 3> depth_buffers_;  // Triple buffers
    u32 current_write_index_{ 0 };
    bool initialized_{ false };
    mutable std::mutex mutex_;  // Thread safety for multi-threaded access

    // Compute pipeline for D32→R32 depth blit
    rhi::PipelineHandle depth_copy_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineLayoutHandle depth_copy_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetLayoutHandle depth_copy_ds_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    // P0.1 (03047):copy set 按帧槽三缓冲。单 set 每帧 update 时,上一帧的
    // pending command buffer 仍绑定它(Vulkan 视为 in-use),触发
    // VUID-vkUpdateDescriptorSets-None-03047 并作废整条 recording。槽间
    // 由 BeginFrame 的 slot fence 隔离。
    static constexpr u32 kCopySetSlots = 3;
    rhi::DescriptorSetHandle depth_copy_ds_[kCopySetSlots]{ rhi::handles::INVALID_DESCRIPTOR_SET,
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET };
    rhi::ResourceHandle depth_copy_cb_{ rhi::handles::INVALID_RESOURCE };

    bool CreateCopyPipeline();
};

} // namespace prism::graphics::nanite

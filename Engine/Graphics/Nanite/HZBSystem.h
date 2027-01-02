#pragma once

#include "CommonHeaders.h"
#include "HZBMipViews.h"
#include <array>
#include <optional>

namespace prism::graphics::rhi {
    class RHIDeviceBase;
    class RHICommandBuffer;
}

namespace prism::graphics::nanite {
    class VisibilityBufferSystem;

/**
 * @brief Hierarchical Z-Buffer System for Nanite
 * @details Implements multi-level depth pyramid for efficient occlusion culling
 * Based on UE5 Nanite's HZB approach with simplified implementation
 */
class HZBSystem {
public:
    /**
     * @brief HZB Configuration
     */
    struct Config {
        u32 max_width;           // Maximum HZB width
        u32 max_height;          // Maximum HZB height
        u32 min_mip_size;        // Minimum mip dimension (8x8 pixels)
        bool enable_compression;  // Enable depth compression
        bool generate_on_gpu;     // Generate HZB on GPU
    };

    /**
     * @brief HZB Build Result
     */
    struct BuildResult {
        rhi::ResourceHandle hzb_texture{ rhi::handles::INVALID_RESOURCE };  // HZB texture with mip chain
        u32 mip_levels{ 0 };               // Number of mip levels generated
        u32 build_time_ms{ 0 };           // Time taken to build HZB
    };

    // Stage 5 projects the current bounds, so only matching depth is usable.
    // Other consumers can still read an untagged pyramid.
    struct OcclusionSource {
        math::m4x4 view_projection;
        std::array<u64, 4> geometry;
        math::v2 jitter{};
    };
    bool CanCull(const OcclusionSource& source) const;

    HZBSystem() = default;
    ~HZBSystem();

    /**
     * @brief Initialize HZB system
     */
    bool Initialize(rhi::RHIDeviceBase* device, const Config& config = Config{});

    /**
     * @brief Shutdown HZB system
     */
    void Shutdown();

    /**
     * @brief Build HZB from depth buffer (simplified interface)
     * @param depth_texture Source depth texture (full resolution)
     * @param cmd_buffer Command buffer for GPU operations
     */
    BuildResult BuildHZB(rhi::ResourceHandle depth_texture,
                        rhi::RHICommandBuffer* cmd_buffer,
                        u32 frame_slot = 0,
                        std::optional<OcclusionSource> source = std::nullopt, u32 build_in_frame = 0);

    /**
     * @brief Get HZB texture for reading (MIN-mip chain, consumed by SPGI/SSGI/SSR)
     */
    rhi::ResourceHandle GetHZBTexture() const { return hzb_texture_; }

    /**
     * @brief Get conservative MAX-HZB texture for occlusion culling (Stage B1).
     * Half-res R32_Float pyramid with odd-dimension conservative 3x3 reduction.
     * Falls back to MIN-HZB when PRIMAL_MAX_HZB=0 or shader unavailable.
     */
    rhi::ResourceHandle GetMaxHZBTexture() const {
        return HasMaxHZB() ? max_hzb_texture_ : hzb_texture_;
    }

    bool HasMaxHZB() const {
        return initialized_ && max_hzb_enabled_ &&
               max_hzb_texture_ != rhi::handles::INVALID_RESOURCE &&
               hzb_max_downsample_pipeline_ != rhi::handles::INVALID_PIPELINE;
    }

    bool HasValidMaxHistory() const { return HasMaxHZB() && max_history_valid_; }

    u32 GetMaxMipLevels() const { return max_mip_levels_; }

    /**
     * @brief Get HZB sampler for reading
     */
    rhi::SamplerHandle GetHZBSampler() const { return hzb_sampler_; }

    /**
     * @brief Get current HZB configuration
     */
    const Config& GetConfig() const { return config_; }

    /**
     * @brief Check if HZB is ready for use
     */
    bool IsReady() const { return initialized_ && hzb_texture_ != rhi::handles::INVALID_RESOURCE; }

    // Allocation readiness does not imply occluder depth exists. Cull before
    // the first successful GPU build must conservatively keep geometry.
    // The caller submits the recorded build before a later frame consumes it.
    void InvalidateHistory() { history_valid_ = false; max_history_valid_ = false; }
    bool HasValidHistory() const { return IsReady() && history_valid_; }

    /**
     * @brief Get HZB mip level count
     */
    u32 GetMipLevels() const { return mip_levels_; }

    /**
     * @brief Get HZB dimensions at specific mip level
     */
    math::v2 GetMipDimensions(u32 mip_level) const;

    /**
     * @brief Update HZB configuration (rebuilds resources)
     */
    bool Resize(u32 width, u32 height);
    bool UpdateConfig(const Config& new_config);

private:
    friend class VisibilityBufferSystem;

    bool CreateHZBResources();
    bool CreateHZBComputePipeline();
    bool CreateHZBSampler();

    bool GenerateHZBOnGPU(rhi::RHICommandBuffer* cmd_buffer, rhi::ResourceHandle depth_texture,
                          u32 frame_slot);

    bool CreateHZBTexture();
    bool UpdateHZBMipLevel(u32 mip_level, rhi::RHICommandBuffer* cmd_buffer);

    rhi::RHIDeviceBase* device_{ nullptr };
    Config config_;
    BuildResult last_result_;

    rhi::ResourceHandle hzb_texture_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle max_hzb_texture_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle last_depth_texture_{ rhi::handles::INVALID_RESOURCE };
    rhi::SamplerHandle hzb_sampler_{ rhi::handles::INVALID_SAMPLER };
    HZBMipViews mip_views_;
    HZBMipViews max_mip_views_;
    rhi::ShaderHandle copy_shader_{ rhi::handles::INVALID_SHADER };
    rhi::ShaderHandle mip_shader_{ rhi::handles::INVALID_SHADER };
    rhi::ShaderHandle max_mip_shader_{ rhi::handles::INVALID_SHADER };
    rhi::PipelineHandle hzb_copy_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle hzb_downsample_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle hzb_max_downsample_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineLayoutHandle hzb_pipeline_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetLayoutHandle hzb_descriptor_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    // Dawn-only: copy stage reads texture_depth_2d (needs SampledDepthImage binding),
    // mip stage reads texture_2d<f32> (needs SampledImage). WGSL can't host both
    // binding types at slot 0 in one module, so we split copy into its own DSL+PL.
    rhi::PipelineLayoutHandle hzb_copy_pipeline_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetLayoutHandle hzb_copy_descriptor_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };

    // P0.1 (03047) 修复:mip 派发的持久描述符集池,按帧槽(3)+迭代(≤16 级)
    // 分槽。此前 Vulkan 每帧「创建→录制→销毁」11 个 set,GC 立即回收同 id,
    // 下一帧更新时上一帧 pending 的 command buffer 仍握着旧 native 句柄,
    // MoltenVK 判 set 在用(03047)并作废整条 recording。持久池下每个 set
    // 每帧槽只更新一次,槽间由 BeginFrame 的 fence 等待隔离。
    // 3 frame slots x 2 builds/frame so a mid-frame HZB rebuild does not
    // UpdateDescriptorSets on sets already recorded earlier in the same CB.
    static constexpr u32 kMipPoolFrames = 6;
    static constexpr u32 kMipPoolBuildsPerFrame = 2;
    static constexpr u32 kMipPoolPerFrame = HZBMipViews::kCapacity - 1;
    static constexpr u32 kMaxMipPoolPerFrame = HZBMipViews::kCapacity;
    rhi::DescriptorSetHandle mip_set_pool_[kMipPoolFrames][kMipPoolPerFrame]{};
    rhi::DescriptorSetHandle max_mip_set_pool_[kMipPoolFrames][kMaxMipPoolPerFrame]{};
    // copy 阶段(Dawn/Vulkan)同理:每帧一槽,避免「帧内创建销毁→GC 同 id
    // 回收→旧 pending command buffer 握着新 set」的 03047。
    rhi::DescriptorSetHandle copy_set_pool_[kMipPoolFrames]{};

    u32 mip_levels_{ 0 };
    u32 max_mip_levels_{ 0 };
    u32 max_hzb_width_{ 0 };
    u32 max_hzb_height_{ 0 };
    bool max_hzb_enabled_{ true };
    bool initialized_{ false };
    bool history_valid_{ false };
    std::optional<OcclusionSource> occlusion_source_;
    bool max_history_valid_{ false };
    std::mutex mutex_;
};

/**
 * @brief HZB Occlusion Culling Result
 */
struct HZBOcclusionResult {
    u32 total_objects_tested{ 0 };
    u32 objects_visible{ 0 };
    u32 objects_occluded{ 0 };
    float culling_time_ms{ 0.0f };
};

/**
 * @brief HZB Occlusion Culling Interface
 * @details Provides utilities for performing occlusion culling against HZB
 */
class HZBOcclusionCulling {
public:
    /**
     * @brief Test bounding box against HZB
     * @param bbox World-space bounding box
     * @param view_projection View-projection matrix
     * @param hzb_system HZB system to test against
     * @return True if potentially visible, false if definitely occluded
     */
    static bool TestBoundingBox(const math::v3& bbox_min, const math::v3& bbox_max,
                               const math::m4x4& view_projection,
                               const HZBSystem& hzb_system);

    /**
     * @brief Test sphere against HZB
     * @param sphere_center World-space sphere center
     * @param sphere_radius World-space sphere radius
     * @param view_projection View-projection matrix
     * @param hzb_system HZB system to test against
     * @return True if potentially visible, false if definitely occluded
     */
    static bool TestSphere(const math::v3& sphere_center, float sphere_radius,
                         const math::m4x4& view_projection,
                         const HZBSystem& hzb_system);

    /**
     * @brief Batch test multiple objects against HZB
     * @param bounding_boxes Array of world-space bounding boxes (pairs of min/max)
     * @param view_projection View-projection matrix
     * @param hzb_system HZB system to test against
     * @param out_visibility Output visibility array (same size as input)
     * @return Occlusion culling statistics
     */
    static HZBOcclusionResult TestBatch(const std::vector<std::pair<math::v3, math::v3>>& bounding_boxes,
                                       const math::m4x4& view_projection,
                                       const HZBSystem& hzb_system,
                                       std::vector<bool>& out_visibility);
};

} // namespace prism::graphics::nanite

#pragma once

#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Particles/ParticleTypes.h"
#include "Particles/ParticleSorter.h"
#ifndef DISABLE_PARTICLE_SYSTEM



namespace prism::graphics {

class ParticlePass {
public:
    ParticlePass();
    ~ParticlePass();
    
    bool initialize(rhi::RHIDeviceBase* device);
    void shutdown();
    
    void execute(rhi::RHICommandBuffer* cmd_buffer,
                 u32 frame_index,
                 const math::m4x4& view_matrix,
                 const math::m4x4& projection_matrix);
    
    void set_blend_mode(particles::blend_mode mode);

    // PFX 渲染兼容桥（§7-N2 前置）：渲染端每帧把 pfx::packed_frame_pool 的
    // 输出喂进来；execute 在 legacy 池之后按混合桶逐段绘制。
    void set_pfx_data(const particles::particle_data* data, u32 total, const u32 blend_counts[4]);
    void set_depth_write_enabled(bool enabled);
    void set_depth_test_enabled(bool enabled);
    
    void set_texture_sheet(u32 frames_x, u32 frames_y, f32 frame_rate);
    void set_particle_texture(rhi::ResourceHandle texture);
    void set_sorting_enabled(bool enabled) { enable_sorting_ = enabled; }
    bool is_sorting_enabled() const { return enable_sorting_; }

    // N6 soft particles 真实现：绑定场景深度并启用深度差淡出（旧假开关的了断）。
    // depth 传 INVALID_RESOURCE = 禁用（shader 分支旁路，采样不会执行）。
    void set_soft_particles(bool enabled, f32 softness = 0.004f) {
        soft_enabled_ = enabled;
        softness_ = softness > 1e-5f ? softness : 1e-5f;
    }
    void set_scene_depth(rhi::ResourceHandle depth) {
        scene_depth_ = depth;
        if (device_) for (u32 i = 0; i < rhi::MAX_FRAMES_IN_FLIGHT; ++i) update_descriptor_set(i);
    }
    rhi::PipelineHandle get_current_pipeline() const;
private:
    struct ParticlePushConstants {
        math::m4x4 view_projection;
        math::m4x4 view_matrix;
        f32 time;
        f32 delta_time;
        u32 blend_mode;
        u32 texture_frames_x;
        u32 texture_frames_y;
        f32 frame_rate;
        f32 soft_params[4];   // N6 soft particles：x=softness y=enabled zw=pad（尾部追加，Vulkan UBO 布局兼容）
    };
    
    rhi::RHIDeviceBase* device_{ nullptr };
    
    rhi::ShaderHandle vertex_shader_{ rhi::handles::INVALID_SHADER };
    rhi::ShaderHandle fragment_shader_{ rhi::handles::INVALID_SHADER };
    
    rhi::PipelineLayoutHandle pipeline_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineHandle pipelines_[4]{ 
        rhi::handles::INVALID_PIPELINE, 
        rhi::handles::INVALID_PIPELINE, 
        rhi::handles::INVALID_PIPELINE, 
        rhi::handles::INVALID_PIPELINE 
    };  // additive, alpha, multiply, premultiplied
    
    rhi::DescriptorSetLayoutHandle descriptor_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetHandle descriptor_sets_[rhi::MAX_FRAMES_IN_FLIGHT]{ 
        rhi::handles::INVALID_DESCRIPTOR_SET, 
        rhi::handles::INVALID_DESCRIPTOR_SET, 
        rhi::handles::INVALID_DESCRIPTOR_SET 
    };
    rhi::ResourceHandle particle_texture_{ rhi::handles::INVALID_RESOURCE };
    rhi::SamplerHandle defaultSampler_{ rhi::handles::INVALID_SAMPLER };
    rhi::ResourceHandle scene_depth_{ rhi::handles::INVALID_RESOURCE };
    bool soft_enabled_{ false };
    f32 softness_{ 0.004f };
    bool soft_log_once_{ false };
    
    particles::blend_mode current_blend_mode_{ particles::blend_mode::additive };
    bool depth_write_enabled_{ false };
    bool depth_test_enabled_{ false };  // DEBUG: Disabled for visibility testing
    
    u32 texture_frames_x_{ 1 };
    u32 texture_frames_y_{ 1 };
    f32 texture_frame_rate_{ 0.0f };
    
    // Persistent buffers for each frame in flight
    static constexpr size_t MAX_PARTICLE_BUFFER_SIZE = 1024 * 1024;  // 1MB for particle data
    
    rhi::ResourceHandle uniform_buffers_[rhi::MAX_FRAMES_IN_FLIGHT]{ rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle particle_buffers_[rhi::MAX_FRAMES_IN_FLIGHT]{ rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle count_buffers_[rhi::MAX_FRAMES_IN_FLIGHT]{ rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle index_buffers_[rhi::MAX_FRAMES_IN_FLIGHT]{ rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE };
    void* uniform_buffer_mapped_[rhi::MAX_FRAMES_IN_FLIGHT]{ nullptr, nullptr, nullptr };
    
    // CPU-side sorting data
    utl::vector<u32> sorted_indices_;
    bool enable_sorting_{ true };

    // PFX 分桶数据（指针由渲染端当帧持有，execute 期间有效）
    const particles::particle_data* pfx_data_{ nullptr };
    u32 pfx_total_{ 0 };
    u32 pfx_blend_counts_[4]{ 0, 0, 0, 0 };
    
    bool create_pipelines();
    bool create_descriptor_sets();
    bool create_buffers();
    void create_default_texture();
    void update_descriptor_set(u32 frame_index);
};

} // namespace prism::graphics

#else

namespace prism::graphics {

// Stub types used when DISABLE_PARTICLE_SYSTEM is defined.
namespace particles {
enum class blend_mode : u8 {};
}

class ParticlePass {
public:
    ParticlePass() = default;
    ~ParticlePass() = default;

    bool initialize(rhi::RHIDeviceBase*) { return true; }
    void shutdown() {}

    void execute(rhi::RHICommandBuffer*, u32, const math::m4x4&, const math::m4x4&) {}
    void set_blend_mode(particles::blend_mode) {}
    void set_depth_write_enabled(bool) {}
};

} // namespace prism::graphics

#endif // !DISABLE_PARTICLE_SYSTEM

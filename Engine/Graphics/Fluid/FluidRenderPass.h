#pragma once

#include "CommonHeaders.h"
#include "Graphics/Fluid/FluidTypes.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RenderGraph/RenderGraphDefinitions.h"

#include <array>
#include <span>
#include <vector>

namespace prism::graphics::rhi { class RHIDeviceBase; }
namespace prism::graphics::rendergraph { class RenderGraph; }

namespace prism::graphics::fluid {

struct FluidInputs {
    // Optional caller-owned float4 SSBO. When omitted, SetParticles supplies the
    // per-frame data and the pass uploads it into its fenced frame slot.
    rhi::ResourceHandle particle_buffer = rhi::handles::INVALID_RESOURCE;
    u32 particle_count = 0;
    u32 frame_index = 0;
    math::m4x4 view_matrix;
    math::m4x4 proj_matrix;
    math::v3 camera_position;
    rendergraph::RGResourceHandle scene_color;
    rendergraph::RGResourceHandle gbuffer_depth;
    u32 width = 0;
    u32 height = 0;
};

struct FluidOutput {
    rendergraph::RGResourceHandle fluid_color;
    bool valid = false;
};

class FluidRenderPass {
public:
    FluidRenderPass() = default;
    ~FluidRenderPass();

    bool Initialize(rhi::RHIDeviceBase* device, u32 render_width, u32 render_height,
                    const FluidConfig& config = {});
    void Shutdown();
    bool Resize(u32 width, u32 height);
    bool SetParticles(const std::vector<FluidParticle>& particles);
    bool SetVolumeGrid(const FluidVolumeGrid& volume, u32 frame_index);
    void ClearVolumeGrid();
    void SetPreviewStudio(bool enabled) { preview_studio_ = enabled; }
    FluidOutput AddPass(rendergraph::RenderGraph& graph, const FluidInputs& inputs);
    bool IsInitialized() const { return initialized_; }
    bool Matches(rhi::RHIDeviceBase* device, u32 width, u32 height) const {
        return initialized_ && device_ == device && render_width_ == width && render_height_ == height;
    }

private:
    bool CreateResources();
    bool CreatePipeline();
    void DestroyResources();

    static constexpr u32 kFrameSlots = 3;
    static constexpr u32 kMaxParticles = 4096;

    bool initialized_{false};
    rhi::RHIDeviceBase* device_{nullptr};
    u32 render_width_{0};
    u32 render_height_{0};
    FluidConfig config_{};
    std::vector<FluidParticle> particles_;

    rhi::PipelineHandle pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineLayoutHandle layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::DescriptorSetLayoutHandle set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::DescriptorSetHandle descriptor_sets_[kFrameSlots]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET,
        rhi::handles::INVALID_DESCRIPTOR_SET};
    rhi::ResourceHandle params_buffers_[kFrameSlots]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle particle_buffers_[kFrameSlots]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle tile_range_buffers_[kFrameSlots]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle tile_particle_buffers_[kFrameSlots]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle extinction_buffers_[kFrameSlots]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle volume_textures_[kFrameSlots]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle volume_staging_[kFrameSlots]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle material_textures_[kFrameSlots]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle material_staging_[kFrameSlots]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle material_dummy_textures_[kFrameSlots]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    bool volume_needs_upload_[kFrameSlots]{};
    bool volume_texture_ready_[kFrameSlots]{};
    bool material_needs_upload_[kFrameSlots]{};
    bool material_texture_ready_[kFrameSlots]{};
    bool volume_material_enabled_[kFrameSlots]{};
    std::array<u32, 3> volume_dimensions_{};
    u32 volume_row_pitch_bytes_ = 0;
    u32 material_row_pitch_bytes_ = 0;
    rhi::SamplerHandle volume_sampler_{rhi::handles::INVALID_SAMPLER};
    math::v3 volume_origin_{};
    math::v3 volume_extent_{};
    float volume_extinction_square_meters_per_kg_{0.0f};
    float volume_heat_emission_scale_{0.0f};
    bool volume_enabled_{false};
    bool preview_studio_{false};
    rhi::ResourceHandle output_textures_[kFrameSlots]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
};

} // namespace prism::graphics::fluid

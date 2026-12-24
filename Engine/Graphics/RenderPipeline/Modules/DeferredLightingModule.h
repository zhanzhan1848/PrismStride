#pragma once
#include <array>
#include "Graphics/Scene/WorldLightBinding.h"

#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RenderGraph/RenderGraphDefinitions.h"

namespace primal::graphics {
namespace rendergraph { class RenderGraph; }

namespace nanite { class GPUDrivenDrawPipeline; }
namespace lumen { class LumenSSAOPass; }

struct DeferredLightingInputs {
    WorldLightBinding world_lights;
    nanite::GPUDrivenDrawPipeline* gpu_draw_pipeline = nullptr;
    lumen::LumenSSAOPass* ssao_pass = nullptr;
    rendergraph::RGResourceHandle ssao_rg{};

    bool measured_environment_visibility = false;

    // sun-audit P2 第二步: DDGI 探针深度可见性（PRIMAL_PROBE_OCC 变体）。
    // probe_depth_buf = 128 floats/probe 的 SSBO（64 mean + 64 variance，
    // 8×8 octahedral）；origin/spacing/counts 来自 DDGIVolumeData。句柄
    // 无效时模块绑定 1-float dummy 且 params.counts=0（shader 早退）。
    rhi::ResourceHandle probe_depth_buf{rhi::handles::INVALID_RESOURCE};
    math::v4 probe_origin_spacing{0.0f, 0.0f, 0.0f, 3.0f};  // xyz=origin, w=spacing
    math::v4 probe_counts{0.0f, 0.0f, 0.0f, 0.0f};          // xyz=counts, w=total

    math::m4x4 view_matrix{};
    math::m4x4 proj_matrix{};
    math::v3 camera_position{};
    math::v4 light_pos{};
    math::v4 light_color{20.0f, 20.0f, 20.0f, 1.0f};
    math::v4 cascade_splits{600.0f, 2000.0f, 0.0f, 0.0f};
    math::m4x4 shadow_matrix0{};
    math::m4x4 shadow_matrix1{};
    math::m4x4 shadow_matrix2{};   // P4.2: 级联 2
    math::m4x4 shadow_matrix3{};   // P4.2: 级联 3

    u32 current_buffer_index = 0;
    u32 raster_frame = 0;
    u64 di_light_epoch = 0;
    bool camera_cut = false;

    // From ShadowMapModule outputs
    rendergraph::RGResourceHandle shadow_visibility_rg;
    rhi::ResourceHandle shadow_visibility_tex;
    rendergraph::RGResourceHandle shadow_translucent_rg;   // P4.1
    rhi::ResourceHandle shadow_translucent_tex;            // P4.1

    // VSM path (ShadowMapModule vsm_enabled): blurred RG32 moments per
    // cascade — shader samples + Chebyshev upper bound instead of the
    // pre-filtered R8 visibility. shadow_moments_tex[] must be valid when
    // vsm_enabled is set, otherwise binding 6 (R8) is used.
    bool vsm_enabled = false;
    std::array<rendergraph::RGResourceHandle, 4> shadow_moments_rg{};
    rhi::ResourceHandle shadow_moments_tex[4]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};

    // GBuffer RG handles for render graph dependency tracking
    rendergraph::RGResourceHandle gbuffer_albedo_rg;
    rendergraph::RGResourceHandle gbuffer_normal_rg;
    rendergraph::RGResourceHandle gbuffer_orm_rg;
    rendergraph::RGResourceHandle gbuffer_depth_rg;
};

struct DeferredLightingOutputs {
    rendergraph::RGResourceHandle deferred_output_rg;
    rhi::ResourceHandle deferred_output_tex{rhi::handles::INVALID_RESOURCE};
    // Display-only environment reflection. Never use as screen-space GI radiance.
    rendergraph::RGResourceHandle environment_specular_rg{};
    rhi::ResourceHandle environment_specular_tex{rhi::handles::INVALID_RESOURCE};
};

class DeferredLightingModule {
public:
    bool Initialize(rhi::RHIDeviceBase* device,
                    rhi::ShaderHandle vertex_shader, rhi::ShaderHandle pixel_shader,
                    u32 render_width, u32 render_height, bool world_lights = false, bool shadow_atlas = false,
                    bool screen_sun_cache = false, bool screen_sun_audit = false,
                    rhi::ShaderHandle shadowed_point_shader = rhi::handles::INVALID_SHADER,
                    std::array<rhi::ShaderHandle, 2> stable_neighbors = {rhi::handles::INVALID_SHADER, rhi::handles::INVALID_SHADER});
    bool AllocateLightHistory(rhi::RHIDeviceBase* device, u32 width, u32 height, bool rejectSecond = false);
    // Explicit Vulkan experiment. The two PSOs share one descriptor layout.
    void PrepareTemporalVariant(rhi::ShaderHandle shader) { adaptive_shader_ = shader; }
    bool CanSwitchLights() const { return adaptive_pipeline_ != rhi::handles::INVALID_PIPELINE; }
    void SelectTemporal(bool request, u64 completed, bool rejectSecond);
    void NoteLightSubmission(u64 ticket) { if (adaptive_active_) last_temporal_ticket_ = ticket; }
    bool TemporalSelected() const { return adaptive_active_; }
    bool HistoryValidForDraw() const { return di_valid_for_draw_; }
    u64 HistoryLastUse() const { return last_temporal_ticket_; }
    u64 HistoryBytes() const { return 2 * di_history_bytes_; }
    bool HasLightHistory() const { return di_history_bytes_ != 0; }
    void ResetLightHistory() { di_last_epoch_ = 0; }
    void SetScreenSunFastShaders(rhi::ShaderHandle fast_pixel_shader, rhi::ShaderHandle miss_compute_shader);
    void Shutdown();

    DeferredLightingOutputs AddPasses(rendergraph::RenderGraph& graph, const DeferredLightingInputs& inputs);

    /// R55：deferred 绘制独立 cmd 重放（诊断）——在调用方给定的 cmd 上
    /// 重放 viewport/管线/描述符/Draw(3)（不含 render pass 包装，调用方
    /// 负责 BeginRenderPass/RT 状态）。R53b shadow_map_reborn 的 graphics
    /// 对照：独立 cmd 重放活=RG cmd 上下文问题；恒零=deferred 管线/draw
    /// 语义自身问题（D3D12 光栅化层专项）。
    void DebugStandaloneDraw(rhi::RHICommandBuffer* cmd, u32 buffer_index);

    /// R60：scene_cb shadowParams.z 直写（诊断）——独立 cmd 重放前把诊断
    /// 档（z=8 常数）写进指定槽的 SceneData，绕开每帧 env 写路径。
    void DebugSetDiagnosticZ(u32 buffer_index, float z);

    rhi::ResourceHandle GetOutputTexture(u32 buffer_index) const;
    rhi::ResourceHandle GetEnvironmentTexture(u32 slot) const { return slot<3?environment_textures_[slot]:rhi::handles::INVALID_RESOURCE; }

    // T4.6.5 part 37: IBL resources (Tier 5 visual fidelity). Call after
    // Initialize. Pass INVALID_RESOURCE to disable IBL (shader falls back to
    // flat ambient). irradiance/prefilter are cube maps; brdfLUT is 2D.
    void SetIBLResources(rhi::ResourceHandle irradiance,
                         rhi::ResourceHandle prefilter,
                         rhi::ResourceHandle brdfLUT);

    rhi::ResourceHandle GetViewCB(u32 idx) const { return idx < 3 ? view_cb_[idx] : rhi::handles::INVALID_RESOURCE; }
    rhi::ResourceHandle GetSceneCB(u32 idx) const { return idx < 3 ? scene_cb_[idx] : rhi::handles::INVALID_RESOURCE; }
    rhi::DescriptorSetHandle GetDescriptorSet(u32 idx) const { return idx < 3 ? descriptor_sets_[idx] : rhi::handles::INVALID_DESCRIPTOR_SET; }
    rhi::PipelineHandle GetPipeline() const { return pipeline_; }
    rhi::PipelineLayoutHandle GetPipelineLayout() const { return layout_; }
    rhi::ResourceHandle GetFallbackCube() const { return fallback_cube_tex_; }
    rhi::SamplerHandle GetSampler() const { return sampler_; }

private:
    rhi::RHIDeviceBase* device_ = nullptr;
    bool world_lights_ = false;
    bool shadow_atlas_ = false;
    bool UseLightHistory() const { return HasLightHistory() && (!CanSwitchLights() || adaptive_active_); }
    void ReleaseLightHistory();
    rhi::ShaderHandle adaptive_shader_{rhi::handles::INVALID_SHADER};
    rhi::PipelineHandle adaptive_pipeline_{rhi::handles::INVALID_PIPELINE};
    bool adaptive_active_{}, allocation_failed_{}, di_valid_for_draw_{};
    u64 last_temporal_ticket_{};
    // The prior drawing frame is independent of the three descriptor/fence slots.
    std::array<rhi::ResourceHandle, 2> di_history_{rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::PipelineHandle di_shadowed_pipeline_{rhi::handles::INVALID_PIPELINE};
    std::array<rhi::PipelineHandle, 2> di_stable_{rhi::handles::INVALID_PIPELINE, rhi::handles::INVALID_PIPELINE};
    std::array<rhi::PipelineHandle, 3> di_slot_{};
    u64 di_history_bytes_{}, di_last_epoch_{};
    u32 di_last_frame_{};
    math::m4x4 di_last_vp_{};
    math::v2 di_last_jitter_{};
    bool di_audit_ = false;
    bool screen_sun_cache_ = false;
    bool screen_sun_audit_ = false;
    std::array<rhi::ResourceHandle, 3> screen_sun_audit_buffers_{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle PrepareScreenSunAudit(const DeferredLightingInputs& inputs, rhi::RHICommandBuffer& cmd);
    struct ScreenSunKey {
        std::array<math::m4x4, 6> matrices{}; // view, projection, four CSM projections
        std::array<float, 6> receiver{};      // camera xyz, actual raster jitter xy, sun bias
        u32 sun_entity{};
        u64 sun_generation{};
        bool Matches(const ScreenSunKey& other) const;
    };
    struct ScreenSunPhase {
        ScreenSunKey key{};
        rhi::ResourceHandle buffer{rhi::handles::INVALID_RESOURCE};
        u32 generation{};
        u32 pending_slots{};
        bool populated{false};
    };
    struct ScreenSunBinding {
        rhi::ResourceHandle buffer{rhi::handles::INVALID_RESOURCE};
        u32 generation{};
        u32 phase_index{};
    };
    std::array<ScreenSunPhase, 16> screen_sun_phases_{};
    std::array<ScreenSunBinding, 3> screen_sun_bindings_{};
    std::array<bool, 3> screen_sun_fast_used_{};
    std::array<rhi::ResourceHandle, 3> screen_sun_miss_buffers_{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    std::array<rhi::ResourceHandle, 3> last_bound_ssao_{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    rhi::ShaderHandle vertex_shader_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle pixel_shader_{rhi::handles::INVALID_SHADER};
    rhi::PipelineHandle screen_sun_fast_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineHandle screen_sun_miss_pipeline_{rhi::handles::INVALID_PIPELINE};
    std::array<math::m4x4, 2> last_screen_sun_camera_matrices_{};
    std::array<float, 3> last_screen_sun_camera_position_{};
    bool last_screen_sun_camera_valid_ = false;
    void PrepareScreenSun(const DeferredLightingInputs& inputs, rhi::RHICommandBuffer& cmd);
    rhi::ResourceHandle UpdateLightingBindings(const DeferredLightingInputs& inputs, u32 cbIdx,
                                               ScreenSunBinding& screen,
                                               rhi::ResourceHandle auditResource);
    u32 render_width_ = 0;
    u32 render_height_ = 0;

    rhi::PipelineHandle pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineLayoutHandle layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::DescriptorSetLayoutHandle set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::DescriptorSetHandle descriptor_sets_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET,
        rhi::handles::INVALID_DESCRIPTOR_SET,
        rhi::handles::INVALID_DESCRIPTOR_SET
    };

    rhi::ResourceHandle output_textures_[3]{
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE
    };
    rhi::ResourceHandle environment_textures_[3]{
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE
    };
    rhi::ResourceHandle view_cb_[3]{
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE
    };
    rhi::ResourceHandle scene_cb_[3]{
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE
    };
    // R53：deferred RT0 角落同 cmd copy 读回（诊断）——R37 RG 探针同款
    // 机制：Draw(3) 后同 cmd 内 RT→CopySource barrier + CopyTextureRegion
    // 64×64 角落 → 持久 Readback，下一帧 execute 开头 Map 打印。分离
    // "GPU 写真死"与"帧尾 dump 面读回路径问题"（R53 面向 deferred_out
    // 恒零的最终判别）。
    rhi::ResourceHandle rt_readback_[3]{
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE
    };
    // sun-audit P2 第二步: 探针参数 UBO（三缓冲）+ dummy 探针深度 SSBO
    rhi::ResourceHandle probe_param_cb_[3]{
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE
    };
    rhi::ResourceHandle probe_depth_dummy_{rhi::handles::INVALID_RESOURCE};
    rhi::SamplerHandle sampler_{rhi::handles::INVALID_SAMPLER};

    // T4.6.5 part 24.4 (B2 fix): 1x1 fallback texture for invalid bindings
    // (SSAO/shadow_visibility when those features aren't enabled). Vulkan
    // validation rejects VK_NULL_HANDLE imageView without nullDescriptor
    // feature — use a real texture as a safe fallback.
    rhi::ResourceHandle fallback_tex_{rhi::handles::INVALID_RESOURCE};

    // R7-WIN(07752): IBL 不可用时 bindings 10/11(cube 槽)的占位 cube
    // (1x1x6 RGBA8,TextureType::TextureCube)。旧实现把 2D fallback_tex_
    // 绑进 cube 槽,shader OpTypeImage Dim=Cube 与 TYPE_2D 视图不符触发
    // VUID-vkCmdDraw-viewType-07752。IBL 有效时(Mac 正常路径)不参与绑定。
    rhi::ResourceHandle fallback_cube_tex_{rhi::handles::INVALID_RESOURCE};

    // T4.6.5 part 37: IBL resources (Tier 5 visual fidelity).
    // Set via SetIBLResources before first AddPasses call.
    rhi::ResourceHandle ibl_irradiance_{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle ibl_prefilter_{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle ibl_brdf_lut_{rhi::handles::INVALID_RESOURCE};
};

} // namespace primal::graphics

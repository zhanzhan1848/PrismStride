#pragma once
#include "../RHI/Core/ClusterDagTypes.h"

#include "CommonHeaders.h"
#include "../RHI/Core/RHIDevice.h"
#include "../RHI/Core/RHIMeshAsset.h"
#include "../RHI/Core/P2DynamicUbo.h"
#include "GPUCullingPipeline.h"
#include "../Animation/SkinningPass.h"
#include <array>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>
#include <unordered_map>
#include <iostream>

namespace prism::graphics::rhi {
    class RHIDeviceBase;
    class RHICommandBuffer;
}

namespace prism::graphics {
    class RenderScene;
    class MaterialInstance;
    struct WorldSurfaceMaterial;
}

namespace prism::graphics::nanite {

class HZBSystem;
class NaniteStreamingManager;
struct DagGroupRequest;
struct DagCompactCut;
struct DagResidentLayout;
struct DagGeometryStream;

class VisibilityBufferSystem;

struct BinningConfig {
    u32 bin_size{ 64 };
    u32 max_bins_per_frame{ 4096 };
    u32 max_clusters_per_bin{ 256 };
    bool enable_spatial_sorting{ true };
};

struct VisibilityBufferConfig {
    u32 width{ 1920 };
    u32 height{ 1080 };
    rhi::DataFormat format{ rhi::DataFormat::R32_UInt };
    bool enable_depth{ true };
    bool enable_conservative_rasterization{ false };
    bool player_world_materials{ false };
    bool enable_world_albedo_mips{ false };
    bool UseWorldAlbedoMips(rhi::RHIPlatform platform) const;
};

// T4.6.5 part 39: Stage2/Stage3 mutual exclusion. Determines which raster
// path runs in Execute() and what downstream passes (HZB / Shadow / Deferred
// / FinalBlit) read from.
//   GBuffer              — (default) Stage3 rasterizes GBuffer RTs. A shaded
//                          view may omit Stage2 when no visibility IDs are
//                          requested. DeferredLighting + shadows + SSAO all
//                          consume GBuffer. FinalBlit reads deferred output.
//   VisibilityBufferOnly — Stage2 rasterizes visibility_buffer_; Stage3 +
//                          DeferredLighting + shadows + SSAO skipped (HZB
//                          still works — Stage2 writes final_depth_texture_).
//                          FinalBlit reads resolve_output_texture_.
//   Hybrid               — Both stages run (current behavior pre-Part 39).
//                          Downstream reads Stage3 output. Kept for debugging.
enum class GPURenderMode : u32 {
    GBuffer              = 0,
    VisibilityBufferOnly = 1,
    Hybrid               = 2,
};

struct IndirectDrawCommand {
    u32 indexCount;
    u32 instanceCount;
    u32 firstIndex;
    u32 vertexOffset;
    u32 firstInstance;
};

struct GPUDrawResults {
    u32 total_draw_calls{ 0 };
    u32 total_primitives_rendered{ 0 };
    u32 total_clusters_rendered{ 0 };
    u32 bin_count{ 0 };

    rhi::ResourceHandle indirect_draw_buffer{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle visibility_buffer{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle bin_counter_buffer{ rhi::handles::INVALID_RESOURCE };
};

class GPUDrivenDrawPipeline {
public:
    static GPUDrivenDrawPipeline& Get();
    ~GPUDrivenDrawPipeline();

    GPUDrivenDrawPipeline(const GPUDrivenDrawPipeline&) = delete;
    GPUDrivenDrawPipeline& operator=(const GPUDrivenDrawPipeline&) = delete;

    bool Initialize(rhi::RHIDeviceBase* device,
                   const BinningConfig& binning_config = BinningConfig{},
                   const VisibilityBufferConfig& visibility_config = VisibilityBufferConfig{});
    // The caller must retire all commands using the previous raster targets.
    bool Resize(u32 width, u32 height);
    void Shutdown();

    bool Execute(rhi::RHICommandBuffer* cmd_buffer,
                 const RenderSceneSnapshot& scene_snapshot,
                 const math::m4x4& view_matrix,
                 const math::m4x4& projection_matrix,
                 const CullingResults& culling_results,
                 u32 frame_index = 0,
                 u32 buffer_index = 0,
                 NaniteStreamingManager* streaming = nullptr,
                 u32 jitterSampleOffset = 0,
                 bool requireVisibility = true);

    // Only after the matching command completed or was definitively discarded.
    void CompleteStage3Slot(u32 slot, const rhi::RHICommandBuffer* command);
    bool CanRecordSlot(u32 slot) const;

    // Phase 9.3b: Issue one DrawIndirect per visible, non-tombstoned streaming
    // mesh. Must be called inside a render pass with a graphics pipeline bound.
    // v1 relies on whatever material/pipeline is currently bound (Task 12 will
    // validate visually and wire a default material if needed).
    void DrawStreamingMeshes(rhi::RHICommandBuffer* cmd_buffer);

    const GPUDrawResults& GetResults() const { return results_; }
    const BinningConfig& GetBinningConfig() const { return binning_config_; }
    const VisibilityBufferConfig& GetVisibilityConfig() const { return visibility_config_; }
    bool IsInitialized() const { return initialized_; }

    void SetHZBSystem(HZBSystem* hzb_system) { hzb_system_ = hzb_system; }
    void SetVisibilityBufferSystem(VisibilityBufferSystem* vis_system) { visibility_buffer_system_ = vis_system; }
    void SetCullingPipeline(class GPUCullingPipeline* culling_pipeline) { culling_pipeline_ = culling_pipeline; }

    // Debug visualization mode for the meshlet GBuffer pass.
    // 0=off, 1=meshlet_id, 2=triangle_id, 3=mesh_id (instance).
    // Written into DrawConstants.debug_mode each frame.
    void SetDebugMode(u32 mode) { meshlet_debug_mode_ = mode; }

    // T4.6.5 part 39: Stage2/Stage3 mutual exclusion switch. Default = GBuffer
    // (production). Switch to VisibilityBufferOnly for debug visualization of
    // meshlet IDs. Hybrid runs both stages (wasteful; for debugging only).
    void SetRenderMode(GPURenderMode mode) { render_mode_ = mode; }
    GPURenderMode GetRenderMode() const { return render_mode_; }

    // A7 视图模式: 0=Shaded (default), 1=Wireframe. Wireframe binds a twin
    // GBuffer pipeline created with rhi::FillMode::Wireframe (Metal
    // TriangleFillModeLines / Vulkan VK_POLYGON_MODE_LINE). Dawn/WebGPU has
    // no fill-mode concept — there the wireframe request falls back to the
    // solid pipeline (twin creation is skipped when unsupported).
    void SetViewMode(u32 mode) { view_mode_ = mode; }
    u32 GetViewMode() const { return view_mode_; }

    // Phase 9.3b: Streaming terrain — RenderScene accessor for iterating
    // GetStreamingMeshes() and issuing one DrawIndirect per visible mesh.
    void SetRenderScene(RenderScene* scene) { render_scene_ = scene; }

    void UpdateGeometryData(const RenderSceneSnapshot& scene_snapshot);
    void UpdateGeometryData(const RenderSceneSnapshot& scene_snapshot, bool refreshInstances);
    bool UpdateMergedSkinning(const RenderSceneSnapshot& scene_snapshot,
                              rhi::RHICommandBuffer* cmd = nullptr, u32 slot = 0);
    bool HasMergedSkinning() const { return !skinned_vertex_ranges_.empty(); }
    void MarkSkinnedInstances(std::span<InstanceData> instances) const;
    // Pass the prior pose only after draining shared draw buffer readers.
    bool TryUpdateGeometryData(const RenderSceneSnapshot& scene_snapshot, bool refreshInstances = false,
                               const std::array<u64, 4>* drainedPose = nullptr,
                               const std::function<void()>& selectInitialDagView = {});
    void CancelDagStreaming();
    void FinishDagSceneAfterDrain();
    void ScheduleDagCut();
    void SetDagStreamingManager(NaniteStreamingManager* manager) { dag_streaming_manager_ = manager; }
    void PrefetchDagCameraCut(const math::m4x4& target, u32 framesUntilCut);
    void RequestDagStreaming(const RenderSceneSnapshot& scene_snapshot,
                             const math::m4x4& view_matrix, const math::m4x4& projection_matrix,
                             u64 frame, f32 pixel_error, bool cameraCut);
    bool PrepareDagStreaming(const RenderSceneSnapshot& scene_snapshot,
                             NaniteStreamingManager* streaming,
                             const math::m4x4& view_matrix,
                             const math::m4x4& projection_matrix,
                             u64 frame,
                             f32 pixel_error, u32 bufferIndex, rhi::RHICommandBuffer& cmd);
    // [PassDebugView 排查] 几何集签名重建：销毁一次构建的全局几何缓冲
    void DestroyGlobalGeometryBuffers();
    bool CreateGeometryBuffers(u32 vertex_count, u32 index_count);
    void UploadGeometryData(const RenderSceneSnapshot& scene_snapshot);

    void SetMaterialDataBuffer(rhi::ResourceHandle material_buffer) {
        global_material_data_buffer_ = material_buffer;
        if (HasWorldSurfaceMaterials()) EnsureWorldSurfaceRaster();
    }

    // [PassDebugView 排查] 编辑器材质注册：内容纹理 blit 进编辑器纹理数组
    // 新层 + 追加 MaterialData 记录，返回记录索引（instance materialID）。
    // 记录 0 = 无纹理白模默认，首个注册材质从 1 开始。
    u32 RegisterEditorMaterial(rhi::ResourceHandle albedo_tex,
                               rhi::ResourceHandle normal_tex,
                               rhi::ResourceHandle orm_tex,
                               std::shared_ptr<const WorldSurfaceMaterial> surface = {},
                               u32 flags = 0,
                               std::array<u32, 3> reusedLayers = {});

    // Before injection only, with no live proxies or GPU readers from the previous world.
    bool BeginWorldMaterials(const std::array<u32, 3>& counts);

    u32 RegisterContentMaterial(const std::array<u32, 3>& textureIds,
                                std::shared_ptr<const WorldSurfaceMaterial> surface,
                                bool hasTangentFrame = false);

    // Bindings are borrowed. Their owner must keep them alive until the
    // last draw completes. Rebinding never transfers ownership to this pipeline.
    void SetTextureArrays(rhi::ResourceHandle albedo_array,
                          rhi::ResourceHandle normal_array,
                          rhi::ResourceHandle orm_array,
                          rhi::SamplerHandle sampler) {
        albedo_texture_array_ = albedo_array;
        normal_texture_array_ = normal_array;
        orm_texture_array_ = orm_array;
        texture_sampler_ = sampler;
    }

    void RegisterWorldSurfaceTable(rhi::ResourceHandle table, bool masked, u64 bytes, u32 count) {
        ++world_surface_revision_;
        world_surface_material_count_ = count;
        world_surface_bytes_ = bytes;
        world_surface_table_ = table; world_masked_ = masked;
    }
    bool HasWorldSurfaceMaterials() const {
        return world_surface_table_ != rhi::handles::INVALID_RESOURCE && global_material_data_buffer_ == world_surface_table_;
    }
    rhi::ResourceHandle GetWorldSurfaceTable() const { return world_surface_table_; }
    u64 GetWorldSurfaceRevision() const { return world_surface_revision_; }
    u64 GetWorldSurfaceBytes() const { return world_surface_bytes_; }
    u32 GetWorldSurfaceMaterialCount() const { return world_surface_material_count_; }
    std::shared_ptr<const WorldSurfaceMaterial> GetWorldSurfaceSource(u32 id) const;
    bool HasWorldMaskedMaterials() const { return HasWorldSurfaceMaterials() && world_masked_; }
    rhi::ResourceHandle GetSurfaceEmission() const {
        return HasWorldSurfaceMaterials() ? surface_emission_ : rhi::handles::INVALID_RESOURCE;
    }

    // Get the final output texture that was rendered to
    rhi::ResourceHandle GetFinalOutputTexture() const { return final_color_texture_; }

    // T4.6.5 part 23: ResolveVisibilityBuffer output (RGBA8_UNorm, W×H from
    // VisibilityBufferConfig). Current only when GetResults().visibility_buffer
    // is valid. Execute defaults to producing both outputs for direct callers.
    rhi::ResourceHandle GetResolveOutputTexture() const { return resolve_output_texture_; }

    // T4.6.5 part 22.1: diagnostic accessor for tests to read back visibility_buffer_
    // (R32_UInt) directly and verify Stage2 actually rasterized geometry.
    rhi::ResourceHandle GetVisibilityBuffer() const { return visibility_buffer_; }

    // T4.6.5 part 23: Dispatch the resolve compute shader. Auto-called at the
    // end of Execute() — external callers no longer need to invoke this. Kept
    // public for rare cases where a caller wants to re-resolve with different
    // state (e.g., after a debug-mode change). Reads visibility_buffer_ +
    // final_depth_texture_, writes resolve_output_texture_.
    void ResolveVisibilityBuffer(rhi::RHICommandBuffer* cmd_buffer);

    // Get the final depth texture for HZB generation
    rhi::ResourceHandle GetFinalDepthTexture() const { return final_depth_texture_; }

    // ---- Shadow Mapping ----

    struct alignas(16) DirectionalLightData {
        math::v4 direction;        // xyz = normalized light dir (toward light), w = 0
        math::v4 color;            // rgb = light intensity, a = unused
        math::v4 viewPos;          // xyz = camera position (cascade selection), w = unused
        math::m4x4 shadowMatrix0;  // Light VP matrix for cascade 0
        math::m4x4 shadowMatrix1;  // Light VP matrix for cascade 1
        math::v4 cascadeSplits;    // x = cascade 0 max distance, y = cascade 1 max distance
    };

    struct ShadowFrameResources {
        // P4.2 (2026-09-15): CSM 2→4 级联。具名 _0/_1 成员转 [4] 数组，
        // 创建/销毁/选取全部按级联索引参数化。
        static constexpr u32 kShadowCascades = 4;
        rhi::ResourceHandle shadow_depth_rt[kShadowCascades]{
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};  // D32_Float, 2048x2048
        rhi::ResourceHandle shadow_map[kShadowCascades]{
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};  // R32_Float sampleable
        // VSM moments (RG32_Float = (z, z²)), written directly by the moments
        // raster pass — replaces the D32→R32 blit + ShadowFilter chain.
        rhi::ResourceHandle shadow_moments[kShadowCascades]{
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};

        static constexpr u32 kShadowDrawBuckets = 5;
        // GPU-driven 4-way BVH shadow traversal resources (lazily created on first DAG scene).
        rhi::ResourceHandle dag_counters_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle dag_dispatch_args_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle dag_queues_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle dag_visibility[kShadowCascades]{
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle shadow_dag_cb[kShadowCascades]{
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE };
        rhi::DescriptorSetHandle shadow_dag_traversal_set[kShadowCascades]{
            rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET,
            rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET };
        rhi::DescriptorSetHandle shadow_dag_prepare_set[kShadowCascades]{
            rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET,
            rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET };
        rhi::DescriptorSetHandle shadow_dag_finalize_set[kShadowCascades]{
            rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET,
            rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET };
        std::array<rhi::ResourceHandle, 3> shadow_dag_bound_geom[kShadowCascades]{};
        u32 shadow_draw_command_count[kShadowCascades]{ 1u, 1u, 1u, 1u };

        // Per-cascade resources to avoid CPU/GPU data races and descriptor set overwrite issues
        rhi::ResourceHandle visible_clusters_buffer[kShadowCascades]{
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle visible_counter_buffer[kShadowCascades]{
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};  // atomic counter per cascade
        rhi::ResourceHandle indirect_draw_buffer[kShadowCascades]{
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle light_frustum_cb[kShadowCascades]{
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle shadow_depth_cb[kShadowCascades]{
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};    // ShadowDepthUniforms for raster pass
        rhi::ResourceHandle blit_resolution_cb[kShadowCascades]{
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
            rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE}; // BlitResolution for depth blit

        rhi::DescriptorSetHandle shadow_cull_descriptor_set[kShadowCascades]{
            rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET,
            rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET };
        rhi::DescriptorSetHandle shadow_depth_descriptor_set[kShadowCascades]{
            rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET,
            rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET };  // 8 bindings for vertex pulling
        rhi::DescriptorSetHandle shadow_blit_descriptor_set[kShadowCascades]{
            rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET,
            rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET };   // 3 bindings for D32→R32 blit
        std::vector<ClusterDrawBatch> additional_draws[kShadowCascades];
        std::vector<rhi::DescriptorSetHandle> additional_sets[kShadowCascades];
        u32 active_draws[kShadowCascades]{};
    };

    bool InitializeShadowResources(u32 num_instances, u32 max_clusters);
    void ShutdownShadowResources();

    rhi::DescriptorSetLayoutHandle GetShadowDepthSetLayout() const { return shadow_depth_set_layout_; }
    rhi::PipelineLayoutHandle GetShadowDepthLayout() const { return shadow_depth_layout_; }
    rhi::PipelineHandle GetShadowDepthPipeline() const {
        return HasWorldMaskedMaterials() ? shadow_mask_pipeline_ : shadow_depth_pipeline_;
    }
    rhi::PipelineHandle GetOpaqueShadowPipeline() const { return shadow_depth_pipeline_; }
    bool HasMaterialPages() const { return paged_materials_ && global_material_data_buffer_ == editor_material_buffer_; }
    bool NeedsMaterialBatches() const { return HasMaterialPages() && !indexed_pages_; }
    u32 MaterialPages(u32 id) const {
        return HasMaterialPages() && id < editor_material_count_
            ? (editor_material_words_[12 * id + 11] >> kPageShift) & 7u : 0;
    }
    u32 MaterialRevision() const { return editor_material_revision_; }
    bool IsBatchingEnabled() const { return batching_enabled_; }
    bool NeedsCardBatches() const { return batching_enabled_ || HasMaterialPages(); }
    u32 GetShadowBatchCapacity() const { return shadow_max_clusters_; }
    bool CanCullBatchSides(const RenderSceneSnapshot& snapshot) const;
    // A shared draw can include several material pages. Unknown or masked
    // coverage must never produce an opaque occluder.
    bool HasOpaqueMaterialCoverage(u32 material) const;
    bool HasOpaqueWorldCoverage() const {
        return editor_material_buffer_ != rhi::handles::INVALID_RESOURCE &&
            global_material_data_buffer_ == editor_material_buffer_ && !editor_alpha_clip_ &&
            (!HasWorldSurfaceMaterials() || (!world_masked_ && world_surface_material_count_ == editor_material_count_));
    }

    bool CanSupplyShadowDepth(u32 count) const {
        return shadow_initialized_ && count != 0 && shadow_max_clusters_ != 0 &&
               (count <= shadow_max_clusters_ || IsBatchingEnabled()) &&
               count == cluster_map_entry_count_ && merged_geometry_valid_ &&
               global_instance_data_buffer_ != rhi::handles::INVALID_RESOURCE &&
               GetShadowDepthPipeline() != rhi::handles::INVALID_PIPELINE &&
               shadow_blit_pipeline_ != rhi::handles::INVALID_PIPELINE;
    }

    bool ExecuteShadowCulling(rhi::RHICommandBuffer* cmd_buffer,
                              const RenderSceneSnapshot& scene_snapshot,
                              const DirectionalLightData& light_data,
                              u32 cascade_index,
                              u32 buffer_index,
                              std::span<const u8> exclude_instances = {},
                              bool worldShadow = false);

    bool ExecuteShadowRaster(rhi::RHICommandBuffer* cmd_buffer,
                             const math::m4x4& light_view_projection,
                             u32 cascade_index,
                             u32 buffer_index);

    // VSM variant: same vertex pulling + CPU-side state as ExecuteShadowRaster,
    // but the pipeline writes (z, z²) moments into the cascade's RG32 color
    // target (shadow_moments_c) while depth-testing against the shared D32.
    bool ExecuteShadowMomentsRaster(rhi::RHICommandBuffer* cmd_buffer,
                                    const math::m4x4& light_view_projection,
                                    u32 cascade_index,
                                    u32 buffer_index);

    bool ExecuteShadowDepthBlit(rhi::RHICommandBuffer* cmd_buffer,
                                u32 cascade_index,
                                u32 buffer_index);

    // GBuffer depth blit: D32_Float -> R32_Float via compute shader (ShadowBlit.metal)
    // Metal TBDR cannot sample D32_Float; this uses the same compute pipeline as shadow blit.
    bool ExecuteGBufferDepthBlit(rhi::RHICommandBuffer* cmd_buffer);

    // --- Planar reflection (Mirror) ---
    // Renders the scene through a reflected camera into caller-owned RTs
    // (PlanarReflectionModule supplies 1024² RGBA16F + D32). CPU frustum
    // culling (ExtractFrustumPlanes on the reflected VP) + vertex-pulling
    // forward-lit raster (lambert + ambient, albedo from material arrays).
    bool InitializeReflectionResources(u32 max_clusters);
    void ShutdownReflectionResources();
    bool IsReflectionReady() const { return reflection_initialized_; }
    bool ExecuteReflectionPass(rhi::RHICommandBuffer* cmd_buffer,
                               const RenderSceneSnapshot& scene_snapshot,
                               const math::m4x4& reflected_view_projection,
                               const math::v4& light_dir, const math::v4& light_color,
                               const math::v4& ambient,
                               rhi::ResourceHandle color_rt, rhi::ResourceHandle depth_rt,
                               u32 buffer_index, const math::v4& clip_plane,
                               const math::v3& reflected_camera_pos = {}, f32 proj_y = 0);

    // --- T8.12 card-view capture (Surface Cache atlas) ---
    // Renders the scene from ONE Surface Cache card's orthographic view into
    // the card's atlas pages (caller-owned RTs: albedo rgba8, normal rg16f,
    // axis-depth r32f). Same vertex-pulling + CPU-cull skeleton as
    // ExecuteReflectionPass, but the visible list is CLUSTER IDS (feeding the
    // PipelineDraw-style cib→cmap decode) and the pixel shader writes the
    // card-axis depth (worldToCardUV semantics). Call once per captured card
    // face. Each visible-list page needs a unique scratch slot until retirement.
    // `writer_audit` is an opt-in Vulkan-only variant.  The default call keeps
    // the original three-render-target pipeline and descriptor layout.
    static constexpr u32 kCardCaptureSlots = 32;
    bool InitializeCardCaptureResources(u32 max_clusters, bool writer_audit = false,
                                        bool geometry_audit = false);
    void ShutdownCardCaptureResources();
    bool IsCardCaptureReady() const { return card_capture_initialized_; }
    bool IsCardCaptureWriterReady() const { return card_capture_writer_initialized_; }
    bool IsCardCaptureGeometryReady() const { return card_capture_geometry_initialized_; }
    struct CardCaptureReceipt {
        u32 requiredClusters{};
        u64 capacity{}; // Measured prefix, including the last page considered.
        u32 firstMissingCluster{0xFFFFFFFFu};
        u32 pages{};    // Published only after the complete face has been recorded.
        bool drewSurface{};
    };
    // Stop once even an unculled view would fit. Only tighter budgets
    // need an exact count against the card frustum before frame recording.
    u64 CardCaptureCapacity(u32 frame, u32 upperBound) const;
    CardCaptureReceipt MeasureCardCapture(const RenderSceneSnapshot& snapshot,
                                          const math::m4x4& viewProjection, u32 owner,
                                          bool ownerOnly, u64 capacity, u32 frame = 0, u32 resolution = 0) const;
    bool ExecuteCardCapturePass(rhi::RHICommandBuffer* cmd_buffer,
                                const RenderSceneSnapshot& scene_snapshot,
                                const math::m4x4& view,
                                const math::m4x4& proj,
                                const math::v4& card_center,
                                const math::v4& card_fwd,
                                float depth_near, float depth_far,
                                u32 first_slot, u32 available_slots, CardCaptureReceipt& receipt,
                                u32 frame_index,
                                u32 viewport_x, u32 viewport_y, u32 resolution,
                                rhi::ResourceHandle albedo_rt,
                                rhi::ResourceHandle normal_rt,
                                rhi::ResourceHandle depth_rt,
                                rhi::ResourceHandle depth_attachment_rt,
                                // [SC 卡片 Lumen 对齐 Phase 3 实验项]
                                // （PRIMAL_SC_CAPTURE_OWNER=1，默认关）：
                                // 只提交 owning 实例的 cluster——贴面卡语义下
                                // 捕获面 = 卡片负责面，近邻遮挡物不再污染
                                // 深度；A/B 以 WRC_SC_FUNNEL queryFail 裁决。
                                u32 owning_instance_id = 0xFFFFFFFFu,
                                bool owner_only = false,
                                // Optional diagnostic MRT3.  It is accepted only
                                // by the Vulkan writer pipeline; the default
                                // path remains the original three RTs.
                                rhi::ResourceHandle writer_rt = rhi::handles::INVALID_RESOURCE,
                                rhi::ResourceHandle geometry_rt0 = rhi::handles::INVALID_RESOURCE,
                                rhi::ResourceHandle geometry_rt1 = rhi::handles::INVALID_RESOURCE,
                                rhi::ResourceHandle geometry_rt2 = rhi::handles::INVALID_RESOURCE,
                                rhi::ResourceHandle geometry_rt3 = rhi::handles::INVALID_RESOURCE,
                                bool diffuse_reflectance = false, rhi::ResourceHandle emission_rt = rhi::handles::INVALID_RESOURCE);

    void SetShadowDagTraversalEnabled(bool enabled) { shadow_dag_traversal_enabled_ = enabled; }
    bool IsShadowDagTraversalEnabled() const { return shadow_dag_traversal_enabled_; }
    void SetShadowGpuDagEnabled(bool enabled) { shadow_gpu_dag_enabled_ = enabled; }
    bool IsShadowGpuDagEnabled() const { return shadow_gpu_dag_enabled_; }
    bool IsShadowDrawBucketsEnabled() const { return shadow_draw_buckets_enabled_; }
    void SetShadowDagTexelError(float texel_error) { shadow_dag_texel_error_ = texel_error > 0.0f ? texel_error : 0.0f; }
    float GetShadowDagTexelError() const { return shadow_dag_texel_error_; }
    void SetShadowDagMinCascade(u32 min_cascade) { shadow_dag_min_cascade_ = min_cascade; }
    u32 GetShadowDagMinCascade() const { return shadow_dag_min_cascade_; }
    u64 PublishedDagCut() const { return dag_streaming_active_ ? dag_cut_serial_ : 0; }
    void CompleteDagUploadsAfterWait() {
        if (!retired_dag_buffers_.empty()) ReleaseRetiredDagBuffers(false, true);
    }
    bool IsDagStreaming() const { return dag_streaming_active_; }
    u64 GetShadowDagConfigKey(u32 cascade_index) const;
    std::span<const rhi::RHIMeshlet> GetShadowMeshlets() const {
        return {cpu_meshlet_cache_.data(), static_cast<std::size_t>(cpu_meshlet_cache_.size())};
    }
    bool IsDagInstance(u32 owner) const {
        return owner < cpu_dag_cache_.instance_meta.size() && (cpu_dag_cache_.instance_meta[owner].flags & 1u);
    }
    void CullPerspectiveShadowClusters(const RenderSceneSnapshot& snapshot, const math::m4x4& vp,
                                        const math::v3& origin, f32 projY, u32 resolution,
                                        u32 exclude_entity_id, std::vector<u32>& pairs) const;
    const ShadowFrameResources& GetShadowFrameResources(u32 buffer_index) const {
        return shadow_frames_[buffer_index % 3];
    }

    rhi::ResourceHandle GetShadowMap(u32 cascade_index, u32 buffer_index) const {
        return shadow_frames_[buffer_index % 3].shadow_map[cascade_index % ShadowFrameResources::kShadowCascades];
    }

    // R32 黑帧诊断：D32 深度原图（ShadowDepth 光栅产物，blit 源）——与
    // GetShadowMap（R32 blit 目标）配对判读"depth pass 没画 vs blit 坏"。
    rhi::ResourceHandle GetShadowDepthRenderTarget(u32 cascade_index, u32 buffer_index) const {
        return shadow_frames_[buffer_index % 3].shadow_depth_rt[cascade_index % ShadowFrameResources::kShadowCascades];
    }

    rhi::ResourceHandle GetShadowMoments(u32 cascade_index, u32 buffer_index) const {
        return shadow_frames_[buffer_index % 3].shadow_moments[cascade_index % ShadowFrameResources::kShadowCascades];
    }

    // R37：RG 命令缓冲内 UAV 探针读回（blit cmd 内 dispatch+copy 的结果；
    // 未拷贝/不可映射时返回 false）。黑帧 dump 面调用。
    bool ReadRGUavProbe(float* outFloats, u32 count) const;
    /// R43：RG 探针输出纹理本体（静态探针资源，创建后不销毁）——dump 面
    /// 经 R23BlackStageDumpTexture 独立读回，与 R37 的静态 readback 拷贝
    /// 互为对账（分离"写未落地"与"静态 readback 陈旧"）。
    rhi::ResourceHandle GetRGProbeTexture() const { return rg_probe_tex_; }
    /// R43：blit 分辨率 CB 句柄（dump 面 CopyBufferRegion 读回核对 UPLOAD
    /// 直填；诊断专用，非 const——reborn 块持有可变引用）。
    rhi::ResourceHandle DebugBlitResolutionCb(u32 cascade_index, u32 buffer_index) {
        return shadow_frames_[buffer_index % 3]
            .blit_resolution_cb[cascade_index % ShadowFrameResources::kShadowCascades];
    }

    // GBuffer texture accessors for downstream passes (SSGI, DDGI, etc.)
    /// TAA sub-pixel jitter gate. Only enable when a TAA resolve pass actually
    /// runs in the frame graph — jitter without temporal resolve is visible
    /// as per-frame pixel crawl.
    void SetJitterEnabled(bool enabled) { jitter_enabled_ = enabled; }
    bool IsJitterEnabled() const { return jitter_enabled_; }
    math::v2 RasterJitterNDC(u32 frame, u32 sampleOffset) const;
    bool GetLastRasterJitterNDC(u32 frame, math::v2& value) const {
        if (last_raster_jitter_frame_ != frame) return false;
        value=last_raster_jitter_ndc_; return true;
    }

    // Velocity and the TAA jitter receipt advance during recording.
    struct FrameHistory {
        math::m4x4 view{}, projection{};
        math::v2 jitter{}, rasterJitter{};
        u32 rasterFrame{~u32(0)};
        bool valid{};
    };
    FrameHistory CaptureFrameHistory() const {
        return {prev_view_matrix_, prev_proj_matrix_, prev_jitter_, last_raster_jitter_ndc_,
                last_raster_jitter_frame_, has_prev_frame_};
    }
    void RestoreFrameHistory(const FrameHistory& history) {
        prev_view_matrix_ = history.view;
        prev_proj_matrix_ = history.projection;
        prev_jitter_ = history.jitter;
        last_raster_jitter_ndc_ = history.rasterJitter;
        last_raster_jitter_frame_ = history.rasterFrame;
        has_prev_frame_ = history.valid;
    }

    rhi::ResourceHandle GetGBufferAlbedo() const { return gbuffer_albedo_texture_; }
    rhi::ResourceHandle GetGBufferNormal() const { return gbuffer_normal_texture_; }
    rhi::ResourceHandle GetGBufferORM() const { return gbuffer_orm_texture_; }
    rhi::ResourceHandle GetGBufferVelocity() const { return gbuffer_velocity_texture_; }
    // Sampleable depth for DeferredLighting — returns D32 depth texture directly.
    // Fragment shaders read it via depth2d<float> (Metal supports sampling depth textures directly).
    rhi::ResourceHandle GetGBufferDepthSampleable() const { return final_depth_texture_; }

    // Get global meshlet buffer for backface culling
    struct GlobalDagLayout {
        rhi::ResourceHandle buffer{ rhi::handles::INVALID_RESOURCE };
        u32 instance_meta_word_offset{ 0 };
        u32 nodes_word_offset{ 0 };
        u32 groups_word_offset{ 0 };
        u32 clusters_word_offset{ 0 };
        u32 instance_count{ 0 };
        u32 node_count{ 0 };
        u32 group_count{ 0 };
        u32 cluster_count{ 0 };
        u32 max_depth{ 0 };
        u32 max_bvh_height{ 0 };
        [[nodiscard]] bool IsValid() const noexcept {
            return buffer != rhi::handles::INVALID_RESOURCE && node_count > 0 && group_count > 0;
        }
    };
    const GlobalDagLayout& GetGlobalDagLayout() const { return global_dag_layout_; }
    bool HasDagGeometry() const { return global_dag_layout_.IsValid(); }
    u32 GetViewportHeight() const { return visibility_config_.height; }
    rhi::ResourceHandle GetGlobalMeshletBuffer() const { return global_meshlet_buffer_; }

    // Geometry buffer accessors for GlobalSDF voxelization
    rhi::ResourceHandle GetGlobalVertexBuffer() const { return global_vertex_buffer_; }
    // Read-only diagnostic access; no new resource or shader binding.
    rhi::ResourceHandle GetGlobalElementBuffer() const { return global_element_buffer_; }
    rhi::ResourceHandle GetGlobalMeshletVerticesBuffer() const { return global_meshlet_vertices_buffer_; }
    rhi::ResourceHandle GetGlobalMeshletTrianglesBuffer() const { return global_meshlet_triangles_buffer_; }
    u32 GetMergedInstanceCount() const { return static_cast<u32>(instance_meshlet_bases_.size()); }
    // 合并实例的逻辑簇总数（保留旧计数接口）。
    u32 GetClusterMapEntryCount() const { return cluster_map_entry_count_; }
    u64 GetMeshletRevision() const { return meshlet_revision_; }
    std::span<const rhi::RHIMeshlet> GetVoxelizationMeshlets(const RenderSceneSnapshot& snapshot) const {
        if (!batching_enabled_ || instance_pose_ != snapshot.GetDepthIdentity() ||
            !GetCullingMeshletCount(snapshot) || cpu_meshlet_cache_.size() != total_meshlet_count_) return {};
        for (const auto& range : skinned_vertex_ranges_)
            if (!snapshot.GetSkinPose(range.entity)) return {};
        return {cpu_meshlet_cache_.data(), static_cast<std::size_t>(cpu_meshlet_cache_.size())};
    }
    std::span<const u32> GetInstanceMeshletBases() const {
        if (!merged_geometry_valid_) return {};
        return {instance_meshlet_bases_.data(), static_cast<std::size_t>(instance_meshlet_bases_.size())};
    }
    rhi::ResourceHandle GetVoxelInstanceBuffer() const {
        return dag_streaming_active_ ? dag_voxel_instances_ : global_instance_data_buffer_;
    }
    rhi::ResourceHandle GetGlobalInstanceDataBuffer() const { return global_instance_data_buffer_; }
    void RemoveSurfaceBakeMaterialSource(const MaterialInstance* source);
    void SetSurfaceBakeMaterialSource(u32 id, MaterialInstance* source);
    u64 GetSurfaceBakeMaterialDigest(u32 id) const;
    u64 GetWorldBounceMaterialDigest(u32 id) const;
    rhi::ResourceHandle GetMaterialDataBuffer() const { return global_material_data_buffer_; }
    u32 GetBoundMaterialCount() const {
        return HasWorldSurfaceMaterials() ? world_surface_material_count_ :
            (global_material_data_buffer_ == editor_material_buffer_ ? editor_material_count_ : 0);
    }
    rhi::ResourceHandle GetAlbedoTextureArray() const { return albedo_texture_array_; }
    // Read-only diagnostic access for the opt-in DDGI first-surface proof.
    // These return the exact array and sampler bound by the native draw path;
    // production descriptor bindings are unchanged.
    rhi::ResourceHandle GetNormalTextureArray() const { return normal_texture_array_; }
    rhi::ResourceHandle GetORMTextureArray() const { return orm_texture_array_; }
    rhi::SamplerHandle GetTextureSampler() const { return texture_sampler_; }

    // T4.6.5 part 35.2: total meshlet count for OOB validation in culling
    // shader's per-cluster bounds lookup. Returns 0 before first Execute().
    u32 GetTotalMeshletCount() const { return total_meshlet_count_; }
    // Returns the meshlet count only while the instance table and global buffers
    // describe the supplied, complete scene snapshot.
    u32 GetCullingMeshletCount(const RenderSceneSnapshot& snapshot) const;

private:
    friend class P3GBufferPressure;
    struct SurfaceBakeSource { MaterialInstance* instance; std::weak_ptr<void> lifetime; };
    std::unordered_map<u32, SurfaceBakeSource> surface_bake_materials_;
    GPUDrivenDrawPipeline() = default;

    bool CreatePipelines();
    void DestroyPipelineResources();
    void ReleaseMaterialBindings();
    bool CreateResources();
    bool CreateVisibilityTexture();
    bool CreateResolveOutput();
    bool CreateSurfacePass();
    bool CreateRenderPasses();
    struct RasterTargets;
    bool CreateDescriptorSets();

    bool Stage1_ClusterBinning(rhi::RHICommandBuffer* cmd_buffer,
                               const RenderSceneSnapshot& scene_snapshot,
                               const CullingResults& culling_results,
                               u32 frame_index);

    bool Stage2_VisibilityBuffer(rhi::RHICommandBuffer* cmd_buffer,
                                  const RenderSceneSnapshot& scene_snapshot,
                                  const math::m4x4& view_matrix,
                                  const math::m4x4& projection_matrix,
                                  const CullingResults& culling_results,
                                  u32 frame_index,
                                  u32 buffer_index,
                                  const rhi::DescriptorBufferInfo& meshletInfo,
                                  NaniteStreamingManager* pageOwner);

    bool Stage3_GPUDrawCalls(rhi::RHICommandBuffer* cmd_buffer,
                             const RenderSceneSnapshot& scene_snapshot,
                             const CullingResults& culling_results,
                             bool shadedOnly,
                             u32 frame_index,
                             u32 buffer_index,
                             const rhi::DescriptorBufferInfo& meshletInfo,
                             NaniteStreamingManager* pageOwner,
                             math::v2 jitter);
    // PRIMAL_P2_DYNAMIC_UBO=1 only. Failure leaves the 3-slot path in place.
    bool TryStage3DynamicUbo(const void* bytes, u32 byteCount, u64 bindingHash,
                             u32 snapshotIndex, rhi::ResourceHandle& outBuffer,
                             rhi::p2_ubo::Slice& outSlice);
    void DestroyStage3DynamicUbo();
    bool CommitStage3DynamicUbo(const rhi::p2_ubo::Slice& slice, u64 serial);

    void SetupVisibilityBufferPipeline(rhi::RHICommandBuffer* cmd_buffer);
    rhi::ResourceHandle GetPreviousFrameDepth();

    rhi::RHIDeviceBase* device_{ nullptr };
    BinningConfig binning_config_;
    VisibilityBufferConfig visibility_config_;
    bool world_tangent_frame_{false};
    bool world_albedo_mips_{false};
    GPUDrawResults results_;

    HZBSystem* hzb_system_{ nullptr };
    VisibilityBufferSystem* visibility_buffer_system_{ nullptr };
    class GPUCullingPipeline* culling_pipeline_{ nullptr };

    // Phase 9.3b: Non-owning pointer to the RenderScene, set by the render
    // pipeline each frame. Used by DrawStreamingMeshes to iterate streaming meshes.
    RenderScene* render_scene_{ nullptr };

    // Locally created shader modules remain valid for PSO reloads. The draw
    // pair is also used by the lazy WorldSurface PSO via surface_base_pipeline_.
    rhi::ShaderHandle binning_shader_{ rhi::handles::INVALID_SHADER };
    rhi::ShaderHandle visibility_vs_{ rhi::handles::INVALID_SHADER };
    rhi::ShaderHandle visibility_fs_{ rhi::handles::INVALID_SHADER };
    rhi::ShaderHandle visibility_mask_vs_{ rhi::handles::INVALID_SHADER };
    rhi::ShaderHandle visibility_mask_fs_{ rhi::handles::INVALID_SHADER };
    rhi::ShaderHandle surface_fs_{ rhi::handles::INVALID_SHADER };
    rhi::ShaderHandle resolve_shader_{ rhi::handles::INVALID_SHADER };
    rhi::DescriptorSetLayoutHandle binning_descriptor_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::PipelineLayoutHandle binning_pipeline_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineHandle binning_pipeline_{ rhi::handles::INVALID_PIPELINE };

    rhi::PipelineLayoutHandle visibility_pipeline_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineHandle visibility_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle visibility_mask_pipeline_{ rhi::handles::INVALID_PIPELINE };
    bool EnsureMaskedVisibilityPipeline();

    rhi::PipelineLayoutHandle draw_pipeline_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineHandle draw_pipeline_{ rhi::handles::INVALID_PIPELINE };
    // A7: fill-mode twin of draw_pipeline_ (Wireframe). Created alongside the
    // solid pipeline; INVALID when creation failed or the backend has no
    // fill-mode support (then view_mode_ == 1 renders solid).
    rhi::PipelineHandle draw_pipeline_wireframe_{ rhi::handles::INVALID_PIPELINE };
    u32 view_mode_{ 0 };

    struct FrameResource {
        rhi::ResourceHandle camera_constants_buffer_pass2{ rhi::handles::INVALID_RESOURCE };
        rhi::DescriptorSetHandle global_draw_descriptor_set_pass2{ rhi::handles::INVALID_DESCRIPTOR_SET };
        rhi::ResourceHandle visibility_cb_pass2{ rhi::handles::INVALID_RESOURCE };
        rhi::DescriptorSetHandle visibility_descriptor_set_pass2{ rhi::handles::INVALID_DESCRIPTOR_SET };
        rhi::ResourceHandle camera_constants_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::DescriptorSetHandle global_draw_descriptor_set{ rhi::handles::INVALID_DESCRIPTOR_SET };
        std::optional<u64> stage3_serial;
        const rhi::RHICommandBuffer* stage3_command{};
        // T4.6.5 part 30 X10: per-frame Stage2 visibility-buffer resources.
        // Previously a single visibility_descriptor_set_ was written every frame;
        // the prior frame's cmd buffer was still pending when the next frame's
        // vkUpdateDescriptorSets fired → VUID-vkUpdateDescriptorSets-None-03047.
        rhi::ResourceHandle resolve_constants{ rhi::handles::INVALID_RESOURCE };
        rhi::DescriptorSetHandle resolve_set{ rhi::handles::INVALID_DESCRIPTOR_SET };
        std::array<rhi::ResourceHandle, 4> resolve_inputs{};
        rhi::ResourceHandle visibility_cb{ rhi::handles::INVALID_RESOURCE };
        rhi::DescriptorSetHandle visibility_descriptor_set{ rhi::handles::INVALID_DESCRIPTOR_SET };
        // A recorded draw must keep its own binding 5 until its slot completes.
        std::vector<rhi::DescriptorSetHandle> extra_visibility_sets, extra_draw_sets;
    };

    utl::vector<FrameResource> frame_resources_;

    // Single buffers (read-only or static)
    rhi::ResourceHandle bin_data_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle bin_counter_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle visibility_buffer_{ rhi::handles::INVALID_RESOURCE }; // Texture
    rhi::ResourceHandle indirect_draw_buffer_{ rhi::handles::INVALID_RESOURCE };
    
    // Global Geometry Buffers (Static/Append only)

    rhi::ResourceHandle vertex_position_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle vertex_normal_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle vertex_uv_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle index_buffer_{ rhi::handles::INVALID_RESOURCE };

    // Global Buffers for GPU-Driven Rendering (Merged Scene Data)
    rhi::ResourceHandle global_meshlet_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle global_meshlet_vertices_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle global_meshlet_triangles_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle global_vertex_buffer_{ rhi::handles::INVALID_RESOURCE }; // Merged Positions
    rhi::ResourceHandle global_element_buffer_{ rhi::handles::INVALID_RESOURCE }; // Merged Vertex Elements (Normal, Tangent, UV)
    u32 cluster_map_entry_count_{ 0 };
    rhi::ResourceHandle global_instance_data_buffer_{ rhi::handles::INVALID_RESOURCE }; // Instance ID -> World Matrix
    rhi::ResourceHandle global_material_data_buffer_{ rhi::handles::INVALID_RESOURCE }; // Material Data (for material sampling)
    bool placeholder_textures_layout_done_{ false }; // True after first Execute transitions placeholder arrays to ShaderResource

    // 🎨 Texture arrays for material sampling
    // Only the embedded defaults and editor arrays are ours. The active
    // bindings below can instead reference a scene material registry.
    struct MaterialDefaults {
        rhi::ResourceHandle albedo{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle normal{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle orm{rhi::handles::INVALID_RESOURCE};
        rhi::SamplerHandle sampler{rhi::handles::INVALID_SAMPLER};
    } material_defaults_;
    rhi::ResourceHandle albedo_texture_array_{ rhi::handles::INVALID_RESOURCE };    // Albedo texture array
    rhi::ResourceHandle normal_texture_array_{ rhi::handles::INVALID_RESOURCE };    // Normal texture array
    rhi::ResourceHandle orm_texture_array_{ rhi::handles::INVALID_RESOURCE };       // ORM texture array
    rhi::SamplerHandle texture_sampler_{ rhi::handles::INVALID_SAMPLER };           // Texture sampler

    // Total counts for global buffers
    u32 total_meshlet_count_{ 0 };
    // [PassDebugView 排查] 几何集签名：实例集（geometry_id+cluster_count 序列）
    // 变化时触发全局几何缓冲重建，晚注册实体不再缺 mesh
    u64 geometry_signature_{ 0 };
    std::array<u64, 4> instance_pose_{};
    struct SkinnedRange {
        id::id_type entity;
        u32 first_vertex, first_meshlet, meshlets;
        std::array<animation::SkinningBindings, rhi::MAX_FRAMES_IN_FLIGHT> bindings{};
    };
    std::vector<SkinnedRange> skinned_vertex_ranges_;
    u64 meshlet_revision_{ 0 };
    bool ReplaceMergedInstances(const RenderSceneSnapshot& scene_snapshot);
    // 编辑器材质数组（GPUMaterialRegistry 未接入前的轻量路径）
    rhi::ResourceHandle editor_albedo_array_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle editor_normal_array_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle editor_orm_array_{ rhi::handles::INVALID_RESOURCE };
    std::array<u32,3> editor_array_layers_{32, 32, 32};
    std::array<u32,3> editor_next_texture_layer_{1, 1, 1};
    // The world contract allows 257 textures per role. Two 256-layer
    // arrays suffice even with layer zero reserved on each page.
    static constexpr u32 kPageTextures = 255;
    std::array<rhi::ResourceHandle, 3> extra_arrays_{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    static constexpr u32 kPageShift = 24; // flags above transmission and thickness, one bit per role
    bool paged_materials_{};
    bool indexed_pages_{};
    void ReleaseEditorArrays();
    std::array<rhi::ResourceHandle, 3> TextureArrays(u32 pages) const;
    bool content_layers_reserved_{};
    // Only the content loader supplies immutable, process-unique texture IDs.
    std::vector<std::optional<std::array<u32, 3>>> content_material_textures_;
    u32 editor_material_revision_{};

    u32 AppendEditorMaterial(u32 albedo, u32 normal, u32 orm, std::shared_ptr<const WorldSurfaceMaterial> surface,
                             u32 flags);
    u32 editor_material_count_{ 1 };   // 记录 0 = 白模默认，注册材质从 1 开始
    bool editor_alpha_clip_{}; // Legacy albedo cutoff is independent of the surface mask.
    std::vector<u32> editor_material_words_;
    std::vector<std::shared_ptr<const WorldSurfaceMaterial>> editor_surfaces_{1};
    rhi::ResourceHandle editor_material_buffer_{rhi::handles::INVALID_RESOURCE};
    // 拷贝 PSO（源纹理采样 → RGBA8 层视图渲染；块压缩源必须走采样路径）
    rhi::PipelineHandle editor_copy_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineLayoutHandle editor_copy_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetLayoutHandle editor_copy_dsl_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::SamplerHandle editor_copy_sampler_{ rhi::handles::INVALID_SAMPLER };
    bool EnsureEditorCopyPipeline();
    void DestroyEditorCopyPipeline();
    rhi::ResourceHandle CreateEditorArrayLayerView(rhi::ResourceHandle array, u32 layer);
    bool EditorBlitToLayer(rhi::ResourceHandle src, rhi::RenderPassHandle pass,
                           float uv_scale_x, float uv_scale_y,
                           rhi::ResourceHandle dst_layer_view, rhi::ResourceHandle mip_array, u32 layer);
    u32 total_meshlet_vertex_count_{ 0 };
    u32 total_meshlet_triangle_count_{ 0 };
    u32 total_vertex_count_{ 0 };

    // CPU-side mirror of global_meshlet_buffer_. Dawn Storage buffers are
    // GPU-only: MapBuffer returns zeroed staging, so reads must come from CPU.
    GlobalDagLayout global_dag_layout_{};
    std::unique_ptr<DagGeometryStream> dag_stream_;
    struct RetiredDagBuffers {
        std::shared_ptr<const DagResidentLayout> layout;
        bool complete{};
        std::array<rhi::ResourceHandle, 6> buffers;
        u32 slot{};
        u64 serial{};
    };
    std::vector<RetiredDagBuffers> retired_dag_buffers_;
    std::shared_ptr<const DagResidentLayout> active_dag_layout_;
    rhi::ResourceHandle dag_voxel_instances_{rhi::handles::INVALID_RESOURCE};
    utl::vector<u32> dag_instance_group_count_;
    utl::vector<u32> dag_group_resident_bits_;
    utl::vector<u32> cpu_packed_dag_;
    NaniteStreamingManager* dag_streaming_manager_{ nullptr };
    u64 dag_streaming_generation_applied_{ 0 };
    u64 dag_cut_serial_{ 0 };
    bool dag_streaming_active_{ false };
    bool last_skin_recorded_{};
    void QueueDagCut(u64 frame, u64 generation);
    bool PublishDagCut(DagCompactCut&& cut, u32 slot);
    void ReleaseRetiredDagBuffers(bool shutdown, bool waited = false);
    bool PublishDagStreaming(const RenderSceneSnapshot& scene_snapshot,
                             NaniteStreamingManager* streaming,
                             const math::m4x4& view_matrix,
                             const math::m4x4& projection_matrix,
                             u64 frame,
                             f32 pixel_error, u32 bufferIndex);
    std::vector<u32> dag_request_priorities_, dag_request_touched_, dag_requested_bits_;
    std::vector<DagGroupRequest> dag_request_batch_;
    u64 dag_requested_generation_{};
    struct CpuDagCache {
        utl::vector<rhi::RHIDagInstanceMeta>  instance_meta;
        utl::vector<rhi::RHIDagHierarchyNode> nodes;
        utl::vector<rhi::RHIDagClusterGroup>  groups;
        utl::vector<rhi::RHIDagClusterMeta>   cluster_meta;
        [[nodiscard]] bool IsValid() const noexcept {
            return !instance_meta.empty() && !nodes.empty() && !groups.empty() && !cluster_meta.empty();
        }
        void Clear() {
            instance_meta.clear();
            nodes.clear();
            groups.clear();
            cluster_meta.clear();
        }
    };
    CpuDagCache cpu_dag_cache_;
    template<class Emit>
    void VisitDagCut(const InstanceData& inst, u32 owner, const math::v4* planes,
                     f32 unitsPerTexel, f32 threshold, const math::v3* camera,
                     f32 projY, utl::vector<u32>& stack, Emit emit) const;
    bool shadow_dag_traversal_enabled_{ true };
    bool shadow_gpu_dag_enabled_{ true };
    bool shadow_draw_buckets_enabled_{ true };
    float shadow_dag_texel_error_{ 1.0f };
    u32 shadow_dag_min_cascade_{ 0u };

    // GPU-driven 4-way BVH shadow traversal pipelines & helpers (mirrors ClusterDagTraversal).
    struct alignas(16) ShadowDagUniforms {
        math::m4x4 view_matrix;
        math::m4x4 projection_matrix;
        math::m4x4 view_projection_matrix;
        math::v4   camera_position;
        f32        near_plane;
        f32        far_plane;
        f32        error_threshold;
        f32        view_forward_sign;
        u32        instance_count;
        u32        max_clusters;
        u32        max_nodes_queue;
        u32        max_leaf_batches;
        u32        frame_index;
        u32        force_pass_all;
        u32        total_meshlet_count;
        u32        pass_index;
        u32        nodes_word_offset;
        u32        groups_word_offset;
        u32        clusters_word_offset;
        u32        queue_b_word_offset;
        u32        leaf_queue_word_offset;
        u32        enable_frustum_cull;
        u32        enable_backface_cull;
        f32        ortho_world_units_per_texel;
        math::m4x4 prev_view_matrix;
        math::m4x4 prev_projection_matrix;
    };
    static_assert(sizeof(ShadowDagUniforms) == 416, "ShadowDagUniforms ABI drift");

    bool InitShadowDagPipelines();
    bool EnsureShadowDagFrameResources(rhi::ResourceHandle instances,
                                       rhi::ResourceHandle dag_data,
                                       rhi::ResourceHandle meshlets);
    void DestroyShadowDagResources();
    bool ExecuteShadowCullingGpuDag(rhi::RHICommandBuffer* cmd_buffer,
                                    const RenderSceneSnapshot& scene_snapshot,
                                    const math::m4x4& light_vp,
                                    f32 world_units_per_texel,
                                    bool shadow_no_cull,
                                    u32 cascade_index,
                                    u32 bi, u32 instanceCount, std::span<const u8> exclude);

    std::array<rhi::ShaderHandle, 9> shadow_dag_shaders_{};
    rhi::DescriptorSetLayoutHandle shadow_dag_traversal_dsl_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::PipelineLayoutHandle shadow_dag_traversal_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetLayoutHandle shadow_dag_prepare_dsl_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::PipelineLayoutHandle shadow_dag_prepare_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineHandle shadow_dag_reset_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle shadow_dag_seed_roots_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle shadow_dag_prepare_nodes_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle shadow_dag_traverse_bvh4_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle shadow_dag_prepare_leaves_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle shadow_dag_eval_clusters_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle shadow_dag_finalize_draw_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle shadow_dag_prepare_scatter_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle shadow_dag_scatter_buckets_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::ResourceHandle shadow_dag_dummy_hzb_{ rhi::handles::INVALID_RESOURCE };
    bool shadow_dag_pipelines_ready_{ false };
    bool shadow_dag_resources_created_{ false };
    u32 shadow_dag_max_nodes_queue_{ 0 };
    u32 shadow_dag_max_leaf_batches_{ 0 };

    utl::vector<rhi::RHIMeshlet> cpu_meshlet_cache_;
    // CPU culling uses the same flattened instance-cluster to merged meshlet map as vertex pulling.
    utl::vector<u32> instance_meshlet_bases_;
    bool merged_geometry_valid_{};

    math::m4x4 cached_view_matrix_;
    math::m4x4 cached_proj_matrix_;
    math::m4x4 prev_view_matrix_;   // Previous frame view matrix for velocity
    math::m4x4 prev_proj_matrix_;   // Previous frame proj matrix for velocity
    bool has_prev_frame_{ false };   // Whether previous frame data is available
    u32 meshlet_debug_mode_{ 0 };   // Normal rendering
    GPURenderMode render_mode_{ GPURenderMode::GBuffer };  // T4.6.5 part 39
    u32 vertex_count_{ 0 };
    u32 index_count_{ 0 };
    rhi::DataFormat index_format_{ rhi::DataFormat::R32_UInt };

    rhi::DescriptorSetLayoutHandle global_descriptor_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetHandle global_descriptor_set_{ rhi::handles::INVALID_DESCRIPTOR_SET };

    rhi::DescriptorSetLayoutHandle draw_descriptor_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetHandle draw_descriptor_set_{ rhi::handles::INVALID_DESCRIPTOR_SET };

    rhi::RenderPassHandle visibility_render_pass_{ rhi::handles::INVALID_RENDER_PASS };
    bool EnsureWorldSurfaceRaster();
    bool RequiresVisibilityRaster() const;
    void TryCreateShadedRaster(const rhi::GraphicsPipelineDesc& base, bool surface);
    rhi::ShaderHandle shaded_vs_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle shaded_fs_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle shaded_surface_fs_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle opaque_fs_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle opaque_surface_fs_{rhi::handles::INVALID_SHADER};
    rhi::PipelineHandle shaded_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineHandle shaded_surface_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineHandle opaque_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineHandle opaque_surface_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::RenderPassDesc surface_base_pass_{}, visibility_pass_desc_{}, surface_emission_pass_desc_{};
    rhi::ResourceHandle visibility_split_depth_{rhi::handles::INVALID_RESOURCE};
    rhi::GraphicsPipelineDesc surface_base_pipeline_{};
    rhi::ResourceHandle world_surface_table_{rhi::handles::INVALID_RESOURCE}, surface_emission_{rhi::handles::INVALID_RESOURCE};
    rhi::RenderPassHandle surface_pass_{rhi::handles::INVALID_RENDER_PASS};
    rhi::PipelineHandle surface_pipeline_{rhi::handles::INVALID_PIPELINE}, card_surface_pipeline_{rhi::handles::INVALID_PIPELINE};
    bool world_masked_{};
    u64 world_surface_bytes_{};
    u64 world_surface_revision_{};
    u32 world_surface_material_count_{};
    rhi::RenderPassHandle final_render_pass_{ rhi::handles::INVALID_RENDER_PASS };
    rhi::ResourceHandle final_color_texture_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle final_depth_texture_{ rhi::handles::INVALID_RESOURCE };

    // GBuffer render targets (created in CreateRenderPasses)
    math::v2 last_raster_jitter_ndc_{0.0f,0.0f};
    u32 last_raster_jitter_frame_=~u32(0);
    bool jitter_enabled_ = false;   // TAA-only: sub-pixel jitter gate
    math::v2 prev_jitter_{0.0f, 0.0f};  // jitter the previous frame rendered with
    // P2.3 dynamic UBO. Default off (3-slot). Adopt only when the env switch works.
    std::unique_ptr<rhi::p2_ubo::P2DynamicUboPool> stage3_dynamic_ubo_;
    std::vector<rhi::ResourceHandle> stage3_ubo_pages_;
    u64 stage3_ubo_resident_bytes_{0};
    bool stage3_ubo_gave_up_{false};
    bool stage3_ubo_logged_adopt_{false};
    bool stage3_ubo_logged_cache_{false};
    bool stage3_ubo_logged_fallback_{false};
    rhi::ResourceHandle gbuffer_albedo_texture_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle gbuffer_normal_texture_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle gbuffer_orm_texture_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle gbuffer_velocity_texture_{ rhi::handles::INVALID_RESOURCE };

    // Sampleable depth (R32_Float) for GTAO, SSDO, DeferredLighting
    rhi::ResourceHandle gbuffer_depth_sampleable_{ rhi::handles::INVALID_RESOURCE };

    rhi::PipelineLayoutHandle resolve_pipeline_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineHandle resolve_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::DescriptorSetLayoutHandle resolve_descriptor_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    u32 resolve_slot_{ 0 };

    rhi::ResourceHandle resolve_output_texture_{ rhi::handles::INVALID_RESOURCE };
    rhi::SamplerHandle resolve_sampler_{ rhi::handles::INVALID_SAMPLER };

    // T4.6.5 part 22: Stage2 visibility-buffer raster resources.
    // Per-frame CB + descriptor set live in FrameResource (triple-buffered, X10 fix).
    // visibility_descriptor_set_layout_ retained so we can allocate descriptor sets
    //   from it after pipeline creation (was previously destroyed immediately).
    rhi::DescriptorSetLayoutHandle visibility_descriptor_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };

    // ---- Shadow Mapping Resources ----
    ShadowFrameResources shadow_frames_[3];                         // Triple-buffered per-frame

    // ---- Planar Reflection (Mirror) Resources ----
    bool reflection_initialized_{false};
    u32 reflection_max_clusters_{0};
    rhi::PipelineHandle reflection_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineLayoutHandle reflection_layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::DescriptorSetLayoutHandle reflection_set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::ShaderHandle reflection_vs_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle reflection_fs_{rhi::handles::INVALID_SHADER};
    struct ReflectionPage {
        rhi::ResourceHandle list{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle args{rhi::handles::INVALID_RESOURCE};
        rhi::DescriptorSetHandle set{rhi::handles::INVALID_DESCRIPTOR_SET};
    };
    // One camera per frame slot, distinct descriptor/list/command per draw.
    std::vector<ReflectionPage> reflection_pages_[3];
    rhi::ResourceHandle reflection_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};

    // ---- T8.12 Card-View Capture Resources ----
    // 32 face slots so a multi-face batch can coexist in flight; visible list
    // = u32 cluster ids, indirect = 4×u32, params = CardCaptureParams (176B).
    // The three buffer sets (and their descriptor sets) are TRIPLE-buffered by
    // frame-in-flight: slot = (frame%3)*kCardCaptureSlots + face_slot.
    // Metal managed buffers are read at GPU execute time — without per-frame
    // copies the CPU rewrite for frame N+2 races frame N's read (torn indirect
    // args → wild instanceCount → GPU hang). Vulkan's same-code path tolerates
    // the race only by timing luck (52FPS, short execute windows).
    static constexpr u32 kCardCaptureFrameCopies = 3;
    bool card_capture_initialized_{false};
    bool card_capture_writer_initialized_{false};
    bool card_capture_geometry_initialized_{false};
    void ReleaseCardCaptureResources(u32 slots);
    u32 CardSlotCapacity(u32 slot) const;
    struct CardPages {
        u32 count{};
        u32 sizes[kCardCaptureSlots]{};
        u32 textures[kCardCaptureSlots]{};
    };
    bool AppendCardCluster(CardPages& pages, CardCaptureReceipt& receipt, u32 first, u32 slots,
                           u32 cluster, u32 material) const;
    template<class Visit>
    void VisitViewClusters(const RenderSceneSnapshot& snapshot, const math::m4x4& viewProjection,
                           u32 owner, bool ownerOnly, u32 resolution, const math::v3* camera,
                           f32 projY, Visit visit) const;
    u32 card_capture_max_clusters_{0};
    rhi::ShaderHandle card_capture_vs_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle card_capture_fs_{rhi::handles::INVALID_SHADER};
    rhi::ShaderHandle card_surface_fs_{rhi::handles::INVALID_SHADER};
    rhi::PipelineHandle card_capture_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineHandle card_capture_writer_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineHandle card_capture_geometry_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineLayoutHandle card_capture_layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::DescriptorSetLayoutHandle card_capture_set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::ResourceHandle card_capture_visible_buffer_[kCardCaptureFrameCopies * kCardCaptureSlots]{
        rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle card_capture_indirect_buffer_[kCardCaptureFrameCopies * kCardCaptureSlots]{
        rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle card_capture_params_buffer_[kCardCaptureFrameCopies * kCardCaptureSlots]{
        rhi::handles::INVALID_RESOURCE};
    rhi::DescriptorSetHandle card_capture_ds_[kCardCaptureFrameCopies * kCardCaptureSlots]{
        rhi::handles::INVALID_DESCRIPTOR_SET};

    rhi::PipelineHandle shadow_cull_pipeline_{ rhi::handles::INVALID_PIPELINE };    // Compute: cluster culling
    rhi::PipelineHandle shadow_depth_pipeline_{ rhi::handles::INVALID_PIPELINE };   // Graphics: depth-only raster
    rhi::PipelineHandle shadow_mask_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle shadow_moments_pipeline_{ rhi::handles::INVALID_PIPELINE }; // Graphics: VSM moments raster (ShadowDepth VS + moments FS)
    rhi::PipelineHandle shadow_finalize_pipeline_{ rhi::handles::INVALID_PIPELINE }; // Compute: finalize indirect args
    rhi::PipelineHandle shadow_blit_pipeline_{ rhi::handles::INVALID_PIPELINE };    // Compute: D32→R32 blit
    rhi::PipelineLayoutHandle shadow_cull_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineLayoutHandle shadow_depth_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineLayoutHandle shadow_blit_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetLayoutHandle shadow_cull_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetLayoutHandle shadow_depth_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetLayoutHandle shadow_blit_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    u32 shadow_max_clusters_{ 100000 };
    bool shadow_initialized_{ false };
    // R37：RG 命令缓冲内 UAV 探针（blit cmd 内 dispatch+copy 的 READBACK；
    // dump 面经 ReadRGUavProbe 读出）
    rhi::ResourceHandle rgProbeReadback_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle rg_probe_tex_{ rhi::handles::INVALID_RESOURCE };  // R43
    bool rgProbeCopied_{ false };

    // GBuffer depth blit resources (reuses shadow_blit_pipeline_/layout/set_layout)
    rhi::DescriptorSetHandle gbuffer_depth_blit_descriptor_set_{ rhi::handles::INVALID_DESCRIPTOR_SET };
    rhi::ResourceHandle gbuffer_depth_blit_cb_{ rhi::handles::INVALID_RESOURCE };  // Resolution uniform buffer

    bool initialized_{ false };
    bool batching_enabled_{ false };
    bool batch_frustum_enabled_{ false };
    std::mutex mutex_;
};

} // namespace prism::graphics::nanite

#pragma once
#include "BoundaryRadianceCache.h"
#include "BoundaryMixedIndex.h"

#include "CommonHeaders.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RHI/Core/RHIResourceLedger.h"
#include "Graphics/RHI/Core/P1OnDemandLifecycle.h"
#include "Graphics/RenderGraph/RenderGraphDefinitions.h"
#include "SurfaceCacheTypes.h"
#include "LightDispatchBuffers.h"
#include "SurfaceCacheOptionalAtlases.h"
#include "SurfaceCacheHistory.h"
#include "CardGenerator.h"
#include "SurfaceStaticPages.h"
#include "BoundaryStaticSamples.h"
#include <memory>
#include <array>    // R3 IWYU: std::array 使用点直接补齐（MSVC 传递链风险）
#include <vector>
#include <string>
#include "Graphics/Utilities/GeometryFirstHit.h"
#include "Graphics/Utilities/GeometryBVHStore.h"
#include "Graphics/Utilities/EnvironmentHybridCertificate.h"
#include "../LumenTypes.h"
#include "../GICacheView.h"

namespace primal::graphics::rhi {
    class RHIDeviceBase;
    class RHICommandBuffer;
}

namespace primal::graphics::rendergraph {
    class RenderGraph;
}

namespace primal::graphics {
class RenderSceneSnapshot;
}

namespace primal::graphics::lumen {

// ============================================================================
// SurfaceCachePass — orchestrates all surface cache sub-passes
// ============================================================================

/**
 * @brief Self-contained surface cache pass: CardCapture -> DepthDilate -> LightCull -> LightEval -> IndirectTrace -> IndirectResolve.
 *
 * Lifecycle:
 *   1. Initialize(device, config)       -- once
 *   2. AddPass(graph, ..., frame_data)  -- every frame
 *   3. Shutdown()                        -- once
 *
 * The pass owns all persistent GPU resources:
 *   - Atlas textures (albedo, normal, depth, emissive, lighting)
 *   - Triple-buffered constant buffers and lighting atlas
 *   - Compute pipelines (stubs until later tasks)
 *   - Runtime buffers for light assignment, light info, ray hits
 */
class SurfaceCachePass {
public:
    SurfaceCachePass() = default;
    ~SurfaceCachePass();

    // TEMP diagnosis (T8.13 Metal sync): direct CPU read of the SC shadow
    // visibility buffer (Dynamic/shared memory). Returns -1 when unavailable.
    float DebugShadowVisibilityAt(u32 index) const;
    // T3.3 诊断：可见性缓冲统计（均值/零值占比）——直射项归零排查。
    void DebugShadowVisibilityStats() const;
    bool DebugShadowPipelineReady() const { return shadow_pipeline_ != rhi::handles::INVALID_PIPELINE; }

    // Vulkan opt-in, one-shot pre/post CardFill readback. Four R32/rgba8
    // atlas-sized segments: pre-depth, pre-albedo, post-depth, post-albedo.
    struct CardFillAuditView {
        rhi::ResourceHandle staging{rhi::handles::INVALID_RESOURCE};
        u32 frame = 0;
        u32 atlas_size = 0;
        rhi::ResourceHandle sdf_staging{rhi::handles::INVALID_RESOURCE};
        math::v3 sdf_origin{}, sdf_extent{};
        u32 sdf_resolution = 0, sdf_stride = 0, sdf_count = 0;
        bool offline_source = false;
        bool queued = false;
        // Optional actual binding10/11/7 snapshot, not CPU upload surrogates.
        rhi::ResourceHandle tables_staging{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle instance_source{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle material_source{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle albedo_source{rhi::handles::INVALID_RESOURCE};
        u64 instance_bytes=0, material_bytes=0;
        u32 albedo_width=0, albedo_height=0, albedo_layers=0;
    };
    CardFillAuditView GetCardFillAuditView() const { return card_fill_audit_; }
    const std::vector<SurfaceCacheCard>& GetCardFillAuditCards() const { return card_fill_audit_cards_; }

    // T8.13: offline merged SDF (384^3) for the per-texel shadow march —
    // the runtime cascades (1m/2m/4m) misplace SC shadow hits the same way
    // they do for the DDGI trace.
    void SetOfflineSDFSource(rhi::ResourceHandle texture,
                             math::v3 origin, math::v3 extent, u32 resolution,
                             bool signed_field = false) {
        sc_offline_sdf_texture_ = texture;
        sc_offline_sdf_origin_ = origin;
        sc_offline_sdf_extent_ = extent;
        sc_offline_sdf_resolution_ = resolution;
        sc_offline_sdf_signed_ = signed_field;
    }

    bool Initialize(rhi::RHIDeviceBase* device, const LumenConfig& config, bool worldLights = false, bool shadowAtlas = false);
    void Shutdown();

    // Attach the shared ledger before initialization. Only an acknowledged
    // graphics submission can extend the lifetime of a published generation.
    // Set before Initialize only. The pipeline owns the submission state.
    void SetLightDispatchSlots(LightDispatchSlots* slots) {
        if (!device_) borrowed_light_slots_ = slots;
    }
    void SetResourceLedger(rhi::RHIResourceLedger* ledger) { optional_atlases_.SetLedger(ledger); }
    void SetOnDemandAtlasesEnabled(bool enabled) { on_demand_atlases_requested_ = enabled; }
    bool WasOnDemandAtlasesRequested() const { return on_demand_atlases_requested_; }
    bool IsOnDemandAtlasesEnabled() const { return on_demand_atlases_requested_ && can_defer_atlases_; }
    bool HasOptionalAtlases() const { return optional_atlases_.Present(); }
    bool SyncOnDemandConsumers(const rhi::P1SurfaceCacheConsumers& consumers, u64 frame, u32 frameSlot, u64 submitTicket);
    // Hosts without ticket tracking must still acknowledge a successful
    // graphics submission. A discarded recording never advances either clear.
    void OnRecordingSubmitted() {
        page_clear_.OnRecordingSubmitted();
        optional_atlases_.OnRecordingSubmitted();
        history_.Submitted();
        pending_seeds_.Submitted();
    }
    void CancelRecording();
    bool RecordLedgerLastUseSubmit(u64 frame, u32 frameSlot, u64 submitTicket) {
        const bool accepted = optional_atlases_.Submitted(frame, frameSlot, submitTicket);
        if (accepted) {
            page_clear_.OnRecordingSubmitted();
            history_.Submitted();
            pending_seeds_.Submitted();
        }
        return accepted;
    }
    void OnFrameSlotCompleted(u64 completedTicket, u64 frame);
    void InvalidateAtlasCompletionProof() { optional_atlases_.InvalidateCompletionProof(); }
    void OnConfirmedDeviceIdle() { optional_atlases_.OnConfirmedDeviceIdle(); }
    u32 GetAtlasLedgerLiveCount() const { return optional_atlases_.LiveCount(); }

    SurfaceCacheOutput AddPass(
        rendergraph::RenderGraph& graph,
        rendergraph::RGResourceHandle prev_frame_color,
        rhi::ResourceHandle light_data_buffer,
        const SurfaceCacheFrameData& frame_data,
        u32 current_frame_index,
        LightDispatchRecording recording = {});

    // T8.12: card-view capture — renders a rotating batch of cards from their
    // own orthographic views straight into the atlas pages (albedo/normal/
    // axis-depth), replacing the camera-bound screen-space re-projection.
    // Enabled via env SC_CARDVIEW=1; when on, AddPass skips the screen-space
    // capture_gather dispatch (the two paths are mutually exclusive).
    bool IsCardViewEnabled() const { return card_view_enabled_; }
    // Vulkan-only, exact opt-in SC_CAPTURE_SOURCE_AUDIT=1.  These accessors
    // expose the actual persistent writer image for the DUMP2 readback; no
    // writer allocation exists when the gate is off.
    bool IsSourceWriterAuditEnabled() const { return source_writer_audit_enabled_; }
    bool IsSourceWriterAuditFailed() const { return source_writer_audit_failed_; }
    rhi::ResourceHandle GetSourceWriterAtlas() const { return source_writer_atlas_; }
    bool IsSourceWriterAtlasInUAV() const { return source_writer_atlas_in_uav_; }
    bool IsGeometryAuditEnabled() const { return geometry_audit_enabled_; }
    bool IsGeometryAuditFailed() const { return geometry_audit_failed_; }
    rhi::ResourceHandle GetGeometryWitness(u32 index) const {
        return index < 4 ? geometry_witness_[index] : rhi::handles::INVALID_RESOURCE;
    }
    bool IsGeometryWitnessInUAV() const { return geometry_witness_in_uav_; }
    void AddCardCapturePasses(rendergraph::RenderGraph& graph,
                              const RenderSceneSnapshot& scene_snapshot,
                              u32 current_frame_index, u64 immutableSceneEpoch = 0,
                              LightDispatchRecording recording = {});

    rhi::ResourceHandle GetLightingAtlas(u32 frame_index) const {
        return cache_view_ready_ ? lighting_atlas_[frame_index % 3] : rhi::handles::INVALID_RESOURCE;
    }
    // [E0-B 2026-09-21] 直射剥离副本（LightEval 另存：result − direct·ρ/π）。
    // 消费者（SPGI SC 查询 / SC tile 反弹查询源）用它把探针可见链路收敛到
    // indirect-only；未分配时 INVALID。
    rhi::ResourceHandle GetLightingNoDirectAtlas(u32 frame_index) const {
        return cache_view_ready_ ? lighting_nodirect_atlas_[frame_index % 3] : rhi::handles::INVALID_RESOURCE;
    }
    rhi::ResourceHandle GetAlbedoAtlas() const { return albedo_atlas_; }
    rhi::ResourceHandle GetNormalAtlas() const { return normal_atlas_; }
    rhi::ResourceHandle GetDepthAtlas() const { return depth_atlas_; }
    rhi::ResourceHandle GetEmissiveAtlas() const { return emissive_atlas_; }
    // [F3 扩展 2026-09-20] 剩余存储的调试视图 accessor（"SC 所有纹理可视化"）。
    rhi::ResourceHandle GetShadowVisibilityBuffer() const { return shadow_visibility_buffer_; }
    rhi::ResourceHandle GetIndirectOutTexture(u32 slot) const {
        // A submitted generation clear covers indirect_out, never the
        // separately allocated tile textures.
        return cache_view_ready_ && history_.CanInspectIndirect(slot % 3) ?
            indirect_out_tex_[slot % 3] : rhi::handles::INVALID_RESOURCE;
    }
    rhi::ResourceHandle GetTileRadianceTexture(u32 slot) const {
        return cache_view_ready_ && history_.Tiles(slot % 3) ?
            indirect_tile_tex_[slot % 3] : rhi::handles::INVALID_RESOURCE;
    }
    rhi::ResourceHandle GetTileAuxTexture() const {
        return cache_view_ready_ && history_.TileAux() ? indirect_tile_aux_ : rhi::handles::INVALID_RESOURCE;
    }
    bool HasRecordedAtlasClear() const {
        return page_clear_.HasRecordedClear() || optional_atlases_.HasRecordedClear();
    }
    bool HasGenerationClearSet() const { return optional_atlases_.ClearSet() != rhi::handles::INVALID_DESCRIPTOR_SET; }
    bool UsesWorldLights() const { return world_lights_; }
    // Diagnostic readback only; 32 ProbeRayHit records per tile, 32 B each.
    rhi::ResourceHandle GetIndirectRayHitsBuffer() const { return ray_hits_buffer_; }
    // Host diagnostics, cumulative per pass instance. These are recorded,
    // non-empty dispatches. Submission and completion are verified by the host.
    struct IndirectDispatchCounts {
        u64 trace{}, resolve{}, reconstruct{}, coldResolve{}, warmResolve{};
        u64 lightHistoryReads{}, lightHistorySuppressed{};
    };
    const IndirectDispatchCounts& GetIndirectDispatchCounts() const { return indirect_dispatch_counts_; }
    rhi::ResourceHandle GetLightInfoBuffer() const { return GetLightInfoBuffer(last_light_info_slot_); }
    rhi::ResourceHandle GetLightInfoBuffer(u32 slot) const { return light_dispatch_buffers_.Light(slot); }
    rhi::ResourceHandle GetCardDispatchBuffer(u32 slot) const { return light_dispatch_buffers_.Dispatch(slot); }
    // Read-only test-host source diagnostics; no additional production binding.
    rhi::ResourceHandle GetLightingParamsBuffer(u32 slot) const { return params_cb_[slot % 3]; }
    rhi::ResourceHandle GetShadowParamsBuffer(u32 slot) const { return shadow_cb_[slot % 3]; }
    struct LightWriterSnapshot {
        rhi::ResourceHandle staging{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle sources[12]{};
        u64 offsets[12]{}, sizes[12]{}, bytes = 0;
        u32 frame = 0, render_slot = 0, output_slot = 0, dispatch_cards = 0;
        bool recorded = false, failed = false;
    };
    const LightWriterSnapshot& GetLightWriterSnapshot() const { return light_writer_snapshot_; }
    static bool BoundaryLightingProofFrame(u32 frame);
    static bool BoundaryContinuousFrame(u32 frame);
    bool ReadbackBoundaryLightingProof(const char* prefix);
    u32 GetAtlasSize() const { return atlas_size_; }
    u32 GetPageSize() const { return page_size_; }

    // T4.1: runtime LightEval page budget (GIAdaptiveGovernor). 0 keeps the
    // legacy full-update path; takes effect at the next AddPass.
    void SetPageBudget(u32 pages) { config_.surface_cache_capture_budget = pages; }
    u32 GetPageBudget() const { return config_.surface_cache_capture_budget; }
    // GI 能量所有权修复 Phase 5a: 灯光修改事件 → 下帧 tile validity 清零。
    void RequestTileValidityReset() {
        tile_validity_reset_pending_ = true;
        history_.InvalidateIndirect();
        boundary_radiance_cache_.Clear();
    }
    void RequestWorldLightRefresh() {
        RequestTileValidityReset();
        history_.Reset();
    }
    rhi::ResourceHandle GetCardDataBuffer() const {
        return card_generator_.GetCardDataBuffer();
    }
    rhi::ResourceHandle GetCardLookupBuffer() const {
        return card_generator_.GetCardLookupBuffer();
    }
    rhi::ResourceHandle GetGridOffsetsBuffer() const {
        return card_generator_.GetGridOffsetsBuffer();
    }
    rhi::ResourceHandle GetGridCardsBuffer() const {
        return card_generator_.GetGridCardsBuffer();
    }

    // X2/A3: 统一 Cache View —— 消费者（DDGI finalize、SPGI）从这里取 SC 数据
    // 快照，不再逐个摸 pass 内部 buffer getter。纯数据搬运，逐字段等价于上方
    // 现有 getter 的组合；lighting_rg 由管线侧按需回填。
    SurfaceCacheView GetCacheView(u32 atlas_idx) const {
        SurfaceCacheView view;
        if (!initialized_ || !cache_view_ready_ || !card_generator_.HasValidUpload()) return view;
        view.albedo_atlas = albedo_atlas_;
        view.lighting_atlas = GetLightingAtlas(atlas_idx);
        view.lighting_nodirect_atlas = GetLightingNoDirectAtlas(atlas_idx);  // E0-B
        view.card_data = card_generator_.GetCardDataBuffer();
        view.card_lookup = card_generator_.GetCardLookupBuffer();
        view.grid_offsets = card_generator_.GetGridOffsetsBuffer();
        view.grid_cards = card_generator_.GetGridCardsBuffer();
        view.depth_atlas = depth_atlas_;               // T3.4 (D3)
        view.material_capture_revision = &material_capture_revision_;
        view.atlas_size = atlas_size_;                 // == LumenConfig::surface_cache_atlas_size
        view.card_count = card_generator_.GetCardCount();
        view.max_card_count = card_generator_.GetMaxCardCount();
        view.lookup_count = card_generator_.GetLookupCount();
        return view;
    }

    // X2/A3: 时域策略枚举存储（SC 自身无 probe 时域链；X3 归并入五轴配置）。
    void SetTemporalStrategy(GITemporalStrategy strategy);
    GITemporalStrategy GetTemporalStrategy() const { return temporal_strategy_; }

    // SC owns the fenced frame slots; expose only its current scene epoch.
    rhi::ResourceHandle GetGeometryFirstHitBuffer(u32 frame,u32 i) const {
        const auto& s=geometry_buffers_[frame%3];
        return i<4 && s.ready && s.epoch==geometry_epoch_ ? s.buffers[i] : rhi::handles::INVALID_RESOURCE;
    }
    struct GeometryWitnessView {
        rhi::ResourceHandle buffers[4]{};
        u64 sizes[4]{}, scene_epoch{}, slot_epoch{}, source_digest{};
        u32 slot{};
        bool ready=false;
        bool equal_box_ready=false;
        rhi::ResourceHandle equal_box_buffer{rhi::handles::INVALID_RESOURCE};
        u64 equal_box_size=0,equal_box_flags_hash=0,equal_box_payload_hash=0,equal_box_serial=0;
        bool compact_ready=false;
        u32 compact_top_max=0, compact_bottom_max=0;
        bool upper_ready=false;
        rhi::ResourceHandle upper_buffer{rhi::handles::INVALID_RESOURCE};
        u64 upper_size=0, upper_original_hash=0, upper_candidate_hash=0;
    };
    // Diagnostic snapshot only: never uploads/rebuilds a different scene.
    GeometryWitnessView GetGeometryWitnessView(u32 frame) const {
        const auto& s=geometry_buffers_[frame%3];GeometryWitnessView v{};
        v.slot=frame%3;v.scene_epoch=geometry_epoch_;v.slot_epoch=s.epoch;
        v.source_digest=geometry_source_digest_;v.ready=s.ready && s.epoch==geometry_epoch_;
        for(u32 i=0;i<4;++i){v.buffers[i]=s.buffers[i];v.sizes[i]=s.sizes[i];
            v.ready=v.ready && s.buffers[i]!=rhi::handles::INVALID_RESOURCE && s.sizes[i]>0;}
        v.equal_box_buffer=s.equal_box_buffer;v.equal_box_size=s.equal_box_size;
        v.equal_box_flags_hash=s.equal_box_flags_hash;v.equal_box_payload_hash=s.equal_box_payload_hash;v.equal_box_serial=s.equal_box_serial;
        v.equal_box_ready=v.ready && geometry_equal_box_ && geometry_equal_box_->valid && s.equal_box_ready &&
            s.equal_box_buffer!=rhi::handles::INVALID_RESOURCE && EqualBoxSlotComplete(frame%3) &&
            ray_geometry::EqualBoxBindingMatches(s.equal_box_epoch,s.equal_box_digest,s.equal_box_slot,s.equal_box_payload_hash,s.equal_box_flags_hash,
                s.equal_box_buffer,s.equal_box_size,s.equal_box_sources,s.equal_box_source_sizes,geometry_epoch_,geometry_source_digest_,frame%3,
                geometry_equal_box_->payload_hash,geometry_equal_box_->flags_hash,s.equal_box_buffer,geometry_equal_box_->flags.size()*sizeof(u32),s.buffers,s.sizes);
        v.compact_top_max=s.compact.top_max_pending; v.compact_bottom_max=s.compact.bottom_max_pending;
        v.compact_ready=v.ready && ray_geometry::CompactBindingMatches(s.compact,
            s.compact_epoch,s.compact_digest,s.compact_slot,s.compact_buffers,s.compact_sizes,
            geometry_epoch_,geometry_source_digest_,frame%3,s.buffers,s.sizes);
        v.upper_buffer=s.upper_buffer; v.upper_size=s.upper_size;
        v.upper_original_hash=s.upper_original_hash; v.upper_candidate_hash=s.upper_candidate_hash;
        v.upper_ready=v.ready && s.upper_ready && s.upper_buffer!=rhi::handles::INVALID_RESOURCE &&
            ray_geometry::UpperBindingMatches(s.upper_epoch,s.upper_digest,s.upper_slot,s.upper_original_hash,s.upper_candidate_hash,
                s.upper_buffer,s.upper_size,s.upper_source_buffers,s.upper_source_sizes,geometry_epoch_,geometry_source_digest_,frame%3,
                geometry_upper_stats_.original_payload_hash,geometry_upper_stats_.candidate_payload_hash,s.upper_buffer,s.upper_size,s.buffers,s.sizes);
        return v;
    }
    environment_hybrid::Binding GetHybridBinding(u32 frame) const;
    std::span<const u8> GetHybridField() const {return hybrid_certified_?std::span<const u8>(hybrid_field_):std::span<const u8>{};}
    // Publish fenced geometry to independent visibility consumers without
    // changing the Surface Cache trace/resolve algorithm.
    const ray_geometry::SceneBVH& GetCertifiedSceneGeometry() const { return geometry_scene_; }
    bool PrepareGeometryConsumer(u32 frame) { return device_ && UploadGeometryScene(frame % 3u); }
    bool PrepareEqualBoxConsumer(u32 frame);
    bool EqualBoxSlotComplete(u32 frame) const;
    // Called only by the explicitly enabled Gather candidate. Immutable snapshot
    // prevents a later scene rebuild from mutating an already built RG input.
    std::shared_ptr<const ray_geometry::InstanceNormalOwnerCertificate> GetInstanceNormalOwners() {
        if(normal_owner_epoch_!=geometry_epoch_) {
            normal_owner_epoch_=geometry_epoch_;
            normal_owners_=ray_geometry::TryCertifyInstanceNormalOwners(geometry_scene_,128ull*1024*1024,53ull*1024*1024);
        }
        return normal_owners_;
    }
    bool WantsGeometryFirstHit() const { return geometry_first_requested_; }
    bool SetGeometryScene(std::span<const ray_geometry::InstanceInput> instances, bool persist = true);
    // P9B-2+ Dynamic SurfaceCache observability & active-tile indirect telemetry
    bool IsActiveTileIndirectReady() const {
        const bool needRecon = device_ && (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                                           device_->GetPlatform() == rhi::RHIPlatform::D3D12);
        return active_tile_reset_pipeline_ != rhi::handles::INVALID_PIPELINE &&
               active_tile_compact_pipeline_ != rhi::handles::INVALID_PIPELINE &&
               active_tile_args_pipeline_ != rhi::handles::INVALID_PIPELINE &&
               indirect_carry_pipeline_ != rhi::handles::INVALID_PIPELINE &&
               indirect_trace_ind_pipeline_ != rhi::handles::INVALID_PIPELINE &&
               indirect_resolve_ind_pipeline_ != rhi::handles::INVALID_PIPELINE &&
               (!needRecon || indirect_reconstruct_ind_pipeline_ != rhi::handles::INVALID_PIPELINE) &&
               active_tile_counts_buffer_ != rhi::handles::INVALID_RESOURCE &&
               active_tile_args_buffer_ != rhi::handles::INVALID_RESOURCE;
    }
    uint32_t GetLastOwnedTileCount() const { return last_owned_tile_count_; }
    uint32_t GetLastDirtyStaticCompositeCards() const { return last_dirty_static_composite_cards_; }
    uint32_t GetLastDirtyInvalidatedTiles() const { return last_dirty_invalidated_tiles_; }
    uint64_t GetActiveTileIndirectDispatchCount() const { return active_tile_indirect_dispatches_; }

    void InvalidateGeometryScene(bool resetTiles = true) { hybrid_certified_=false;hybrid_field_.clear();for(auto& b:hybrid_bindings_)b={}; geometry_scene_={}; geometry_equal_box_.reset(); geometry_compact_={}; geometry_upper_nodes_.clear(); geometry_upper_stats_={}; geometry_source_digest_=0; ++geometry_epoch_; if (resetTiles) RequestTileValidityReset(); }

    bool IsInitialized() const { return initialized_; }
    bool HasWorldLightPipeline() const {
        return initialized_ && world_lights_ && light_eval_pipeline_ != rhi::handles::INVALID_PIPELINE;
    }

    CardGenerator& GetCardGenerator() { return card_generator_; }
    const CardGenerator& GetCardGenerator() const { return card_generator_; }

    // T4.4: per-instance emissive（rgb = radiance）。下一帧 capture 写入
    // emissive_atlas，LightEval 项随之进入 SC↔probe 反弹（≤8.0 钳制）。
    void SetInstanceEmissive(uint32_t instance_id, const math::v3& rgb);

    // ============================================================================
    // [SC per-mesh 计划 P2] 静态表面页（PRIMAL_SC_STATIC_PAGES=<scsurf 路径>，
    // 默认关——计划门禁纪律：候选初始默认关闭，P6 完整门禁通过才考虑翻默认）。
    //   AttachStaticPages  — 读 sidecar header/records（页按需 fread）。
    //   ResolveStaticSlot  — 注册循环用双摘要键控；INVALID = 无页（保持 capture
    //                        路径）。合成管线不可用（Metal v1）时恒 INVALID，
    //                        保证旗标与合成能力同生同灭。
    // ============================================================================
    // Diagnostic caller invokes after the production frame submission.
    bool ReadbackRayLookupStats(uint32_t frame);
    bool AttachStaticPages(const char* path);
    uint32_t ResolveStaticSlot(uint64_t geometry_digest, uint64_t layout_digest, uint64_t material_digest) const;
    bool StaticPagesEnabled() const { return static_pages_ && static_pages_->IsAttached(); }
    bool AttachBoundarySamples(const char* path);
    const rhi::card_boundary::Mesh* BoundarySamplesForStaticSlot(u32 slot) const {
        return static_pages_ ? boundary_samples_.Find(slot,*static_pages_) : nullptr;
    }

private:
    friend struct SurfaceCacheShadowProbe;
    void CreateAtlasTextures();
    void CreateConstantBuffers();
    void CreateDescriptorSetLayouts();
    void CreatePipelines();
    void CreateRayLookupStats();   // [SC per-mesh P4]

    bool              initialized_{ false };
    bool boundary_continuous_requested_{false};
    bool boundary_consumer_requested_{false};
    bool world_lights_ = false;
    rhi::ResourceHandle sun_visibility_cache_{rhi::handles::INVALID_RESOURCE};
    bool shadow_atlas_ = false;
    bool geometry_first_requested_ = false;
    bool sc_fast_resolve_requested_ = false;
    bool sc_wg_stride_requested_ = false;
    bool indirect_trace_ray_parallel_ = false;
    bool p1_tile_ema_ = false;  // Opt-in Vulkan resolve instrumentation, fixed for this pipeline.
    ray_geometry::SceneBVH geometry_scene_;
    bool hybrid_certified_=false;u64 hybrid_owner_id_=environment_hybrid::NewProducerId(),hybrid_generation_=0;std::vector<u8> hybrid_field_;environment_hybrid::Binding hybrid_bindings_[3]{};
    u64 normal_owner_epoch_=~u64(0);
    std::shared_ptr<const ray_geometry::InstanceNormalOwnerCertificate> normal_owners_;
    ray_geometry::CompactTraversalCertificate geometry_compact_{};
    std::shared_ptr<const ray_geometry::EqualBoxSidecar> geometry_equal_box_;
    std::vector<ray_geometry::Node> geometry_upper_nodes_;
    ray_geometry::UpperBVHStats geometry_upper_stats_{};
    u64 geometry_epoch_ = 0;
    u64 geometry_source_digest_ = 0;
    struct GeometryBuffers {
        rhi::ResourceHandle buffers[4]{rhi::handles::INVALID_RESOURCE,rhi::handles::INVALID_RESOURCE,
            rhi::handles::INVALID_RESOURCE,rhi::handles::INVALID_RESOURCE};
        u64 sizes[4]{}, epoch{~u64(0)};
        bool ready = false;
        rhi::ResourceHandle equal_box_buffer{rhi::handles::INVALID_RESOURCE};
        u64 equal_box_size=0,equal_box_epoch=~u64(0),equal_box_digest=0,equal_box_flags_hash=0,equal_box_payload_hash=0,equal_box_serial=0;
        u64 equal_box_sources[4]{},equal_box_source_sizes[4]{};u32 equal_box_slot=~u32(0);bool equal_box_ready=false;
        ray_geometry::CompactTraversalCertificate compact{};
        u64 compact_epoch{~u64(0)}, compact_digest{};
        u32 compact_slot{~u32(0)};
        rhi::ResourceHandle compact_buffers[4]{};
        u64 compact_sizes[4]{};
        rhi::ResourceHandle upper_buffer{rhi::handles::INVALID_RESOURCE};
        u64 upper_size=0,upper_epoch{~u64(0)},upper_digest=0,upper_original_hash=0,upper_candidate_hash=0;
        u32 upper_slot{~u32(0)}; bool upper_ready=false;
        rhi::ResourceHandle upper_source_buffers[4]{}; u64 upper_source_sizes[4]{};
    } geometry_buffers_[3];
    bool UploadGeometryScene(u32 frame);
    rhi::ResourceHandle triangle_support_buffer_{rhi::handles::INVALID_RESOURCE};
    u32 triangle_support_word_count_{0};
    uint32_t triangle_support_epoch_{0xffffffffu};
    rhi::ResourceHandle triangle_atlas_buffer_{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle ray_triangle_buffer_{rhi::handles::INVALID_RESOURCE};
    u64 ray_triangle_capacity_ = 0;

    rhi::RHIDeviceBase* device_{ nullptr };
    LumenConfig       config_{};

    CardGenerator     card_generator_;

    // Atlas textures (persistent)
    rhi::ResourceHandle albedo_atlas_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle normal_atlas_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle depth_atlas_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle emissive_atlas_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle lighting_atlas_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    // [E0-B 2026-09-21] nodirect 副本（三缓冲，与 lighting_atlas_ 同步轮转）：
    // LightEval 每帧同时写 result_nodirect = result − direct_light·ρ/π。
    rhi::ResourceHandle lighting_nodirect_atlas_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    // UNITS: lighting_atlas_ = DiffuseOutgoingRadiance（Lo = ρ(E_direct +
    // E_probe_floor + E_sc_bounce)/π + emissive，LightEval 产出；审计 §5：
    // DDGI trace 反向采样它是合法 radiance；审计 §3.2：探针项是冷启动地板，
    // 收敛后应由 E2 逐射线采样承担）。

    // T8.12 card-view capture state
    bool card_view_enabled_{ false };
    u32  card_view_cursor_{ 0 };          // face cursor over card indices
    u64 material_capture_revision_{};
    std::vector<u8> material_card_captured_;
    u64 material_reuse_epoch_{};
    bool card_view_seeded_{ false };      // all faces captured at least once
    u32  card_view_faces_total_{ 0 };
    rhi::ResourceHandle card_view_depth_{ rhi::handles::INVALID_RESOURCE };  // scratch D32 (atlas-sized)

    // SC_CAPTURE_SOURCE_AUDIT=1 diagnostics.  The requested/failed flags are
    // kept separate so an unavailable Vulkan writer can never silently select
    // the production card capture or the non-card-view GBuffer path.
    bool source_writer_audit_requested_{ false };
    bool source_writer_audit_enabled_{ false };
    bool source_writer_audit_failed_{ false };
    bool source_writer_atlas_in_uav_{ false };
    rhi::ResourceHandle source_writer_atlas_{ rhi::handles::INVALID_RESOURCE };

    // SC_CAPTURE_GEOMETRY_AUDIT=1: four persistent RGBA32_UInt MRT witnesses
    // appended after the existing writer RT.  They are allocated only when the
    // source writer audit is explicitly enabled and device caps pass.
    bool geometry_audit_requested_{ false };
    bool geometry_audit_enabled_{ false };
    bool geometry_audit_failed_{ false };
    bool geometry_witness_in_uav_{ false };
    rhi::ResourceHandle geometry_witness_[4]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE };

    // Constant buffers (triple-buffered)
    rhi::ResourceHandle global_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    rhi::ResourceHandle params_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    // Immutable zero policy CB for the Vulkan full-atlas pre-capture reset.
    rhi::ResourceHandle atlas_reset_cb_{rhi::handles::INVALID_RESOURCE};
    void ResetSurfaceAtlas(rhi::RHICommandBuffer* cmd, u32 frame_slot);
    bool HasOfflineSDFSource() const;

    // Descriptor set layouts
    utl::vector<rhi::ShaderHandle> owned_shaders_;
    rhi::SamplerHandle card_fill_sampler_{rhi::handles::INVALID_SAMPLER};
    rhi::ResourceHandle cone_staging_{rhi::handles::INVALID_RESOURCE};
    void ReleasePassBindings();
    rhi::DescriptorSetLayoutHandle dilate_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetLayoutHandle light_cull_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetLayoutHandle light_eval_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetLayoutHandle capture_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetLayoutHandle indirect_trace_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetLayoutHandle indirect_resolve_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetLayoutHandle atlas_init_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetLayoutHandle capture_gather_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetLayoutHandle card_fill_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetLayoutHandle shadow_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };   // T3.3

    // Pipelines
    rhi::PipelineHandle capture_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle dilate_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle light_cull_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle light_eval_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle indirect_trace_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle indirect_resolve_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle indirect_resolve_rp_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle atlas_init_pipeline_{ rhi::handles::INVALID_PIPELINE };
    // [SC per-mesh P2] 静态页合成（Vulkan-only；Metal 走原 capture 路径）。
    rhi::PipelineHandle static_composite_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineLayoutHandle static_composite_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetLayoutHandle static_composite_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetHandle static_composite_set_{ rhi::handles::INVALID_DESCRIPTOR_SET };
    rhi::ResourceHandle static_composite_info_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle static_composite_pool_buffer_{ rhi::handles::INVALID_RESOURCE };
    std::unique_ptr<SurfaceStaticPages> static_pages_;
    BoundaryStaticSamples boundary_samples_;
    uint32_t surface_seed_epoch_{ 0xFFFFFFFFu };
    uint32_t static_composite_epoch_{ 0xFFFFFFFFu };   // 已合成的分配纪元
    uint32_t static_composite_card_count_{ 0 };        // 上次合成的静态卡数（诊断）
    uint64_t static_composite_pool_bytes_{ 0 };        // 上次合成的页字节（诊断）
    rhi::PipelineHandle capture_gather_pipeline_{ rhi::handles::INVALID_PIPELINE };
    // A7: write/clear phases of the three-dispatch capture (same comp file)
    rhi::PipelineHandle capture_write_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle capture_clear_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle card_fill_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle shadow_pipeline_{ rhi::handles::INVALID_PIPELINE };   // T3.3

    // Pipeline layouts
    rhi::PipelineLayoutHandle capture_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineLayoutHandle dilate_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineLayoutHandle light_cull_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineLayoutHandle light_eval_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineLayoutHandle indirect_trace_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineLayoutHandle indirect_resolve_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineLayoutHandle atlas_init_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineLayoutHandle capture_gather_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineLayoutHandle card_fill_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineLayoutHandle shadow_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };   // T3.3

    // Descriptor sets (triple-buffered per pass)
    rhi::DescriptorSetHandle atlas_init_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetHandle capture_gather_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetHandle card_fill_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetHandle shadow_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };   // T3.3
    rhi::DescriptorSetHandle capture_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetHandle dilate_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetHandle light_cull_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetHandle light_eval_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetHandle indirect_trace_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetHandle indirect_resolve_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };

    // Runtime buffers
    LightDispatchBuffers light_dispatch_buffers_;
    LightDispatchSlots* borrowed_light_slots_{};
    bool UseLightSlots() const { return borrowed_light_slots_ || experimental_light_dispatch_slots_; }
    bool experimental_light_dispatch_slots_ = false;
    u32 last_light_info_slot_ = 0;
    u64 light_dispatch_consumed_serial_[3]{};
    rhi::ResourceHandle ray_hits_buffer_{ rhi::handles::INVALID_RESOURCE };
    // G (plan §三.G): actual hit capacity of ray_hits_buffer_ in ProbeRayHit
    // entries (tilesX×tilesY×raysPerProbe) — sized from the runtime tile
    // config, guarded before every trace/resolve dispatch.
    u64 ray_hits_capacity_{ 0 };
    // B (plan §三.B): per-tile validity bitmask (1 bit per tile, packed u32).
    // A set bit means "ray_hits for this tile were consumed while current" —
    // resolve may carry that tile's history; a clear bit means never-traced
    // (or post-reset) and its texels must be explicit zeros, never stale
    // hits reinterpreted as measurements. Recreated (zeroed) when the tile
    // grid or the card set changes.
    rhi::ResourceHandle indirect_tile_valid_buffer_{ rhi::handles::INVALID_RESOURCE };
    // GI 能量所有权修复 Phase 5a: 灯光修改事件 → 下帧 tile validity 位图
    // 强制清零（indirect tile EMA 历史失效，radiosity 重新积累）。
    bool tile_validity_reset_pending_{ false };
    u64 indirect_tile_config_sig_{ 0 };
    // A (plan §三.A): per-tile INCIDENT radiance + validity (triple-buffered,
    // tile-domain EMA) and the compat-evidence tile texture (oct normal /
    // capture depth / owning card id, single-buffered — rewritten per frame).
    rhi::ResourceHandle indirect_tile_tex_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle indirect_tile_aux_{ rhi::handles::INVALID_RESOURCE };
    // A: reconstruct pass (tile-grid → validated continuous full atlas).
    rhi::PipelineHandle indirect_reconstruct_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineLayoutHandle indirect_reconstruct_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetLayoutHandle indirect_reconstruct_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetHandle indirect_reconstruct_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET,
        rhi::handles::INVALID_DESCRIPTOR_SET
    };
    // Dynamic SurfaceCache: Sparse-Atlas Active-Tile Compaction + DispatchIndirect
    // + Local Invalidation (PRIMAL_SC_ACTIVE_TILE_INDIRECT, PRIMAL_SC_INCREMENTAL_UPDATE).
    bool sc_active_tile_indirect_requested_{ false };
    rhi::DescriptorSetLayoutHandle active_tile_compact_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::PipelineLayoutHandle active_tile_compact_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineHandle active_tile_reset_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle active_tile_compact_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle active_tile_args_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::DescriptorSetHandle active_tile_compact_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetLayoutHandle indirect_carry_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::PipelineLayoutHandle indirect_carry_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineHandle indirect_carry_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::DescriptorSetHandle indirect_carry_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetLayoutHandle indirect_trace_ind_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::PipelineLayoutHandle indirect_trace_ind_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineHandle indirect_trace_ind_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::DescriptorSetHandle indirect_trace_ind_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetLayoutHandle indirect_resolve_ind_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::PipelineLayoutHandle indirect_resolve_ind_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineHandle indirect_resolve_ind_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::DescriptorSetHandle indirect_resolve_ind_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::DescriptorSetLayoutHandle indirect_reconstruct_ind_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::PipelineLayoutHandle indirect_reconstruct_ind_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineHandle indirect_reconstruct_ind_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::DescriptorSetHandle indirect_reconstruct_ind_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };
    rhi::ResourceHandle active_tile_compact_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    rhi::ResourceHandle active_tile_owned_buffers_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    u64 active_tile_owned_bytes_[3]{};
    u32 active_tile_owned_counts_[3]{};
    rhi::ResourceHandle active_tile_dirty_mask_buffers_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    u64 active_tile_dirty_mask_bytes_[3]{};
    rhi::ResourceHandle active_tile_trace_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle active_tile_carry_buffer_{ rhi::handles::INVALID_RESOURCE };
    u64 active_tile_list_capacity_{ 0 };
    rhi::ResourceHandle active_tile_counts_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle active_tile_args_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle dirty_rect_clear_buffers_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    u64 dirty_rect_clear_bytes_[3]{};
    uint32_t last_incremental_update_epoch_{ 0 };
    uint32_t last_owned_tile_count_{ 0 };
    uint32_t last_dirty_static_composite_cards_{ 0 };
    uint32_t last_dirty_invalidated_tiles_{ 0 };
    uint64_t active_tile_indirect_dispatches_{ 0 };
    std::vector<uint32_t> pending_dirty_tile_cards_;
    // A7: nearest-depth scratch (u32 floatBits per atlas texel) for the
    // three-dispatch GBuffer-gather capture (clear → atomicMin → write).
    rhi::ResourceHandle capture_min_depth_buffer_{ rhi::handles::INVALID_RESOURCE };
    // T3.3 (D10): indirect trace/resolve wiring — params UBOs, per-frame
    // indirect_out target and a 16B dummy for the unused GlobalShaderData slot.
    rhi::ResourceHandle indirect_tile_owner_buffers_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    u64 indirect_tile_owner_bytes_[3]{};
    u64 indirect_tile_owner_signatures_[3]{~u64(0),~u64(0),~u64(0)};
    rhi::ResourceHandle indirect_trace_params_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle indirect_resolve_params_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE };
    // [SC per-mesh P4] 射线 lookup 分类统计（15×u32，host-visible，常驻绑定）。
    rhi::ResourceHandle ray_lookup_stats_buffer_{ rhi::handles::INVALID_RESOURCE };
    uint32_t ray_lookup_stats_dumped_{ 0 };
    // Vulkan/D3D12 use rectangle clears. Desktop Metal binds three immutable
    // sets, each covering one lighting, no-direct and indirect slot.
    rhi::PipelineHandle page_clear_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineLayoutHandle page_clear_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetLayoutHandle page_clear_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::DescriptorSetHandle page_clear_sets_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET,
        rhi::handles::INVALID_DESCRIPTOR_SET};
    SurfaceCachePageClear page_clear_;
    void ClearReassignedPages(rhi::RHICommandBuffer* cmd, u32 frame, u32 slot,
                              rhi::ResourceHandle rects, bool neutral);
    rhi::ResourceHandle indirect_out_tex_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle indirect_dummy_cb_{ rhi::handles::INVALID_RESOURCE };
    // 1x1 stand-in for shader-layout SampledImage slots that the resolve
    // pass never reads — binding a real atlas there forces the descriptor's
    // SHADER_READ_ONLY_OPTIMAL expectation onto a texture that is parked in
    // GENERAL for storage writes (VUID-vkCmdDraw-None-09600 every dispatch).
    rhi::ResourceHandle indirect_dummy_tex_{ rhi::handles::INVALID_RESOURCE };
    // T3.3: atlas-space directional visibility (float per atlas texel,
    // CPU-initialized to 1.0) + triple-buffered shadow params CB.
    rhi::ResourceHandle shadow_visibility_buffer_{ rhi::handles::INVALID_RESOURCE };
    bool s_ab_readback_done_ = false;
    bool s_albedo_readback_done_ = false;
    rhi::ResourceHandle sc_offline_sdf_texture_{ rhi::handles::INVALID_RESOURCE };
    math::v3 sc_offline_sdf_origin_{};
    math::v3 sc_offline_sdf_extent_{};
    u32 sc_offline_sdf_resolution_ = 0;
    bool sc_offline_sdf_signed_ = false;
    rhi::ResourceHandle shadow_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };

    u32 atlas_size_ = 0;
    u32 page_size_ = 0;
    u32 light_eval_rr_cursor_ = 0;   // T1.4: round-robin card cursor for page-budget LightEval
    SurfaceCacheHistory history_;
    SurfaceCacheBufferSeeds pending_seeds_;
    GITemporalStrategy temporal_strategy_ = GITemporalStrategy::EMA;   // X2/A3 枚举存储（暂不改变行为）

    // [WRC 计划 Stream D1]（PRIMAL_SC_PRIORITY=1）：卡片重要性打分的新鲜度
    // 状态——上次被 LightEval / card-view capture 服务的帧号。打分 =
    // 屏幕占比代理(4·ex·ey) × 1/dist² × mix(1, freshness, importance_weight)，
    // d > surface_cache_update_distance 的卡片 score=0（两个死配置参数复活）。
    std::vector<u32> card_light_last_frame_;
    std::vector<u32> card_capture_last_frame_;

    // GBuffer-gather capture state
    rhi::ResourceHandle capture_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    // T4.4 v1: capture emissive 源（场景级 uniform；PRIMAL_SC_EMISSIVE="r,g,b"，
    // 默认 0 = 行为不变）。per-material 源随 GBuffer-emissive 批次落地。
    rhi::ResourceHandle capture_emissive_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    // T4.4: per-instance emissive 表（SetInstanceEmissive 写入；a>0.5 覆盖
    // 场景级源）。容量 kMaxEmissiveInstances，索引 = mesh_instance_id。
    static constexpr u32 kMaxEmissiveInstances = 1024;
    rhi::ResourceHandle instance_emissive_buffer_{
        rhi::handles::INVALID_RESOURCE };
    bool instance_emissive_dirty_ = false;
    std::array<math::v4, kMaxEmissiveInstances> instance_emissive_cpu_{};
    // CardFill (SDF-based fill) state
    rhi::ResourceHandle card_fill_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    rhi::ResourceHandle card_fill_writer_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    rhi::DescriptorSetLayoutHandle card_fill_writer_set_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::PipelineHandle card_fill_writer_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineLayoutHandle card_fill_writer_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetHandle card_fill_writer_set_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET,
        rhi::handles::INVALID_DESCRIPTOR_SET
    };
    bool atlas_seeded_ = false;   // AtlasInit runs once; Capture overwrites per frame
    LightWriterSnapshot light_writer_snapshot_{};
    // One-shot Vulkan diagnostic; these results never enter production lookup.
    struct BoundaryLightingProof {
        rhi::ResourceHandle points{rhi::handles::INVALID_RESOURCE},visibility{rhi::handles::INVALID_RESOURCE},
            results{rhi::handles::INVALID_RESOURCE},staging{rhi::handles::INVALID_RESOURCE};
        rhi::PipelineHandle pipelines[5]{rhi::handles::INVALID_PIPELINE,rhi::handles::INVALID_PIPELINE,rhi::handles::INVALID_PIPELINE,rhi::handles::INVALID_PIPELINE,rhi::handles::INVALID_PIPELINE};
        rhi::PipelineLayoutHandle layouts[5]{rhi::handles::INVALID_PIPELINE_LAYOUT,rhi::handles::INVALID_PIPELINE_LAYOUT,rhi::handles::INVALID_PIPELINE_LAYOUT,rhi::handles::INVALID_PIPELINE_LAYOUT,rhi::handles::INVALID_PIPELINE_LAYOUT};
        rhi::DescriptorSetLayoutHandle set_layouts[5]{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT,rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT,rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT,rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT,rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
        rhi::DescriptorSetHandle sets[5]{rhi::handles::INVALID_DESCRIPTOR_SET,rhi::handles::INVALID_DESCRIPTOR_SET,rhi::handles::INVALID_DESCRIPTOR_SET,rhi::handles::INVALID_DESCRIPTOR_SET,rhi::handles::INVALID_DESCRIPTOR_SET};
        rhi::ResourceHandle radio_buffers[6]{rhi::handles::INVALID_RESOURCE,rhi::handles::INVALID_RESOURCE,rhi::handles::INVALID_RESOURCE,rhi::handles::INVALID_RESOURCE,rhi::handles::INVALID_RESOURCE,rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle cache{rhi::handles::INVALID_RESOURCE},cache_staging{rhi::handles::INVALID_RESOURCE};
        BoundaryRadianceCache::Key cache_key{};
        bool cache_recorded=false,reused=false,consumer_recorded=false,readback_requested=false;
        u64 completion_serial=0;
        rhi::QueryPoolHandle timings{rhi::handles::INVALID_QUERY_POOL};
        u32 timing_mask=0,timing_frame=UINT32_MAX;
        std::vector<BoundaryLightPoint> cpu_points;
        rhi::ResourceHandle mixed_index{rhi::handles::INVALID_RESOURCE};
        std::vector<u32> mixed_words;
        rhi::ResourceHandle lookup_lighting{rhi::handles::INVALID_RESOURCE};
        u64 radio_offsets[8]{},radio_sizes[8]{},radio_bytes=0,radio_staging_capacity=0;
        bool radio_traced=false,radio_recorded=false;
        u64 offsets[10]{},sizes[10]{},bytes=0,staging_capacity=0;
        u32 count=0,frame=0,epoch=0;
        bool failed=false,shadowed=false,recorded=false,dumped=false;
    } boundary_light_proof_[3];
    u32 boundary_proof_slot_=0;
    void BoundaryTimestamp(rhi::RHICommandBuffer* cmd,u32 query);
    BoundaryLightingProof& BoundaryProof(){return boundary_light_proof_[boundary_proof_slot_];}
    std::vector<BoundaryPointIndex::Group> boundary_atlas_groups_;
    u32 boundary_atlas_epoch_=UINT32_MAX;
    BoundaryRadianceCache boundary_radiance_cache_;
    bool ReadbackBoundaryLookupProof(const char* prefix);
    bool RecordBoundaryRadianceCache(rhi::RHICommandBuffer* cmd,rhi::ResourceHandle params);
    bool PrepareBoundaryLightingProof(u32 frame,u32 slot);
    void ReleaseBoundaryLightingProof();
    bool PrepareBoundaryRadiosityProof(u32 pass,const std::vector<rhi::DescriptorSetLayoutBinding>& bindings);
    CardFillAuditView card_fill_audit_{};
    std::vector<SurfaceCacheCard> card_fill_audit_cards_;
    SurfaceCacheOptionalAtlases optional_atlases_;
    IndirectDispatchCounts indirect_dispatch_counts_{};
    void ClearNewOptionalAtlases(rhi::RHICommandBuffer* cmd, u64 frame);
    bool can_defer_atlases_{};
    bool can_reconstruct_tiles_{};
    bool cache_view_ready_{};
    bool on_demand_atlases_requested_{ false };
    u64 last_frame_{};
};

} // namespace primal::graphics::lumen

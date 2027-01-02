#pragma once

#include "CommonHeaders.h"
#include "../RHI/Core/RHITypes.h"
#include "../RHI/Core/FrameSlotCompletion.h"
#include "../Scene/RenderSceneSnapshot.h"
#include <memory>
#include <span>
#include <mutex>
#include <atomic>
#include <array>
#include <vector>

namespace prism::graphics { struct WorldLightRecord; }

namespace prism::graphics::rhi {
    class RHIDeviceBase;
    class RHICommandBuffer;
}

namespace prism::graphics::nanite {

class NaniteStreamingManager;
class NaniteResourceManager;
class GPUDrivenDrawPipeline;
enum class MixedBatchKind : u8;

struct CullingConfig {
    u32 max_clusters_per_dispatch{ 100000 };
    u32 max_instances_per_dispatch{ 10000 };
    float lod_bias{ 1.0f };
    float dag_pixel_error{1.0f};
    // [PassDebugView 排查] PRIMAL_OCCLUSION=0 可关遮挡剔除（HZB 异常时全剔的 A/B 位）。
    bool enable_occlusion_culling{ [] {
        const char* e = std::getenv("PRIMAL_OCCLUSION");
        return !(e && e[0] == '0');
    }() };
    bool enable_lod_selection{ true };
    bool enable_small_object_culling{ false }; // Keep disabled for now
    bool enable_streaming_feedback{ true };
    bool debug_visualization{ false };
    bool enable_gpu_culling{ true };
    float small_object_threshold{ 0.01f }; // Screen space threshold
    uint32_t max_lod_levels{ 4 };
    bool enable_debug_output{ false }; // Enable culling debug output
};

struct ClusterBounds {
    math::v3 min{ 0.0f, 0.0f, 0.0f };
    math::v3 max{ 0.0f, 0.0f, 0.0f };
    float screen_space_error{ 1.0f };
};

// Debug culling data structure
struct CullingDebugData {
    float view_space_z;           // Z value in view space
    float bounds_radius;          // Object bounding radius
    float distance_to_camera;     // Distance from camera
    u32 is_visible;              // Visibility result
    u32 instance_id;             // Instance identifier
    u32 cluster_id;              // Cluster identifier
    u32 culling_reason;          // Why it was culled (0=frustum, 1=distance, 2=none, 3=backface)
    u32 culling_plane;           // 🔥 NEW: Which plane caused culling (0=left, 1=right, 2=bottom, 3=top, 4=near, 5=far, 0xFFFFFFFF=none)
    float plane_distances[6];     // 🔥 NEW: Distance to each frustum plane for debugging

    // 🔥 NEW: Backface culling specific data
    u32 meshlet_id;              // Meshlet ID for backface culling
    float backface_cos_angle;     // Cosine of angle between view dir and cone axis
    float backface_cutoff;        // Cone cutoff value for debugging
    u32 is_backface_culled;      // Whether backface culling was triggered (0=no, 1=yes)
};

struct VisibilityResult {
    std::atomic<uint32_t> is_visible{ 0 };
    uint32_t cluster_index{ 0 };
    uint32_t instance_index{ 0 };
    uint32_t padding{ 0 };
};

struct ClusterDrawBatch {
    rhi::ResourceHandle visible_cluster_list_buffer{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle indirect_args_buffer{rhi::handles::INVALID_RESOURCE};
    u32 materialPages{};
    bool opaqueCoverage{}; // All owners passed both material coverage checks.
    u32 draw_command_count{1};
    bool operator==(const ClusterDrawBatch&) const = default;
};

struct CullingResults {
    u32 visible_cluster_count{ 0 };
    u32 visible_instance_count{ 0 };
    u32 culled_cluster_count{ 0 };
    u32 culled_instance_count{ 0 };
    u32 lod_transitions{ 0 };
    bool needs_readback{ false }; // Flag to indicate when GPU->CPU readback is needed

    rhi::ResourceHandle indirect_args_buffer{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle instance_visibility_buffer{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle cluster_visibility_buffer{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle visible_cluster_list_buffer{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle draw_command_buffer{ rhi::handles::INVALID_RESOURCE };

    // The first draw uses the two handles above. Later draws follow in map order.
    std::vector<ClusterDrawBatch> additional_draws;
    u32 first_material_pages{};
    bool first_opaque_coverage{};
    u32 coverage_material_revision{};
    u64 coverage_surface_revision{};
    u32 draw_command_count{1};
    u64 batch_meshlet_revision{};
    rhi::ResourceHandle batch_meshlets{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle batch_instances{rhi::handles::INVALID_RESOURCE};
};

class GPUCullingPipeline {
public:
    static constexpr u32 kDrawBucketCount = 5u;
    static constexpr u32 kDrawBucketMaxTris[kDrawBucketCount]  = { 8u, 16u, 32u, 64u, 128u };
    static constexpr u32 kDrawBucketMaxVerts[kDrawBucketCount] = { 24u, 48u, 96u, 192u, 384u };
    static constexpr u32 kMaxCompactWorkgroups = 256u;
    // Header plus per-workgroup totals/prefixes. Lane scans stay in shared memory.
    static constexpr u32 kVisibleCounterWords = 16u + kMaxCompactWorkgroups * kDrawBucketCount;

    // Bitmask stored in CullingConstants::b1_flags (0 = legacy ABI/behavior).
    static constexpr u32 kCullFlagParallelExpand     = 1u << 0;
    static constexpr u32 kCullFlagDrawBuckets        = 1u << 1;
    static constexpr u32 kCullFlagConservativeMaxHZB = 1u << 2;
    static constexpr u32 kCullFlagMultiWgCompact     = 1u << 3;

    static GPUCullingPipeline& Get();

    GPUCullingPipeline();
    ~GPUCullingPipeline();
    
    GPUCullingPipeline(const GPUCullingPipeline&) = delete;
    GPUCullingPipeline& operator=(const GPUCullingPipeline&) = delete;
    
    bool Initialize(rhi::RHIDeviceBase* device, const CullingConfig& config = CullingConfig{});
    void Shutdown();
    void CancelIndirectReadback() { indirect_readbacks_.Cancel(); }
    void CommitIndirectReadback(u32 slot, bool submitted);
    void CompleteIndirectReadbackAfterWait(u32 slot);
    
    bool Execute(rhi::RHICommandBuffer* cmd_buffer,
                const RenderSceneSnapshot& snapshot,
                const math::m4x4& view_matrix,
                const math::m4x4& projection_matrix,
                NaniteStreamingManager* streaming_manager = nullptr,
                u32 buffer_index = 0, math::v2 jitter = {});
    
    // Prepare before accepting the camera. Recording consumes this slot's
    // packed ranges once, with the actual jitter and occlusion history.
    enum class BatchPreparation { Ready, MapFailed, Invalid };
    BatchPreparation PrepareBatches(const RenderSceneSnapshot& snapshot, u32 slot,
                                    std::span<const WorldLightRecord> lights = {});
    bool ExecuteBatched(rhi::RHICommandBuffer* cmd, const RenderSceneSnapshot& snapshot,
                        const math::m4x4& view, const math::m4x4& projection, u32 bufferIndex,
                        math::v2 jitter = {});

    // After Pass 1 raster + current-frame HZB rebuild: retest recorded occluded
    // DAG nodes/clusters and publish only newly visible rows. No-op success
    // when Pass 1 did not arm 2-pass HZB.
    bool ExecuteHzbOcclusionPass2(rhi::RHICommandBuffer* cmd_buffer,
                                  const RenderSceneSnapshot& snapshot,
                                  const math::m4x4& view_matrix,
                                  const math::m4x4& projection_matrix,
                                  u32 buffer_index = 0);
    // Geometry is published before Execute creates the traversal PSOs.
    // Gating streaming on those PSOs would force every first scene eager.
    bool DagTraversalEnabled() const { return initialized_ && dag_traversal_enabled_; }
    bool NeedsHzbOcclusionPass2() const { return hzb_two_pass_pending_; }
    bool HzbOcclusionPass2Ran() const { return hzb_two_pass_ran_; }

    const CullingResults& GetResults() {
        // Try to update results from GPU if readback is needed
        const_cast<GPUCullingPipeline*>(this)->UpdateResults();
        return results_;
    }
    // Importing a slot for graph construction does not publish a draw.
    bool CanConsumeResults(const CullingResults& value, u32 slot) const {
        if (!initialized_ || slot >= frame_resources_.size() || slot != current_frame_resource_)
            return false;
        const auto& frame = frame_resources_[slot];
        return value.indirect_args_buffer != rhi::handles::INVALID_RESOURCE &&
               value.visible_cluster_list_buffer != rhi::handles::INVALID_RESOURCE &&
               value.indirect_args_buffer == results_.indirect_args_buffer &&
               value.visible_cluster_list_buffer == results_.visible_cluster_list_buffer &&
               value.draw_command_count == results_.draw_command_count &&
               value.first_material_pages == results_.first_material_pages &&
               value.first_opaque_coverage == results_.first_opaque_coverage &&
               value.coverage_material_revision == results_.coverage_material_revision &&
               value.coverage_surface_revision == results_.coverage_surface_revision &&
               value.additional_draws == results_.additional_draws &&
               value.batch_meshlet_revision == results_.batch_meshlet_revision &&
               value.batch_meshlets == results_.batch_meshlets && value.batch_instances == results_.batch_instances &&
               value.indirect_args_buffer == frame.indirect_args_buffer &&
               value.visible_cluster_list_buffer == frame.visible_cluster_list_buffer;
    }

    // Limits are fixed by the physical buffers at initialization. Runtime
    // config changes must never make those allocations appear larger.
    bool FitsDispatch(const RenderSceneSnapshot& snapshot) const;
    bool NeedsBatches(const RenderSceneSnapshot& snapshot) const;
    bool CanBatch(const RenderSceneSnapshot& snapshot) const;
    bool PreferMixedStatic(const RenderSceneSnapshot& snapshot) const;
    void RequestDagStreaming(const RenderSceneSnapshot& snapshot, const math::m4x4& view,
                             const math::m4x4& projection, bool cameraCut);
    const CullingConfig& GetConfig() const { return config_; }
    
    void SetConfig(const CullingConfig& config) { config_ = config; }
    void SetLODBias(float bias) { config_.lod_bias = bias; }

    // Debug bypass for the gray-white bug investigation. When true, the next
    // Execute() call will set CullingConstants.force_pass_all = 1, which stage4
    // of GPUCullingPipeline.wgsl consumes to skip the instance-visibility check
    // and the far-plane cluster cull. Effect: all clusters from all instances
    // survive the culling pipeline and reach DrawIndirect. Use to bisect whether
    // the gray-white bug originates in stage4's visibility/far-plane logic or
    // downstream (stage5 occlusion, stage6/7 compact+indirect, or post-cull).
    void SetForcePassAll(bool enabled) { force_pass_all_debug_ = enabled; }
    bool IsForcePassAll() const { return force_pass_all_debug_; }

    // Set HZB System for occlusion culling
    void SetHZBSystem(class HZBSystem* hzb_system) {
        hzb_system_ = hzb_system;
        bound_hzb_.fill(rhi::handles::INVALID_RESOURCE);
        // Rebind each slot only after the host has waited for its fence.
    }

    // Set GPU Draw Pipeline for accessing global meshlet buffer (for backface culling)
    void SetGPUDrawPipeline(GPUDrivenDrawPipeline* pipeline) { gpuDrawPipeline_ = pipeline; }

    // Debug methods
    void EnableDebugOutput(bool enable) { config_.enable_debug_output = enable; }
    bool ReadDebugData(utl::vector<prism::graphics::nanite::CullingDebugData>& out_debug_data);
    
    bool IsInitialized() const { return initialized_; }

    // Helper to get frame resources for external systems (like RenderGraph)
    rhi::ResourceHandle GetIndirectBuffer(u32 frame_index) const {
        return frame_resources_[frame_index % 3].indirect_args_buffer;
    }

    rhi::ResourceHandle GetVisibleClusterListBuffer(u32 frame_index) const {
        return frame_resources_[frame_index % 3].visible_cluster_list_buffer;
    }

    // [PassDebugView 排查] 可见 counter（atomic，u32）——GPU 剔除输出的真实可见数。
    rhi::ResourceHandle GetVisibleCounterBuffer(u32 frame_index) const {
        return frame_resources_[frame_index % 3].visible_counter_buffer;
    }

private:
    rhi::RHIDeviceBase* device_{ nullptr };
    CullingConfig config_;
    CullingResults results_;
    
    // Metal debug labels resolve the shader handle while binding the PSO.
    std::array<rhi::ShaderHandle, 8> stage_shaders_{};
    rhi::ResourceHandle reset_buffers_pipeline_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle frustum_culling_pipeline_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle distance_culling_pipeline_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle lod_selection_pipeline_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle cluster_expansion_pipeline_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle occlusion_culling_pipeline_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle compaction_pipeline_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle indirect_command_pipeline_{ rhi::handles::INVALID_RESOURCE };
    
    rhi::ResourceHandle streaming_feedback_pipeline_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle update_access_time_pipeline_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle check_residency_pipeline_{ rhi::handles::INVALID_RESOURCE };

    // Triple-buffered frame resources for Culling-Draw synchronization
    struct FrameResources {
        rhi::ResourceHandle instance_visibility_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle cluster_visibility_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle visible_counter_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle cluster_visibility_counter_buffer{ rhi::handles::INVALID_RESOURCE }; // NEW: Atomic counter for cluster expansion
        rhi::ResourceHandle visible_cluster_list_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle indirect_args_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle culling_constants_buffer{ rhi::handles::INVALID_RESOURCE };
        u32 frame_index{ 0 };
        bool in_use{ false };
    };
    std::array<FrameResources, 3> frame_resources_;
    u32 current_frame_resource_{ 0 };

    // Only scratch and counters are reused between dispatches. Batch zero
    // borrows its constants and draw buffers from the ordinary frame slot.
    struct BatchResources {
        rhi::DescriptorSetHandle set{rhi::handles::INVALID_DESCRIPTOR_SET};
        rhi::ResourceHandle instances{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle constants{rhi::handles::INVALID_RESOURCE};
        ClusterDrawBatch draw;
        u32 instanceCapacity{}, clusterCapacity{};
        u32 instanceCount{}, clusterCount{}, globalBase{};
        u32 listCapacity{};
        MixedBatchKind kind{};
    };
    friend struct BatchRecordingProbe;
    std::array<std::vector<BatchResources>, 3> batches_;
    struct PreparedBatches {
        std::array<u64, 4> identity{};
        u32 slot{}, count{};
        bool mixed{};
        u32 materialRevision{};
        u64 surfaceRevision{};
    } prepared_;
    struct MaterialBatchCache {
        PreparedBatches prepared;
        u64 meshletRevision{};
        u32 materialRevision{};
    };
    std::array<MaterialBatchCache, 3> material_batches_{};
    bool ReserveBatch(BatchResources& batch, u32 instances, u32 clusters, bool first);

    struct Dispatch {
        rhi::DescriptorSetHandle set;
        u32 instances, clusters;
    };

    rhi::ResourceHandle hiz_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle occlusion_query_buffer_{ rhi::handles::INVALID_RESOURCE };

    // Pointer to HZB System for occlusion culling
    class HZBSystem* hzb_system_{ nullptr };

    // Pointer to GPU Draw Pipeline for accessing global meshlet buffer
    GPUDrivenDrawPipeline* gpuDrawPipeline_{ nullptr };

    // Triple-buffered debug buffers to avoid data races
    std::array<rhi::ResourceHandle, 3> culling_debug_buffers_{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE};
    static constexpr u32 MAX_DEBUG_ENTRIES = 1000; // Limit debug data size

    // Copies use the host's physical slot, not an independent frame counter.
    // Hosts without a proven slot completion never consume the staging data.
    // Initialization-time diagnostic policy; no live toggle can retire a
    // staging buffer while its copy is in flight. Production Stage7 is separate.
    bool vk_cull_diagnostics_enabled_{true};
    std::array<rhi::ResourceHandle, 3> indirect_readback_staging_{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE};
    rhi::FrameSlotReadback<u32> indirect_readbacks_; // source cluster count
    u32 indirect_sample_count_{};
    void ReadIndirectCount(u32 slot, u32 sourceClusters, bool waited);

    rhi::PipelineLayoutHandle culling_pipeline_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetLayoutHandle culling_descriptor_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    // Note: brace-init with a single value only initializes element 0 — the rest
    // get value-initialized to 0, which is a VALID DescriptorSetHandle. UpdateHZBBindings
    // would then write to descriptor sets belonging to OTHER layouts (silent corruption).
    std::array<rhi::DescriptorSetHandle, 3> culling_descriptor_sets_{ rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET };
    
    rhi::PipelineLayoutHandle streaming_pipeline_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetLayoutHandle streaming_descriptor_layout_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    // T4.6.5 part 30.6 (X6 fix): triple-buffer streaming descriptor set.
    // Single-set variant updated every frame while the prior frame's cmd
    // buffer was still in flight → VUID-vkUpdateDescriptorSets-None-03047.
    std::array<rhi::DescriptorSetHandle, 3> streaming_descriptor_sets_{
        rhi::handles::INVALID_DESCRIPTOR_SET,
        rhi::handles::INVALID_DESCRIPTOR_SET,
        rhi::handles::INVALID_DESCRIPTOR_SET
    };

    bool initialized_{ false };
    std::mutex mutex_;

    // Execution state tracking (replaces static locals in Execute())
    // These must be member variables to reset properly across Initialize/Shutdown cycles
    // T4.6.5 part 30.2: previously these were file/function-scope statics, which
    // leaked across sub-tests in the same binary — singleton Shutdown left them
    // set, so the next sub-test's Execute never re-created descriptor sets on
    // the new device → null descriptor set cascade.
    u32 execute_call_count_{ 0 };
    bool basic_descriptor_sets_created_{ false };
    std::array<rhi::ResourceHandle, 3> bound_hzb_{};
    // Bind only the retired frame slot. Snapshot and merged geometry have independent lifetimes.
    std::array<std::array<rhi::ResourceHandle, 3>, 3> bound_geometry_{};
    u32 matrix_print_count_{ 0 };

    // T4.6.5 part 30.2: converted from function-scope statics for the same reason.
    rhi::ResourceHandle placeholder_meshlet_buffer_{ rhi::handles::INVALID_RESOURCE };
    std::array<rhi::ResourceHandle, 3> streaming_constant_buffers_{ rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE };
    bool warned_streaming_constants_invalid_{ false };

    // Reflects CullingConstants.force_pass_all for the diagnostic toggle.
    // Default false so production behavior is unchanged.
    bool force_pass_all_debug_{false};
    bool stable_compaction_{false};
    u32 compaction_group_size_{64};
    bool draw_buckets_{};
    bool dag_traversal_enabled_{true};
    bool dag_hzb_enabled_{true};
    bool dag_pipelines_ready_{false};
    float dag_pixel_error_{1.0f};
    // Runtime ClusterGroup DAG + 4-way BVH traversal resources (Layout A: 1 UBO + 8 SSBOs;
    // Layout B: 1 UBO + 2 SSBOs so dag_dispatch_args is never UAV & IndirectArg simultaneously).
    std::array<rhi::ShaderHandle, 7> dag_shaders_{};
    rhi::DescriptorSetLayoutHandle dag_traversal_dsl_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::PipelineLayoutHandle dag_traversal_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::DescriptorSetLayoutHandle dag_prepare_dsl_{ rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT };
    rhi::PipelineLayoutHandle dag_prepare_layout_{ rhi::handles::INVALID_PIPELINE_LAYOUT };
    rhi::PipelineHandle dag_reset_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle dag_seed_roots_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle dag_prepare_nodes_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle dag_traverse_bvh4_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle dag_prepare_leaves_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle dag_eval_clusters_pipeline_{ rhi::handles::INVALID_PIPELINE };
    rhi::PipelineHandle dag_reseed_occluded_pipeline_{ rhi::handles::INVALID_PIPELINE };

    struct DagFrameResources {
        u32 capacity{};
        rhi::ResourceHandle constants_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle constants_buffer_pass2{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle counters_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle dispatch_args_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle queues_buffer{ rhi::handles::INVALID_RESOURCE };
        rhi::DescriptorSetHandle traversal_set{ rhi::handles::INVALID_DESCRIPTOR_SET };
        rhi::DescriptorSetHandle prepare_set{ rhi::handles::INVALID_DESCRIPTOR_SET };
        rhi::DescriptorSetHandle traversal_set_pass2{ rhi::handles::INVALID_DESCRIPTOR_SET };
        rhi::DescriptorSetHandle prepare_set_pass2{ rhi::handles::INVALID_DESCRIPTOR_SET };
        std::array<rhi::ResourceHandle, 3> bound_geometry{}; // {instances, dag_data, meshlets}
        std::array<rhi::ResourceHandle, 3> bound_geometry_pass2{};
        rhi::ResourceHandle bound_hzb{ rhi::handles::INVALID_RESOURCE };
        rhi::ResourceHandle bound_hzb_pass2{ rhi::handles::INVALID_RESOURCE };
    };
    std::array<DagFrameResources, 3> dag_frames_;

    struct alignas(16) DagTraversalUniforms {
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
        f32        ortho_world_units_per_texel; // >0: ortho ComputeOrthoProjectedError; 0: perspective
        math::m4x4 prev_view_matrix;
        math::m4x4 prev_projection_matrix;
    };
    static_assert(sizeof(DagTraversalUniforms) == 416, "DagTraversalUniforms ABI drift");
    bool has_prev_camera_{false};
    math::m4x4 prev_view_matrix_{};
    math::m4x4 prev_projection_matrix_{};
    bool dag_two_pass_hzb_enabled_{true};
    bool hzb_two_pass_pending_{false};
    bool hzb_two_pass_ran_{false};
    u32 last_dag_hzb_dilation_px_{1};
    bool last_dag_hzb_active_{false};
    rhi::ResourceHandle visible_counter_zeros_{ rhi::handles::INVALID_RESOURCE };

    u32 allocated_clusters_{};
    u32 allocated_instances_{};

    // Culling constants structure matching Metal shader layout
    struct CullingConstants {
        math::m4x4 view_matrix;
        math::m4x4 projection_matrix;
        math::m4x4 view_projection_matrix;
        math::v4 camera_position;
        float near_plane;
        float far_plane;
        u32 frame_index;
        u32 enable_occlusion_culling;
        u32 enable_lod_selection;
        u32 enable_small_object_culling;
        float small_object_threshold;
        float lod_bias;
        u32 max_lod_levels;
        u32 instance_count;
        u32 cluster_count;
        u32 force_pass_all; // 🔥 DEBUG: Force all geometry to pass culling
        u32 enable_debug_output; // 🔥 DEBUG: Enable debug output
        u32 reserved{};
        // T4.6.5 part 35.2: OOB guard for instance bases lookup.
        u32 total_meshlet_count;
        // [PassDebugView 排查] 视锥近平面符号：+1 = view space +Z forward
        //（编辑器 MetalCamera::createLookToLH），-1 = -Z forward（测试壳
        // CreateLookAtMatrix）。stage1 用它统一近/远平面判据，两种相机约定
        // 都不再全拒。偏移必须与 EngineTest/shaders/GPUCullingPipeline.metal
        // 的 CullingUniforms 追加字段对齐（total_meshlet_count 之后）。
        float view_forward_sign;
        u32 b1_flags{}, hzb_dilation_px{};
        u32 global_cluster_base{};
        u32 packed_batch{};
        float clip_guard_x{}, clip_guard_y{};
        u32 pad[2]{};
    };

    bool CreatePipelines();
    bool CreateDagPipelines();
    bool EnsureDagFrameResources(u32 slot, u32 capacity, rhi::ResourceHandle instances,
                                 rhi::ResourceHandle dagData, rhi::ResourceHandle meshlets);
    void ReleaseDagSlot(DagFrameResources& df);
    void DestroyDagResources();
    bool Stage4_DagTraversal(rhi::RHICommandBuffer* cmd_buffer,
                             const RenderSceneSnapshot& snapshot,
                             const math::m4x4& view_matrix,
                             const math::m4x4& projection_matrix,
                             const math::m4x4& view_projection,
                             const math::v3& camera_position,
                             rhi::ResourceHandle instances,
                             rhi::ResourceHandle meshlets,
                             u32 buffer_index,
                             bool enable_hzb,
                             u32 hzb_dilation_px,
                             bool two_pass_record);

    bool CreateCullingStages(bool wide);
    void DestroyCullingStages();
    bool CreateBuffers();
    bool CreateDescriptorSets(const RenderSceneSnapshot& snapshot,
                              rhi::ResourceHandle meshlets, rhi::ResourceHandle stamped);
    void WriteCullingDescriptors(u32 slot, const RenderSceneSnapshot& snapshot,
                                 rhi::ResourceHandle meshlets, rhi::ResourceHandle stamped);
    bool UpdateHZBBinding(u32 slot);
    void WriteCullingDescriptors(u32 slot, const FrameResources& frame, rhi::DescriptorSetHandle set,
                                 rhi::ResourceHandle instances, rhi::ResourceHandle refs,
                                 rhi::ResourceHandle meshlets);
    bool UploadSnapshot(rhi::RHICommandBuffer* cmd, const RenderSceneSnapshot& snapshot);
    bool WriteBuffer(rhi::ResourceHandle buffer, const void* data, u64 size);

    bool Stage0_ResetBuffers(rhi::RHICommandBuffer* cmd_buffer, const Dispatch& dispatch);

    bool Stage1_FrustumCulling(rhi::RHICommandBuffer* cmd_buffer, const Dispatch& dispatch);
    
    bool Stage2_OcclusionCulling(rhi::RHICommandBuffer* cmd_buffer,
                                 const RenderSceneSnapshot& snapshot,
                                 u32 frame_index);
    
    bool Stage3_LODSelection(rhi::RHICommandBuffer* cmd_buffer,
                            const RenderSceneSnapshot& snapshot,
                            const math::m4x4& view_matrix,
                            const math::v3& camera_position,
                            u32 frame_index);
    
    bool Stage4_InstanceCulling(rhi::RHICommandBuffer* cmd_buffer,
                               const RenderSceneSnapshot& snapshot,
                               u32 frame_index);

    bool Stage2_DistanceCulling(rhi::RHICommandBuffer* cmd_buffer,
                               const RenderSceneSnapshot& snapshot,
                               u32 frame_index);

    bool Stage4_ClusterExpansion(rhi::RHICommandBuffer* cmd_buffer, rhi::DescriptorSetHandle set, u32 workItems);

    bool Stage5_OcclusionCulling(rhi::RHICommandBuffer* cmd_buffer, const Dispatch& dispatch);

    bool Stage6_Compaction(rhi::RHICommandBuffer* cmd_buffer, const Dispatch& dispatch);

    bool Stage7_BuildIndirectCommands(rhi::RHICommandBuffer* cmd_buffer, const Dispatch& dispatch);

    CullingConstants MakeCullingConstants(const RenderSceneSnapshot& snapshot, const math::m4x4& view_matrix,
                                          const math::m4x4& projection_matrix, const math::m4x4& view_projection,
                                          const math::v3& camera_position, u32 frame_index, math::v2 jitter);

    // Helper function to get current frame's descriptor set
    rhi::DescriptorSetHandle GetCurrentFrameDescriptorSet(u32 frame_index) const {
        return culling_descriptor_sets_[frame_index % 3];
    }

    math::v3 extract_camera_position(const math::m4x4& view_matrix);
    void ReadbackResults(const RenderSceneSnapshot& snapshot, u32 frame_index);
    
    bool CompactResults(rhi::RHICommandBuffer* cmd_buffer, u32 frame_index);
    
    void StreamingFeedback(rhi::RHICommandBuffer* cmd_buffer,
                           NaniteStreamingManager* streaming_manager,
                           u32 frame_index);
    
    void UpdateResults();
};

} // namespace prism::graphics::nanite

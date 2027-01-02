#pragma once
#include <span>

#include "CommonHeaders.h"
#include "../RHI/Core/RHIDevice.h"
#include "../RHI/Core/RHITypes.h"
#include "../RHI/Core/RHIResourceLedger.h"
#include "../RHI/Core/RHIMeshAsset.h"
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

namespace prism::graphics::nanite {

class NaniteResourceManager;

struct NaniteStreamingConfig {
    u64 page_pool_size_bytes{ 256 * 1024 * 1024 };
    u32 page_size_bytes{ 256 * 1024 };
    u32 max_requests_per_frame{ 100 };
    f32 eviction_threshold{ 0.8f };
    bool enable_prefetching{ true };
    bool on_demand_page_pool{ false };
    // Explicit workload, independent of eager vs lazy pool allocation.
    bool enable_meshlet_page_draw{ false };
    // ClusterDAG group-page residency. Default off: the draw pipeline keeps
    // uploading the full fine+coarse payload. When on, only pinned coarse
    // groups start resident and finer groups stream in under the byte budget.
    bool enable_dag_streaming{ false };
    u64 dag_payload_budget_bytes{ 0 }; // 0 = page_pool_size_bytes
};

struct DagGroupRequest { u32 global_group{0}; u32 priority{0}; };

struct DagGroupResidency {
    id::id_type geometry_id{ id::invalid_id };
    u32 local_group{ 0 };
    u32 global_group{ 0 };
    u32 depth{ 0 };
    u64 payload_bytes{ 0 };
    u64 last_access_frame{ 0 };
    u32 pending_priority{ 0 };
    bool pinned{ false };
    bool resident{ false };
    bool requested{ false };
    std::vector<u32> parents; // All coarser groups containing a replacement for this group.
};

struct ClusterPageInfo {
    u32 page_index{ UINT32_MAX };
    u32 page_count{};
    u64 last_access_frame{ 0 };
    u32 pool_generation{ 0 };
    u64 payload_checksum{ 0 };
    u64 payload_bytes{ 0 };
    u64 source_revision{ 0 };
    u64 upload_ticket{ 0 };
    u64 last_use_ticket{ 0 };
    u64 last_draw_ticket{ 0 };
    bool is_resident{ false };
};

struct StreamingRequest {
    id::id_type geometry_id;
    u32 cluster_index;
    u32 priority;
    math::v3 camera_position;
};

struct StreamingStats {
    u32 total_clusters_streamed{ 0 };
    u32 total_clusters_evicted{ 0 };
    u32 current_resident_clusters{ 0 };
    u32 page_pool_usage{ 0 };
    u32 pending_requests_count{ 0 };
    f32 avg_streaming_latency_ms{ 0.0f };
    u32 eviction_count{ 0 };
    u32 page_request_count{ 0 };
    u32 logical_page_alloc_count{ 0 };
    u32 retiring_pool_count{ 0 };
    u32 submitted_page_draws{ 0 };
    u32 page_fallback_count{ 0 };
};

class NaniteStreamingManager {
public:
    NaniteStreamingManager() = default;
    ~NaniteStreamingManager() = default;
    
    NaniteStreamingManager(const NaniteStreamingManager&) = delete;
    NaniteStreamingManager& operator=(const NaniteStreamingManager&) = delete;
    
    bool Initialize(rhi::RHIDeviceBase* device, const NaniteStreamingConfig& config);
    // Returns false while an unsubmitted recording or unconfirmed GPU use exists.
    bool Shutdown();
    
    // Without a recording, leave requests queued. The graphics overload returns
    // true if the host must call OnDrawSubmitted or CancelDraw for this batch.
    void ProcessRequests(u64 current_frame);
    bool ProcessRequests(u64 current_frame, rhi::RHICommandBuffer& cmd, u32 slot);
    void UpdateLRU(u64 current_frame, const math::v3& camera_position);
    
    bool IsClusterResident(id::id_type geometry_id, u32 cluster_index) const;
    bool RequestCluster(id::id_type geometry_id, u32 cluster_index, u32 priority, const math::v3& camera_position);
    
    rhi::ResourceHandle GetResidencyBuffer() const { return residency_buffer_; }
    rhi::ResourceHandle GetRequestBuffer() const { return request_buffer_; }
    rhi::ResourceHandle GetFeedbackBuffer() const { return feedback_buffer_; }
    rhi::ResourceHandle GetPagePoolBuffer() const { return page_pool_buffer_; }
    
    const StreamingStats& GetStats() const { return stats_; }
    const NaniteStreamingConfig& GetConfig() const { return config_; }
    
    using ClusterSource = bool (*)(void*, id::id_type, u32, rhi::RHIMeshlet&);
    void SetClusterSource(ClusterSource source, void* context) {
        source_ = source;
        source_context_ = context;
    }
    void SetNaniteResourceManager(NaniteResourceManager* manager);
    void SetResourceLedger(rhi::RHIResourceLedger* ledger) { ledger_ = ledger; }
    void SetOnDemandPagePoolRequested(bool requested) {
        on_demand_page_pool_requested_ = requested;
        request_explicit_ = true;
    }
    bool SetOnDemandPagePoolEnabled(bool enabled, u64 frame);
    bool WasOnDemandPagePoolRequested() const { return on_demand_page_pool_requested_; }
    bool IsOnDemandPagePoolEnabled() const { return config_.on_demand_page_pool; }
    // The first consumer is the merged meshlet header SSBO. All upload and
    // draw commands share one graphics queue and its monotonic submission IDs.
    rhi::DescriptorBufferInfo RecordMeshletPage(rhi::RHICommandBuffer& cmd, id::id_type geometry,
        u64 source_revision, std::span<const rhi::RHIMeshlet> headers, u64 frame, u32 slot);
    void RecordPageDraw(u32 slot);
    bool OnDrawSubmitted(u64 frame, u32 slot, u64 ticket);
    void CancelDraw(u32 slot);
    bool BeginSceneUnload(u64 current_frame, u32 frame_slot, u64 retire_ticket);
    void OnFenceCompleted(u64 completed_ticket, u64 current_frame);
    bool GetPageInfo(id::id_type geometry_id, u32 cluster_index, ClusterPageInfo& info) const;
    bool VerifyPagePayloadForDraw(id::id_type geometry_id, u32 cluster_index, u64 completed_ticket) const;
    // Merged headers carry global vertex/triangle offsets and use their own
    // key domain. They cannot satisfy an asset-local cluster-zero request.
    bool GetMeshletTableInfo(id::id_type geometry, ClusterPageInfo& info) const;
    bool VerifyMeshletTableForDraw(id::id_type geometry, u64 completed_ticket) const;
    bool CanWithdrawPagePool() const;
    bool IsPagePoolAllocated() const { return page_pool_buffer_ != rhi::handles::INVALID_RESOURCE; }

    void ClearDagGroups();
    bool RegisterDagGroup(u32 global_group, id::id_type geometry, u32 local_group,
                          u32 depth, u64 payload_bytes, bool pinned);
    // Register all groups before edges. Strictly increasing depth excludes cycles.
    bool RegisterDagDependency(u32 child, u32 parent);
    // Counts distinct, newly requested valid groups. Duplicate priorities merge by max.
    u32 RequestDagGroupsBatch(std::span<const DagGroupRequest> requests);
    u64 SubmitDagRequestsAndProcess(u64 frame, std::span<const DagGroupRequest> requests,
                                    bool* out_changed = nullptr);
    // Return the selection under the same lock as its generation.
    u64 SubmitDagRequestsAndProcess(u64 frame, std::span<const DagGroupRequest> requests,
                                    bool* out_changed, std::span<u32> residency);
    bool RequestDagGroup(u32 global_group, u32 priority);
    bool IsDagGroupResident(u32 global_group) const;
    bool ProcessDagResidency(u64 frame);
    u32 CopyDagResidencyBits(u32* out_bits, u32 count) const;
    u64 DagResidentPayloadBytes() const;
    u64 DagPayloadBudgetBytes() const;
    u32 DagResidentGroupCount() const;
    u32 DagRegisteredGroupCount() const;
    u64 DagResidencyGeneration() const { std::lock_guard lock(mutex_); return dag_residency_generation_; }
    u32 GetPagePoolGeneration() const { return page_pool_generation_; }
    u64 GetPagePoolLedgerHandle() const { return page_pool_ledger_handle_; }
    
private:
    friend class NanitePoolPressure;
    bool meshlet_pool_suspended_{false};
    struct RetiringPagePool {
        rhi::ResourceHandle buffer{ rhi::handles::INVALID_RESOURCE };
        u64 ledger_handle{ 0 };
        u64 retire_ticket{ 0 };
    };

    struct PendingDraw {
        u64 key{};
        u32 slot{ UINT32_MAX };
        u32 draws{};
        u32 queued_count{};
    };
    struct PendingUpload {
        u64 key;
        rhi::ResourceHandle staging;
    };
    struct Upload {
        rhi::ResourceHandle staging;
        u64 ticket;
    };
    struct RetiringSpan {
        u32 first;
        u32 count;
        u64 ticket;
    };
    bool AllocatePagePool(u64 frame);
    bool AllocateBuffers();
    void DestroyBuffers();
    void ResetPoolPages();
    void CollectRetired(u64 frame);
    
    u32 AllocatePages(u32 count, u32 alignment);
    void FreePages(u32 first, u32 count);
    bool GetInfo(u64 key, ClusterPageInfo& info) const;
    bool VerifyDraw(u64 key, u64 ticket) const;
    
    void EvictLRUClusters(bool allocationPressure);
    void ConsumeRequests(u32 count);
    bool CanRecord(const rhi::RHICommandBuffer& cmd, u32 slot) const;
    bool LoadClusterToGPU(u64 key, std::span<const rhi::RHIMeshlet> headers, u64 source_revision,
                          u64 frame, rhi::RHICommandBuffer& cmd);
    
    rhi::RHIDeviceBase* device_{ nullptr };
    ClusterSource source_{};
    void* source_context_{};
    rhi::RHIResourceLedger* ledger_{ nullptr };
    u64 page_pool_ledger_handle_{ 0 };
    u32 page_pool_generation_{ 0 };
    u64 last_submit_ticket_{ 0 };
    u64 completed_ticket_{ 0 };
    u64 pool_last_use_{ 0 };
    u64 current_frame_{ 0 };
    PendingDraw pending_draw_{};
    utl::vector<PendingUpload> pending_uploads_;
    utl::vector<Upload> uploads_;
    utl::vector<RetiringSpan> retiring_spans_;
    bool on_demand_page_pool_requested_{ false };
    bool request_explicit_{ false };
    utl::vector<RetiringPagePool> retiring_page_pools_;
    
    NaniteStreamingConfig config_;
    
    rhi::ResourceHandle page_pool_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle residency_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle request_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle feedback_buffer_{ rhi::handles::INVALID_RESOURCE };
    
    rhi::ResourceHandle request_staging_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle feedback_staging_buffer_{ rhi::handles::INVALID_RESOURCE };
    
    utl::vector<u32> free_pages_;
    std::unordered_map<u64, ClusterPageInfo> cluster_page_info_;
    
    utl::vector<StreamingRequest> pending_requests_;
    u32 RequestDagGroupsLocked(std::span<const DagGroupRequest> requests);
    bool ProcessDagResidencyLocked(u64 frame);
    std::vector<u32> dag_candidates_;
    std::vector<u8> dag_selected_;
    std::vector<DagGroupResidency> dag_groups_;
    std::vector<u32> dag_fine_to_coarse_;
    u64 dag_residency_generation_{ 0 };
    
    StreamingStats stats_;
    
    mutable std::recursive_mutex mutex_;
    bool initialized_{ false };
    
    u64 MakeClusterKey(id::id_type geometry_id, u32 cluster_index) const {
        return (static_cast<u64>(geometry_id) << 32) | cluster_index;
    }
    u64 MakeTableKey(id::id_type geometry) const {
        return MakeClusterKey(id::invalid_id, geometry);
    }
};

} // namespace prism::graphics

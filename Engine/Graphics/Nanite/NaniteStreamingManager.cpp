#include "NaniteStreamingManager.h"
#include "../RHI/Core/RHICommand.h"
#include "../RHI/Core/RHIResource.h"
#include "../RHI/Core/P1OnDemandLifecycle.h"
#include <algorithm>
#include <cmath>

namespace prism::graphics::nanite {

namespace {
    constexpr u64 RESIDENCY_BUFFER_SIZE = 1024 * 1024;
    constexpr u64 REQUEST_BUFFER_SIZE = 512 * 1024;
    constexpr u64 kMaxStorageRange = 128ull * 1024 * 1024;
    constexpr auto kInvalidBuffer = rhi::handles::INVALID_RESOURCE;
}

bool NaniteStreamingManager::Initialize(rhi::RHIDeviceBase* device, const NaniteStreamingConfig& config) {
    std::lock_guard lock(mutex_);
    if (initialized_) return device == device_;
    if (!device || !config.page_size_bytes || config.page_pool_size_bytes < config.page_size_bytes ||
        config.page_pool_size_bytes / config.page_size_bytes > UINT32_MAX) return false;

    device_ = device;
    config_ = config;
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
    if (device->GetPlatform() == rhi::RHIPlatform::Dawn) config_.enable_dag_streaming = false;
#else
    config_.enable_dag_streaming = false;
#endif
    if (!request_explicit_) on_demand_page_pool_requested_ = config.on_demand_page_pool;
    // CDAG has its own compact buffers. Leave the separate meshlet pool
    // lazy until LoadClusterToGPU actually needs a legacy page.
    const bool lazy = config.on_demand_page_pool || (config_.enable_dag_streaming && !config.enable_meshlet_page_draw);
    if (!AllocateBuffers() || (!lazy && !AllocatePagePool(0))) {
        DestroyBuffers();
        device_ = nullptr;
        return false;
    }
    initialized_ = true;
    return true;
}

void NaniteStreamingManager::ClearDagGroups() {
    std::lock_guard lock(mutex_);
    dag_groups_.clear();
    dag_fine_to_coarse_.clear();
    ++dag_residency_generation_;
}

u64 NaniteStreamingManager::DagPayloadBudgetBytes() const {
    std::lock_guard lock(mutex_);
    return config_.dag_payload_budget_bytes ? config_.dag_payload_budget_bytes
                                            : config_.page_pool_size_bytes;
}

bool NaniteStreamingManager::RegisterDagGroup(u32 global_group, id::id_type geometry, u32 local_group,
                                              u32 depth, u64 payload_bytes, bool pinned) {
    std::lock_guard lock(mutex_);
    if (!initialized_ || geometry == id::invalid_id || global_group == UINT32_MAX) return false;
    if (global_group >= dag_groups_.size()) dag_groups_.resize(global_group + 1u);
    if (dag_candidates_.capacity() < dag_groups_.size()) {
        const auto capacity = dag_groups_.capacity();
        dag_candidates_.reserve(capacity);
        dag_selected_.reserve(capacity);
        dag_fine_to_coarse_.reserve(capacity);
    }
    auto& g = dag_groups_[global_group];
    if (g.geometry_id != id::invalid_id) return false;
    dag_fine_to_coarse_.clear();
    g.geometry_id = geometry;
    g.local_group = local_group;
    g.global_group = global_group;
    g.depth = depth;
    g.payload_bytes = payload_bytes;
    g.pinned = pinned;
    g.resident = pinned;
    g.requested = false;
    g.pending_priority = 0;
    g.last_access_frame = current_frame_;
    ++dag_residency_generation_;
    return true;
}

bool NaniteStreamingManager::RegisterDagDependency(u32 child, u32 parent) {
    std::lock_guard lock(mutex_);
    if (child >= dag_groups_.size() || parent >= dag_groups_.size()) return false;
    auto& finer = dag_groups_[child];
    const auto& coarser = dag_groups_[parent];
    if (finer.geometry_id == id::invalid_id || finer.geometry_id != coarser.geometry_id ||
        finer.pinned || finer.depth >= coarser.depth) return false;
    // Several clusters can replace different parts of the same finer group.
    auto& parents = finer.parents;
    if (std::find(parents.begin(), parents.end(), parent) == parents.end()) parents.push_back(parent);
    return true;
}

bool NaniteStreamingManager::RequestDagGroup(u32 global_group, u32 priority) {
    std::lock_guard lock(mutex_);
    const DagGroupRequest request{global_group, priority};
    RequestDagGroupsLocked({&request, 1});
    return initialized_ && config_.enable_dag_streaming && global_group < dag_groups_.size() &&
           dag_groups_[global_group].resident;
}

u32 NaniteStreamingManager::RequestDagGroupsLocked(std::span<const DagGroupRequest> requests) {
    if (!initialized_ || !config_.enable_dag_streaming) return 0;
    u32 accepted = 0;
    for (const auto& r : requests) {
        if (r.global_group >= dag_groups_.size()) continue;
        auto& g = dag_groups_[r.global_group];
        if (g.geometry_id == id::invalid_id) continue;
        accepted += !g.requested;
        g.requested = true;
        g.pending_priority = std::max(g.pending_priority, r.priority);
    }
    return accepted;
}

u32 NaniteStreamingManager::RequestDagGroupsBatch(std::span<const DagGroupRequest> requests) {
    std::lock_guard lock(mutex_);
    return RequestDagGroupsLocked(requests);
}

u64 NaniteStreamingManager::SubmitDagRequestsAndProcess(u64 frame,
        std::span<const DagGroupRequest> requests, bool* out_changed) {
    return SubmitDagRequestsAndProcess(frame, requests, out_changed, {});
}

u64 NaniteStreamingManager::SubmitDagRequestsAndProcess(u64 frame,
        std::span<const DagGroupRequest> requests, bool* out_changed, std::span<u32> residency) {
    std::lock_guard lock(mutex_);
    RequestDagGroupsLocked(requests);
    const bool changed = ProcessDagResidencyLocked(frame);
    if (out_changed) *out_changed = changed;
    for (size_t i = 0; i < std::min(residency.size(), dag_groups_.size()); ++i)
        residency[i] = dag_groups_[i].resident;
    return dag_residency_generation_;
}

bool NaniteStreamingManager::IsDagGroupResident(u32 global_group) const {
    std::lock_guard lock(mutex_);
    return global_group < dag_groups_.size() && dag_groups_[global_group].resident;
}

u64 NaniteStreamingManager::DagResidentPayloadBytes() const {
    std::lock_guard lock(mutex_);
    u64 bytes = 0;
    for (const auto& g : dag_groups_) if (g.resident) bytes += g.payload_bytes;
    return bytes;
}

u32 NaniteStreamingManager::DagResidentGroupCount() const {
    std::lock_guard lock(mutex_);
    u32 n = 0;
    for (const auto& g : dag_groups_) if (g.resident) ++n;
    return n;
}

u32 NaniteStreamingManager::DagRegisteredGroupCount() const {
    std::lock_guard lock(mutex_);
    return static_cast<u32>(dag_groups_.size());
}

u32 NaniteStreamingManager::CopyDagResidencyBits(u32* out_bits, u32 count) const {
    std::lock_guard lock(mutex_);
    if (!out_bits) return 0;
    const u32 n = std::min(count, static_cast<u32>(dag_groups_.size()));
    for (u32 i = 0; i < n; ++i) out_bits[i] = dag_groups_[i].resident ? 1u : 0u;
    for (u32 i = n; i < count; ++i) out_bits[i] = 1u;
    return n;
}

bool NaniteStreamingManager::ProcessDagResidency(u64 frame) {
    std::lock_guard lock(mutex_);
    return ProcessDagResidencyLocked(frame);
}

bool NaniteStreamingManager::ProcessDagResidencyLocked(u64 frame) {
    if (!initialized_ || !config_.enable_dag_streaming) return false;
    current_frame_ = frame;
    const u64 budget = config_.dag_payload_budget_bytes ? config_.dag_payload_budget_bytes
                                                        : config_.page_pool_size_bytes;
    if (dag_fine_to_coarse_.empty()) {
        for (const auto& g : dag_groups_) {
            if (g.geometry_id != id::invalid_id) dag_fine_to_coarse_.push_back(g.global_group);
        }
        std::sort(dag_fine_to_coarse_.begin(), dag_fine_to_coarse_.end(), [&](u32 a, u32 b) {
            return dag_groups_[a].depth < dag_groups_[b].depth;
        });
    }

    // Propagate demand up *every* path. A finer group can span several parent
    // groups. Dropping even one parent would draw an ancestor over that child.
    u64 remaining = budget;
    u64 full_remaining = budget;
    bool full_fit = true;
    for (u32 index : dag_fine_to_coarse_) {
        auto& g = dag_groups_[index];
        if (g.payload_bytes > full_remaining) full_fit = false;
        else full_remaining -= g.payload_bytes;
        // The covering roots are mandatory even below the minimum budget.
        if (g.pinned) remaining -= std::min(remaining, g.payload_bytes);
        if (!g.requested) continue;
        g.last_access_frame = frame;
        for (u32 parent : g.parents) {
            auto& p = dag_groups_[parent];
            p.requested = true;
            p.pending_priority = std::max(p.pending_priority, g.pending_priority);
        }
    }

    auto& candidates = dag_candidates_;
    candidates.clear();
    auto& selected = dag_selected_;
    selected.assign(dag_groups_.size(), 0);
    for (u32 index : dag_fine_to_coarse_) {
        const auto& g = dag_groups_[index];
        if (full_fit || g.pinned) selected[index] = 1;
        else if (g.requested || g.resident) candidates.push_back(index);
    }
    // Parent demand dominates its children. At equal priority coarser groups
    // go first, then a stable ID breaks ties regardless of request order.
    std::sort(candidates.begin(), candidates.end(), [&](u32 a, u32 b) {
        const auto& x = dag_groups_[a];
        const auto& y = dag_groups_[b];
        if (x.requested != y.requested) return x.requested;
        if (x.pending_priority != y.pending_priority) return x.pending_priority > y.pending_priority;
        if (x.last_access_frame != y.last_access_frame) return x.last_access_frame > y.last_access_frame;
        if (x.depth != y.depth) return x.depth > y.depth;
        return a < b;
    });

    const float threshold = config_.eviction_threshold;
    const u64 water = threshold >= 1.f ? budget :
        (threshold > 0.f ? static_cast<u64>(static_cast<double>(budget) * threshold) : 0u);
    for (u32 index : candidates) {
        const auto& g = dag_groups_[index];
        if (g.payload_bytes > remaining) continue;
        // Only idle cache entries need to fit the low water mark.
        if (!g.requested && remaining - g.payload_bytes < budget - water) continue;
        if (!std::all_of(g.parents.begin(), g.parents.end(), [&](u32 p) { return selected[p]; })) continue;
        selected[index] = 1;
        remaining -= g.payload_bytes;
    }

    bool changed = false;
    for (u32 index : dag_fine_to_coarse_) {
        auto& g = dag_groups_[index];
        g.requested = false;
        g.pending_priority = 0; // Rejected demand expires too (camera may have moved).
        if (g.resident == bool(selected[index])) continue;
        g.resident = selected[index] != 0;
        if (g.resident) ++stats_.total_clusters_streamed;
        else {
            ++stats_.total_clusters_evicted;
            ++stats_.eviction_count;
        }
        changed = true;
    }
    if (changed) ++dag_residency_generation_;
    return changed;
}

bool NaniteStreamingManager::Shutdown() {
    std::lock_guard lock(mutex_);
    if (!initialized_) return true;
    // A void WaitIdle call cannot distinguish a timeout from a completed fence.
    // Keep ownership until the submitting host confirms or cancels the recording.
    if (pending_draw_.slot != UINT32_MAX || pool_last_use_ > completed_ticket_ ||
        !retiring_page_pools_.empty() || !uploads_.empty()) return false;
    if (!BeginSceneUnload(0, 0, 0)) return false;
    DestroyBuffers();
    stats_ = {};
    last_submit_ticket_ = completed_ticket_ = current_frame_ = 0;
    request_explicit_ = false;
    meshlet_pool_suspended_ = false;
    source_ = nullptr;
    source_context_ = nullptr;
    initialized_ = false;
    device_ = nullptr;
    return true;
}

bool NaniteStreamingManager::SetOnDemandPagePoolEnabled(bool enabled, u64 frame) {
    std::lock_guard lock(mutex_);
    if (!initialized_) return false;
    SetOnDemandPagePoolRequested(enabled);
    if (pending_draw_.slot != UINT32_MAX || pool_last_use_ > completed_ticket_) return false;
    // BeginSceneUnload detached the previous pool and its last-use ticket.
    // Rebinding the same policy can start a separate generation immediately.
    // A policy change still requires the host to drain all previous work.
    if (enabled != config_.on_demand_page_pool && !retiring_page_pools_.empty()) return false;
    if (!enabled && !meshlet_pool_suspended_ &&
        (!config_.enable_dag_streaming || config_.enable_meshlet_page_draw) && !AllocatePagePool(frame)) return false;
    if (enabled && IsPagePoolAllocated() && cluster_page_info_.empty() && pending_requests_.empty())
        BeginSceneUnload(frame, 0, 0);
    if (enabled) meshlet_pool_suspended_ = false;
    config_.on_demand_page_pool = enabled;
    return true;
}

bool NaniteStreamingManager::CanWithdrawPagePool() const {
    std::lock_guard lock(mutex_);
    if (!IsPagePoolAllocated() || config_.on_demand_page_pool || !completed_ticket_ ||
        pool_last_use_ > completed_ticket_ || pending_draw_.slot != UINT32_MAX ||
        !pending_requests_.empty() || !pending_uploads_.empty() || !uploads_.empty() ||
        !retiring_spans_.empty() || !retiring_page_pools_.empty()) return false;
    // Only merged headers have a permanently available global SSBO fallback.
    // Asset-local clusters share this pool but cannot be discarded as a cache.
    return std::all_of(cluster_page_info_.begin(), cluster_page_info_.end(),
        [](const auto& entry) { return id::id_type(entry.first >> 32) == id::invalid_id; });
}

bool NaniteStreamingManager::AllocatePagePool(u64 frame) {
    if (IsPagePoolAllocated()) return true;
    rhi::BufferDesc desc{};
    desc.size = config_.page_pool_size_bytes;
    desc.type = rhi::BufferType::Structured;
    desc.usage = rhi::GPUMemoryUsage::Static;
    desc.bindFlags = static_cast<u32>(rhi::ResourceUsage::UnorderedAccess);
    desc.name = "Nanite_PagePool";
    page_pool_buffer_ = device_->CreateBuffer(desc);
    if (!IsPagePoolAllocated()) {
        if (ledger_) ledger_->OnCreateFailed(rhi::ResourceOwner::Nanite, desc.size, frame);
        return false;
    }
    ++page_pool_generation_;
    if (ledger_) {
        // The handle identifies the logical buffer, not a VMA/D3D12MA heap block.
        page_pool_ledger_handle_ = ledger_->OnCreateSucceeded(
            rhi::ResourceOwner::Nanite, static_cast<u64>(page_pool_buffer_), desc.size, 0,
            rhi::ResourceBindingKind::Primary, frame, 0, rhi::kP1LogicalKeyNanitePool);
    }
    const auto count = static_cast<u32>(desc.size / config_.page_size_bytes);
    free_pages_.resize(count);
    for (u32 i = 0; i < count; ++i) free_pages_[i] = i;
    return true;
}

void NaniteStreamingManager::ResetPoolPages() {
    cluster_page_info_.clear();
    // The whole detached pool now owns these spans through pool_last_use_.
    // Their indices must never return to a later generation's free list.
    retiring_spans_.clear();
    free_pages_.clear();
    pending_requests_.clear();
    stats_.current_resident_clusters = stats_.pending_requests_count = stats_.page_pool_usage = 0;
}

bool NaniteStreamingManager::BeginSceneUnload(u64 frame, u32 slot, u64 retire_ticket) {
    std::lock_guard lock(mutex_);
    if (pending_draw_.slot != UINT32_MAX) return false;
    ResetPoolPages();
    ClearDagGroups();
    if (IsPagePoolAllocated()) {
        const auto ticket = std::max(retire_ticket, pool_last_use_);
        if (ledger_ && page_pool_ledger_handle_)
            ledger_->OnLogicalRelease(page_pool_ledger_handle_, frame, slot, ticket);
        retiring_page_pools_.push_back({page_pool_buffer_, page_pool_ledger_handle_, ticket});
        page_pool_buffer_ = kInvalidBuffer;
        page_pool_ledger_handle_ = pool_last_use_ = 0;
        CollectRetired(frame);
    }
    return true;
}

void NaniteStreamingManager::CollectRetired(u64 frame) {
    for (u64 i = retiring_spans_.size(); i > 0; --i) {
        const auto& old = retiring_spans_[i - 1];
        if (old.ticket > completed_ticket_) continue;
        FreePages(old.first, old.count);
        retiring_spans_.erase_unordered(i - 1);
    }
    for (u64 i = 0; i < uploads_.size();) {
        if (uploads_[i].ticket <= completed_ticket_) {
            device_->DestroyBuffer(uploads_[i].staging);
            uploads_.erase_unordered(i);
        } else ++i;
    }
    for (u64 i = 0; i < retiring_page_pools_.size();) {
        const auto& pool = retiring_page_pools_[i];
        if (pool.retire_ticket <= completed_ticket_) {
            device_->DestroyBuffer(pool.buffer);
            if (ledger_ && pool.ledger_handle)
                ledger_->OnHandleRetireCompleted(pool.ledger_handle, completed_ticket_, frame);
            retiring_page_pools_.erase_unordered(i);
        } else ++i;
    }
    stats_.retiring_pool_count = static_cast<u32>(retiring_page_pools_.size());
}

void NaniteStreamingManager::OnFenceCompleted(u64 ticket, u64 frame) {
    std::lock_guard lock(mutex_);
    if (!initialized_ || ticket <= completed_ticket_) return;
    completed_ticket_ = ticket;
    CollectRetired(frame);
}

bool NaniteStreamingManager::GetPageInfo(id::id_type geometry, u32 cluster, ClusterPageInfo& info) const {
    return geometry != id::invalid_id && GetInfo(MakeClusterKey(geometry, cluster), info);
}

bool NaniteStreamingManager::GetMeshletTableInfo(id::id_type geometry, ClusterPageInfo& info) const {
    return geometry != id::invalid_id && GetInfo(MakeTableKey(geometry), info);
}

bool NaniteStreamingManager::GetInfo(u64 key, ClusterPageInfo& info) const {
    std::lock_guard lock(mutex_);
    const auto it = cluster_page_info_.find(key);
    if (it == cluster_page_info_.end()) return false;
    info = it->second;
    return true;
}

bool NaniteStreamingManager::VerifyPagePayloadForDraw(id::id_type geometry, u32 cluster, u64 ticket) const {
    return geometry != id::invalid_id && VerifyDraw(MakeClusterKey(geometry, cluster), ticket);
}

bool NaniteStreamingManager::VerifyMeshletTableForDraw(id::id_type geometry, u64 ticket) const {
    return geometry != id::invalid_id && VerifyDraw(MakeTableKey(geometry), ticket);
}

bool NaniteStreamingManager::VerifyDraw(u64 key, u64 ticket) const {
    std::lock_guard lock(mutex_);
    ClusterPageInfo info{};
    return GetInfo(key, info) && info.is_resident &&
           info.pool_generation == page_pool_generation_ && info.payload_bytes && info.upload_ticket &&
           info.upload_ticket <= ticket && info.upload_ticket <= completed_ticket_ &&
           info.last_draw_ticket >= info.upload_ticket && info.last_draw_ticket <= ticket &&
           info.last_draw_ticket <= completed_ticket_;
}

bool NaniteStreamingManager::AllocateBuffers() {
    rhi::BufferDesc desc{};
    desc.type = rhi::BufferType::Structured;
    desc.usage = rhi::GPUMemoryUsage::Static;
    desc.size = RESIDENCY_BUFFER_SIZE;
    desc.bindFlags = static_cast<u32>(rhi::ResourceUsage::UnorderedAccess);
    residency_buffer_ = device_->CreateBuffer(desc);
    if (residency_buffer_ == kInvalidBuffer) return false;
    desc.size = REQUEST_BUFFER_SIZE;
    desc.usage = rhi::GPUMemoryUsage::Dynamic;
    for (auto* buffer : {&request_buffer_, &request_staging_buffer_, &feedback_buffer_, &feedback_staging_buffer_}) {
        *buffer = device_->CreateBuffer(desc);
        if (*buffer == kInvalidBuffer) return false;
    }
    return true;
}

void NaniteStreamingManager::DestroyBuffers() {
    for (auto* buffer : {&residency_buffer_, &request_buffer_, &request_staging_buffer_,
                         &feedback_buffer_, &feedback_staging_buffer_}) {
        if (*buffer != kInvalidBuffer) device_->DestroyBuffer(*buffer);
        *buffer = kInvalidBuffer;
    }
}

u32 NaniteStreamingManager::AllocatePages(u32 count, u32 alignment) {
    if (free_pages_.size() < count) EvictLRUClusters(true);
    if (free_pages_.size() < count) return UINT32_MAX;
    const auto aligned = [&](u32 first) {
        return (u64(first) * config_.page_size_bytes) % alignment == 0;
    };
    if (count == 1 && aligned(free_pages_.back())) {
        const auto index = free_pages_.back();
        free_pages_.erase(free_pages_.end() - 1);
        return index;
    }
    // Only a new allocation needs a contiguous run. Cached draws never
    // search the free list or hash/copy the meshlet table again.
    if (!std::is_sorted(free_pages_.begin(), free_pages_.end()))
        std::sort(free_pages_.begin(), free_pages_.end());
    u32 run = 0;
    for (u64 i = free_pages_.size(); i > 0; --i) {
        const auto first = free_pages_[i - 1];
        run = (i < free_pages_.size() && first + 1 == free_pages_[i]) ? run + 1 : 1;
        if (run < count || !aligned(first)) continue;
        for (u32 n = count; n > 0; --n) free_pages_.erase_unordered(i - 1 + n - 1);
        return first;
    }
    return UINT32_MAX;
}

void NaniteStreamingManager::FreePages(u32 first, u32 count) {
    for (u32 i = 0; i < count; ++i) free_pages_.push_back(first + i);
}

void NaniteStreamingManager::ProcessRequests(u64 frame) {
    std::lock_guard lock(mutex_);
    // The legacy entry has no recording or completion source. A static page
    // pool need not be host visible, so only the graphics overload may upload.
    if (initialized_) current_frame_ = frame;
}

bool NaniteStreamingManager::CanRecord(const rhi::RHICommandBuffer& cmd, u32 slot) const {
    // Both queued uploads and meshlet draws can lazily allocate the same pool.
    return initialized_ && !meshlet_pool_suspended_ && cmd.CanRecord() &&
           cmd.GetType() == rhi::CommandQueueType::Graphics &&
           slot < rhi::MAX_FRAMES_IN_FLIGHT && pending_draw_.slot == UINT32_MAX &&
           device_->GetPlatform() != rhi::RHIPlatform::Dawn;
}

bool NaniteStreamingManager::ProcessRequests(u64 frame, rhi::RHICommandBuffer& cmd, u32 slot) {
    std::lock_guard lock(mutex_);
    if (!CanRecord(cmd, slot) || !source_ || pending_requests_.empty()) return false;
    current_frame_ = frame;
    // There is no fenced GPU feedback count yet. Only process explicit requests.
    std::sort(pending_requests_.begin(), pending_requests_.end(),
              [](const auto& a, const auto& b) { return a.priority > b.priority; });
    u32 consumed = 0;
    for (const auto& request : pending_requests_) {
        if (consumed >= config_.max_requests_per_frame) break;
        const auto key = MakeClusterKey(request.geometry_id, request.cluster_index);
        auto it = cluster_page_info_.find(key);
        if (it != cluster_page_info_.end()) {
            it->second.last_access_frame = frame;
        } else {
            rhi::RHIMeshlet header{};
            if (source_(source_context_, request.geometry_id, request.cluster_index, header) &&
                !LoadClusterToGPU(key, {&header, 1}, 0, frame, cmd)) break;
        }
        ++consumed;
    }
    if (pending_uploads_.empty()) {
        ConsumeRequests(consumed);
        return false;
    }
    // Keep the original requests until submission so a cancelled batch can retry.
    pending_draw_.slot = slot;
    pending_draw_.queued_count = consumed;
    cmd.RequireBufferState(page_pool_buffer_, rhi::ResourceState::ShaderResource);
    return true;
}

void NaniteStreamingManager::ConsumeRequests(u32 count) {
    while (count) pending_requests_.erase_unordered(--count);
    stats_.pending_requests_count = static_cast<u32>(pending_requests_.size());
}

void NaniteStreamingManager::UpdateLRU(u64 frame, const math::v3&) {
    std::lock_guard lock(mutex_);
    if (!initialized_ || !IsPagePoolAllocated()) return;
    current_frame_ = frame;
    const u64 capacity = config_.page_pool_size_bytes / config_.page_size_bytes;
    const auto used = capacity - free_pages_.size();
    stats_.page_pool_usage = static_cast<u32>(used * 100 / capacity);
    if (used > config_.eviction_threshold * capacity) EvictLRUClusters(false);
}

bool NaniteStreamingManager::IsClusterResident(id::id_type geometry, u32 cluster) const {
    ClusterPageInfo info{};
    return GetPageInfo(geometry, cluster, info) && info.is_resident;
}

bool NaniteStreamingManager::RequestCluster(id::id_type geometry, u32 cluster, u32 priority,
                                             const math::v3& camera) {
    std::lock_guard lock(mutex_);
    if (!initialized_ || geometry == id::invalid_id) return false;
    ++stats_.page_request_count;
    const auto key = MakeClusterKey(geometry, cluster);
    auto it = cluster_page_info_.find(key);
    if (it != cluster_page_info_.end()) {
        // Preserve access order even if eviction happens before the next ProcessRequests.
        it->second.last_access_frame = current_frame_ + 1;
        return it->second.is_resident;
    }
    for (auto& req : pending_requests_) {
        if (req.geometry_id == geometry && req.cluster_index == cluster) {
            req.priority = std::max(priority, req.priority);
            return false;
        }
    }
    pending_requests_.push_back({geometry, cluster, priority, camera});
    stats_.pending_requests_count = static_cast<u32>(pending_requests_.size());
    return false;
}

void NaniteStreamingManager::EvictLRUClusters(bool allocationPressure) {
    utl::vector<std::pair<u64, u64>> eligible;
    eligible.reserve(cluster_page_info_.size());
    for (const auto& [key, info] : cluster_page_info_) {
        if (!info.is_resident || info.last_use_ticket > completed_ticket_ ||
            (pending_draw_.slot != UINT32_MAX && !pending_draw_.queued_count && key == pending_draw_.key)) continue;
        // UpdateLRU runs before the next draw. A large, recently used table
        // must not trigger its own upload every frame solely by exceeding the
        // water mark. A competing allocation can still reclaim completed work.
        if (!allocationPressure && info.source_revision &&
            (current_frame_ <= info.last_access_frame || current_frame_ - info.last_access_frame <= 1)) continue;
        eligible.emplace_back(key, info.last_access_frame);
    }
    if (eligible.empty()) return;
    std::sort(eligible.begin(), eligible.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    const u64 count = std::max<u64>(1, eligible.size() / 5);
    for (u64 i = 0; i < count; ++i) {
        auto it = cluster_page_info_.find(eligible[i].first);
        FreePages(it->second.page_index, it->second.page_count);
        cluster_page_info_.erase(it);
        ++stats_.total_clusters_evicted;
        ++stats_.eviction_count;
        --stats_.current_resident_clusters;
    }
}

bool NaniteStreamingManager::LoadClusterToGPU(u64 key, std::span<const rhi::RHIMeshlet> headers,
                                              u64 revision, u64 frame, rhi::RHICommandBuffer& cmd) {
    const u64 bytes = headers.size_bytes();
    if (!bytes || bytes > kMaxStorageRange || config_.page_size_bytes % 4) return false;
    const auto count = u32((bytes + config_.page_size_bytes - 1) / config_.page_size_bytes);
    if (count > config_.page_pool_size_bytes / config_.page_size_bytes || !AllocatePagePool(frame)) return false;
    const u32 index = AllocatePages(count, revision ? 256u : 4u);
    if (index == UINT32_MAX) return false;
    const u64 offset = u64(index) * config_.page_size_bytes;
    rhi::BufferDesc desc{};
    desc.size = bytes;
    desc.type = rhi::BufferType::Raw;
    desc.usage = desc.memoryUsage = rhi::GPUMemoryUsage::Staging;
    desc.name = "Nanite_MeshletUpload";
    const auto staging = device_->CreateBuffer(desc);
    if (staging == kInvalidBuffer || !device_->UpdateBufferData(staging, headers.data(), bytes, 0)) {
        if (staging != kInvalidBuffer) device_->DestroyBuffer(staging);
        FreePages(index, count);
        return false;
    }
    cmd.MemoryBarrier(rhi::PipelineStage::Host, rhi::PipelineStage::Transfer,
                       rhi::AccessFlag::HostWrite, rhi::AccessFlag::TransferRead);
    cmd.RequireBufferState(page_pool_buffer_, rhi::ResourceState::CopyDest);
    cmd.CopyBuffer(staging, page_pool_buffer_, 0, offset, bytes);
    cmd.MemoryBarrier(rhi::PipelineStage::Transfer, rhi::PipelineStage::VertexShader,
                       rhi::AccessFlag::TransferWrite, rhi::AccessFlag::ShaderRead);
    pending_uploads_.push_back({key, staging});
    auto& info = cluster_page_info_[key];
    info.page_index = index;
    info.page_count = count;
    info.last_access_frame = frame;
    info.pool_generation = page_pool_generation_;
    info.payload_checksum = rhi::card_surface_identity::Hash(headers.data(), bytes);
    info.payload_bytes = bytes;
    info.source_revision = revision;
    stats_.logical_page_alloc_count += count;
    return true;
}

rhi::DescriptorBufferInfo NaniteStreamingManager::RecordMeshletPage(
        rhi::RHICommandBuffer& cmd, id::id_type geometry, u64 revision,
        std::span<const rhi::RHIMeshlet> headers, u64 frame, u32 slot) {
    std::lock_guard lock(mutex_);
    if (!initialized_ || !config_.enable_meshlet_page_draw) return {};
    ++stats_.page_request_count;
    const auto fallback = [&]() {
        ++stats_.page_fallback_count;
        return rhi::DescriptorBufferInfo{};
    };
    if (geometry == id::invalid_id || !revision || headers.empty() ||
        headers.size_bytes() > kMaxStorageRange || config_.page_size_bytes % 4 ||
        headers.size_bytes() > config_.page_pool_size_bytes / config_.page_size_bytes * config_.page_size_bytes ||
        !CanRecord(cmd, slot))
        return fallback();

    // The pilot binds one entire merged table. A new packing revision must
    // not reuse an old page even when the content ID and header count match.
    const auto key = MakeTableKey(geometry);
    auto it = cluster_page_info_.find(key);
    if (it != cluster_page_info_.end() && (it->second.source_revision != revision ||
                                          it->second.payload_bytes != headers.size_bytes())) {
        // A new packing invalidates only this merged table. The queue's
        // cluster pages and queued requests still describe the same assets.
        const auto& old = it->second;
        if (old.last_use_ticket > completed_ticket_)
            retiring_spans_.push_back({old.page_index, old.page_count, old.last_use_ticket});
        else
            FreePages(old.page_index, old.page_count);
        if (old.is_resident) --stats_.current_resident_clusters;
        cluster_page_info_.erase(it);
        it = cluster_page_info_.end();
    }
    if (it == cluster_page_info_.end()) {
        if (!LoadClusterToGPU(key, headers, revision, frame, cmd)) return fallback();
        it = cluster_page_info_.find(key);
    }
    auto& info = it->second;
    info.last_access_frame = frame;
    pending_draw_.key = key;
    pending_draw_.slot = slot;
    cmd.RequireBufferState(page_pool_buffer_, rhi::ResourceState::ShaderResource);
    return {page_pool_buffer_, u64(info.page_index) * config_.page_size_bytes, info.payload_bytes};
}

void NaniteStreamingManager::RecordPageDraw(u32 slot) {
    std::lock_guard lock(mutex_);
    if (slot == pending_draw_.slot && slot != UINT32_MAX && !pending_draw_.queued_count) ++pending_draw_.draws;
}

bool NaniteStreamingManager::OnDrawSubmitted(u64 frame, u32 slot, u64 ticket) {
    std::lock_guard lock(mutex_);
    if (pending_draw_.slot == UINT32_MAX) return true;
    if (slot != pending_draw_.slot || ticket <= last_submit_ticket_ || ticket <= completed_ticket_) return false;
    // The active recording protects each page against eviction and scene unload.
    for (const auto& upload : pending_uploads_) {
        auto& info = cluster_page_info_.at(upload.key);
        uploads_.push_back({upload.staging, ticket});
        info.upload_ticket = info.last_use_ticket = ticket;
        info.is_resident = true;
        ++stats_.total_clusters_streamed;
        ++stats_.current_resident_clusters;
    }
    pending_uploads_.clear();
    if (pending_draw_.queued_count) {
        ConsumeRequests(pending_draw_.queued_count);
    } else {
        auto& info = cluster_page_info_.at(pending_draw_.key);
        info.last_use_ticket = ticket;
        if (pending_draw_.draws) {
            info.last_draw_ticket = ticket;
            stats_.submitted_page_draws += pending_draw_.draws;
            if (ledger_ && page_pool_ledger_handle_) ledger_->OnBind(page_pool_ledger_handle_, frame);
        }
    }
    pool_last_use_ = last_submit_ticket_ = ticket;
    if (ledger_ && page_pool_ledger_handle_)
        ledger_->OnLastUseSubmit(page_pool_ledger_handle_, frame, slot, ticket);
    pending_draw_ = {};
    return true;
}

void NaniteStreamingManager::CancelDraw(u32 slot) {
    std::lock_guard lock(mutex_);
    if (pending_draw_.slot != slot || slot == UINT32_MAX) return;
    for (const auto& upload : pending_uploads_) {
        device_->DestroyBuffer(upload.staging);
        auto it = cluster_page_info_.find(upload.key);
        FreePages(it->second.page_index, it->second.page_count);
        cluster_page_info_.erase(it);
    }
    pending_uploads_.clear();
    pending_draw_ = {};
}

} // namespace prism::graphics::nanite

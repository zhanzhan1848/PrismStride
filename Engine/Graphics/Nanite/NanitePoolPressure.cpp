#include "NanitePoolPressure.h"
#include "NaniteStreamingManager.h"

namespace primal::graphics::nanite {

NanitePoolPressure::Sample NanitePoolPressure::Read(NaniteStreamingManager& m) {
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    std::lock_guard lock(m.mutex_);
    if (!m.initialized_ || m.device_->GetPlatform() != rhi::RHIPlatform::Vulkan) return {};
    const auto sample = rhi::ReadVulkanPoolBudget(*m.device_, m.page_pool_buffer_, previous_);
    if (sample.heap >= 0) previous_ = sample;
    return sample;
#else
    return {};
#endif
}

NanitePoolPressure::Result NanitePoolPressure::Apply(NaniteStreamingManager& m, Bytes completed,
                                                     const Sample& sample, bool deferWithdrawal,
                                                     bool allowRecovery) {
    Result r{};
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    std::lock_guard lock(m.mutex_);
    if (!m.initialized_ || !completed || m.completed_ticket_ != completed ||
        m.device_->GetPlatform() != rhi::RHIPlatform::Vulkan) return r;
    const auto allocated = m.IsPagePoolAllocated();
    const auto decision = control_.step(sample.used, sample.budget, sample.block, 1u + unsigned(allocated), allowRecovery);
    r.limit = decision.limit;
    r.lastUse = m.pool_last_use_;
    if (!sample.budget || !sample.block || m.config_.on_demand_page_pool) {
        r.action = !sample.budget ? "no_budget" : !sample.block ? "shared" : "manual";
        return r;
    }
    if (decision.limit == 2) {
        if (m.meshlet_pool_suspended_) {
            m.meshlet_pool_suspended_ = false;
            // Restore the eager policy. A failed creation keeps the normal
            // global-buffer fallback and can retry on an actual request.
            r.action = m.AllocatePagePool(completed) ? "restore" : "restore_failed";
        }
        return r;
    }
    if (!allocated) return r;
    // Let a coordinated host switch off sampled lighting first. P7 still
    // advances its limit on this sample. No bytes are credited.
    if (deferWithdrawal) {
        r.action = "wait_lighting";
        return r;
    }
    if (!m.CanWithdrawPagePool()) {
        r.action = "protected";
        return r;
    }
    r.expected = decision.expected;
    // A never-read eager allocation still needs a real completed render
    // boundary. Keep its actual lastUse=0 in the receipt.
    const auto retireTicket = r.lastUse ? r.lastUse : completed;
    if (!rhi::ReturnVulkanPoolBuffer(*m.device_, m.page_pool_buffer_, retireTicket,
                                     completed, sample.heap, r.before, r.after)) {
        r.action = "deferred";
        return r;
    }
    if (r.before >= r.after && r.before - r.after == sample.block) r.returned = sample.block;
    if (m.ledger_ && m.page_pool_ledger_handle_) {
        m.ledger_->OnLogicalRelease(m.page_pool_ledger_handle_, completed, 0, retireTicket);
        m.ledger_->OnHandleRetireCompleted(m.page_pool_ledger_handle_, completed, completed);
    }
    m.page_pool_buffer_ = rhi::handles::INVALID_RESOURCE;
    m.page_pool_ledger_handle_ = m.pool_last_use_ = 0;
    m.meshlet_pool_suspended_ = true;
    m.ResetPoolPages();
    r.action = r.returned ? "released" : "unconfirmed";
#endif
    return r;
}

} // namespace primal::graphics::nanite

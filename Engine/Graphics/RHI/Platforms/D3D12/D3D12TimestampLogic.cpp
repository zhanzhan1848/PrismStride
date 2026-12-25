#include "D3D12TimestampLogic.h"

namespace prism::graphics::rhi::d3d12 {

D3D12TimestampTracker::D3D12TimestampTracker(u32 capacity, u64 queueFrequencyHz) {
    ResetPool(capacity, queueFrequencyHz);
}

void D3D12TimestampTracker::ResetPool(u32 capacity, u64 queueFrequencyHz) {
    capacity_ = capacity;
    queueFrequencyHz_ = queueFrequencyHz;
    writtenMask_.clear();
    writtenMask_.resize(capacity, 0);
    lastResolve_ = D3D12ResolveRange{};
}

void D3D12TimestampTracker::SetQueueFrequency(u64 queueFrequencyHz) {
    queueFrequencyHz_ = queueFrequencyHz;
}

double D3D12TimestampTracker::TimestampPeriodNs() const {
    if (queueFrequencyHz_ == 0) return 0.0;
    return 1e9 / static_cast<double>(queueFrequencyHz_);
}

bool D3D12TimestampTracker::RecordWrite(u32 queryIndex) {
    if (queryIndex >= capacity_) return false;
    writtenMask_[queryIndex] = 1;
    return true;
}

void D3D12TimestampTracker::ResetRange(u32 firstQuery, u32 queryCount) {
    if (firstQuery >= capacity_ || queryCount == 0) return;
    const u32 end = (firstQuery + queryCount > capacity_) ? capacity_ : (firstQuery + queryCount);
    for (u32 i = firstQuery; i < end; ++i) {
        writtenMask_[i] = 0;
    }
    if (lastResolve_.resolved) {
        const u32 resEnd = lastResolve_.firstQuery + lastResolve_.queryCount;
        if (firstQuery < resEnd && end > lastResolve_.firstQuery) {
            lastResolve_.resolved = false;
        }
    }
}

bool D3D12TimestampTracker::ComputePendingResolveRange(u32& outFirst, u32& outCount) const {
    bool found = false;
    u32 first = 0;
    u32 last = 0;
    for (u32 i = 0; i < capacity_; ++i) {
        if (writtenMask_[i] != 0) {
            if (!found) {
                first = i;
                found = true;
            }
            last = i;
        }
    }
    if (!found) {
        outFirst = 0;
        outCount = 0;
        return false;
    }
    outFirst = first;
    outCount = (last - first) + 1;
    return true;
}

bool D3D12TimestampTracker::FindPendingResolveRange(u32 cursor, u32& first, u32& count) const {
    while (cursor < capacity_ && !writtenMask_[cursor]) ++cursor;
    first = cursor;
    while (cursor < capacity_ && writtenMask_[cursor]) ++cursor;
    count = cursor - first;
    return count != 0;
}

bool D3D12TimestampTracker::MarkResolved(u32 firstQuery, u32 queryCount,
                                         u64 frameId, u64 fenceTarget) {
    if (firstQuery >= capacity_ || queryCount == 0 || queryCount > capacity_ - firstQuery) return false;
    lastResolve_.firstQuery = firstQuery;
    lastResolve_.queryCount = queryCount;
    lastResolve_.frameId = frameId;
    lastResolve_.fenceTarget = fenceTarget;
    lastResolve_.resolved = true;
    return true;
}

D3D12TimestampStatus D3D12TimestampTracker::ValidateReadback(u32 firstQuery, u32 queryCount,
                                                             u64 expectedFrameId,
                                                             u64 completedFenceValue) const {
    if (firstQuery >= capacity_ || queryCount == 0 || queryCount > capacity_ - firstQuery) {
        return D3D12TimestampStatus::OutOfRange;
    }
    if (queueFrequencyHz_ == 0) {
        return D3D12TimestampStatus::InvalidFrequency;
    }
    if (!lastResolve_.resolved) {
        return D3D12TimestampStatus::NotResolved;
    }
    if (firstQuery < lastResolve_.firstQuery ||
        (firstQuery + queryCount) > (lastResolve_.firstQuery + lastResolve_.queryCount)) {
        return D3D12TimestampStatus::OutOfRange;
    }
    for (u32 query = firstQuery; query < firstQuery + queryCount; ++query) {
        if (!writtenMask_[query]) return D3D12TimestampStatus::NotResolved;
    }
    if (expectedFrameId != 0 && lastResolve_.frameId != 0 &&
        lastResolve_.frameId != expectedFrameId) {
        return D3D12TimestampStatus::FrameMismatch;
    }
    // ID3D12Fence reports UINT64_MAX when the device has been removed.
    if (completedFenceValue == ~u64{0} || completedFenceValue < lastResolve_.fenceTarget) {
        return D3D12TimestampStatus::ResolveNotCompleted;
    }
    return D3D12TimestampStatus::Valid;
}

D3D12TimestampEvalResult D3D12TimestampTracker::EvaluateInterval(u64 startTick, u64 endTick,
                                                                 u64 expectedFrameId,
                                                                 u64 completedFenceValue,
                                                                 u32 startQueryIndex,
                                                                 u32 endQueryIndex) const {
    D3D12TimestampEvalResult out{};
    const u32 lo = startQueryIndex < endQueryIndex ? startQueryIndex : endQueryIndex;
    const u32 hi = startQueryIndex > endQueryIndex ? startQueryIndex : endQueryIndex;
    const D3D12TimestampStatus st = ValidateReadback(lo, (hi - lo) + 1, expectedFrameId, completedFenceValue);
    if (st != D3D12TimestampStatus::Valid) {
        out.status = st;
        return out;
    }
    if (endTick < startTick) {
        out.status = D3D12TimestampStatus::NegativeDelta;
        return out;
    }
    out.status = D3D12TimestampStatus::Valid;
    out.deltaTicks = endTick - startTick;
    out.durationMs = (static_cast<double>(out.deltaTicks) * 1000.0) / static_cast<double>(queueFrequencyHz_);
    return out;
}

} // namespace prism::graphics::rhi::d3d12

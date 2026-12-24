#pragma once

#include "CommonHeaders.h"
#include "Utilities/Vector.h"

#include <cstdint>

namespace prism::graphics::rhi::d3d12 {

enum class D3D12TimestampStatus : u8 {
    Valid = 0,
    InvalidFrequency,
    ResolveNotCompleted,
    FrameMismatch,
    OutOfRange,
    NegativeDelta,
    NotResolved
};

struct D3D12ResolveRange {
    u32 firstQuery = 0;
    u32 queryCount = 0;
    u64 frameId = 0;
    u64 fenceTarget = 0;
    bool resolved = false;
};

struct D3D12TimestampEvalResult {
    D3D12TimestampStatus status = D3D12TimestampStatus::Valid;
    double durationMs = 0.0;
    u64 deltaTicks = 0;
};

/// 平台中立的 D3D12 Timestamp Query 区间、频率、fence 完成与原帧关联逻辑核。
/// Windows 侧 D3D12QueryPool 复用此核；macOS/Linux 单测直接编译并验证所有边界条件。
class D3D12TimestampTracker {
public:
    explicit D3D12TimestampTracker(u32 capacity = 0, u64 queueFrequencyHz = 0);

    void ResetPool(u32 capacity, u64 queueFrequencyHz);
    void SetQueueFrequency(u64 queueFrequencyHz);

    u32 Capacity() const { return capacity_; }
    u64 QueueFrequencyHz() const { return queueFrequencyHz_; }

    /// 计算每 tick 的纳秒数；频率为 0 返回 0.0（无效）。
    double TimestampPeriodNs() const;

    /// 录制一次 WriteTimestamp（标记该槽位在当前命令缓冲中被写入）。
    bool RecordWrite(u32 queryIndex);

    /// 清空已写区间并重新开启一帧的录制。
    void ResetRange(u32 firstQuery, u32 queryCount);

    /// 计算当前待 resolve 的最小包围区间 [outFirst, outFirst + outCount)。
    /// 返回 false 表示本次无写入槽位。
    bool ComputePendingResolveRange(u32& outFirst, u32& outCount) const;

    /// Find the next contiguous range of queries written at or after cursor.
    bool FindPendingResolveRange(u32 cursor, u32& first, u32& count) const;

    /// 登记 ResolveQueryData 区间，并绑定原帧号与目标 fence 值。
    bool MarkResolved(u32 firstQuery, u32 queryCount, u64 frameId, u64 fenceTarget);

    /// 校验读回前置条件：范围、队列频率、resolve 状态、fence 完成值与原帧匹配。
    D3D12TimestampStatus ValidateReadback(u32 firstQuery, u32 queryCount,
                                          u64 expectedFrameId,
                                          u64 completedFenceValue) const;

    /// 给定已读回的起止 tick，校验并换算毫秒耗时。
    D3D12TimestampEvalResult EvaluateInterval(u64 startTick, u64 endTick,
                                              u64 expectedFrameId,
                                              u64 completedFenceValue,
                                              u32 startQueryIndex,
                                              u32 endQueryIndex) const;

    const D3D12ResolveRange& LastResolve() const { return lastResolve_; }

private:
    u32 capacity_ = 0;
    u64 queueFrequencyHz_ = 0;
    primal::utl::vector<u8> writtenMask_;
    D3D12ResolveRange lastResolve_{};
};

} // namespace prism::graphics::rhi::d3d12

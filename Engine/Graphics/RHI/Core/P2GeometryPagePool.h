#pragma once

#include "Engine/Common/CommonHeaders.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace prism::graphics::rhi {
class FrameSlotCompletion;
class GraphicsSubmissionTimeline;
} // namespace prism::graphics::rhi

namespace prism::graphics::rhi::p2_geometry {

constexpr u64 kDesktopGeometryStagingBudgetBytes = 64ull * 1024ull * 1024ull;
constexpr u64 kDiscrete6GiBGeometryStagingBudgetBytes = 32ull * 1024ull * 1024ull;
constexpr u64 kLogicalPage512KiB = 512ull * 1024ull;
constexpr u64 kLogicalPage1MiB = 1024ull * 1024ull;

enum class PageState : u8 {
    Idle = 0,
    Filling,
    Recording,
    InFlight,
    Reclaimable,
    Isolated,
};

enum class EnqueueStatus : u8 {
    Ok = 0,
    RejectedZeroLength,
    RejectedOverflow,
    RejectedBounds,
    RejectedBudget,
    RejectedIsolatedPage,
    RejectedInvalidSource,
};

enum class SubmitStatus : u8 {
    Ok = 0,
    RejectedEmpty,
    RejectedOverlapInBatch,
    RejectedNotRecording,
    RejectedFaultSubmitFailure,
    RejectedInvalidBatch,
};

struct PoolConfig {
    u64 totalBudgetBytes = kDesktopGeometryStagingBudgetBytes;
    u64 logicalPageSizeBytes = kLogicalPage512KiB;
    u32 copyAlignmentBytes = 16u;
    u32 tailPaddingBytes = 16u;
};

struct UploadRequestDesc {
    u64 resourceId = 0;
    u32 resourceGeneration = 0;
    u64 dstOffset = 0;
    u64 dstCapacityBytes = 0;
    u64 payloadBytes = 0;
    const void* src = nullptr;
    u64 srcBytes = 0;
};

struct SliceView {
    u32 pageId = 0;
    u32 pageGeneration = 0;
    u32 requestId = 0;
    u64 pageOffset = 0;
    u64 payloadBytes = 0;
    u64 reservedSpan = 0;
    bool valid = false;
};

struct TargetDeferral {
    u64 resourceId = 0;
    u32 resourceGeneration = 0;
    u64 deferUntilTicket = 0;
    bool logicallyDestroyed = false;
};

struct PoolStats {
    u64 bytesCommitted = 0;
    u64 peakBytesCommitted = 0;
    u64 reclaimCount = 0;
    u64 isolatedPageCount = 0;
    u64 cancelCount = 0;
    u64 submitCount = 0;
    u64 deferredTargetCount = 0;
    u64 completedRetireCount = 0;
};

class P2GeometryPagePool {
public:
    explicit P2GeometryPagePool(PoolConfig config = {});
    ~P2GeometryPagePool();

    static PoolConfig ConfigDesktop(u64 logicalPageSizeBytes = kLogicalPage512KiB);
    static PoolConfig ConfigDiscrete6GiB(u64 logicalPageSizeBytes = kLogicalPage512KiB);

    EnqueueStatus EnqueueCopy(const UploadRequestDesc& desc, u32& outRequestId, SliceView& outSlice);
    bool CancelRequest(u32 requestId);

    bool OpenBatch(u32& outBatchId);
    bool AttachRequest(u32 batchId, u32 requestId);
    bool BeginPageRecording(u32 pageId);
    bool RecordEncodeRef(u32 pageId);
    SubmitStatus SubmitBatch(u32 batchId, u32 frameSlot, u64& outTicket);

    bool NotifySlotPublished(u32 frameSlot);
    bool NotifySlotComplete(u32 frameSlot, bool waitSucceeded);
    bool AdvanceCompletedTicket(u64 ticket, bool success);

    u32 ReclaimReadyPages();
    bool DestroyTargetLogical(u64 resourceId, u32 resourceGeneration, TargetDeferral& outDeferral);
    u32 PumpDeferredTargetRetirements();

    void InjectLostReceipt(u32 pageId);
    void InjectTimeout(u32 pageId);
    void InjectSubmitFailure();

    PoolStats Stats() const;
    u64 CompletedTicket() const;
    u64 SubmittedTicket() const;
    PageState PageStateOf(u32 pageId) const;
    bool RequestCancelled(u32 requestId) const;
    bool QueryRequestSlice(u32 requestId, SliceView& out) const;
    bool PeekRequestBytes(u32 requestId, std::vector<u8>& out) const;
    bool PageBufferSnapshot(u32 pageId, std::vector<u8>& out) const;
    bool IsTargetLogicallyDead(u64 resourceId, u32 resourceGeneration) const;

    FrameSlotCompletion& SlotCompletionForTest();
    const GraphicsSubmissionTimeline& TimelineForTest() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace prism::graphics::rhi::p2_geometry
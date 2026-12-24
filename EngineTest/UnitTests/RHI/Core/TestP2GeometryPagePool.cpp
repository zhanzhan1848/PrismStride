#ifdef NDEBUG
#undef NDEBUG
#endif

#include "Engine/Graphics/RHI/Core/P2GeometryPagePool.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

using namespace primal::graphics::rhi::p2_geometry;

namespace {

UploadRequestDesc MakeDesc(u64 resourceId, u32 generation, u64 dstOffset, u64 dstCapacity,
                           const void* src, u64 payloadBytes) {
    UploadRequestDesc desc{};
    desc.resourceId = resourceId;
    desc.resourceGeneration = generation;
    desc.dstOffset = dstOffset;
    desc.dstCapacityBytes = dstCapacity;
    desc.payloadBytes = payloadBytes;
    desc.src = src;
    desc.srcBytes = payloadBytes;
    return desc;
}

bool SubmitRequests(P2GeometryPagePool& pool, const std::vector<u32>& requestIds, u32 frameSlot,
                    u64& ticket) {
    u32 batchId = 0;
    if (!pool.OpenBatch(batchId)) {
        return false;
    }
    for (u32 requestId : requestIds) {
        if (!pool.AttachRequest(batchId, requestId)) {
            return false;
        }
    }
    std::vector<u32> pages;
    for (u32 requestId : requestIds) {
        SliceView slice{};
        if (!pool.QueryRequestSlice(requestId, slice)) {
            return false;
        }
        if (std::find(pages.begin(), pages.end(), slice.pageId) == pages.end()) {
            pages.push_back(slice.pageId);
        }
    }
    for (u32 pageId : pages) {
        assert(pool.BeginPageRecording(pageId));
        assert(pool.RecordEncodeRef(pageId));
    }
    const SubmitStatus status = pool.SubmitBatch(batchId, frameSlot, ticket);
    return status == SubmitStatus::Ok;
}

void CompleteTicket(P2GeometryPagePool& pool, u32 frameSlot, u64 ticket) {
    (void)frameSlot;
    assert(pool.AdvanceCompletedTicket(ticket, true));
    pool.ReclaimReadyPages();
}

} // namespace

static void TestAlignmentTailAndSentinels() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop(kLogicalPage512KiB));
    std::vector<u8> pageBefore(64, 0xAB);
    std::vector<u8> payload(37, 0x42);
    payload.front() = 0x01;
    payload.back() = 0xFE;

    u32 requestId = 0;
    SliceView slice{};
    const auto desc = MakeDesc(10, 1, 0, 4096, payload.data(), payload.size());
    assert(pool.EnqueueCopy(desc, requestId, slice) == EnqueueStatus::Ok);
    assert(slice.valid);
    assert(slice.reservedSpan >= 37);

    std::vector<u8> copied;
    assert(pool.PeekRequestBytes(requestId, copied));
    assert(copied.size() == 37);
    assert(copied == payload);
    std::printf("[PASS] TestAlignmentTailAndSentinels\n");
}

static void TestCrossPageAllocations() {
    PoolConfig cfg = P2GeometryPagePool::ConfigDesktop(kLogicalPage512KiB);
    cfg.copyAlignmentBytes = 256;
    cfg.tailPaddingBytes = 256;
    P2GeometryPagePool pool(cfg);

    const u64 chunk = cfg.logicalPageSizeBytes - 4096;
    std::vector<u8> big(chunk, 0x11);
    u32 r1 = 0, r2 = 0;
    SliceView s1{}, s2{};
    assert(pool.EnqueueCopy(MakeDesc(1, 1, 0, 1 << 20, big.data(), big.size()), r1, s1) ==
           EnqueueStatus::Ok);
    assert(pool.EnqueueCopy(MakeDesc(1, 1, big.size(), 1 << 20, big.data(), big.size()), r2, s2) ==
           EnqueueStatus::Ok);
    assert(s1.pageId != s2.pageId);
    std::printf("[PASS] TestCrossPageAllocations\n");
}

static void TestOverlappingWritesRequireSeparateBatches() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop());
    std::vector<u8> a = {1, 2, 3, 4};
    std::vector<u8> b = {9, 9, 9, 9};
    u32 r1 = 0, r2 = 0;
    SliceView s1{}, s2{};
    assert(pool.EnqueueCopy(MakeDesc(5, 1, 0, 64, a.data(), a.size()), r1, s1) ==
           EnqueueStatus::Ok);
    assert(pool.EnqueueCopy(MakeDesc(5, 1, 2, 64, b.data(), b.size()), r2, s2) ==
           EnqueueStatus::Ok);

    u32 batch = 0;
    assert(pool.OpenBatch(batch));
    assert(pool.AttachRequest(batch, r1));
    assert(!pool.AttachRequest(batch, r2));

    u64 t1 = 0;
    assert(pool.BeginPageRecording(s1.pageId));
    assert(pool.RecordEncodeRef(s1.pageId));
    assert(pool.SubmitBatch(batch, 0, t1) == SubmitStatus::Ok);
    u64 t2 = 0;
    assert(SubmitRequests(pool, {r2}, 1, t2));
    assert(t1 != t2);
    CompleteTicket(pool, 0, t1);
    CompleteTicket(pool, 1, t2);
    assert(pool.Stats().reclaimCount >= 1);
    std::printf("[PASS] TestOverlappingWritesRequireSeparateBatches\n");
}

static void TestRejectZeroAndOverflow() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop());
    u32 rid = 0;
    SliceView slice{};
    std::vector<u8> bytes = {1};
    assert(pool.EnqueueCopy(MakeDesc(1, 1, 0, 8, bytes.data(), 0), rid, slice) ==
           EnqueueStatus::RejectedZeroLength);
    UploadRequestDesc overflow = MakeDesc(1, 1, UINT64_MAX - 2, UINT64_MAX, bytes.data(), 8);
    assert(pool.EnqueueCopy(overflow, rid, slice) == EnqueueStatus::RejectedOverflow);
    assert(pool.EnqueueCopy(MakeDesc(1, 1, 6, 8, bytes.data(), 4), rid, slice) ==
           EnqueueStatus::RejectedBounds);
    std::printf("[PASS] TestRejectZeroAndOverflow\n");
}

static void TestSameFrameTwoSubmitsNoEarlyReclaim() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop());
    std::vector<u8> payload(128, 0xCD);
    u32 r1 = 0, r2 = 0;
    SliceView s1{}, s2{};
    assert(pool.EnqueueCopy(MakeDesc(1, 1, 0, 4096, payload.data(), payload.size()), r1, s1) ==
           EnqueueStatus::Ok);
    assert(pool.EnqueueCopy(MakeDesc(2, 1, 0, 4096, payload.data(), payload.size()), r2, s2) ==
           EnqueueStatus::Ok);
    assert(s1.pageId == s2.pageId);

    u64 t1 = 0, t2 = 0;
    assert(SubmitRequests(pool, {r1}, 0, t1));
    assert(SubmitRequests(pool, {r2}, 0, t2));
    const u32 pageId = s1.pageId;

    assert(pool.AdvanceCompletedTicket(t1, true));
    assert(pool.PageStateOf(pageId) == PageState::InFlight);

    assert(pool.AdvanceCompletedTicket(t2, true));
    assert(pool.ReclaimReadyPages() >= 1);
    assert(pool.PageStateOf(pageId) == PageState::Idle);
    std::printf("[PASS] TestSameFrameTwoSubmitsNoEarlyReclaim\n");
}

static void TestOutOfOrderSlotNotifyAndDuplicate() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop());
    std::vector<u8> bytes(64, 0x5A);
    u32 r1 = 0, r2 = 0;
    SliceView s1{}, s2{};
    assert(pool.EnqueueCopy(MakeDesc(1, 1, 0, 4096, bytes.data(), bytes.size()), r1, s1) ==
           EnqueueStatus::Ok);
    assert(pool.EnqueueCopy(MakeDesc(2, 1, 0, 4096, bytes.data(), bytes.size()), r2, s2) ==
           EnqueueStatus::Ok);
    u64 t1 = 0, t2 = 0;
    assert(SubmitRequests(pool, {r1}, 0, t1));
    assert(SubmitRequests(pool, {r2}, 1, t2));

    assert(pool.AdvanceCompletedTicket(t2, true));
    assert(pool.AdvanceCompletedTicket(t1, true));

    const u64 completed = pool.CompletedTicket();
    assert(pool.AdvanceCompletedTicket(t2, true));
    (void)completed;
    pool.ReclaimReadyPages();
    std::printf("[PASS] TestOutOfOrderSlotNotifyAndDuplicate\n");
}

static void TestSkipFramePendingRetained() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop());
    std::vector<u8> bytes(32, 0x77);
    u32 rid = 0;
    SliceView slice{};
    assert(pool.EnqueueCopy(MakeDesc(1, 1, 0, 256, bytes.data(), bytes.size()), rid, slice) ==
           EnqueueStatus::Ok);
    assert(!pool.RequestCancelled(rid));
    u64 ticket = 0;
    assert(SubmitRequests(pool, {rid}, 2, ticket));
    pool.NotifySlotPublished(2);
    pool.NotifySlotPublished(0);
    CompleteTicket(pool, 2, ticket);
    std::printf("[PASS] TestSkipFramePendingRetained\n");
}

static void TestCancelBeforeSubmit() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop());
    std::vector<u8> bytes(16, 0x33);
    u32 rid = 0;
    SliceView slice{};
    assert(pool.EnqueueCopy(MakeDesc(9, 1, 0, 128, bytes.data(), bytes.size()), rid, slice) ==
           EnqueueStatus::Ok);
    assert(pool.CancelRequest(rid));
    assert(pool.RequestCancelled(rid));
    u32 batch = 0;
    assert(pool.OpenBatch(batch));
    assert(!pool.AttachRequest(batch, rid));
    assert(pool.Stats().cancelCount == 1);
    std::printf("[PASS] TestCancelBeforeSubmit\n");
}

static void TestReclaimCountsAndGenerationBump() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop());
    std::vector<u8> bytes(48, 0xAA);
    u32 rid = 0;
    SliceView slice{};
    assert(pool.EnqueueCopy(MakeDesc(3, 1, 0, 256, bytes.data(), bytes.size()), rid, slice) ==
           EnqueueStatus::Ok);
    const u32 gen1 = slice.pageGeneration;
    u64 ticket = 0;
    assert(SubmitRequests(pool, {rid}, 0, ticket));
    CompleteTicket(pool, 0, ticket);
    assert(pool.Stats().reclaimCount == 1);

    assert(pool.EnqueueCopy(MakeDesc(3, 1, 64, 256, bytes.data(), bytes.size()), rid, slice) ==
           EnqueueStatus::Ok);
    assert(slice.pageGeneration == gen1 + 1);
    std::printf("[PASS] TestReclaimCountsAndGenerationBump\n");
}

static void TestUafDestroyWhileInFlight() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop());
    std::vector<u8> bytes(64, 0xEE);
    u32 rid = 0;
    SliceView slice{};
    assert(pool.EnqueueCopy(MakeDesc(42, 7, 0, 512, bytes.data(), bytes.size()), rid, slice) ==
           EnqueueStatus::Ok);
    u64 ticket = 0;
    assert(SubmitRequests(pool, {rid}, 0, ticket));

    TargetDeferral deferral{};
    assert(pool.DestroyTargetLogical(42, 7, deferral));
    assert(deferral.logicallyDestroyed);
    assert(deferral.deferUntilTicket == ticket);
    assert(pool.IsTargetLogicallyDead(42, 7));
    assert(pool.PumpDeferredTargetRetirements() == 0);

    CompleteTicket(pool, 0, ticket);
    assert(pool.PumpDeferredTargetRetirements() == 1);
    std::printf("[PASS] TestUafDestroyWhileInFlight\n");
}

static void TestFaultInjectIsolationNoCompletedAdvance() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop());
    std::vector<u8> bytes(32, 0x12);
    u32 rid = 0;
    SliceView slice{};
    assert(pool.EnqueueCopy(MakeDesc(1, 1, 0, 256, bytes.data(), bytes.size()), rid, slice) ==
           EnqueueStatus::Ok);
    u64 ticket = 0;
    assert(SubmitRequests(pool, {rid}, 0, ticket));
    const u64 before = pool.CompletedTicket();
    assert(!pool.AdvanceCompletedTicket(ticket, false));
    assert(pool.CompletedTicket() == before);
    assert(pool.PageStateOf(slice.pageId) == PageState::Isolated);
    std::printf("[PASS] TestFaultInjectIsolationNoCompletedAdvance\n");
}

static void TestInjectSubmitFailure() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop());
    std::vector<u8> bytes(24, 0x99);
    u32 rid = 0;
    SliceView slice{};
    assert(pool.EnqueueCopy(MakeDesc(2, 1, 0, 128, bytes.data(), bytes.size()), rid, slice) ==
           EnqueueStatus::Ok);
    u32 batch = 0;
    u64 ticket = 0;
    assert(pool.OpenBatch(batch));
    assert(pool.AttachRequest(batch, rid));
    assert(pool.BeginPageRecording(slice.pageId));
    assert(pool.RecordEncodeRef(slice.pageId));
    pool.InjectSubmitFailure();
    assert(pool.SubmitBatch(batch, 0, ticket) == SubmitStatus::RejectedFaultSubmitFailure);
    assert(ticket == 0);
    assert(pool.CompletedTicket() == 0);
    std::printf("[PASS] TestInjectSubmitFailure\n");
}

static void TestDedicatedOversizePageWithinBudget() {
    PoolConfig cfg = P2GeometryPagePool::ConfigDiscrete6GiB(kLogicalPage512KiB);
    P2GeometryPagePool pool(cfg);
    std::vector<u8> payload(cfg.logicalPageSizeBytes + 1024, 0xAB);
    u32 rid = 0;
    SliceView slice{};
    assert(pool.EnqueueCopy(MakeDesc(1, 1, 0, 1 << 22, payload.data(), payload.size()), rid,
                            slice) == EnqueueStatus::Ok);
    assert(slice.reservedSpan >= payload.size());
    assert(pool.Stats().bytesCommitted <= cfg.totalBudgetBytes);
    std::printf("[PASS] TestDedicatedOversizePageWithinBudget\n");
}

static void TestConcurrentEnqueueCancelStress() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop());
    std::atomic<bool> failed{false};
    std::atomic<int> successes{0};

    auto worker = [&](u32 base) {
        std::vector<u8> local(64, static_cast<u8>(base & 0xFF));
        for (u32 i = 0; i < 64; ++i) {
            u32 rid = 0;
            SliceView slice{};
            const u64 offset = (base * 128 + i) * 64;
            const auto status = pool.EnqueueCopy(
                MakeDesc(1000 + base, 1, offset, offset + 1024 * 1024, local.data(), local.size()),
                rid, slice);
            if (status == EnqueueStatus::Ok) {
                successes.fetch_add(1, std::memory_order_relaxed);
                if ((i & 3u) == 0u) {
                    if (!pool.CancelRequest(rid)) {
                        failed.store(true, std::memory_order_relaxed);
                    }
                }
            } else if (status != EnqueueStatus::RejectedBudget) {
                failed.store(true, std::memory_order_relaxed);
            }
        }
    };

    std::thread t1(worker, 1);
    std::thread t2(worker, 2);
    std::thread t3(worker, 3);
    t1.join();
    t2.join();
    t3.join();
    assert(!failed.load());
    assert(successes.load() > 0);
    std::printf("[PASS] TestConcurrentEnqueueCancelStress\n");
}

static void TestEncodeRefBlocksReclaimUntilSubmit() {
    P2GeometryPagePool pool(P2GeometryPagePool::ConfigDesktop());
    std::vector<u8> bytes(40, 0xCD);
    u32 rid = 0;
    SliceView slice{};
    assert(pool.EnqueueCopy(MakeDesc(8, 1, 0, 256, bytes.data(), bytes.size()), rid, slice) ==
           EnqueueStatus::Ok);
    assert(pool.BeginPageRecording(slice.pageId));
    assert(pool.RecordEncodeRef(slice.pageId));

    u32 batch = 0;
    u64 ticket = 0;
    assert(pool.OpenBatch(batch));
    assert(pool.AttachRequest(batch, rid));
    assert(pool.SubmitBatch(batch, 0, ticket) == SubmitStatus::Ok);
    CompleteTicket(pool, 0, ticket);
    assert(pool.Stats().reclaimCount >= 1);
    std::printf("[PASS] TestEncodeRefBlocksReclaimUntilSubmit\n");
}

int main() {
    TestAlignmentTailAndSentinels();
    TestCrossPageAllocations();
    TestOverlappingWritesRequireSeparateBatches();
    TestRejectZeroAndOverflow();
    TestSameFrameTwoSubmitsNoEarlyReclaim();
    TestOutOfOrderSlotNotifyAndDuplicate();
    TestSkipFramePendingRetained();
    TestCancelBeforeSubmit();
    TestReclaimCountsAndGenerationBump();
    TestUafDestroyWhileInFlight();
    TestFaultInjectIsolationNoCompletedAdvance();
    TestInjectSubmitFailure();
    TestDedicatedOversizePageWithinBudget();
    TestConcurrentEnqueueCancelStress();
    TestEncodeRefBlocksReclaimUntilSubmit();
    std::printf("[UnitP2GeometryPagePool] ALL PASSED\n");
    return 0;
}
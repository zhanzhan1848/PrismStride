// Keep ledger operations and checks active in the Release CI executable.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "Engine/Graphics/RHI/Core/RHIResourceLedger.h"

#include <cassert>
#include <cstdio>

using namespace primal::graphics::rhi;

static void TestBackingDedupAndOwnerAccounting() {
    RHIResourceLedger ledger;
    FrameSlotCompletion slotCompletion;

    // 1. Create a 10 MiB backing owned by SurfaceCache
    constexpr u64 k10MiB = 10ull * 1024ull * 1024ull;
    const u64 h1 = ledger.OnCreateSucceeded(ResourceOwner::SurfaceCache, /*backingId*/ 100,
                                            /*logicalBytes*/ k10MiB, /*physicalBytes*/ k10MiB,
                                            ResourceBindingKind::Primary, /*frame*/ 1, /*ticket*/ 10);
    assert(h1 != 0);
    assert(ledger.GetGlobalStats().liveHandles == 1);
    assert(ledger.GetGlobalStats().liveLogicalBytes == k10MiB);
    assert(ledger.GetGlobalStats().physicalCommittedBytes == k10MiB);
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveBytes == k10MiB);

    // 2. Add a View, Import, and Alias referencing the SAME backingId=100
    // Physical bytes MUST be deduplicated (still 10 MiB), while logical handles increase.
    const u64 hView = ledger.OnCreateSucceeded(ResourceOwner::SurfaceCache, /*backingId*/ 100,
                                               k10MiB, k10MiB, ResourceBindingKind::View, 1, 10);
    const u64 hImport = ledger.OnCreateSucceeded(ResourceOwner::RenderGraph, /*backingId*/ 100,
                                                 k10MiB, k10MiB, ResourceBindingKind::Import, 1, 10);
    const u64 hAlias = ledger.OnCreateSucceeded(ResourceOwner::History, /*backingId*/ 100,
                                                k10MiB, k10MiB, ResourceBindingKind::Alias, 1, 10);
    assert(hView != 0 && hImport != 0 && hAlias != 0);
    assert(ledger.GetGlobalStats().liveHandles == 4);
    assert(ledger.GetGlobalStats().physicalCommittedBytes == k10MiB);
    assert(ledger.GetGlobalStats().deduplicatedAliasCount == 3);

    // 3. Bind & LastUseSubmit
    ledger.OnBind(h1, /*frame*/ 2);
    ledger.OnLastUseSubmit(h1, /*frame*/ 2, /*slot*/ 0, /*ticket*/ 20);

    // 4. Logical release moves handle into retiring state until completion ticket
    assert(ledger.OnLogicalRelease(h1, /*frame*/ 2, /*slot*/ 0, /*retireTicket*/ 20));
    assert(ledger.GetGlobalStats().liveHandles == 3);
    assert(ledger.GetGlobalStats().retiringHandles == 1);
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).retiringBytes == k10MiB);

    // 5. Duplicate release must be rejected and counted
    assert(!ledger.OnLogicalRelease(h1, /*frame*/ 2, /*slot*/ 0, /*retireTicket*/ 20));
    assert(ledger.GetGlobalStats().duplicateReleaseCount == 1);

    // 6. Retire completed after frame slot completion
    slotCompletion.Publish(0);
    ledger.OnRetireCompleted(/*completedTicket*/ 20, /*frame*/ 3);
    assert(ledger.GetGlobalStats().retiringHandles == 0);
    // Backing still has 3 active refs (view, import, alias), so physical bytes remain committed
    assert(ledger.GetGlobalStats().physicalCommittedBytes == k10MiB);

    // Release remaining 3 refs and retire
    assert(ledger.OnLogicalRelease(hView, 3, 0, 21));
    assert(ledger.OnLogicalRelease(hImport, 3, 0, 21));
    assert(ledger.OnLogicalRelease(hAlias, 3, 0, 21));
    ledger.OnRetireCompleted(21, 4);
    ledger.OnPhysicalBlockReturned(/*backingId*/ 100, k10MiB, 4);
    assert(ledger.GetGlobalStats().physicalCommittedBytes == 0);
    assert(ledger.GetGlobalStats().peakPhysicalCommittedBytes == k10MiB);
}

static void TestCreateFailureBudgetAndHeapPolling() {
    RHIResourceLedger ledger;

    constexpr u64 k4MiB = 4ull * 1024ull * 1024ull;
    ledger.OnCreateFailed(ResourceOwner::Nanite, k4MiB, /*frame*/ 5);
    assert(ledger.GetGlobalStats().createFailureCount == 1);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).createFailureCount == 1);

    // Missing OS budget
    ledger.OnHeapSample(/*intervalMs*/ 16.0, /*driverUsage*/ 128ull << 20,
                        /*driverBudget*/ 0, /*budgetAvailable*/ false,
                        /*processRss*/ 512ull << 20, /*frame*/ 6);
    assert(!ledger.GetHeapStats().budgetAvailable);
    assert(ledger.GetHeapStats().missingBudgetSampleCount == 1);
    assert(ledger.GetHeapStats().observedMaxDriverUsageBytes == (128ull << 20));

    // Subsequent valid sample with higher usage updates observed max
    ledger.OnHeapSample(/*intervalMs*/ 16.0, /*driverUsage*/ 256ull << 20,
                        /*driverBudget*/ 1024ull << 20, /*budgetAvailable*/ true,
                        /*processRss*/ 600ull << 20, /*frame*/ 7);
    assert(ledger.GetHeapStats().budgetAvailable);
    assert(ledger.GetHeapStats().observedMaxDriverUsageBytes == (256ull << 20));
    assert(ledger.GetHeapStats().observedMaxProcessRssBytes == (600ull << 20));
}

static void TestLogicalKeyGenerationBump() {
    RHIResourceLedger ledger;
    constexpr u64 kKey = 0xABCDull;
    constexpr u64 kBytes = 1024ull;
    const u64 h1 = ledger.OnCreateSucceeded(ResourceOwner::SurfaceCache, 1, kBytes, kBytes,
                                            ResourceBindingKind::Primary, 1, 10, kKey);
    const u64 h2 = ledger.OnCreateSucceeded(ResourceOwner::SurfaceCache, 2, kBytes, kBytes,
                                            ResourceBindingKind::Primary, 2, 20, kKey);
    assert(ledger.GetHandleGeneration(h1) == 1);
    assert(ledger.GetHandleGeneration(h2) == 2);
    assert(ledger.GetHandleLogicalKey(h1) == kKey);
    assert(ledger.GetHandleLogicalKey(h2) == kKey);
}

static void TestIndependentTimelinesAndReuse() {
    for (bool capture : {false, true}) {
        RHIResourceLedger ledger(capture);
        for (u32 generation = 1; generation <= 20; ++generation) {
            const auto sc = ledger.OnCreateSucceeded(ResourceOwner::SurfaceCache, 9, 128, 128,
                ResourceBindingKind::Primary, 1, 0, 1234);
            const auto pool = ledger.OnCreateSucceeded(ResourceOwner::Nanite, 10, 256, 0,
                ResourceBindingKind::Primary, 1, 0, 5678);
            assert(ledger.GetHandleGeneration(sc) == generation);
            assert(ledger.GetGlobalStats().physicalCommittedBytes == 128);
            ledger.OnLastUseSubmit(sc, 2, 0, 9);
            ledger.OnLastUseSubmit(sc, 2, 1, 3);
            assert(ledger.OnLogicalRelease(sc, 3, 0, 2));
            assert(ledger.OnLogicalRelease(pool, 3, 1, 1));
            assert(!ledger.OnHandleRetireCompleted(sc, 8, 4));
            assert(ledger.OnHandleRetireCompleted(sc, 9, 4));
            assert(!ledger.OnHandleRetireCompleted(sc, 10, 4));
            assert(ledger.GetOwnerStats(ResourceOwner::Nanite).retiringBytes == 256);
            ledger.OnPhysicalBlockReturned(9, 256, 4);
            assert(ledger.GetGlobalStats().physicalCommittedBytes == 128);
            ledger.OnPhysicalBlockReturned(9, 128, 4);
            assert(ledger.GetGlobalStats().physicalCommittedBytes == 0);
            assert(ledger.OnHandleRetireCompleted(pool, 1, 4));
            assert(ledger.GetGlobalStats().retiringHandles == 0);
            if (!capture) assert(ledger.GetEvents().size() == 0);
        }
    }
}

static void TestSubmissionTimeline() {
    FrameSlotCompletion fences;
    GraphicsSubmissionTimeline queue;
    assert(fences.Publish(0));
    assert(queue.Commit(fences, 0) == 1);
    assert(!queue.Poll(fences, 0));
    assert(queue.Commit(fences, 2) == 2);
    assert(queue.Commit(fences, 3) == 0);
    fences.Invalidate(); // timeout or skipped frame
    assert(!queue.Poll(fences, 2));
    assert(!queue.CompleteLatest(2, false));
    assert(!queue.CompleteLatest(1, true));
    assert(queue.Completed() == 0);
    assert(fences.Publish(2) && queue.Poll(fences, 2));
    assert(queue.Completed() == 2 && !queue.Pending());
    assert(fences.Publish(0) && !queue.Poll(fences, 0));
    assert(queue.Commit(fences, 0) == 3);
    assert(!queue.Poll(fences, 0));
    assert(queue.CompleteLatest(3, true));
    assert(!queue.CompleteLatest(3, true));
}

static void TestCommittedReadback() {
    FrameSlotCompletion slots;
    FrameSlotReadback<u32> reads;
    assert(!reads.Record(slots, 3, 3) && !reads.Take(slots, 3));
    // An offscreen host waits on the submitted command itself. A missing
    // frame-slot publisher must not prevent that host from reading safely.
    assert(reads.Record(slots, 0, 3) && !reads.TakeAfterWait(0));
    assert(reads.Commit(slots, 0, true) && !reads.Take(slots, 0));
    assert(!reads.TakeAfterWait(2) && !reads.Record(slots, 0, 4));
    assert(reads.TakeAfterWait(0) == 3 && !reads.TakeAfterWait(0));
    assert(reads.Record(slots, 0, 4) && !reads.Commit(slots, 0, false));
    assert(!reads.TakeAfterWait(0) && !reads.Record(slots, 0, 5));
    assert(slots.Publish(0) && reads.Record(slots, 0, 393));
    assert(!reads.Record(slots, 0, 394) && !reads.Take(slots, 0));
    assert(reads.Commit(slots, 0, true) && !reads.Commit(slots, 0, true));
    assert(!reads.Take(slots, 0) && !reads.Record(slots, 0, 395));
    assert(slots.Publish(1) && !reads.Take(slots, 0));
    assert(reads.Record(slots, 1, 12) && !reads.Commit(slots, 1, false));
    assert(slots.Publish(1) && !reads.Take(slots, 1));
    assert(reads.Record(slots, 1, 13));
    reads.Cancel();
    assert(!reads.Commit(slots, 1, true) && !reads.Record(slots, 1, 14));
    assert(slots.Publish(1) && !reads.Take(slots, 1));
    assert(reads.Record(slots, 1, 15) && !reads.Commit(slots, 2, true));
    assert(slots.Publish(1) && !reads.Take(slots, 1));
    assert(reads.Record(slots, 1, 16) && slots.Publish(1));
    assert(!reads.Commit(slots, 1, true) && !reads.Take(slots, 1));
    slots.Invalidate(); // a timeout is not a completion
    assert(!reads.Take(slots, 0));
    assert(slots.Publish(0) && !reads.Record(slots, 0, 396));
    assert(reads.Take(slots, 0) == 393 && !reads.Take(slots, 0));
    assert(reads.Record(slots, 0, 27) && reads.Commit(slots, 0, true));
    assert(slots.Publish(0) && reads.Take(slots, 0) == 27);
}

int main() {
    TestCommittedReadback();
    TestSubmissionTimeline();
    TestIndependentTimelinesAndReuse();
    TestBackingDedupAndOwnerAccounting();
    TestCreateFailureBudgetAndHeapPolling();
    TestLogicalKeyGenerationBump();
    std::printf("[UnitRHIResourceLedger] ALL PASSED\n");
    return 0;
}

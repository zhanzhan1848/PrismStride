// These standalone model tests also exercise the operations inside assert in Release CI.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "Engine/Graphics/RHI/Core/RHIResourceLedger.h"
#include "Engine/Graphics/RHI/Core/FrameSlotCompletion.h"
#include "Engine/Graphics/RHI/Core/P1OnDemandLifecycle.h"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace primal::graphics::rhi;

namespace {

constexpr u64 kAtlas2048RGBA16FBytes = 2048ull * 2048ull * 8ull; // 32 MiB
constexpr u64 kSixAtlasesBytes = 6ull * kAtlas2048RGBA16FBytes;  // 192 MiB
constexpr u64 kNaniteDefaultPoolBytes = 256ull * 1024ull * 1024ull; // 256 MiB

void TestBaselineLegacyPolicyLedgerObservability() {
    RHIResourceLedger ledger;
    P1SurfaceCacheLifecycle sc(&ledger);
    P1NaniteLifecycle nanite(&ledger);

    P1LifecycleConfig cfg{};
    cfg.onDemandSurfaceCache = false;
    cfg.onDemandNanite = false;

    // Legacy SC allocates all 6 atlases upfront even with no consumers
    assert(sc.Initialize(cfg, /*frame=*/1, /*ticket=*/10));
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveHandles == 6);
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveBytes == kSixAtlasesBytes);

    // Legacy Nanite allocates 256 MiB pool upfront even on empty working set
    assert(nanite.Initialize(cfg, kNaniteDefaultPoolBytes, /*frame=*/1, /*ticket=*/10));
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveHandles == 1);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveBytes == kNaniteDefaultPoolBytes);

    const auto scObs = ObserveOwner(ledger, ResourceOwner::SurfaceCache);
    const auto naniteObs = ObserveOwner(ledger, ResourceOwner::Nanite);
    assert(scObs.liveHandles == 6);
    assert(naniteObs.liveHandles == 1);
    assert(ledger.GetGlobalStats().physicalCommittedBytes == kSixAtlasesBytes + kNaniteDefaultPoolBytes);

    // Last-use submit & shutdown drain
    sc.RecordLastUseSubmit(/*frame=*/2, /*frameSlot=*/0, /*ticket=*/20);
    nanite.RecordLastUseSubmit(/*frame=*/2, /*frameSlot=*/0, /*ticket=*/20);

    sc.Shutdown(/*frame=*/3, /*frameSlot=*/1, /*retireTicket=*/20);
    nanite.Shutdown(/*frame=*/3, /*frameSlot=*/1, /*retireTicket=*/20);

    // Still retiring before fence completes
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).retiringHandles == 6);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).retiringHandles == 1);

    // Fence drain + physical reclaim
    sc.OnFenceCompleted(/*completedTicket=*/20, /*frame=*/4);
    nanite.OnFenceCompleted(/*completedTicket=*/20, /*frame=*/4);

    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveHandles == 0);
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).retiringHandles == 0);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveHandles == 0);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).retiringHandles == 0);
    assert(ledger.GetGlobalStats().physicalCommittedBytes == 0);
    std::printf("[PASS] TestBaselineLegacyPolicyLedgerObservability\n");
}

void TestNoConsumerStillAllocatesUnderLegacyPolicy() {
    // Failing-case contract: with both candidates OFF, idle/no-consumer still allocates.
    RHIResourceLedger ledger;
    P1SurfaceCacheLifecycle sc(&ledger);
    P1NaniteLifecycle nanite(&ledger);

    P1LifecycleConfig requested{};
    requested.onDemandSurfaceCache = false;
    requested.onDemandNanite = false;
    const P1LifecycleConfig effective = requested; // step ①: no override
    const auto receipt = MakeP1SwitchReceipt(requested, effective);
    assert(receipt.requestedOnDemandSurfaceCache == false);
    assert(receipt.effectiveOnDemandSurfaceCache == false);
    assert(receipt.requestedOnDemandNanite == false);
    assert(receipt.effectiveOnDemandNanite == false);

    assert(sc.Initialize(effective, 1, 10));
    assert(nanite.Initialize(effective, kNaniteDefaultPoolBytes, 1, 10));
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveBytes == kSixAtlasesBytes);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveBytes == kNaniteDefaultPoolBytes);
    std::printf("[PASS] TestNoConsumerStillAllocatesUnderLegacyPolicy\n");
}

void TestSameLogicalResourceRebuildDistinguishesGenerations() {
    RHIResourceLedger ledger;
    P1SurfaceCacheLifecycle sc(&ledger);

    P1LifecycleConfig cfg{};
    cfg.onDemandSurfaceCache = true;
    assert(sc.Initialize(cfg, 1, 10));

    P1SurfaceCacheConsumers on{};
    on.needsLightingNoDirect = true;
    on.needsIndirectOut = true;
    assert(sc.SyncConsumers(on, 2, 0, 20));
    const u32 gen1 = sc.GetNoDirectGeneration(0);
    assert(gen1 == 1);
    const u64 h1 = sc.NoDirectHandles()[0];

    sc.RecordLastUseSubmit(3, 1, 30);
    P1SurfaceCacheConsumers off{};
    assert(sc.SyncConsumers(off, 4, 2, 30));
    sc.OnFenceCompleted(30, 5);

    assert(sc.SyncConsumers(on, 6, 0, 40));
    const u32 gen2 = sc.GetNoDirectGeneration(0);
    const u64 h2 = sc.NoDirectHandles()[0];
    assert(gen2 == 2);
    assert(h2 != h1);
    assert(ledger.GetHandleLogicalKey(h1) == ledger.GetHandleLogicalKey(h2));
    assert(ledger.GetHandleLogicalKey(h1) == kP1LogicalKeySCNoDirect0);
    std::printf("[PASS] TestSameLogicalResourceRebuildDistinguishesGenerations\n");
}

void TestSCOnlyOnDemandFaultInjectionAndInFlightSwitch() {
    RHIResourceLedger ledger;
    P1SurfaceCacheLifecycle sc(&ledger);

    P1LifecycleConfig cfg{};
    cfg.onDemandSurfaceCache = true;
    cfg.onDemandNanite = false;

    assert(sc.Initialize(cfg, /*frame=*/1, /*ticket=*/10));
    // No consumers -> 0 bytes allocated (saves 192 MiB)
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveHandles == 0);
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveBytes == 0);

    // Inject creation failure on the 2nd texture (index 1) — partial publish must roll back
    sc.SetInjectCreateFailureAt(1);
    P1SurfaceCacheConsumers consumers{};
    consumers.needsLightingNoDirect = true;
    consumers.needsIndirectOut = true;
    assert(!sc.SyncConsumers(consumers, /*frame=*/2, /*frameSlot=*/0, /*ticket=*/20));
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveHandles == 0);
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).createFailureCount == 1);
    assert(!sc.IsPublishedReady());

    // Clear fault injection and retry -> full recovery
    sc.SetInjectCreateFailureAt(-1);
    assert(sc.SyncConsumers(consumers, /*frame=*/3, /*frameSlot=*/1, /*ticket=*/30));
    assert(sc.IsPublishedReady());
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveHandles == 6);
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveBytes == kSixAtlasesBytes);

    // In-flight history read: last-use ticket protects old gen until fence completes
    sc.RecordLastUseSubmit(/*frame=*/4, /*frameSlot=*/2, /*ticket=*/40);
    P1SurfaceCacheConsumers none{};
    assert(sc.SyncConsumers(none, /*frame=*/5, /*frameSlot=*/0, /*ticket=*/40));
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveHandles == 0);
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).retiringHandles == 6);

    sc.OnFenceCompleted(/*completedTicket=*/39, /*frame=*/6);
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).retiringHandles == 6);

    sc.OnFenceCompleted(/*completedTicket=*/40, /*frame=*/7);
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).retiringHandles == 0);
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveBytes == 0);
    std::printf("[PASS] TestSCOnlyOnDemandFaultInjectionAndInFlightSwitch\n");
}

void TestNaniteOnlyOnDemandPayloadAndSceneSwitch() {
    RHIResourceLedger ledger;
    P1NaniteLifecycle nanite(&ledger);

    P1LifecycleConfig cfg{};
    cfg.onDemandSurfaceCache = false;
    cfg.onDemandNanite = true;

    // Empty working set: 0 bytes allocated
    assert(nanite.Initialize(cfg, kNaniteDefaultPoolBytes, /*frame=*/1, /*ticket=*/10));
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveHandles == 0);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveBytes == 0);

    // First real request triggers pool creation + payload write + checksum
    const u64 payloadChecksum = 0xDEADBEEF12345678ull;
    assert(nanite.RequestAndUploadPage(/*pageId=*/42, payloadChecksum, /*frame=*/2, /*ticket=*/25));
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveHandles == 1);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveBytes == kNaniteDefaultPoolBytes);
    assert(nanite.RequestCount() == 1);
    assert(nanite.VerifyDrawRead(/*pageId=*/42, payloadChecksum, /*completedTicket=*/25));
    assert(!nanite.VerifyDrawRead(/*pageId=*/42, payloadChecksum, /*completedTicket=*/24));
    // Residency-only must not pass: wrong checksum fails even after upload completes
    assert(!nanite.VerifyDrawRead(/*pageId=*/42, /*expectedChecksum=*/0xBAD, /*completedTicket=*/25));

    // Duplicate request must not allocate a second pool
    assert(nanite.RequestAndUploadPage(/*pageId=*/42, payloadChecksum, /*frame=*/3, /*ticket=*/26));
    assert(nanite.RequestCount() == 2);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveHandles == 1);

    // Scene switch retires old pool protected by lastUseTicket
    nanite.RecordLastUseSubmit(/*frame=*/4, /*frameSlot=*/1, /*ticket=*/50);
    nanite.BeginSceneUnload(/*frame=*/5, /*frameSlot=*/2, /*retireTicket=*/50);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveHandles == 0);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).retiringHandles == 1);

    nanite.OnFenceCompleted(/*completedTicket=*/49, /*frame=*/6);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).retiringHandles == 1);

    nanite.OnFenceCompleted(/*completedTicket=*/50, /*frame=*/7);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).retiringHandles == 0);
    assert(ledger.GetGlobalStats().physicalCommittedBytes == 0);
    std::printf("[PASS] TestNaniteOnlyOnDemandPayloadAndSceneSwitch\n");
}

void TestNaniteTwoConsecutiveOldPoolsWaiting() {
    // Continuous scene switches: two old pools must wait concurrently until each fence.
    RHIResourceLedger ledger;
    P1NaniteLifecycle nanite(&ledger);

    P1LifecycleConfig cfg{};
    cfg.onDemandNanite = true;
    assert(nanite.Initialize(cfg, kNaniteDefaultPoolBytes, 1, 10));

    assert(nanite.RequestAndUploadPage(1, 0x1111, 2, 20));
    const u32 genA = nanite.PoolGeneration();
    const u64 handleA = nanite.PoolHandle();
    nanite.RecordLastUseSubmit(3, 0, 30);
    nanite.BeginSceneUnload(4, 1, 30);
    assert(nanite.RetiringPoolCount() == 1);

    // Second generation while first still retiring
    assert(nanite.RequestAndUploadPage(2, 0x2222, 5, 40));
    const u32 genB = nanite.PoolGeneration();
    const u64 handleB = nanite.PoolHandle();
    assert(genB == genA + 1);
    assert(handleB != handleA);
    assert(ledger.GetHandleGeneration(handleA) != ledger.GetHandleGeneration(handleB));
    assert(ledger.GetHandleLogicalKey(handleA) == kP1LogicalKeyNanitePool);
    assert(ledger.GetHandleLogicalKey(handleB) == kP1LogicalKeyNanitePool);

    nanite.RecordLastUseSubmit(6, 2, 50);
    nanite.BeginSceneUnload(7, 0, 50);
    assert(nanite.RetiringPoolCount() == 2);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).retiringHandles == 2);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveHandles == 0);

    // Completing first ticket only drains first pool
    nanite.OnFenceCompleted(30, 8);
    assert(nanite.RetiringPoolCount() == 1);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).retiringHandles == 1);

    nanite.OnFenceCompleted(50, 9);
    assert(nanite.RetiringPoolCount() == 0);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).retiringHandles == 0);
    assert(ledger.GetGlobalStats().physicalCommittedBytes == 0);
    std::printf("[PASS] TestNaniteTwoConsecutiveOldPoolsWaiting\n");
}

void TestCombined20RoundTripsAndIndependentFallback() {
    RHIResourceLedger ledger;
    P1SurfaceCacheLifecycle sc(&ledger);
    P1NaniteLifecycle nanite(&ledger);

    P1LifecycleConfig cfg{};
    cfg.onDemandSurfaceCache = true;
    cfg.onDemandNanite = true;

    assert(sc.Initialize(cfg, /*frame=*/1, /*ticket=*/1));
    assert(nanite.Initialize(cfg, kNaniteDefaultPoolBytes, /*frame=*/1, /*ticket=*/1));

    u64 frame = 2;
    u64 ticket = 10;
    for (int round = 0; round < 20; ++round) {
        P1SurfaceCacheConsumers on{};
        on.needsLightingNoDirect = true;
        on.needsIndirectOut = (round % 2 == 0);
        assert(sc.SyncConsumers(on, frame, static_cast<u32>(frame % 3), ticket));
        assert(nanite.RequestAndUploadPage(static_cast<u32>(100 + round), 0x1000ull + round, frame, ticket));

        sc.RecordLastUseSubmit(frame, static_cast<u32>(frame % 3), ticket);
        nanite.RecordLastUseSubmit(frame, static_cast<u32>(frame % 3), ticket);

        P1SurfaceCacheConsumers off{};
        assert(sc.SyncConsumers(off, frame + 1, static_cast<u32>((frame + 1) % 3), ticket));
        nanite.BeginSceneUnload(frame + 1, static_cast<u32>((frame + 1) % 3), ticket);

        sc.OnFenceCompleted(ticket, frame + 2);
        nanite.OnFenceCompleted(ticket, frame + 2);

        assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveHandles == 0);
        assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).retiringHandles == 0);
        assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveHandles == 0);
        assert(ledger.GetOwnerStats(ResourceOwner::Nanite).retiringHandles == 0);

        frame += 3;
        ticket += 10;
    }

    cfg.onDemandSurfaceCache = false;
    assert(sc.Reconfigure(cfg, frame++, ticket));
    assert(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).liveHandles == 6);
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveHandles == 0);

    cfg.onDemandNanite = false;
    assert(nanite.Reconfigure(cfg, kNaniteDefaultPoolBytes, frame++, ticket));
    assert(ledger.GetOwnerStats(ResourceOwner::Nanite).liveHandles == 1);

    sc.Shutdown(frame, 0, ticket);
    nanite.Shutdown(frame, 0, ticket);
    sc.OnFenceCompleted(ticket, frame + 1);
    nanite.OnFenceCompleted(ticket, frame + 1);
    assert(ledger.GetGlobalStats().liveHandles == 0);
    assert(ledger.GetGlobalStats().retiringHandles == 0);
    std::printf("[PASS] TestCombined20RoundTripsAndIndependentFallback\n");
}

} // namespace

int main() {
    TestBaselineLegacyPolicyLedgerObservability();
    TestNoConsumerStillAllocatesUnderLegacyPolicy();
    TestSameLogicalResourceRebuildDistinguishesGenerations();
    TestSCOnlyOnDemandFaultInjectionAndInFlightSwitch();
    TestNaniteOnlyOnDemandPayloadAndSceneSwitch();
    TestNaniteTwoConsecutiveOldPoolsWaiting();
    TestCombined20RoundTripsAndIndependentFallback();
    std::printf("All P1 on-demand lifecycle tests passed.\n");
    return 0;
}

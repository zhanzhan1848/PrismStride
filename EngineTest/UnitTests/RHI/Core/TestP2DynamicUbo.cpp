#ifdef NDEBUG
#undef NDEBUG
#endif

#include "Engine/Graphics/RHI/Core/P2DynamicUbo.h"
#include "Engine/Graphics/RHI/Core/P2UploadFeatures.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>

#if !defined(_WIN32)
#include <cstdlib>
#endif

using namespace primal::graphics::rhi;
using namespace primal::graphics::rhi::p2_ubo;
using namespace primal::graphics::rhi::p2_upload;

namespace {

UboPoolConfig TwoSliceConfig() {
    UboPoolConfig cfg;
    cfg.alignment = 256;
    cfg.payloadBytes = kStage3DrawConstantsBytes;
    cfg.budgetBytes = kDynamicUboBudgetBytes;
    cfg.pageBytes = static_cast<u64>(AlignUpU32(cfg.payloadBytes, cfg.alignment)) * 2ull;
    cfg.snapshotCount = 4;
    return cfg;
}

ReserveDesc Desc(u64 hash, bool lock = false, u32 snapshot = 0, bool avoid = false) {
    ReserveDesc desc;
    desc.bindingHash = hash;
    desc.lockSnapshot = lock;
    desc.preferredSnapshot = snapshot;
    desc.avoidInFlightPages = avoid;
    return desc;
}

void TestLayoutAndStride() {
    static_assert(sizeof(Stage3DrawConstants) == 368, "documented DrawConstants size");
    assert(AlignUpU32(368, 256) == 512);
    assert(AlignUpU32(368, 16) == 368);
    P2DynamicUboPool pool(TwoSliceConfig());
    assert(pool.ConfigOk());
    assert(pool.Stride() == 512);
    assert(pool.MaxLegalOffset() == 512);
    assert(pool.PageBytes() == 1024);
    assert(pool.ResidentBytes() == 0);
    std::printf("[PASS] TestLayoutAndStride\n");
}

void TestJitterHoldOnFailure() {
    RasterJitterState state;
    state.prevX = 1.f;
    state.prevY = 2.f;
    state.lastX = 3.f;
    state.lastY = 4.f;
    state.lastFrame = 7;
    assert(!CommitRasterJitter(state, 9.f, 8.f, 10, false, true));
    assert(!CommitRasterJitter(state, 9.f, 8.f, 10, true, false));
    assert(!CommitRasterJitter(state, 9.f, 8.f, 10, false, false));
    assert(state.prevX == 1.f && state.prevY == 2.f);
    assert(state.lastX == 3.f && state.lastY == 4.f);
    assert(state.lastFrame == 7);
    assert(CommitRasterJitter(state, 9.f, 8.f, 11, true, true));
    assert(state.prevX == 9.f && state.prevY == 8.f);
    assert(state.lastX == 9.f && state.lastY == 8.f);
    assert(state.lastFrame == 11);
    assert(!CommitRasterJitter(state, 0.f, 0.f, 12, false, true));
    assert(state.prevX == 9.f && state.lastFrame == 11);
    std::printf("[PASS] TestJitterHoldOnFailure\n");
}

void TestSameFrameInFlightAndCrossPage() {
    P2DynamicUboPool pool(TwoSliceConfig());
    Slice first{};
    Slice second{};
    assert(pool.Reserve(Desc(1), first) == ReserveStatus::Ok);
    assert(pool.Commit(first, 1));
    assert(pool.Reserve(Desc(1), second) == ReserveStatus::Ok);
    assert(second.pageId == first.pageId);
    assert(second.dynamicOffset != first.dynamicOffset);
    assert(second.dynamicOffset == pool.MaxLegalOffset());
    assert(second.dynamicOffset != 0);
    assert(second.descriptorBase == 0);
    assert(EffectiveUniformOffset(second) == second.dynamicOffset);
    assert(SliceRangeValid(second, pool.PageBytes()));
    assert(second.cacheHit);
    assert(!second.bindingMiss);
    assert(pool.Stats().descriptorCacheHits == 1);
    assert(pool.Stats().descriptorCacheMisses == 0);
    assert(pool.Stats().uboPageSwitches == 1);

    Stage3DrawConstants a{};
    Stage3DrawConstants b{};
    a.view_matrix[0] = 1.5f;
    a.jitter_x = 0.25f;
    a.tail_sentinel = 0x11111111u;
    b.view_matrix[0] = 2.5f;
    b.jitter_x = 0.5f;
    b.tail_sentinel = 0x22222222u;
    assert(pool.WriteBytes(first, &a, sizeof(a)));
    assert(pool.WriteBytes(second, &b, sizeof(b)));
    u8 guard = 0;
    assert(pool.ReadPageByte(first.pageId, first.dynamicOffset + first.logicalBytes, guard));
    assert(guard == 0xA5);
    Stage3DrawConstants readBack{};
    assert(pool.ReadBytes(second, &readBack, sizeof(readBack)));
    assert(readBack.view_matrix[0] == 2.5f);
    assert(readBack.tail_sentinel == 0x22222222u);
    assert(readBack.view_matrix[0] != a.view_matrix[0]);

    assert(pool.Commit(second, 1));
    assert(pool.SnapshotBusy(first.snapshotId));
    Slice third{};
    assert(pool.Reserve(Desc(1), third) == ReserveStatus::Ok);
    assert(third.pageId != first.pageId);
    assert(third.snapshotId != first.snapshotId);
    assert(third.crossPage);
    assert(third.descriptorWrite);
    assert(!third.bindingMiss);
    assert(!pool.SnapshotBusy(third.snapshotId) || third.snapshotId != first.snapshotId);
    assert(pool.Commit(third, 2));
    assert(pool.SnapshotBusy(first.snapshotId));
    assert(pool.Stats().uboPageSwitches == 2);
    assert(pool.Stats().descriptorCacheMisses == 0);
    assert(pool.Stats().descriptorUpdates == 2);
    assert(pool.ResidentBytes() <= kDynamicUboBudgetBytes);
    std::printf("[PASS] TestSameFrameInFlightAndCrossPage\n");
}

void TestAbortedAndReplacedDescriptor() {
    P2DynamicUboPool pool(TwoSliceConfig());
    const auto desc = Desc(42, true, 1);
    Slice pending{}, retry{}, fallback{};
    assert(pool.Reserve(desc, pending) == ReserveStatus::Ok);
    assert(pool.Reserve(desc, retry) == ReserveStatus::RejectedInFlightSnapshot);
    assert(pool.Abort(pending));
    assert(pool.Stats().descriptorUpdates == 0);
    assert(pool.Reserve(desc, retry) == ReserveStatus::Ok);
    assert(retry.descriptorWrite && !retry.cacheHit);
    assert(pool.Commit(retry, 1));
    assert(pool.CompleteThrough(1));
    pool.InvalidateSnapshot(retry.snapshotId);
    assert(pool.Reserve(desc, fallback) == ReserveStatus::Ok);
    assert(fallback.descriptorWrite && !fallback.cacheHit);
    std::printf("[PASS] TestAbortedAndReplacedDescriptor\n");
}

void TestBindingMissIsSeparate() {
    P2DynamicUboPool pool(TwoSliceConfig());
    Slice first{};
    assert(pool.Reserve(Desc(1), first) == ReserveStatus::Ok);
    assert(pool.Commit(first, 1));
    assert(pool.CompleteThrough(1));
    const u64 switches = pool.Stats().uboPageSwitches;
    Slice changed{};
    assert(pool.Reserve(Desc(99), changed) == ReserveStatus::Ok);
    assert(changed.pageId == first.pageId);
    assert(changed.bindingMiss);
    assert(!changed.cacheHit);
    assert(pool.Stats().descriptorCacheMisses == 1);
    assert(pool.Stats().uboPageSwitches == switches);
    std::printf("[PASS] TestBindingMissIsSeparate\n");
}

void TestAvoidInFlightPageAndLockedSnapshot() {
    P2DynamicUboPool pool(TwoSliceConfig());
    Slice first{};
    assert(pool.Reserve(Desc(1, true, 0, true), first) == ReserveStatus::Ok);
    assert(pool.Commit(first, 4));
    Slice other{};
    assert(pool.Reserve(Desc(1, true, 1, true), other) == ReserveStatus::Ok);
    assert(other.pageId != first.pageId);
    assert(pool.Commit(other, 4));
    Slice rejected{};
    assert(pool.Reserve(Desc(7, true, 0, false), rejected) == ReserveStatus::RejectedInFlightSnapshot);
    assert(!rejected.valid);
    pool.CompleteSnapshot(other.snapshotId);
    assert(!pool.SnapshotBusy(other.snapshotId) && pool.SnapshotBusy(first.snapshotId));
    std::printf("[PASS] TestAvoidInFlightPageAndLockedSnapshot\n");
}

void TestBudgetCap() {
    UboPoolConfig cfg = TwoSliceConfig();
    cfg.pageBytes = 256ull * 1024ull;
    P2DynamicUboPool pool(cfg);
    assert(pool.ConfigOk());
    u32 reserved = 0;
    for (;;) {
        Slice slice{};
        const ReserveStatus status = pool.Reserve(Desc(1), slice);
        if (status != ReserveStatus::Ok) {
            assert(status == ReserveStatus::RejectedBudget);
            break;
        }
        assert(pool.Commit(slice, 1));
        ++reserved;
        assert(pool.ResidentBytes() <= kDynamicUboBudgetBytes);
        if (reserved > 100000u) break;
    }
    assert(reserved > 0);
    assert(pool.ResidentBytes() <= kDynamicUboBudgetBytes);
    assert(pool.ResidentBytes() + cfg.pageBytes > kDynamicUboBudgetBytes);
    std::printf("[PASS] TestBudgetCap reserved=%u resident=%llu\n",
                reserved, static_cast<unsigned long long>(pool.ResidentBytes()));
}

void TestPlatformPolicy() {
    assert(DynamicUboNonZeroOffsetAllowed(RHIPlatform::Vulkan));
    assert(!DynamicUboNonZeroOffsetAllowed(RHIPlatform::D3D12));
    assert(!DynamicUboNonZeroOffsetAllowed(RHIPlatform::Metal));
    assert(!DynamicUboNonZeroOffsetAllowed(RHIPlatform::Dawn));
    std::printf("[PASS] TestPlatformPolicy\n");
}

void TestFeatureLatch() {
#if defined(_WIN32)
    _putenv_s("PRIMAL_P2_DYNAMIC_UBO", "1");
#else
    const char* previous = std::getenv("PRIMAL_P2_DYNAMIC_UBO");
    const std::string saved = previous ? previous : "";
    setenv("PRIMAL_P2_DYNAMIC_UBO", "1", 1);
#endif
    assert(DynamicUboImplemented());
    FeatureState armed = QueryFeatures();
    assert(armed.uRequested);
    assert(armed.uEffective);
    NoteDynamicUboEffective(false);
    FeatureState failed = QueryFeatures();
    assert(failed.uRequested);
    assert(!failed.uEffective);
    NoteDynamicUboEffective(true);
    FeatureState adopted = QueryFeatures();
    assert(adopted.uEffective);
#if !defined(_WIN32)
    if (previous) setenv("PRIMAL_P2_DYNAMIC_UBO", saved.c_str(), 1);
    else unsetenv("PRIMAL_P2_DYNAMIC_UBO");
#else
    _putenv_s("PRIMAL_P2_DYNAMIC_UBO", "0");
#endif
    std::printf("[PASS] TestFeatureLatch\n");
}

} // namespace

int main() {
    TestLayoutAndStride();
    TestJitterHoldOnFailure();
    TestSameFrameInFlightAndCrossPage();
    TestAbortedAndReplacedDescriptor();
    TestBindingMissIsSeparate();
    TestAvoidInFlightPageAndLockedSnapshot();
    TestBudgetCap();
    TestPlatformPolicy();
    TestFeatureLatch();
    std::printf("[UnitP2DynamicUbo] ALL PASSED\n");
    return 0;
}

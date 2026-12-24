#include "Engine/Graphics/RHI/Platforms/D3D12/D3D12TimestampTracker.h"

#include <cassert>
#include <cmath>
#include <cstdio>

using namespace primal::graphics::rhi::d3d12;

static void TestValidResolveAndDuration() {
    D3D12TimestampTracker tracker(/*maxPairsPerFrame*/ 8);

    assert(tracker.BeginFrame(/*frameIndex*/ 10, /*fenceTarget*/ 100));
    const int pairIdx = tracker.BeginRange("MainPass");
    assert(pairIdx == 0);
    assert(tracker.EndRange(pairIdx));
    assert(tracker.MarkResolved(/*frameIndex*/ 10));

    // Queue frequency = 1 GHz, 5,000,000 ticks = 5.0 ms
    const u64 rawTicks[2] = {10'000'000ull, 15'000'000ull};
    const auto res = tracker.ReadbackAfterFence(/*frameIndex*/ 10, /*completedFence*/ 100,
                                                /*queueFreqHz*/ 1'000'000'000ull,
                                                rawTicks, 2);
    assert(res.status == TimestampReadbackStatus::Valid);
    assert(res.frameIndex == 10);
    assert(res.passDurationsMs.size() == 1);
    assert(std::fabs(res.passDurationsMs[0] - 5.0) < 1e-6);
}

static void TestFaultDetection() {
    D3D12TimestampTracker tracker(4);

    assert(tracker.BeginFrame(20, 200));
    const int p = tracker.BeginRange("ShadowPass");
    assert(p == 0);
    assert(tracker.EndRange(p));

    const u64 rawTicks[2] = {1000, 2000};

    // 1. Resolve not completed yet
    auto r1 = tracker.ReadbackAfterFence(20, 200, 1'000'000'000ull, rawTicks, 2);
    assert(r1.status == TimestampReadbackStatus::ResolveIncomplete);

    assert(tracker.MarkResolved(20));

    // 2. Fence not completed yet
    auto r2 = tracker.ReadbackAfterFence(20, 199, 1'000'000'000ull, rawTicks, 2);
    assert(r2.status == TimestampReadbackStatus::FenceNotCompleted);

    // 3. Invalid queue frequency (0)
    auto r3 = tracker.ReadbackAfterFence(20, 200, 0, rawTicks, 2);
    assert(r3.status == TimestampReadbackStatus::InvalidFrequency);

    // 4. Cross-frame mismatch
    auto r4 = tracker.ReadbackAfterFence(21, 200, 1'000'000'000ull, rawTicks, 2);
    assert(r4.status == TimestampReadbackStatus::FrameMismatch);

    // 5. Inverted timestamps (end < start)
    const u64 badTicks[2] = {5000, 1000};
    auto r5 = tracker.ReadbackAfterFence(20, 200, 1'000'000'000ull, badTicks, 2);
    assert(r5.status == TimestampReadbackStatus::InvalidSample);
}

int main() {
    TestValidResolveAndDuration();
    TestFaultDetection();
    std::printf("[UnitD3D12TimestampTracker] ALL PASSED\n");
    return 0;
}

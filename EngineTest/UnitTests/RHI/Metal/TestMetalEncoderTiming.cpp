#include "Engine/Graphics/RHI/Platforms/Metal/MetalEncoderTiming.h"

#include <cassert>
#include <cmath>
#include <cstdio>

using namespace primal::graphics::rhi::metal;

static void TestCommandBufferAndEncoderIntervals() {
    MetalEncoderTimingCapabilities caps{};
    caps.supportsStageBoundary = false;
    caps.supportsDrawBoundary = true;
    caps.supportsDispatchBoundary = false; // compute encoder sampling unsupported
    caps.supportsBlitBoundary = true;

    MetalEncoderTimingTracker tracker(caps);
    tracker.BeginFrame(/*frameIndex*/ 42);

    // Whole command buffer GPU time: 1.000s -> 1.012s = 12.0 ms
    tracker.RecordCommandBufferGpuWindow(1.000, 1.012);
    assert(tracker.GetCommandBufferGpuMs() > 11.999 && tracker.GetCommandBufferGpuMs() < 12.001);

    // Supported render encoder interval
    assert(tracker.RecordEncoderSample(MetalEncoderKind::Render, "GBuffer", 1000, 4000, 1'000'000'000ull));
    // Unsupported compute encoder -> recorded as unsupported, not valid sample
    assert(!tracker.RecordEncoderSample(MetalEncoderKind::Compute, "GIUpdate", 4000, 6000, 1'000'000'000ull));
    // Supported blit encoder interval
    assert(tracker.RecordEncoderSample(MetalEncoderKind::Blit, "UploadBlit", 6000, 7500, 1'000'000'000ull));
    // Invalid reversed interval on render encoder
    assert(!tracker.RecordEncoderSample(MetalEncoderKind::Render, "BadPass", 9000, 8000, 1'000'000'000ull));

    const auto& records = tracker.GetRecords();
    assert(records.size() == 4);
    assert(records[0].status == MetalTimingStatus::Valid);
    assert(std::fabs(records[0].durationMs - 0.003) < 1e-6);
    assert(records[1].status == MetalTimingStatus::Unsupported);
    assert(records[2].status == MetalTimingStatus::Valid);
    assert(records[3].status == MetalTimingStatus::InvalidSample);
}

int main() {
    TestCommandBufferAndEncoderIntervals();
    std::printf("[UnitMetalEncoderTiming] ALL PASSED\n");
    return 0;
}

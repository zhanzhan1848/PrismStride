#include "Graphics/Lumen/SurfaceCache/LightDispatchSlots.h"
#include "Common/CoreDiag.h"
#include <cstdio>

namespace {
using namespace primal::graphics;
using lumen::LightDispatchSlots;
using lumen::SurfaceLightUpload;
using rhi::FrameSlotCompletion;
using rhi::GraphicsSubmissionTimeline;

int tests{}, failed{};
void Check(bool ok, const char* label) {
    ++tests;
    if (ok) return;
    ++failed;
    primal::diag::Emit(primal::diag::kLevelError, "Render", label);
}

void TestLightCounts() {
    static_assert(SurfaceLightUpload::kStride == 48 && SurfaceLightUpload::kBufferBytes == 4096);
    for (u32 n = 0; n <= 86; ++n) {
        Check(SurfaceLightUpload::Count(n, 0) == (n > 64 ? 0u : n ? n : 1u), "real light array bounds");
        Check(SurfaceLightUpload::Count(0, n) == (n > 85 ? 0u : n ? n : 1u), "fallback buffer capacity");
    }
    Check(SurfaceLightUpload::Count(64, UINT32_MAX) == 64, "real lights take precedence");
    Check(!SurfaceLightUpload::Count(UINT32_MAX, 1) &&
          !SurfaceLightUpload::Count(0, UINT32_MAX), "count must be checked before multiplication");
}

void TestRotation() {
    LightDispatchSlots slots;
    FrameSlotCompletion f;
    GraphicsSubmissionTimeline timeline;
    Check(!slots.Begin(f, 0, 0, 0, 0), "first frame needs actual fence publication");
    Check(!slots.Pending(UINT32_MAX, 0) && !slots.Cancel(UINT32_MAX, 0), "invalid slot cannot match idle state");
    for (u32 i = 0; i < 3; ++i) {
        f.Invalidate();
        Check(!slots.Begin(f, i, i, i, i), "unsuccessful wait cannot rotate a slot");
        Check(f.Publish(i), "publish waited slot");
        Check(!timeline.Poll(f, i), "first three submitted slots must stay in flight");
        Check(!slots.Begin(f, i, 3, i, i), "out-of-range slot");
        Check(!slots.Begin(f, i + 1, i, i, i), "DDGI clock mismatch");
        Check(!slots.Begin(f, i, i, rhi::handles::INVALID_COMMAND_BUFFER, i), "invalid command");
        Check(!slots.Begin(f, i, i, i, rhi::handles::INVALID_SYNC), "invalid fence");
        if (i) {
            Check(!slots.Begin(f, i, i, 0, i), "command aliased across active slots");
            Check(!slots.Begin(f, i, i, i, 0), "fence aliased across active slots");
        }
        const auto serial = slots.Begin(f, i, i, i, i);
        Check(serial == 1 && slots.Pending(i, serial), "zero is a valid command and fence");
        Check(!slots.Begin(f, i, i, i, i), "duplicate entry cannot cancel initial reservation");
        Check(!slots.Cancel(i, serial + 1) && !slots.Cancel(3, serial), "wrong discard cannot consume current recording");
        Check(!slots.OnConfirmedIdle(f) && slots.Pending(), "GPU idle cannot cancel unsubmitted work");
        Check(!slots.Matches(f, i, serial, i, 44), "mismatched fence");
        Check(slots.Matches(f, i, serial, i, i) && slots.Matches(f, i, serial, i, i), "preflight is read-only");
        Check(!slots.Execute(f, i, serial + 1, i) && !slots.Execute(f, i + 1, serial, i) &&
              !slots.Execute(f, i, serial, 88), "stale or foreign graph callback");
        Check(slots.Execute(f, i, serial, i), "record one dispatch");
        Check(!slots.Execute(f, i, serial, i) && !slots.Matches(f, i, serial, i, i), "second execution rejected");
        Check(slots.Commit(timeline, f, i, serial, i, i) == i + 1, "commit exactly one existing timeline ticket");
        Check(!slots.Pending() && !slots.Begin(f, i, i, i, i), "same fence publication cannot authorize reuse");
    }
    Check(timeline.Submitted() == 3 && !timeline.Completed(), "three independent outstanding tickets");
    Check(!slots.Begin(f, 3, 0, 0, 0), "slot two cannot authorize slot zero");
    Check(f.Publish(0) && timeline.Poll(f, 0) && timeline.Completed() == 1, "only first ticket completed");
    Check(!slots.Begin(f, 3, 0, 99, 0) && !slots.Begin(f, 3, 0, 0, 99), "changed command or fence on reuse");
    auto other = f;
    Check(!slots.Begin(other, 3, 0, 0, 0), "copied serials are not the same publisher");
    const auto serial = slots.Begin(f, 3, 0, 0, 0);
    Check(serial == 2 && !slots.Execute(f, 0, 1, 0) && !slots.Execute(other, 0, serial, 0),
          "reused numeric handles cannot authenticate old generation");
    Check(slots.Execute(f, 0, serial, 0) && slots.Commit(timeline, f, 0, serial, 0, 0) == 4,
          "fourth recording uses slot zero");
    Check(!slots.Commit(timeline, f, 0, serial, 0, 0) && timeline.Submitted() == 4,
          "duplicate receipt must not advance the timeline");
}

void TestCancellation() {
    LightDispatchSlots slots;
    FrameSlotCompletion f;
    for (const bool execute : {false, true}) {
        Check(f.Publish(0), "publish cancel frame");
        const auto serial = slots.Begin(f, 0, 0, 1, 2);
        if (execute) Check(slots.Execute(f, 0, serial, 1), "encode before discard");
        Check(slots.Cancel(0, serial) && !slots.Pending() && !slots.Cancel(0, serial), "single known discard");
        Check(!slots.Begin(f, 0, 0, 1, 2), "discard consumes its serial");
    }
    Check(f.Publish(0), "publish pending recording");
    const auto serial = slots.Begin(f, 0, 0, 1, 2);
    Check(f.Publish(1) && !slots.Begin(f, 1, 1, 3, 4) && !slots.Execute(f, 0, serial, 1),
          "different slot cannot replace pending recording");
    Check(f.Publish(0) && !slots.Execute(f, 0, serial, 1) && slots.Cancel(0, serial), "serial changed before execution");
}

enum class Failure { MissingExecution, Command, Fence, Slot, Serial, Inactive, Republished, Signal };
void TestUncertain(Failure failure) {
    LightDispatchSlots slots;
    FrameSlotCompletion f;
    GraphicsSubmissionTimeline timeline;
    Check(f.Publish(0), "publish first recording");
    const auto serial = slots.Begin(f, 0, 0, 0, 0);
    if (failure != Failure::MissingExecution) Check(slots.Execute(f, 0, serial, 0), "begin uncertain recording");
    if (failure == Failure::Inactive) f.Invalidate();
    if (failure == Failure::Republished) Check(f.Publish(0), "unexpected second wait");
    if (failure == Failure::Signal) {
        slots.RequireDrain();
    } else {
        Check(!slots.Commit(timeline, f, failure == Failure::Slot ? 1 : 0,
                            serial + (failure == Failure::Serial), failure == Failure::Command,
                            failure == Failure::Fence), "unrecognized submission must not publish");
    }
    Check(!timeline.Submitted() && slots.NeedsDrain() && slots.Pending(0, serial), "untracked work stays quarantined");
    Check(!slots.Cancel(0, serial) && !slots.Commit(timeline, f, 0, serial, 0, 0),
          "discard and late submit cannot clear ambiguous work");
    Check(f.Publish(0) && !slots.Begin(f, 0, 0, 0, 0), "new serial cannot substitute for confirmed drain");
    const auto other = f;
    Check(!slots.OnConfirmedIdle(other) && slots.NeedsDrain(), "foreign publisher cannot clear quarantine");
    Check(slots.OnConfirmedIdle(f) && !slots.Pending() && !slots.Begin(f, 0, 0, 0, 0),
          "drain requires a fresh publication to resume");
    Check(f.Publish(0), "new publication after drain");
    const auto retry = slots.Begin(f, 0, 0, 0, 0);
    Check(retry > serial && slots.Execute(f, 0, retry, 0) && slots.Commit(timeline, f, 0, retry, 0, 0) == 1,
          "confirmed recovery publishes first tracked ticket");
}
} // namespace

int main() {
    TestLightCounts();
    TestRotation();
    TestCancellation();
    for (const auto failure : {Failure::MissingExecution, Failure::Command, Failure::Fence, Failure::Slot,
                               Failure::Serial, Failure::Inactive, Failure::Republished, Failure::Signal})
        TestUncertain(failure);
    std::printf("{\"tests\":%d,\"failures\":%d}\n", tests, failed);
    return failed ? 1 : 0;
}

#pragma once

#include <cstdint>

namespace prism::graphics::rhi {

// A timed-out registration can still wake the next wait on the same event.
// Only the fence value proves completion. UINT64_MAX signals device removal.
template<class ReadValue, class WaitEvent>
bool WaitForFenceTarget(std::uint64_t target, ReadValue readValue, WaitEvent waitEvent) {
    const auto before = readValue();
    if (before == UINT64_MAX || target == UINT64_MAX) return false;
    if (before >= target) return true;
    if (!waitEvent()) return false;
    const auto after = readValue();
    return after != UINT64_MAX && after >= target;
}

// The frame and upload rings may wrap at different times. Both guards must
// belong to the same queue timeline. Even target zero needs a live fence.
template<class FrameGuard, class Wait, class Advance>
bool TryBeginGuardedFrame(std::uint64_t frameCount, std::uint32_t frameSlots,
                          FrameGuard frameGuard, std::uint64_t nextUploadGuard,
                          Wait wait, Advance advance) {
    if (!frameSlots || frameCount == UINT64_MAX) return false;
    const auto nextSlot = static_cast<std::uint32_t>((frameCount + 1) % frameSlots);
    const auto guard = frameGuard(nextSlot);
    const auto target = guard > nextUploadGuard ? guard : nextUploadGuard;
    if (target == UINT64_MAX || !wait(target)) return false;
    advance();
    return true;
}

} // namespace prism::graphics::rhi

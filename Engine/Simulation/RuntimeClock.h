#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace prism::simulation {

// One host owns the clock. Solvers receive the duration of a committed logical
// step and retain their own substep settings.
class RuntimeClock {
public:
    static constexpr std::uint32_t Frequency = 60;
    static constexpr std::uint32_t MaxCatchUpSteps = 5;
    static constexpr double StepSeconds = 1.0 / Frequency;

    std::uint32_t Advance(std::chrono::nanoseconds elapsed) {
        droppedSteps_ = 0;
        if (elapsed.count() <= 0) return 0;

        // Carry fractional ticks in integer units so a second is exactly 60
        // steps. Split whole seconds first to avoid overflow on a long sleep.
        constexpr std::uint64_t nsPerSecond = 1'000'000'000;
        const auto ns = static_cast<std::uint64_t>(elapsed.count());
        const auto phase = phase_ + (ns % nsPerSecond) * Frequency;
        const auto due = (ns / nsPerSecond) * Frequency + phase / nsPerSecond;
        phase_ = phase % nsPerSecond;
        const auto steps = std::min<std::uint64_t>(due, MaxCatchUpSteps);
        droppedSteps_ = due - steps;
        return static_cast<std::uint32_t>(steps);
    }

    std::uint64_t DroppedSteps() const { return droppedSteps_; }
    std::chrono::nanoseconds Remainder() const {
        return std::chrono::nanoseconds{static_cast<std::int64_t>(phase_ / Frequency)};
    }
    void Reset() { phase_ = 0; droppedSteps_ = 0; }

private:
    std::uint64_t phase_ = 0;
    std::uint64_t droppedSteps_ = 0;
};

} // namespace prism::simulation

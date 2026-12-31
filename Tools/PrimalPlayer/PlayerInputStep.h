#pragma once

#include "../../Engine/Simulation/RuntimeClock.h"
#include <chrono>

namespace player_input {

// On a slow frame a newly pumped edge can miss every due step. In that
// case the next real tick is closer than another render. Never advance
// the simulation speculatively or consume an edge at an earlier boundary.
inline std::chrono::nanoseconds WaitForMovementStep(prism::simulation::RuntimeClock clock,
                                                    std::chrono::nanoseconds elapsed,
                                                    std::chrono::nanoseconds edgeAge) {
    using namespace std::chrono;
    using Logic = prism::simulation::RuntimeClock;
    const auto due = clock.Advance(elapsed);
    if (due < 2 || due >= Logic::MaxCatchUpSteps ||
        edgeAge < nanoseconds::zero() || edgeAge >= clock.Remainder())
        return nanoseconds::zero();

    using Tick = duration<int, std::ratio<1, Logic::Frequency>>;
    return ceil<nanoseconds>(Tick{1}) - clock.Remainder();
}

} // namespace player_input

#if defined(__APPLE__)
void PlayerWindowWaitForMovementStep(const prism::simulation::RuntimeClock& clock,
                                     std::chrono::steady_clock::time_point previous);
#endif

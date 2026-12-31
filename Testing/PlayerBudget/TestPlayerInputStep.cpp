#include "Tools/PrimalPlayer/PlayerInputStep.h"

using namespace std::chrono;
using player_input::WaitForMovementStep;
using Logic = prism::simulation::RuntimeClock;

int main() {
    Logic clock;
    if (WaitForMovementStep(clock, 40ms, 1ms) != 10000001ns ||
        WaitForMovementStep(clock, 40ms, 6666666ns) != 0ns ||
        WaitForMovementStep(clock, 40ms, 10ms) != 0ns ||
        WaitForMovementStep(clock, 40ms, -1ns) != 0ns ||
        WaitForMovementStep(clock, 15ms, 1ms) != 0ns ||
        WaitForMovementStep(clock, 20ms, 1ms) != 0ns ||
        WaitForMovementStep(clock, 84ms, 0ns) != 0ns ||
        WaitForMovementStep(clock, 120ms, 0ns) != 0ns) return 1;

    // Preview must leave the clock untouched. Across fractional phases
    // the requested wake must allow one extra real step without a drop.
    for (int i = 0; i < 2000; ++i) {
        const auto elapsed = 34ms + nanoseconds((i * 7919) % 3000000);
        auto reference = clock;
        const auto due = reference.Advance(elapsed);
        const auto wait = WaitForMovementStep(clock, elapsed, 1ms);
        const bool late = reference.Remainder() > 1ms;
        if ((wait > 0ns) != late || wait > 16666667ns) return 2;
        if (clock.Advance(elapsed + wait) != due + unsigned(late) || clock.DroppedSteps()) return 3;
        if (late && clock.Remainder() > 1ns) return 4;
    }
    return 0;
}

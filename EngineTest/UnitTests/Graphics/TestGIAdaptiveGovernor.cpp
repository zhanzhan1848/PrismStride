#include "Graphics/RenderPipeline/Modules/GIAdaptiveGovernor.h"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <string_view>

// A host-only replay of the production frame-time governor. It deliberately
// receives no memory signals. Counts are requested caps, not actual GPU work.
static int ReplayFrameIntervals() {
    using Clock = std::chrono::steady_clock;
    unsigned frames{}, baseProbes{}, basePages{};
    if (!(std::cin >> frames >> baseProbes >> basePages) || !frames || frames > 100000 ||
        baseProbes > (1u << 24) || basePages > (1u << 24)) return 2;
    primal::graphics::GIAdaptiveGovernor governor;
    Clock::time_point now{};
    governor.RecordFrame(now);
    for (unsigned i = 0; i < frames; ++i) {
        long long ns{};
        if (!(std::cin >> ns) || ns <= 0 || ns > 60000000000LL) return 2;
        const auto dt = std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(ns));
        if (dt <= Clock::duration::zero()) return 2;
        governor.RecordFrame(now += dt);
        const auto scale = governor.Scale();
        std::cout << i << ' ' << scale << ' ' << governor.ScaleBudget(baseProbes, scale)
                  << ' ' << governor.ScaleBudget(basePages, scale) << '\n';
    }
    std::cin >> std::ws;
    return std::cin.eof() && std::cout.good() ? 0 : 2;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--replay-intervals") return ReplayFrameIntervals();
    if (argc != 1) return 2;
    using namespace std::chrono_literals;
    prism::graphics::GIAdaptiveGovernor governor;
    std::chrono::steady_clock::time_point now{};
    governor.RecordFrame(now);
    const auto frames = [&](int count, std::chrono::milliseconds interval) {
        for (int i = 0; i < count; ++i) governor.RecordFrame(now += interval);
    };
    frames(1, 10s);
    frames(140, 16ms);
    if (governor.Scale() != 1.0f) {
        std::puts("A single pause lowered the GI budget");
        return 1;
    }
    frames(140, 1500ms);
    if (governor.ScaleBudget(882, governor.Scale()) != 220) {
        std::puts("Sustained slow frames failed to reduce the near-probe budget");
        return 1;
    }
    frames(200, 16ms);
    return governor.Scale() == 1.0f ? 0 : 1;
}

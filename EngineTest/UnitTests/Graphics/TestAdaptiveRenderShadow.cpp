#include "Graphics/RenderPipeline/Modules/AdaptiveRenderShadow.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanLocalBudget.h"

#include <iostream>
#include <string_view>

using Shadow = primal::graphics::AdaptiveRenderShadow;

struct DenseScene {
    Shadow policy;
    Shadow::Inputs in{};
    DenseScene() {
        in.compatible = in.giFixed = true;
        in.giScale = .25f;
        in.lightIds = 42;
        in.litPoints = 128;
        in.overflowCells = 308;
        in.usedBytes = 2ull << 30;
        in.budgetBytes = 4ull << 30;
        in.renderCpuMs = 1;
    }
    Shadow::Advice tick(double frame = 45, double direct = 22) {
        const auto f = in.frame;
        auto result = policy.Observe(in, f < 3 ? Shadow::Gpu{} : Shadow::Gpu{f-3, frame, direct, 12});
        ++in.frame;
        return result;
    }
};

#define CHECK(expr) do { if (!(expr)) { std::cerr << #expr << " failed at " << __LINE__ << '\n'; return 1; } } while (false)

int main(int argc, char** argv) {
    DenseScene s;
    // Feed archived P7 proposals into a synthetic, otherwise eligible light
    // workload. No pool, device accounting or pressure controller is replayed.
    if (argc == 2 && std::string_view(argv[1]) == "--pool-limits") {
        unsigned proposal;
        while (std::cin >> proposal) {
            s.in.poolRestricted = proposal < 4;
            const auto d = s.tick();
            std::cout << d.evaluateTemporal << ' ' << d.reason << '\n';
        }
        return std::cin.eof() && s.in.frame ? 0 : 2;
    }
    // A small host-visible aperture can also be device-local. Its free
    // space must neither disqualify nor subsidize the primary heap.
    using primal::graphics::rhi::hangdiag::LocalBudgetSample;
    LocalBudgetSample primary;
    CHECK(primary.heap < 0 && !primary.budget);
    primary.ConsiderLocal(0, 256, 250, 255);
    primary.ConsiderLocal(2, 8192, 3200, 6144);
    primary.ConsiderLocal(3, 256, 1, 240);
    CHECK(primary.heap == 2 && primary.used == 3200 && primary.budget == 6144);
    primary.ConsiderLocal(4, 8192, 3, 8000);
    CHECK(primary.heap == 2);
    LocalBudgetSample unavailable;
    unavailable.ConsiderLocal(1, 8192, 1200, 0);
    unavailable.ConsiderLocal(2, 256, 1, 235);
    CHECK(unavailable.heap == 1 && !Shadow::FitsBudget(unavailable.used, unavailable.budget, true));

    DenseScene cycling;
    for (int i = 0; i < 24; ++i) {
        cycling.in.lightIds = i % 3;
        CHECK(!cycling.tick().evaluateTemporal);
    }
    for (int i = 0; i < 35; ++i) CHECK(!s.tick(45, 8).evaluateTemporal); // slow, not direct
    for (int i = 0; i < 11; ++i) CHECK(!s.tick().evaluateTemporal);
    CHECK(s.tick().evaluateTemporal);
    for (int i = 0; i < 32; ++i) CHECK(s.tick(i%2 ? 30 : 45).evaluateTemporal);
    for (int i = 0; i < 16; ++i) s.tick(30);
    CHECK(!s.tick(30).evaluateTemporal);
    for (int i = 0; i < 16; ++i) s.tick();
    CHECK(s.tick().evaluateTemporal);
    const auto blocked = [&](auto change, std::string_view reason) {
        auto copy = s;
        change(copy.in);
        const auto d = copy.tick();
        return !d.evaluateTemporal && !d.samples && d.reason == reason;
    };
    CHECK(blocked([](auto& x){ x.usedBytes = 3ull << 30; }, "headroom"));
    CHECK(blocked([](auto& x){ x.budgetAge = 30; }, "missing_budget"));
    CHECK(blocked([](auto& x){ x.budgetBytes = 0; }, "missing_budget"));
    CHECK(blocked([](auto& x){ x.poolRestricted = true; }, "pool_restricted"));
    CHECK(blocked([](auto& x){ x.samplingLocked = true; }, "manual_sampling"));
    CHECK(blocked([](auto& x){ x.compatible = false; }, "incompatible"));
    CHECK(blocked([](auto& x){ x.overflowCells = 9; }, "low_overlap"));
    CHECK(blocked([](auto& x){ ++x.lightIds; }, "light_transition"));
    CHECK(blocked([](auto& x){ x.giFixed = false; }, "gi_transition"));
    CHECK(blocked([](auto& x){ x.configuredMultiBounce = true; }, "incompatible"));
    // Active temporal stays latched even when the resulting GPU time drops.
    auto active = s;
    active.in.temporalActive = true;
    for (int i = 0; i < 24; ++i) CHECK(active.tick(18, 7).evaluateTemporal);
    active.in.litPoints = 0;
    CHECK(!active.tick().evaluateTemporal);
    active.in.litPoints = 128;
    active.in.temporalActive = false;
    CHECK(!active.tick().evaluateTemporal && !active.tick().samples);
    CHECK(!Shadow::FitsBudget(900, 1000, true));
    CHECK(Shadow::FitsBudget(800, 1000, true));
    s.in.wantsMultiBounce = true;
    const auto d = s.tick();
    CHECK(d.giOwner == std::string_view("fixed") && d.bounce == std::string_view("unmet_unqualified"));
    CHECK(!s.tick(-1, -1).evaluateTemporal);
    return 0;
}

#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Fluid/DamBreak.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>

using namespace prism::fluid;

struct WaterExtent {
    float front, meanX, top;
};

static WaterExtent measure(const std::vector<Particle>& particles) {
    std::vector<float> x;
    float total = 0.0f, top = 0.0f;
    for (const auto& particle : particles) {
        x.push_back(particle.position[0]);
        total += particle.position[0];
        top = std::max(top, particle.position[1]);
    }
    // Track the leading tenth of the volume rather than a lone spray particle.
    const auto front = x.begin() + (9 * x.size()) / 10;
    std::nth_element(x.begin(), front, x.end());
    return {*front, total / float(x.size()), top};
}

int main() {
    LiquidSolver liquid;
    assert(InitializeDamBreak(liquid));
    const auto initial = measure(liquid.particles());
    const float mass = liquid.total_mass_kg();
    for (const auto& p : liquid.particles()) assert(p.velocity == Vec3{});
    for (int step = 0; step < 96; ++step)
        assert(liquid.Step(1.0f / 120.0f));
    const auto released = measure(liquid.particles());
    std::printf("Dam break at 0.8s: front %.3f -> %.3f, center %.3f -> %.3f, height %.3f -> %.3f m\n",
        initial.front, released.front, initial.meanX, released.meanX, initial.top, released.top);
    assert(initial.front < -0.7f && initial.top > 0.85f);
    assert(released.front > 0.0f && released.meanX > initial.meanX + 0.25f);
    assert(released.top < 0.75f * initial.top);
    assert(std::abs(liquid.total_mass_kg() - mass) < 0.001f);
    assert(InitializeDamBreak(liquid));
    assert(measure(liquid.particles()).front == initial.front);

    LiquidSolver highResolution;
    assert(InitializeDamBreak(highResolution,0.07f));
    assert(highResolution.particles().size() > liquid.particles().size());
    assert(std::abs(highResolution.total_mass_kg()-mass) < 0.01f);
    const auto highInitial=measure(highResolution.particles());
    for (int step=0;step<96;++step) assert(highResolution.Step(1.0f/120.0f));
    const auto highReleased=measure(highResolution.particles());
    assert(highInitial.top > 0.85f && highReleased.front > 0.0f);
    assert(highReleased.meanX > highInitial.meanX+0.25f);
    assert(std::abs(highResolution.total_mass_kg()-mass) < 0.01f);
}

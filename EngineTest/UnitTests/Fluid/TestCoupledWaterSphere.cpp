#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Engine/Fluid/CoupledWaterSphere.h"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstdio>

using namespace prism::fluid;

namespace {

float vector_length(const Vec3& value) {
    return std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
}

Vec3 scale(const Vec3& value, float amount) {
    return {value[0] * amount, value[1] * amount, value[2] * amount};
}

bool finite(const Vec3& value) {
    return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
}

void test_two_way_water_sphere_interaction() {
    CoupledWaterSphereConfig config;
    config.sphereInitialPositionMeters = {0.0f, 0.34f, 0.0f};
    config.sphereInitialVelocityMetersPerSecond = {0.0f, -0.08f, 0.0f};

    CoupledWaterSphere example;
    std::string error;
    assert(example.Configure(config, error));
    const auto initial = example.state();
    const auto initialParticles = example.waterParticles();
    assert(initialParticles.size() > 800 && initialParticles.size() < 6000);
    assert(initial.sphereMassKg > 0.0f && initial.sphereRadiusMeters == config.sphereRadiusMeters);

    const Vec3 userImpulse{0.10f, -0.35f, 0.0f};
    assert(example.ApplySphereImpulse(userImpulse));
    const auto kicked = example.state();
    assert(kicked.sphereVelocityMetersPerSecond[0] > initial.sphereVelocityMetersPerSecond[0]);
    assert(kicked.sphereVelocityMetersPerSecond[1] < initial.sphereVelocityMetersPerSecond[1]);
    assert(!example.ApplySphereImpulse({std::nanf(""), 0.0f, 0.0f}));

    bool submerged = false;
    bool forceObserved = false;
    bool reciprocalImpulseObserved = false;
    const double dt = CoupledWaterSphere::FixedTimeStepSeconds();
    for (int step = 0; step < 600; ++step) {
        if (!example.AdvanceFixedStep(error)) {
            std::fprintf(stderr, "coupled fixed step %d failed: %s\n", step, error.c_str());
            std::abort();
        }
        const auto& state = example.state();
        assert(state.stepIndex == static_cast<std::uint64_t>(step + 1));
        assert(std::abs(state.seconds - (step + 1) * dt) < 1.0e-10);
        assert(finite(state.spherePositionMeters) && finite(state.sphereVelocityMetersPerSecond));
        assert(state.sphereFloorClearanceMeters >= -1.0e-4f);
        assert(state.submergedFraction >= 0.0f && state.submergedFraction <= 1.0f);
        assert(std::isfinite(state.localWaterSurfaceYMeters));
        const Vec3 bodyImpulse = scale(state.sphereHydrodynamicForceNewtons, static_cast<float>(dt));
        const Vec3 paired = {bodyImpulse[0] + state.waterReactionImpulseNewtonSeconds[0],
                             bodyImpulse[1] + state.waterReactionImpulseNewtonSeconds[1],
                             bodyImpulse[2] + state.waterReactionImpulseNewtonSeconds[2]};
        assert(vector_length(paired) < 2.0e-4f);
        submerged |= state.submergedFraction > 0.02f;
        forceObserved |= vector_length(state.sphereHydrodynamicForceNewtons) > 0.1f;
        reciprocalImpulseObserved |= vector_length(state.waterReactionImpulseNewtonSeconds) > 1.0e-4f;
    }

    const auto& finalParticles = example.waterParticles();
    assert(finalParticles.size() == initialParticles.size());
    assert(example.state().spherePositionMeters != kicked.spherePositionMeters);
    if (!(example.state().sphereFloorClearanceMeters > 0.03f)) {
        std::fprintf(stderr, "coupled float regression: centerY=%.6f clearance=%.6f surface=%.6f submerged=%.6f forceY=%.6f mass=%.6f\n",
            example.state().spherePositionMeters[1], example.state().sphereFloorClearanceMeters,
            example.state().localWaterSurfaceYMeters, example.state().submergedFraction,
            example.state().sphereHydrodynamicForceNewtons[1], example.state().sphereMassKg);
        std::abort();
    }
    assert(example.state().spherePositionMeters[1] < example.liquidConfig().bounds.maximum[1]);
    assert(submerged && forceObserved && reciprocalImpulseObserved);
    bool waterMoved = false;
    for (std::size_t i = 0; i < finalParticles.size(); ++i) {
        assert(finite(finalParticles[i].position) && finite(finalParticles[i].velocity));
        waterMoved |= finalParticles[i].position != initialParticles[i].position;
    }
    assert(waterMoved);
    std::printf("coupled sphere 120 Hz steps=%llu particles=%zu mass=%.3fkg centerY=%.3fm submerged=%.3f force=%.2fN\n",
        static_cast<unsigned long long>(example.state().stepIndex), finalParticles.size(),
        example.state().sphereMassKg, example.state().spherePositionMeters[1], example.state().submergedFraction,
        vector_length(example.state().sphereHydrodynamicForceNewtons));
}

void test_fixed_clock_and_reset() {
    CoupledWaterSphere example;
    CoupledWaterSphereConfig config;
    std::string error;
    assert(example.Configure(config, error));
    assert(example.Advance(1.0 / 60.0, error));
    assert(example.state().stepIndex == 2);
    assert(std::abs(example.state().seconds - 1.0 / 60.0) < 1.0e-10);
    assert(!example.Advance(0.5, error));
    example.Reset();
    assert(!example.configured());
    assert(example.waterParticles().empty());
}

void test_sphere_impulse_changes_water_against_control() {
    CoupledWaterSphereConfig config;
    config.sphereInitialPositionMeters = {0.0f, 0.43f, 0.0f};
    config.sphereInitialVelocityMetersPerSecond = {0.0f, 0.0f, 0.0f};
    CoupledWaterSphere control;
    CoupledWaterSphere pushed;
    std::string error;
    assert(control.Configure(config, error));
    assert(pushed.Configure(config, error));
    assert(pushed.ApplySphereImpulse({0.0f, -0.72f, 0.0f}));
    for (int step = 0; step < 72; ++step) {
        assert(control.AdvanceFixedStep(error));
        assert(pushed.AdvanceFixedStep(error));
    }
    bool changedWater = false;
    bool changedWaterVelocity = false;
    const auto& controlWater = control.waterParticles();
    const auto& pushedWater = pushed.waterParticles();
    assert(controlWater.size() == pushedWater.size());
    for (std::size_t index = 0; index < controlWater.size(); ++index) {
        changedWater |= controlWater[index].position != pushedWater[index].position ||
                        controlWater[index].velocity != pushedWater[index].velocity;
        changedWaterVelocity |= vector_length({controlWater[index].velocity[0] - pushedWater[index].velocity[0],
                                               controlWater[index].velocity[1] - pushedWater[index].velocity[1],
                                               controlWater[index].velocity[2] - pushedWater[index].velocity[2]}) > 0.01f;
    }
    assert(changedWater && changedWaterVelocity);
    assert(control.state().spherePositionMeters != pushed.state().spherePositionMeters);
}

} // namespace

int main() {
    test_two_way_water_sphere_interaction();
    test_fixed_clock_and_reset();
    test_sphere_impulse_changes_water_against_control();
    std::puts("Coupled water-sphere native checks passed");
    return 0;
}

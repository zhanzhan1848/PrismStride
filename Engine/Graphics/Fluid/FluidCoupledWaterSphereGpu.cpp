#include "Fluid/CoupledWaterSphere.h"

#include "Graphics/Fluid/FluidCompute.h"
#include "Graphics/Fluid/FluidExtrasCompute.h"

#include <algorithm>
#include <cmath>

namespace prism::fluid {

bool CoupledWaterSphere::AdvanceFixedStepGpu(
    graphics::rhi::RHIDeviceBase& device,
    graphics::fluid::FluidComputeSession& liquidCompute,
    graphics::fluid::FluidExtrasComputeSession& extrasCompute,
    std::string& error) {
    if (!configured_) {
        error = "Coupled water-sphere is not configured";
        return false;
    }

    constexpr float dt = static_cast<float>(FixedTimeStepSeconds());
    CoupledWaterSphereState predicted = state_;
    Vec3 velocity = state_.sphereVelocityMetersPerSecond;
    velocity[1] += config_.liquid.gravityMetersPerSecond2[1] * dt;
    Vec3 position = {
        state_.spherePositionMeters[0] + velocity[0] * dt,
        state_.spherePositionMeters[1] + velocity[1] * dt,
        state_.spherePositionMeters[2] + velocity[2] * dt};

    const float horizontalLimit = config_.poolRadiusMeters - state_.sphereRadiusMeters * 0.25f;
    const float horizontalRadius = std::hypot(position[0], position[2]);
    if (horizontalRadius > horizontalLimit) {
        const float scale = horizontalLimit / horizontalRadius;
        position[0] *= scale;
        position[2] *= scale;
        const float outwardSpeed = velocity[0] * position[0] / horizontalLimit +
                                   velocity[2] * position[2] / horizontalLimit;
        if (outwardSpeed > 0.0f) {
            velocity[0] -= 1.15f * outwardSpeed * position[0] / horizontalLimit;
            velocity[2] -= 1.15f * outwardSpeed * position[2] / horizontalLimit;
        }
    }
    if (position[1] < state_.sphereRadiusMeters) {
        position[1] = state_.sphereRadiusMeters;
        if (velocity[1] < 0.0f) velocity[1] *= -0.08f;
    }
    predicted.spherePositionMeters = position;
    predicted.sphereVelocityMetersPerSecond = velocity;

    Vec3 obstacleVelocity{};
    for (std::size_t axis = 0; axis < 3; ++axis)
        obstacleVelocity[axis] = 0.5f * (state_.sphereVelocityMetersPerSecond[axis] + velocity[axis]);
    const SphereObstacle obstacle{position, state_.sphereRadiusMeters, obstacleVelocity, true};
    std::vector<Particle> solvedWater;
    std::vector<Vec3> obstacleImpulses;
    const auto liquidReport = liquidCompute.DispatchLiquidStep(
        device, config_.liquid, {obstacle}, liquid_.particles(), solvedWater, &obstacleImpulses);
    if (liquidReport.status != graphics::fluid::FluidComputeStatus::success) {
        error = "GPU coupled-water PBF failed: " + liquidReport.detail;
        return false;
    }
    Vec3 contactImpulse{};
    for (const auto& impulse : obstacleImpulses)
        for (std::size_t axis = 0; axis < 3; ++axis) contactImpulse[axis] += impulse[axis];
    std::vector<Particle> waterWithReaction;
    CoupledWaterSphereState nextState;
    const auto couplingReport = extrasCompute.DispatchCoupledSphereStep(
        device, config_, predicted, initialWaterSurfaceYMeters_, solvedWater, dt,
        waterWithReaction, nextState, state_, contactImpulse);
    if (!couplingReport.success) {
        error = "GPU coupled-sphere step failed: " + couplingReport.detail;
        return false;
    }
    LiquidSolver nextLiquid;
    if (!nextLiquid.Configure(config_.liquid) || !nextLiquid.SetObstacles({obstacle}) ||
        !nextLiquid.AddParticles(waterWithReaction)) {
        error = "GPU coupled-sphere output failed CPU state validation";
        return false;
    }
    liquid_ = std::move(nextLiquid);
    state_ = nextState;
    ++state_.stepIndex;
    state_.seconds = double(state_.stepIndex) * FixedTimeStepSeconds();
    error.clear();
    return true;
}

} // namespace prism::fluid

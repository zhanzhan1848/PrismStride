#include "Engine/Fluid/CoupledWaterSphere.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>

namespace prism::fluid {
namespace {

constexpr float kPi = std::numbers::pi_v<float>;
constexpr float kGravity = 9.81f;

bool finite(const Vec3& value) {
    return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
}

Vec3 add(const Vec3& a, const Vec3& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

Vec3 subtract(const Vec3& a, const Vec3& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Vec3 multiply(const Vec3& value, float scale) {
    return {value[0] * scale, value[1] * scale, value[2] * scale};
}

float dot(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

float lengthSquared(const Vec3& value) { return dot(value, value); }

std::size_t water_surface_sector(float dx, float dz) {
    constexpr float tan30 = 0.57735026919f;
    constexpr float tan60 = 1.73205080757f;
    if (dz == 0.0f) return dx < 0.0f ? 6u : 0u;
    if (dx == 0.0f) return dz > 0.0f ? 3u : 9u;
    const float ax = std::abs(dx), az = std::abs(dz);
    if (dx > 0.0f && dz > 0.0f)
        return az < ax * tan30 ? 0u : az < ax * tan60 ? 1u : 2u;
    if (dx < 0.0f && dz > 0.0f)
        return ax < az * tan30 ? 3u : ax < az * tan60 ? 4u : 5u;
    if (dx < 0.0f && dz < 0.0f)
        return az < ax * tan30 ? 6u : az < ax * tan60 ? 7u : 8u;
    return ax < az * tan30 ? 9u : ax < az * tan60 ? 10u : 11u;
}

float one_minus_exp_neg(float x) {
    if (x >= 0.0f && x <= 0.125f)
        return x * (1.0f + x * (-0.5f + x * (1.0f/6.0f + x * (-1.0f/24.0f +
            x * (1.0f/120.0f - x * (1.0f/720.0f))))));
    return -std::expm1(-x);
}

float quantize_coupling_impulse(float impulse) {
    constexpr float scale = 65536.0f;
    const float scaled = impulse * scale;
    const float rounded = scaled >= 0.0f ? std::floor(scaled + 0.5f) : -std::floor(-scaled + 0.5f);
    return rounded * (1.0f / scale);
}

float quantize_coupling_delta_velocity(float deltaVelocity) {
    constexpr float scale = 262144.0f;
    const float scaled = deltaVelocity * scale;
    const float rounded = scaled >= 0.0f ? std::floor(scaled + 0.5f) : -std::floor(-scaled + 0.5f);
    return rounded * (1.0f / scale);
}

std::uint32_t coupling_distance_key(float distanceSquared) {
    const float scaled = distanceSquared * 1048576.0f;
    const auto base = static_cast<std::uint32_t>(scaled);
    return base + (scaled - float(base) >= 0.5f ? 1u : 0u);
}

} // namespace

bool CoupledWaterSphere::Configure(const CoupledWaterSphereConfig& requested,
                                   std::string& error) {
    Reset();
    if (!std::isfinite(requested.particleSpacingMeters) || requested.particleSpacingMeters < 0.04f ||
        requested.particleSpacingMeters > 0.12f || !std::isfinite(requested.poolRadiusMeters) ||
        requested.poolRadiusMeters < 0.3f || requested.poolRadiusMeters > 2.0f ||
        !std::isfinite(requested.poolDepthMeters) || requested.poolDepthMeters < 0.12f ||
        requested.poolDepthMeters > 0.8f || !std::isfinite(requested.sphereRadiusMeters) ||
        requested.sphereRadiusMeters < 0.08f || requested.sphereRadiusMeters > 0.3f ||
        !std::isfinite(requested.sphereDensityRatio) || requested.sphereDensityRatio < 0.25f ||
        requested.sphereDensityRatio > 1.5f || !std::isfinite(requested.sphereDragPerSecond) ||
        requested.sphereDragPerSecond < 0.0f || requested.sphereDragPerSecond > 12.0f ||
        !finite(requested.sphereInitialPositionMeters) || !finite(requested.sphereInitialVelocityMetersPerSecond)) {
        error = "Invalid coupled water-sphere configuration";
        return false;
    }

    config_ = requested;
    config_.liquid.bounds = {{-requested.poolRadiusMeters - 0.12f, 0.0f,
                               -requested.poolRadiusMeters - 0.12f},
                              {requested.poolRadiusMeters + 0.12f,
                               requested.poolDepthMeters + 0.90f,
                               requested.poolRadiusMeters + 0.12f}};
    config_.liquid.restDensityKgPerM3 = 1000.0f;
    config_.liquid.smoothingRadiusMeters = requested.particleSpacingMeters * 2.0f;
    config_.liquid.particleRadiusMeters = requested.particleSpacingMeters * 0.30f;
    config_.liquid.maximumStepSeconds = static_cast<float>(FixedTimeStepSeconds());
    config_.liquid.gravityMetersPerSecond2 = {0.0f, -kGravity, 0.0f};
    config_.liquid.collisionDamping = 0.12f;
    config_.liquid.solverIterations = 5;
    if (!liquid_.Configure(config_.liquid)) {
        error = "Could not configure the coupled water solver";
        Reset();
        return false;
    }

    const float spacing = requested.particleSpacingMeters;
    const float particleRadius = config_.liquid.particleRadiusMeters;
    const float particleMass = config_.liquid.restDensityKgPerM3 * spacing * spacing * spacing;
    const float baseY = particleRadius;
    const int radialCells = static_cast<int>(std::floor(
        (requested.poolRadiusMeters - particleRadius) / spacing));
    const int layers = static_cast<int>(std::ceil(requested.poolDepthMeters / spacing));
    std::vector<Particle> water;
    water.reserve(static_cast<std::size_t>((2 * radialCells + 1) * (2 * radialCells + 1) * layers));
    const float poolLimit = requested.poolRadiusMeters - particleRadius;
    for (int y = 0; y < layers; ++y) {
        for (int z = -radialCells; z <= radialCells; ++z) {
            for (int x = -radialCells; x <= radialCells; ++x) {
                const float px = float(x) * spacing;
                const float pz = float(z) * spacing;
                if (px * px + pz * pz > poolLimit * poolLimit) continue;
                water.push_back({{px, baseY + float(y) * spacing, pz}, {0, 0, 0}, particleMass});
            }
        }
    }
    if (water.size() < 128 || !liquid_.AddParticles(water)) {
        error = "Could not seed the coupled water basin";
        Reset();
        return false;
    }

    const float volume = (4.0f / 3.0f) * kPi * requested.sphereRadiusMeters *
                         requested.sphereRadiusMeters * requested.sphereRadiusMeters;
    state_.sphereRadiusMeters = requested.sphereRadiusMeters;
    state_.sphereMassKg = volume * config_.liquid.restDensityKgPerM3 * requested.sphereDensityRatio;
    state_.spherePositionMeters = requested.sphereInitialPositionMeters;
    state_.sphereVelocityMetersPerSecond = requested.sphereInitialVelocityMetersPerSecond;
    state_.sphereFloorClearanceMeters = state_.spherePositionMeters[1] - state_.sphereRadiusMeters;
    initialWaterSurfaceYMeters_ = baseY + float(layers - 1) * spacing + particleRadius;
    state_.localWaterSurfaceYMeters = initialWaterSurfaceYMeters_;
    const float horizontalLimit = requested.poolRadiusMeters - requested.sphereRadiusMeters * 0.25f;
    if (state_.spherePositionMeters[1] < requested.sphereRadiusMeters ||
        state_.spherePositionMeters[1] > config_.liquid.bounds.maximum[1] - requested.sphereRadiusMeters ||
        std::hypot(state_.spherePositionMeters[0], state_.spherePositionMeters[2]) > horizontalLimit) {
        error = "Initial sphere pose is outside the coupled basin";
        Reset();
        return false;
    }

    configured_ = true;
    return true;
}

bool CoupledWaterSphere::Advance(double elapsedSeconds, std::string& error) {
    if (!configured_ || !std::isfinite(elapsedSeconds) || elapsedSeconds < 0.0 || elapsedSeconds > 0.25) {
        error = "Invalid coupled water-sphere elapsed time";
        return false;
    }
    const double total = accumulatorSeconds_ + elapsedSeconds;
    const double dt = FixedTimeStepSeconds();
    const unsigned steps = static_cast<unsigned>(std::floor((total + 1.0e-12) / dt));
    if (steps > 30) {
        error = "Coupled water-sphere catch-up exceeds 30 fixed steps";
        return false;
    }
    for (unsigned step = 0; step < steps; ++step) {
        if (!Step(error)) return false;
    }
    accumulatorSeconds_ = std::max(0.0, total - double(steps) * dt);
    return true;
}

bool CoupledWaterSphere::AdvanceFixedStep(std::string& error) {
    if (!configured_) {
        error = "Coupled water-sphere is not configured";
        return false;
    }
    return Step(error);
}

bool CoupledWaterSphere::ApplySphereImpulse(const Vec3& impulseNewtonSeconds) {
    if (!configured_ || !finite(impulseNewtonSeconds) ||
        lengthSquared(impulseNewtonSeconds) > state_.sphereMassKg * state_.sphereMassKg * 400.0f)
        return false;
    state_.sphereVelocityMetersPerSecond = add(state_.sphereVelocityMetersPerSecond,
        multiply(impulseNewtonSeconds, 1.0f / state_.sphereMassKg));
    return true;
}

bool CoupledWaterSphere::SampleWaterSurface(float x, float z, float& surfaceYMeters) const {
    constexpr std::size_t sectors = 12;
    std::array<float, sectors> sectorHeights;
    sectorHeights.fill(-std::numeric_limits<float>::infinity());
    const float innerRadius = state_.sphereRadiusMeters + 0.5f * config_.particleSpacingMeters;
    const float outerRadius = state_.sphereRadiusMeters * 2.5f + config_.particleSpacingMeters;
    const float innerSquared = innerRadius * innerRadius;
    const float outerSquared = outerRadius * outerRadius;
    for (const Particle& particle : liquid_.particles()) {
        const float dx = particle.position[0] - x;
        const float dz = particle.position[2] - z;
        const float distanceSquared = dx * dx + dz * dz;
        if (distanceSquared < innerSquared || distanceSquared > outerSquared) continue;
        const float height = particle.position[1];
        // Water can settle well below its seeded free surface after the sphere
        // displaces and splashes it. Keep the upper bound to reject detached
        // spray, but never reject a valid lower column by its initial height.
        if (height > initialWaterSurfaceYMeters_ + 0.20f) continue;
        const std::size_t sector = water_surface_sector(dx, dz);
        sectorHeights[sector] = std::max(sectorHeights[sector], height);
    }
    std::vector<float> validSectors;
    for (const float height : sectorHeights)
        if (std::isfinite(height)) validSectors.push_back(height + config_.liquid.particleRadiusMeters);
    if (validSectors.size() < 4) return false;
    std::sort(validSectors.begin(), validSectors.end());
    const float sampled = validSectors[validSectors.size() / 2];
    surfaceYMeters = std::clamp(sampled, config_.liquid.particleRadiusMeters,
                                initialWaterSurfaceYMeters_ + 0.20f);
    return true;
}

Vec3 CoupledWaterSphere::ApplyWaterReactionImpulse(const Vec3& bodyImpulseNewtonSeconds) {
    const auto& particles = liquid_.particles();
    Vec3 appliedWaterImpulse{0.0f, 0.0f, 0.0f};
    if (particles.empty() || lengthSquared(bodyImpulseNewtonSeconds) <= 1.0e-16f)
        return appliedWaterImpulse;

    std::vector<std::pair<std::uint32_t, std::size_t>> nearby;
    const float reach = state_.sphereRadiusMeters + 2.5f * config_.particleSpacingMeters;
    const float reachSquared = reach * reach;
    const std::uint32_t reachKey = coupling_distance_key(reachSquared);
    for (std::size_t index = 0; index < particles.size(); ++index) {
        const Vec3 offset = subtract(particles[index].position, state_.spherePositionMeters);
        const float distanceSquared = lengthSquared(offset);
        const std::uint32_t distanceKey = coupling_distance_key(distanceSquared);
        if (distanceKey > reachKey || particles[index].position[1] > state_.localWaterSurfaceYMeters +
                                                                      config_.liquid.particleRadiusMeters) continue;
        nearby.emplace_back(distanceKey, index);
    }
    if (nearby.empty()) return appliedWaterImpulse;
    const std::size_t maxParticipants = 64;
    const std::size_t participantCount = std::min(maxParticipants, nearby.size());
    std::partial_sort(nearby.begin(), nearby.begin() + participantCount, nearby.end());
    nearby.resize(participantCount);
    float weightSum = 0.0f;
    std::vector<float> weights;
    weights.reserve(nearby.size());
    for (const auto& [distanceKey, index] : nearby) {
        const float distanceSquared = float(distanceKey) * (1.0f / 1048576.0f);
        const float weight = particles[index].massKg * std::max(0.02f, 1.0f -
            std::sqrt(distanceSquared) / reach);
        weights.push_back(weight);
        weightSum += weight;
    }
    if (weightSum <= 1.0e-8f) return appliedWaterImpulse;
    for (std::size_t i = 0; i < nearby.size(); ++i) {
        const Vec3 particleImpulse = multiply(bodyImpulseNewtonSeconds, -weights[i] / weightSum);
        const std::size_t particleIndex = nearby[i].second;
        Particle updated = particles[particleIndex];
        Vec3 deltaVelocity = multiply(particleImpulse, 1.0f / updated.massKg);
        for (float& component : deltaVelocity)
            component = quantize_coupling_delta_velocity(component);
        updated.velocity = add(updated.velocity, deltaVelocity);
        if (liquid_.SetParticleState(particleIndex, updated))
            appliedWaterImpulse = add(appliedWaterImpulse, multiply(deltaVelocity, updated.massKg));
    }
    return appliedWaterImpulse;
}

bool CoupledWaterSphere::Step(std::string& error) {
    constexpr float dt = static_cast<float>(FixedTimeStepSeconds());
    const Vec3 oldPosition = state_.spherePositionMeters;
    Vec3 velocity = add(state_.sphereVelocityMetersPerSecond,
                        {0.0f, config_.liquid.gravityMetersPerSecond2[1] * dt, 0.0f});
    Vec3 position = add(oldPosition, multiply(velocity, dt));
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
    const float floorCenter = state_.sphereRadiusMeters;
    if (position[1] < floorCenter) {
        position[1] = floorCenter;
        if (velocity[1] < 0.0f) velocity[1] *= -0.08f;
    }

    const Vec3 obstacleVelocity = multiply(add(state_.sphereVelocityMetersPerSecond, velocity), 0.5f);
    const SphereObstacle sphere{position, state_.sphereRadiusMeters, obstacleVelocity, true};
    if (!liquid_.SetObstacles({sphere}) || !liquid_.Step(dt)) {
        error = "Coupled liquid obstacle or native fixed step failed";
        return false;
    }
    Vec3 contactImpulse{0.0f, 0.0f, 0.0f};
    const auto& contacts = liquid_.lastObstacleImpulsesNewtonSeconds();
    if (!contacts.empty()) contactImpulse = contacts.front();

    float waterSurface = state_.localWaterSurfaceYMeters;
    const bool hasLocalFreeSurface = SampleWaterSurface(position[0], position[2], waterSurface);
    const float waterDensity = config_.liquid.restDensityKgPerM3;
    const BuoyancyResult displaced = hasLocalFreeSurface
        ? ComputeSphereBuoyancy(position, state_.sphereRadiusMeters, waterSurface,
            waterDensity, state_.sphereMassKg, config_.liquid.gravityMetersPerSecond2, dt)
        : BuoyancyResult{};

    Vec3 waterVelocity{0.0f, 0.0f, 0.0f};
    float velocityWeight = 0.0f;
    const float velocityReach = state_.sphereRadiusMeters + 2.0f * config_.particleSpacingMeters;
    const float velocityReachSquared = velocityReach * velocityReach;
    for (const Particle& particle : liquid_.particles()) {
        const float distanceSquared = lengthSquared(subtract(particle.position, position));
        if (distanceSquared > velocityReachSquared) continue;
        const float weight = particle.massKg * std::exp(-distanceSquared / (0.5f * velocityReachSquared));
        waterVelocity = add(waterVelocity, multiply(particle.velocity, weight));
        velocityWeight += weight;
    }
    if (velocityWeight > 1.0e-8f) waterVelocity = multiply(waterVelocity, 1.0f / velocityWeight);

    const float submergedDrag = hasLocalFreeSurface
        ? one_minus_exp_neg(config_.sphereDragPerSecond * dt * displaced.submergedFraction) : 0.0f;
    const Vec3 dragImpulse = multiply(subtract(waterVelocity, velocity), state_.sphereMassKg * submergedDrag);
    const Vec3 hydroImpulse{0.0f, displaced.upwardImpulseNewtonSeconds, 0.0f};
    Vec3 desiredFluidCouplingImpulse = add(hydroImpulse, dragImpulse);
    for (float& component : desiredFluidCouplingImpulse)
        component = quantize_coupling_impulse(component);
    const Vec3 appliedWaterImpulse = ApplyWaterReactionImpulse(desiredFluidCouplingImpulse);
    const Vec3 appliedBodyCouplingImpulse = multiply(appliedWaterImpulse, -1.0f);
    Vec3 totalBodyImpulse = add(contactImpulse, appliedBodyCouplingImpulse);
    state_.spherePositionMeters = position;
    state_.sphereVelocityMetersPerSecond = add(velocity,
        multiply(totalBodyImpulse, 1.0f / state_.sphereMassKg));
    // Snap the final body velocity to the same 2^-18 m/s grid as water delta-V.
    // The maximum speed change is half a grid cell (1.91 micrometres/second).
    for (float& component : state_.sphereVelocityMetersPerSecond)
        component = quantize_coupling_delta_velocity(component);
    totalBodyImpulse = multiply(subtract(state_.sphereVelocityMetersPerSecond, velocity),
                                state_.sphereMassKg);
    state_.sphereFloorClearanceMeters = position[1] - state_.sphereRadiusMeters;
    if (hasLocalFreeSurface) state_.localWaterSurfaceYMeters = waterSurface;
    state_.submergedFraction = displaced.submergedFraction;
    state_.sphereHydrodynamicForceNewtons = multiply(totalBodyImpulse, 1.0f / dt);
    state_.waterReactionImpulseNewtonSeconds = add(multiply(contactImpulse, -1.0f), appliedWaterImpulse);
    ++state_.stepIndex;
    state_.seconds = double(state_.stepIndex) * FixedTimeStepSeconds();
    if (!finite(state_.spherePositionMeters) || !finite(state_.sphereVelocityMetersPerSecond) ||
        !finite(state_.sphereHydrodynamicForceNewtons)) {
        error = "Non-finite coupled water-sphere state";
        return false;
    }
    return true;
}

void CoupledWaterSphere::Reset() {
    liquid_.Reset();
    config_ = {};
    state_ = {};
    initialWaterSurfaceYMeters_ = 0.0f;
    accumulatorSeconds_ = 0.0;
    configured_ = false;
}

} // namespace prism::fluid

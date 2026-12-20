#pragma once

#include "../Common/PrismNamespace.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prism::fluid {

using Vec3 = std::array<float, 3>;

struct Particle {
    Vec3 position{}; // metres, Y-up
    Vec3 velocity{}; // metres per second
    float massKg{1.0f};
};

struct Bounds {
    Vec3 minimum{-1.0f, 0.0f, -1.0f};
    Vec3 maximum{1.0f, 2.0f, 1.0f};
};

struct SphereObstacle {
    Vec3 center{};
    float radiusMeters{0.25f};
    Vec3 velocityMetersPerSecond{};
    bool dynamic{false};
};

struct LiquidConfig {
    Bounds bounds{};
    float restDensityKgPerM3{1000.0f};
    float smoothingRadiusMeters{0.2f};
    float particleRadiusMeters{0.05f};
    float maximumStepSeconds{1.0f / 60.0f};
    std::uint32_t solverIterations{5};
    Vec3 gravityMetersPerSecond2{0.0f, -9.81f, 0.0f};
    float collisionDamping{0.05f};
};

struct BuoyancyResult {
    float submergedFraction{0.0f};
    float upwardForceNewtons{0.0f};
    float upwardImpulseNewtonSeconds{0.0f};
};

enum class LiquidError {
    none,
    invalid_configuration,
    invalid_obstacle,
    invalid_particle,
    unstable_step,
    constraint_failure,
    non_finite_state
};

// CPU position-based fluids reference implementation. Coordinates are SI metres
// in a right-handed Y-up world. Step is deterministic for identical input/order.
class LiquidSolver {
public:
    bool Configure(const LiquidConfig& config);
    bool SetObstacles(const std::vector<SphereObstacle>& obstacles);
    bool AddParticles(const std::vector<Particle>& particles);
    bool SetParticleState(std::size_t particleIndex, const Particle& particle);
    bool ApplyParticleImpulse(std::size_t particleIndex, const Vec3& impulseNewtonSeconds);
    bool Step(float deltaSeconds);
    void Reset();

    const std::vector<Particle>& particles() const { return particles_; }
    float total_mass_kg() const;
    float last_max_density_error() const { return lastMaxDensityError_; }
    const LiquidConfig& config() const { return config_; }
    LiquidError error() const { return error_; }
    const std::vector<Vec3>& lastObstacleImpulsesNewtonSeconds() const {
        return lastObstacleImpulsesNewtonSeconds_;
    }

private:
    LiquidConfig config_{};
    std::vector<Particle> particles_;
    std::vector<SphereObstacle> obstacles_;
    float lastMaxDensityError_{0.0f};
    std::vector<Vec3> lastObstacleImpulsesNewtonSeconds_;
    LiquidError error_{LiquidError::none};
};

// Archimedes force for a sphere crossing a horizontal free surface. The caller
// applies the returned impulse during its fixed physics step, once per body.
BuoyancyResult ComputeSphereBuoyancy(const Vec3& centerMeters,
                                     float sphereRadiusMeters,
                                     float freeSurfaceYMeters,
                                     float fluidDensityKgPerM3,
                                     float bodyMassKg,
                                     const Vec3& gravityMetersPerSecond2,
                                     float deltaSeconds);

// Equilibrium center height for a sphere with the requested displaced-volume
// ratio. Returns false for non-physical inputs and leaves centerY unchanged.
bool SphereFloatingCenterY(float sphereRadiusMeters,
                          float displacedVolumeFraction,
                          float freeSurfaceYMeters,
                          float& centerY);

} // namespace prism::fluid

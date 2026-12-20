#pragma once

#include "../Common/PrismNamespace.h"
#include <array>
#include <cstddef>
#include <vector>

namespace prism::fluid {

// CPU reference solver for a Lagrangian smoke representation. Positions are
// world-space metres, velocities are metres per second, and +Y is up.
using Vec3 = std::array<float, 3>;

struct GasBounds {
    Vec3 minimum{};
    Vec3 maximum{};
};

struct GasObstacle {
    GasBounds bounds{};
};

struct GasParticle {
    Vec3 position{};
    Vec3 velocity{};
    float mass_kg{0.0f};
    float radius_m{0.0f};
    float temperature_kelvin{293.15f};
};

struct GasConfig {
    GasBounds container{};
    Vec3 gravity_mps2{0.0f, -9.81f, 0.0f};
    float fixed_time_step_seconds{1.0f / 60.0f};
    float particle_radius_m{0.08f};
    float maximum_displacement_fraction{0.5f};
    float buoyancy_mps2_per_kelvin{0.12f};
    float ambient_temperature_kelvin{293.15f};
    float linear_drag_per_second{0.25f};
    float restitution{0.15f};
};

enum class GasError {
    none,
    invalid_configuration,
    invalid_obstacle,
    invalid_particle,
    particle_capacity_exceeded,
    unstable_time_step,
    non_finite_state,
    constraint_failure
};

// This reference path deliberately uses a fixed-step, deterministic particle
// advection model. It preserves particle mass and exposes a normalized compact
// kernel density estimate for volume-rendering consumers.
class GasSolver {
public:
    bool initialize(const GasConfig& config);
    bool set_obstacles(const std::vector<GasObstacle>& obstacles);
    bool add_particle(const GasParticle& particle);
    bool step(float time_step_seconds);
    void reset();

    const std::vector<GasParticle>& particles() const noexcept { return particles_; }
    const std::vector<GasObstacle>& obstacles() const noexcept { return obstacles_; }
    const GasConfig& config() const noexcept { return config_; }
    bool is_initialized() const noexcept { return initialized_; }
    GasError error() const noexcept { return error_; }
    float total_mass_kg() const noexcept;
    float sample_density_kg_m3(Vec3 world_position) const noexcept;

private:
    bool valid_particle_position(const GasParticle& particle) const noexcept;
    bool particle_overlaps_obstacle(const GasParticle& particle,
                                    const GasObstacle& obstacle) const noexcept;

    GasConfig config_{};
    std::vector<GasParticle> particles_;
    std::vector<GasObstacle> obstacles_;
    bool initialized_{false};
    GasError error_{GasError::none};
};

} // namespace prism::fluid

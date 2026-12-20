#include "GasSolver.h"
#include "JobSystem/JobSystem.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace prism::fluid {
namespace {

bool finite(float value) noexcept { return std::isfinite(value); }

bool finite(Vec3 value) noexcept {
    return finite(value[0]) && finite(value[1]) && finite(value[2]);
}

bool valid_bounds(const GasBounds& bounds) noexcept {
    if (!(finite(bounds.minimum) && finite(bounds.maximum) &&
          bounds.minimum[0] < bounds.maximum[0] &&
          bounds.minimum[1] < bounds.maximum[1] &&
          bounds.minimum[2] < bounds.maximum[2])) return false;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const float span = bounds.maximum[axis] - bounds.minimum[axis];
        if (!finite(span) || span > 1.0e6f || std::abs(bounds.minimum[axis]) > 1.0e6f ||
            std::abs(bounds.maximum[axis]) > 1.0e6f) return false;
    }
    return true;
}

float squared_distance(Vec3 a, Vec3 b) noexcept {
    const float x = a[0] - b[0];
    const float y = a[1] - b[1];
    const float z = a[2] - b[2];
    return x * x + y * y + z * z;
}

template <typename Function>
void parallel_for(std::size_t count, Function&& function) {
    if (count >= 64 && count <= std::numeric_limits<std::uint32_t>::max() &&
        jobsystem::JobSystem::Get() && jobsystem::JobSystem::IsRunning()) {
        const auto job = jobsystem::JobSystem::ParallelFor(
            static_cast<std::uint32_t>(count), std::forward<Function>(function));
        jobsystem::JobSystem::Wait(job);
        return;
    }
    for (std::size_t index = 0; index < count; ++index) function(index);
}

bool inside_container(Vec3 position, float radius, const GasConfig& config,
                      float tolerance = 1.0e-5f) noexcept {
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (position[axis] < config.container.minimum[axis] + radius - tolerance ||
            position[axis] > config.container.maximum[axis] - radius + tolerance) return false;
    }
    return finite(position);
}

bool project_outside_box(Vec3& position, float radius, const GasObstacle& obstacle,
                         const GasConfig& config) noexcept {
    Vec3 closest{};
    for (std::size_t axis = 0; axis < 3; ++axis)
        closest[axis] = std::clamp(position[axis], obstacle.bounds.minimum[axis], obstacle.bounds.maximum[axis]);
    Vec3 offset{position[0] - closest[0], position[1] - closest[1], position[2] - closest[2]};
    const float distance_squared = squared_distance(position, closest);
    if (!finite(distance_squared)) return false;
    if (distance_squared >= radius * radius) return true;
    const float distance = std::sqrt(distance_squared);
    if (distance > 1.0e-7f) {
        const float scale = radius / distance;
        for (std::size_t axis = 0; axis < 3; ++axis) position[axis] = closest[axis] + offset[axis] * scale;
        return finite(position);
    }

    // The center is inside the box. Select the shortest exit that remains
    // inside the container; subsequent passes account for adjacent boxes.
    Vec3 best = position;
    float best_distance = std::numeric_limits<float>::max();
    bool found = false;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (int side : {-1, 1}) {
            Vec3 candidate = position;
            const float face = side < 0 ? obstacle.bounds.minimum[axis] : obstacle.bounds.maximum[axis];
            candidate[axis] = face + float(side) * radius;
            if (!inside_container(candidate, radius, config)) continue;
            const float delta_squared = squared_distance(candidate, position);
            if (delta_squared < best_distance) { best = candidate; best_distance = delta_squared; found = true; }
        }
    }
    if (!found) return false;
    position = best;
    return true;
}

bool constraints_satisfied(Vec3 position, float radius, const GasConfig& config,
                           const std::vector<GasObstacle>& obstacles) noexcept {
    if (!inside_container(position, radius, config)) return false;
    for (const GasObstacle& obstacle : obstacles) {
        const float d2 = squared_distance(position, {
                std::clamp(position[0], obstacle.bounds.minimum[0], obstacle.bounds.maximum[0]),
                std::clamp(position[1], obstacle.bounds.minimum[1], obstacle.bounds.maximum[1]),
                std::clamp(position[2], obstacle.bounds.minimum[2], obstacle.bounds.maximum[2])});
        const float allowed = std::max(0.0f, radius - 1.0e-5f);
        if (!finite(d2) || d2 < allowed * allowed) return false;
    }
    return true;
}

bool project_constraints(Vec3& position, float radius, const GasConfig& config,
                         const std::vector<GasObstacle>& obstacles) noexcept {
    constexpr int kIterations = 64;
    for (int iteration = 0; iteration < kIterations; ++iteration) {
        const Vec3 before = position;
        for (std::size_t axis = 0; axis < 3; ++axis)
            position[axis] = std::clamp(position[axis], config.container.minimum[axis] + radius,
                                         config.container.maximum[axis] - radius);
        for (const GasObstacle& obstacle : obstacles)
            if (!project_outside_box(position, radius, obstacle, config)) return false;
        if (!finite(position)) return false;
        if (constraints_satisfied(position, radius, config, obstacles)) return true;
        if (squared_distance(position, before) <= 1.0e-14f) break;
    }
    return constraints_satisfied(position, radius, config, obstacles);
}

Vec3 obstacle_normal(Vec3 position, const GasObstacle& obstacle) noexcept {
    Vec3 closest{};
    bool inside = true;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        closest[axis] = std::clamp(position[axis], obstacle.bounds.minimum[axis], obstacle.bounds.maximum[axis]);
        inside &= position[axis] >= obstacle.bounds.minimum[axis] && position[axis] <= obstacle.bounds.maximum[axis];
    }
    if (!inside) {
        Vec3 n{position[0] - closest[0], position[1] - closest[1], position[2] - closest[2]};
        const float length = std::sqrt(squared_distance(position, closest));
        if (length > 1.0e-7f) for (float& component : n) component /= length;
        return n;
    }
    std::size_t axis = 0;
    float nearest = std::numeric_limits<float>::max();
    float sign = 1.0f;
    for (std::size_t i = 0; i < 3; ++i) {
        const float low = position[i] - obstacle.bounds.minimum[i];
        const float high = obstacle.bounds.maximum[i] - position[i];
        if (low < nearest) { nearest = low; axis = i; sign = -1.0f; }
        if (high < nearest) { nearest = high; axis = i; sign = 1.0f; }
    }
    Vec3 normal{0.0f, 0.0f, 0.0f};
    normal[axis] = sign;
    return normal;
}

} // namespace

bool GasSolver::initialize(const GasConfig& config) {
    if (!valid_bounds(config.container) || !finite(config.gravity_mps2) ||
        !finite(config.fixed_time_step_seconds) || config.fixed_time_step_seconds <= 0.0f ||
        config.fixed_time_step_seconds > 0.1f ||
        !finite(config.particle_radius_m) || config.particle_radius_m < 1.0e-5f ||
        config.particle_radius_m > 1000.0f ||
        !finite(config.maximum_displacement_fraction) ||
        config.maximum_displacement_fraction <= 0.0f || config.maximum_displacement_fraction > 1.0f ||
        !finite(config.buoyancy_mps2_per_kelvin) || config.buoyancy_mps2_per_kelvin < 0.0f ||
        config.buoyancy_mps2_per_kelvin > 100.0f ||
        !finite(config.ambient_temperature_kelvin) || config.ambient_temperature_kelvin <= 0.0f ||
        config.ambient_temperature_kelvin > 1.0e5f ||
        !finite(config.linear_drag_per_second) || config.linear_drag_per_second < 0.0f ||
        config.linear_drag_per_second > 1.0e4f ||
        !finite(config.restitution) || config.restitution < 0.0f || config.restitution > 1.0f) {
        error_ = GasError::invalid_configuration;
        return false;
    }

    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (config.container.maximum[axis] - config.container.minimum[axis] <=
                2.0f * config.particle_radius_m || std::abs(config.gravity_mps2[axis]) > 1000.0f) {
            error_ = GasError::invalid_configuration;
            return false;
        }
    }

    config_ = config;
    particles_.clear();
    obstacles_.clear();
    initialized_ = true;
    error_ = GasError::none;
    return true;
}

bool GasSolver::set_obstacles(const std::vector<GasObstacle>& obstacles) {
    if (!initialized_) {
        error_ = GasError::invalid_configuration;
        return false;
    }

    for (const GasObstacle& obstacle : obstacles) {
        if (!valid_bounds(obstacle.bounds)) {
            error_ = GasError::invalid_obstacle;
            return false;
        }
        for (std::size_t axis = 0; axis < 3; ++axis) {
            if (obstacle.bounds.minimum[axis] < config_.container.minimum[axis] ||
                obstacle.bounds.maximum[axis] > config_.container.maximum[axis]) {
                error_ = GasError::invalid_obstacle;
                return false;
            }
        }
        for (const GasParticle& particle : particles_) {
            if (particle_overlaps_obstacle(particle, obstacle)) {
                error_ = GasError::invalid_obstacle;
                return false;
            }
        }
    }

    obstacles_ = obstacles;
    error_ = GasError::none;
    return true;
}

bool GasSolver::add_particle(const GasParticle& particle) {
    if (!initialized_ || !finite(particle.position) || !finite(particle.velocity) ||
        !finite(particle.mass_kg) || particle.mass_kg < 1.0e-9f ||
        particle.mass_kg > 1.0e6f ||
        !finite(particle.radius_m) || particle.radius_m < 1.0e-5f || particle.radius_m > 1000.0f ||
        !finite(particle.temperature_kelvin) || particle.temperature_kelvin <= 0.0f ||
        particle.temperature_kelvin > 1.0e5f) {
        error_ = GasError::invalid_particle;
        return false;
    }
    if (particles_.size() >= 1'000'000) {
        error_ = GasError::particle_capacity_exceeded;
        return false;
    }
    if (!valid_particle_position(particle)) {
        error_ = GasError::invalid_particle;
        return false;
    }
    for (const GasObstacle& obstacle : obstacles_) {
        if (particle_overlaps_obstacle(particle, obstacle)) {
            error_ = GasError::invalid_particle;
            return false;
        }
    }

    particles_.push_back(particle);
    error_ = GasError::none;
    return true;
}

bool GasSolver::step(float time_step_seconds) {
    if (!initialized_ || !finite(time_step_seconds) || time_step_seconds <= 0.0f ||
        std::abs(time_step_seconds - config_.fixed_time_step_seconds) >
            std::max(1.0e-7f, config_.fixed_time_step_seconds * 1.0e-5f)) {
        error_ = GasError::unstable_time_step;
        return false;
    }

    const float dt = config_.fixed_time_step_seconds;
    for (const GasParticle& particle : particles_) {
        if (!finite(particle.position) || !finite(particle.velocity) ||
            !finite(particle.mass_kg) || !finite(particle.radius_m) ||
            !finite(particle.temperature_kelvin) || !valid_particle_position(particle)) {
            error_ = GasError::non_finite_state;
            return false;
        }
        const float buoyancy = config_.buoyancy_mps2_per_kelvin *
                               (particle.temperature_kelvin - config_.ambient_temperature_kelvin);
        const Vec3 acceleration{config_.gravity_mps2[0], config_.gravity_mps2[1] + buoyancy,
                                config_.gravity_mps2[2]};
        const float speed = std::sqrt(squared_distance(particle.velocity, Vec3{0.0f, 0.0f, 0.0f}));
        const float acceleration_magnitude =
            std::sqrt(squared_distance(acceleration, Vec3{0.0f, 0.0f, 0.0f}));
        const float travel_bound = (speed + acceleration_magnitude * dt) * dt;
        if (!finite(travel_bound) || travel_bound >
            particle.radius_m * config_.maximum_displacement_fraction) {
            error_ = GasError::unstable_time_step;
            return false;
        }
    }

    // Every worker computes one private output particle from the immutable
    // accepted frame. No state is committed until all constraints validate.
    std::vector<GasParticle> next = particles_;
    std::vector<std::uint8_t> failures(particles_.size(), 0);
    parallel_for(particles_.size(), [&](std::size_t index) {
        GasParticle& particle = next[index];
        const float buoyancy = config_.buoyancy_mps2_per_kelvin *
                               (particle.temperature_kelvin - config_.ambient_temperature_kelvin);
        particle.velocity[0] += config_.gravity_mps2[0] * dt;
        particle.velocity[1] += (config_.gravity_mps2[1] + buoyancy) * dt;
        particle.velocity[2] += config_.gravity_mps2[2] * dt;

        const float damping = std::exp(-config_.linear_drag_per_second * dt);
        for (float& component : particle.velocity) component *= damping;
        for (std::size_t axis = 0; axis < 3; ++axis)
            particle.position[axis] += particle.velocity[axis] * dt;

        if (!finite(particle.position) || !finite(particle.velocity) ||
            !project_constraints(particle.position, particle.radius_m, config_, obstacles_)) {
            failures[index] = 1;
            return;
        }

        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float minimum = config_.container.minimum[axis] + particle.radius_m;
            const float maximum = config_.container.maximum[axis] - particle.radius_m;
            if (particle.position[axis] <= minimum + 1.0e-5f && particle.velocity[axis] < 0.0f)
                particle.velocity[axis] = -particle.velocity[axis] * config_.restitution;
            else if (particle.position[axis] >= maximum - 1.0e-5f && particle.velocity[axis] > 0.0f)
                particle.velocity[axis] = -particle.velocity[axis] * config_.restitution;
        }

        for (const GasObstacle& obstacle : obstacles_) {
            Vec3 closest{};
            for (std::size_t axis = 0; axis < 3; ++axis)
                closest[axis] = std::clamp(particle.position[axis], obstacle.bounds.minimum[axis],
                                            obstacle.bounds.maximum[axis]);
            const float distance = std::sqrt(squared_distance(particle.position, closest));
            if (std::abs(distance - particle.radius_m) <= 1.0e-4f) {
                const Vec3 normal = obstacle_normal(particle.position, obstacle);
                const float normal_velocity = particle.velocity[0] * normal[0] +
                    particle.velocity[1] * normal[1] + particle.velocity[2] * normal[2];
                if (normal_velocity < 0.0f) {
                    for (std::size_t axis = 0; axis < 3; ++axis)
                        particle.velocity[axis] -= normal[axis] * (1.0f + config_.restitution) * normal_velocity;
                }
            }
        }
        if (!finite(particle.position) || !finite(particle.velocity) ||
            !constraints_satisfied(particle.position, particle.radius_m, config_, obstacles_))
            failures[index] = 1;
    });

    for (const std::uint8_t failed : failures) {
        if (failed) {
            error_ = GasError::constraint_failure;
            return false;
        }
    }
    particles_.swap(next);

    error_ = GasError::none;
    return true;
}

void GasSolver::reset() {
    particles_.clear();
    obstacles_.clear();
    config_ = {};
    initialized_ = false;
    error_ = GasError::none;
}

float GasSolver::total_mass_kg() const noexcept {
    double total = 0.0;
    for (const GasParticle& particle : particles_) total += particle.mass_kg;
    return static_cast<float>(total);
}

float GasSolver::sample_density_kg_m3(Vec3 world_position) const noexcept {
    if (!finite(world_position)) return 0.0f;
    double density = 0.0;
    for (const GasParticle& particle : particles_) {
        const float radius = particle.radius_m;
        const float distance_squared = squared_distance(world_position, particle.position);
        const float radius_squared = radius * radius;
        if (distance_squared >= radius_squared) continue;
        const double remaining = 1.0 - static_cast<double>(distance_squared / radius_squared);
        const double normalization = 315.0 / (64.0 * 3.14159265358979323846 *
                                               std::pow(static_cast<double>(radius), 3.0));
        density += particle.mass_kg * normalization * remaining * remaining * remaining;
    }
    if (density > std::numeric_limits<float>::max()) return std::numeric_limits<float>::max();
    return static_cast<float>(density);
}

bool GasSolver::valid_particle_position(const GasParticle& particle) const noexcept {
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (particle.position[axis] - particle.radius_m < config_.container.minimum[axis] ||
            particle.position[axis] + particle.radius_m > config_.container.maximum[axis])
            return false;
    }
    return true;
}

bool GasSolver::particle_overlaps_obstacle(const GasParticle& particle,
                                            const GasObstacle& obstacle) const noexcept {
    float distance_squared = 0.0f;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const float closest = std::clamp(particle.position[axis], obstacle.bounds.minimum[axis],
                                        obstacle.bounds.maximum[axis]);
        const float delta = particle.position[axis] - closest;
        distance_squared += delta * delta;
    }
    return distance_squared < particle.radius_m * particle.radius_m;
}

} // namespace prism::fluid

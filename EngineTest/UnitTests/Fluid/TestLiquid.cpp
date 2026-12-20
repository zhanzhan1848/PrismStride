#include "../../../Engine/Fluid/LiquidSolver.h"
#include "Engine/JobSystem/JobSystem.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace prism::fluid;

namespace {

bool close(float a, float b, float tolerance) { return std::abs(a - b) <= tolerance; }

std::vector<Particle> make_block() {
    std::vector<Particle> particles;
    constexpr float spacing = 0.08f;
    constexpr float particleMass = 1000.0f * spacing * spacing * spacing;
    for (int y = 0; y < 3; ++y) {
        for (int z = 0; z < 3; ++z) {
            for (int x = 0; x < 3; ++x) {
                particles.push_back({{-0.12f + x * spacing, 0.55f + y * spacing,
                                      -0.12f + z * spacing}, {0.0f, 0.0f, 0.0f}, particleMass});
            }
        }
    }
    return particles;
}

bool configure(LiquidSolver& solver) {
    LiquidConfig config;
    config.bounds = {{-0.5f, 0.0f, -0.5f}, {0.5f, 1.0f, 0.5f}};
    config.smoothingRadiusMeters = 0.16f;
    config.particleRadiusMeters = 0.025f;
    config.maximumStepSeconds = 1.0f / 120.0f;
    config.solverIterations = 5;
    return solver.Configure(config);
}

bool same_particles(const std::vector<Particle>& a, const std::vector<Particle>& b,
                    float tolerance = 0.0f) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!close(a[i].massKg, b[i].massKg, tolerance)) return false;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            if (!close(a[i].position[axis], b[i].position[axis], tolerance) ||
                !close(a[i].velocity[axis], b[i].velocity[axis], tolerance)) return false;
        }
    }
    return true;
}

bool test_ten_seconds_conservation_and_replay() {
    LiquidSolver first;
    LiquidSolver replay;
    if (!configure(first) || !configure(replay)) return false;
    const auto initial = make_block();
    if (!first.AddParticles(initial) || !replay.AddParticles(initial)) return false;
    const float initialMass = first.total_mass_kg();
    const float dt = 1.0f / 120.0f;
    bool moved = false;
    for (int frame = 0; frame < 1200; ++frame) {
        if (frame == 400) {
            const SphereObstacle obstacle{{0.0f, 0.35f, 0.0f}, 0.13f};
            if (!first.SetObstacles({obstacle}) || !replay.SetObstacles({obstacle})) return false;
        }
        if (frame == 600) {
            const SphereObstacle movedObstacle{{0.12f, 0.35f, 0.0f}, 0.13f};
            if (!first.SetObstacles({movedObstacle}) || !replay.SetObstacles({movedObstacle})) return false;
            moved = true;
        }
        if (!first.Step(dt) || !replay.Step(dt)) return false;
        if (!close(first.total_mass_kg(), initialMass, 1.0e-5f)) return false;
        for (const Particle& particle : first.particles()) {
            if (!std::isfinite(particle.position[1]) || particle.position[1] < 0.0249f ||
                particle.position[1] > 0.9751f) return false;
        }
    }
    if (!moved || !same_particles(first.particles(), replay.particles())) return false;
    bool changed = false;
    for (std::size_t i = 0; i < initial.size(); ++i)
        changed = changed || first.particles()[i].position[1] < initial[i].position[1] - 0.01f;
    return changed;
}

bool test_invalid_step_preserves_state() {
    LiquidSolver solver;
    if (!configure(solver) || !solver.AddParticles(make_block())) return false;
    const auto before = solver.particles();
    if (solver.Step(0.1f)) return false;
    if (solver.Step(std::numeric_limits<float>::quiet_NaN())) return false;
    return same_particles(before, solver.particles());
}

bool test_uniform_block_stays_compact_in_free_fall_and_contacts_floor() {
    LiquidConfig config;
    config.bounds = {{-2.0f, 0.0f, -2.0f}, {2.0f, 4.0f, 2.0f}};
    config.smoothingRadiusMeters = 0.16f;
    config.particleRadiusMeters = 0.025f;
    config.maximumStepSeconds = 1.0f / 120.0f;
    config.solverIterations = 5;
    constexpr float spacing = 0.08f;
    constexpr float mass = 1000.0f * spacing * spacing * spacing;
    std::vector<Particle> seed;
    seed.reserve(7 * 7 * 7);
    for (int y = 0; y < 7; ++y)
        for (int z = 0; z < 7; ++z)
            for (int x = 0; x < 7; ++x)
                seed.push_back({{-0.24f + x * spacing, 1.2f + y * spacing,
                                 -0.24f + z * spacing}, {0.0f, 0.0f, 0.0f}, mass});

    LiquidSolver solver;
    if (!solver.Configure(config) || !solver.AddParticles(seed)) return false;
    auto span = [](const std::vector<Particle>& particles, std::size_t axis) {
        float minimum = std::numeric_limits<float>::max();
        float maximum = std::numeric_limits<float>::lowest();
        for (const Particle& particle : particles) {
            minimum = std::min(minimum, particle.position[axis]);
            maximum = std::max(maximum, particle.position[axis]);
        }
        return maximum - minimum;
    };
    const float initialSpan = 6.0f * spacing;
    bool floorContact = false;
    for (int frame = 1; frame <= 60; ++frame) {
        if (!solver.Step(config.maximumStepSeconds)) return false;
        if (frame == 48) {
            // At 0.4 s the bottom of this block is still ~0.4 m above the floor.
            // A regular-grid pressure imbalance must not turn it into a point cloud.
            for (std::size_t axis : {std::size_t(0), std::size_t(1), std::size_t(2)})
                if (span(solver.particles(), axis) > initialSpan * 1.05f) return false;
        }
        if (frame == 60) {
            for (const Particle& particle : solver.particles()) {
                if (particle.position[1] <= config.particleRadiusMeters + 1.0e-5f)
                    floorContact = true;
                if (!std::isfinite(particle.position[0]) || !std::isfinite(particle.position[1]) ||
                    !std::isfinite(particle.position[2]) ||
                    particle.position[1] < config.particleRadiusMeters - 1.0e-5f ||
                    particle.position[1] > config.bounds.maximum[1] - config.particleRadiusMeters + 1.0e-5f)
                    return false;
            }
            // The impact may spread the block, but projection keeps it inside
            // the tank and preserves actual floor contact.
            if (!floorContact || span(solver.particles(), 0) > 2.5f ||
                span(solver.particles(), 2) > 2.5f) return false;
        }
    }
    return true;
}

bool test_sphere_float_equilibrium_and_impulse() {
    constexpr float radius = 0.25f;
    constexpr float fluidDensity = 1000.0f;
    constexpr float bodyMass = 1000.0f * 0.4f * (4.0f / 3.0f) * 3.14159265358979323846f *
                               radius * radius * radius;
    float centerY = -1.0f;
    if (!SphereFloatingCenterY(radius, bodyMass / (fluidDensity *
            ((4.0f / 3.0f) * 3.14159265358979323846f * radius * radius * radius)), 1.0f, centerY))
        return false;
    const BuoyancyResult buoyancy = ComputeSphereBuoyancy(
        {0.0f, centerY, 0.0f}, radius, 1.0f, fluidDensity, bodyMass,
        {0.0f, -9.81f, 0.0f}, 1.0f / 60.0f);
    const float weight = bodyMass * 9.81f;
    return std::abs(buoyancy.submergedFraction - bodyMass /
            (fluidDensity * ((4.0f / 3.0f) * 3.14159265358979323846f * radius * radius * radius))) <= 0.05f &&
           std::abs(buoyancy.upwardForceNewtons - weight) / weight <= 0.05f &&
           buoyancy.upwardImpulseNewtonSeconds > 0.0f;
}

bool test_add_and_reset_validation() {
    LiquidSolver solver;
    if (!configure(solver)) return false;
    auto particles = make_block();
    particles.front().massKg = -1.0f;
    if (solver.AddParticles(particles) || !solver.particles().empty()) return false;
    solver.Reset();
    return solver.particles().empty() && solver.total_mass_kg() == 0.0f;
}

bool test_three_axis_invalid_and_extreme_inputs() {
    LiquidSolver solver;
    if (!configure(solver)) return false;
    const LiquidConfig original = solver.config();
    for (std::size_t axis = 0; axis < 3; ++axis) {
        LiquidConfig invalid = original;
        invalid.bounds.minimum[axis] = std::numeric_limits<float>::quiet_NaN();
        if (solver.Configure(invalid) || solver.error() != LiquidError::invalid_configuration) return false;
        invalid = original;
        invalid.gravityMetersPerSecond2[axis] = std::numeric_limits<float>::infinity();
        if (solver.Configure(invalid)) return false;
        Particle particle{{0.0f, 0.5f, 0.0f}, {}, 0.01f};
        particle.position[axis] = std::numeric_limits<float>::infinity();
        if (solver.AddParticles({particle}) || !solver.particles().empty()) return false;
        SphereObstacle obstacle{{0.0f, 0.5f, 0.0f}, 0.1f};
        obstacle.center[axis] = std::numeric_limits<float>::quiet_NaN();
        if (solver.SetObstacles({obstacle}) || solver.error() != LiquidError::invalid_obstacle) return false;
    }
    LiquidConfig extreme = original;
    extreme.smoothingRadiusMeters = std::numeric_limits<float>::max();
    if (solver.Configure(extreme)) return false;
    extreme = original;
    extreme.restDensityKgPerM3 = std::numeric_limits<float>::denorm_min();
    if (solver.Configure(extreme)) return false;
    Particle huge_mass{{0.0f, 0.5f, 0.0f}, {}, std::numeric_limits<float>::max()};
    if (solver.AddParticles({huge_mass}) || !solver.particles().empty()) return false;
    return true;
}

bool test_wall_and_sphere_constraints_are_atomic() {
    LiquidSolver feasible;
    LiquidConfig config;
    config.bounds = {{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
    config.smoothingRadiusMeters = 0.2f;
    config.particleRadiusMeters = 0.05f;
    config.maximumStepSeconds = 0.01f;
    config.gravityMetersPerSecond2 = {0.0f, 0.0f, 0.0f};
    if (!feasible.Configure(config) ||
        !feasible.SetObstacles({SphereObstacle{{0.1f, 0.1f, 0.1f}, 0.2f}}) ||
        !feasible.AddParticles({Particle{{0.1f, 0.1f, 0.1f}, {}, 0.01f}}) ||
        !feasible.Step(0.01f)) return false;
    const Particle& settled = feasible.particles().front();
    const float separation = std::sqrt(
        (settled.position[0] - 0.1f) * (settled.position[0] - 0.1f) +
        (settled.position[1] - 0.1f) * (settled.position[1] - 0.1f) +
        (settled.position[2] - 0.1f) * (settled.position[2] - 0.1f));
    if (settled.position[1] < config.particleRadiusMeters - 1.0e-5f ||
        settled.position[1] > config.bounds.maximum[1] - config.particleRadiusMeters + 1.0e-5f ||
        separation < 0.2f + config.particleRadiusMeters - 1.0e-5f) return false;

    LiquidSolver impossible;
    if (!impossible.Configure(config) ||
        !impossible.SetObstacles({SphereObstacle{{0.5f, 0.5f, 0.5f}, 2.0f}}) ||
        !impossible.AddParticles({Particle{{0.5f, 0.5f, 0.5f}, {}, 0.01f}})) return false;
    const auto before = impossible.particles();
    const float previous_error = impossible.last_max_density_error();
    if (impossible.Step(0.01f) || impossible.error() != LiquidError::constraint_failure ||
        !same_particles(before, impossible.particles()) ||
        impossible.last_max_density_error() != previous_error) return false;
    return true;
}

bool test_parallel_and_serial_order_match() {
    prism::jobsystem::JobSchedulerConfig jobs_config{};
    jobs_config.core_thread_count = 2;
    jobs_config.max_thread_count = 2;
    const bool owns_jobs = prism::jobsystem::JobSystem::Get() == nullptr;
    if (owns_jobs && !prism::jobsystem::JobSystem::Initialize(jobs_config)) return false;
    LiquidConfig config;
    config.bounds = {{-0.5f, 0.0f, -0.5f}, {0.5f, 1.0f, 0.5f}};
    config.smoothingRadiusMeters = 0.12f;
    config.particleRadiusMeters = 0.01f;
    config.maximumStepSeconds = 1.0f / 120.0f;
    config.gravityMetersPerSecond2 = {0.0f, -1.0f, 0.0f};
    std::vector<Particle> particles;
    constexpr float spacing = 0.04f;
    for (int y = 0; y < 4; ++y) for (int z = 0; z < 4; ++z) for (int x = 0; x < 4; ++x)
        particles.push_back({{-0.06f + x * spacing, 0.4f + y * spacing,
                               -0.06f + z * spacing}, {}, 0.064f});
    LiquidSolver parallel, serial;
    const bool initialized = parallel.Configure(config) && serial.Configure(config) &&
        parallel.AddParticles(particles) && serial.AddParticles(particles) &&
        parallel.Step(config.maximumStepSeconds);
    if (owns_jobs) prism::jobsystem::JobSystem::Shutdown();
    if (!initialized || !serial.Step(config.maximumStepSeconds)) return false;
    return same_particles(parallel.particles(), serial.particles());
}

bool test_sparse_neighbor_grid_fallback() {
    LiquidConfig config;
    config.bounds = {{-500.0f, -500.0f, -500.0f}, {500.0f, 500.0f, 500.0f}};
    config.smoothingRadiusMeters = 0.1f;
    config.particleRadiusMeters = 0.01f;
    config.maximumStepSeconds = 1.0f / 120.0f;
    config.gravityMetersPerSecond2 = {0.0f, 0.0f, 0.0f};
    std::vector<Particle> particles;
    for (int y = 0; y < 4; ++y) for (int z = 0; z < 4; ++z) for (int x = 0; x < 4; ++x)
        particles.push_back({{-400.0f + x * 200.0f, -400.0f + y * 200.0f,
                              -400.0f + z * 200.0f}, {}, 0.001f});
    LiquidSolver solver;
    if (!solver.Configure(config) || !solver.AddParticles(particles) ||
        !solver.Step(config.maximumStepSeconds) || solver.particles().size() != particles.size())
        return false;
    return same_particles(particles, solver.particles());
}

} // namespace

int main() {
    const bool conservation = test_ten_seconds_conservation_and_replay();
    const bool rollback = test_invalid_step_preserves_state();
    const bool freeFall = test_uniform_block_stays_compact_in_free_fall_and_contacts_floor();
    const bool buoyancy = test_sphere_float_equilibrium_and_impulse();
    const bool reset = test_add_and_reset_validation();
    const bool constraints = test_wall_and_sphere_constraints_are_atomic();
    const bool extreme = test_three_axis_invalid_and_extreme_inputs();
    const bool parallel = test_parallel_and_serial_order_match();
    const bool sparse = test_sparse_neighbor_grid_fallback();
    std::printf("F3 liquid CPU: conservation/replay=%s rollback=%s free-fall/contact=%s buoyancy=%s reset=%s constraints=%s extremes=%s parallel=%s sparse=%s\n",
                conservation ? "PASS" : "FAIL", rollback ? "PASS" : "FAIL",
                freeFall ? "PASS" : "FAIL",
                buoyancy ? "PASS" : "FAIL", reset ? "PASS" : "FAIL",
                constraints ? "PASS" : "FAIL", extreme ? "PASS" : "FAIL",
                parallel ? "PASS" : "FAIL", sparse ? "PASS" : "FAIL");
    return conservation && rollback && freeFall && buoyancy && reset && constraints && extreme && parallel && sparse ? 0 : 1;
}

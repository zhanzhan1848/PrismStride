#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Engine/Fluid/GasSolver.h"
#include "Engine/JobSystem/JobSystem.h"

#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace prism::fluid;

namespace {

GasConfig make_config() {
    GasConfig config;
    config.container = {{-2.0f, 0.0f, -2.0f}, {2.0f, 4.0f, 2.0f}};
    config.fixed_time_step_seconds = 1.0f / 120.0f;
    config.particle_radius_m = 0.08f;
    config.linear_drag_per_second = 0.05f;
    config.restitution = 0.3f;
    return config;
}

GasParticle make_particle(Vec3 position, Vec3 velocity = {0.0f, 0.0f, 0.0f},
                          float temperature = 293.15f) {
    return {position, velocity, 0.02f, 0.08f, temperature};
}

void test_closed_container_and_mass() {
    GasSolver solver;
    assert(solver.initialize(make_config()));
    assert(solver.set_obstacles({{{{-0.2f, 0.0f, -0.2f}, {0.2f, 2.0f, 0.2f}}}}));
    assert(solver.add_particle(make_particle({-0.6f, 1.0f, 0.0f}, {0.45f, 0.0f, 0.0f})));
    assert(solver.add_particle(make_particle({0.6f, 2.8f, 0.0f}, {0.0f, 0.1f, 0.0f}, 393.15f)));

    const float initial_mass = solver.total_mass_kg();
    const Vec3 initial_position = solver.particles()[1].position;
    for (int step = 0; step < 1200; ++step) assert(solver.step(1.0f / 120.0f));

    assert(std::abs(solver.total_mass_kg() - initial_mass) < 1.0e-7f);
    assert(solver.particles().size() == 2);
    assert(solver.particles()[1].position[1] > initial_position[1]);
    for (const GasParticle& particle : solver.particles()) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            assert(particle.position[axis] - particle.radius_m >=
                   solver.config().container.minimum[axis] - 1.0e-6f);
            assert(particle.position[axis] + particle.radius_m <=
                   solver.config().container.maximum[axis] + 1.0e-6f);
            assert(std::isfinite(particle.position[axis]));
        }
    }
    const GasParticle& left_particle = solver.particles()[0];
    assert(left_particle.position[0] + left_particle.radius_m <= -0.2f + 1.0e-5f ||
           left_particle.position[0] - left_particle.radius_m >= 0.2f - 1.0e-5f);
    assert(solver.sample_density_kg_m3(solver.particles()[0].position) > 0.0f);
    assert(solver.sample_density_kg_m3({20.0f, 20.0f, 20.0f}) == 0.0f);
}

void test_rejection_and_reset() {
    GasSolver solver;
    assert(solver.initialize(make_config()));
    assert(solver.add_particle(make_particle({0.0f, 2.0f, 0.0f})));
    GasConfig invalid_config = make_config();
    invalid_config.fixed_time_step_seconds = 0.0f;
    assert(!solver.initialize(invalid_config));
    assert(solver.error() == GasError::invalid_configuration);
    assert(solver.particles().size() == 1);
    const Vec3 before = solver.particles().front().position;
    assert(!solver.step(1.0f / 60.0f));
    assert(solver.error() == GasError::unstable_time_step);
    assert(solver.particles().front().position == before);

    assert(solver.add_particle(make_particle({0.0f, 2.0f, 0.0f}, {100.0f, 0.0f, 0.0f})));
    assert(!solver.step(1.0f / 120.0f));
    assert(solver.error() == GasError::unstable_time_step);
    solver.reset();
    assert(!solver.is_initialized());
    assert(solver.particles().empty());
    assert(solver.obstacles().empty());
    assert(solver.total_mass_kg() == 0.0f);
}

void test_determinism() {
    GasSolver first;
    GasSolver second;
    assert(first.initialize(make_config()));
    assert(second.initialize(make_config()));
    for (int index = 0; index < 8; ++index) {
        const float x = -0.7f + 0.2f * static_cast<float>(index);
        const GasParticle particle = make_particle({x, 1.0f, 0.1f}, {0.05f, 0.02f, -0.01f},
                                                  300.0f + static_cast<float>(index));
        assert(first.add_particle(particle));
        assert(second.add_particle(particle));
    }
    for (int step = 0; step < 240; ++step) {
        assert(first.step(1.0f / 120.0f));
        assert(second.step(1.0f / 120.0f));
    }
    assert(first.particles().size() == second.particles().size());
    for (std::size_t particle = 0; particle < first.particles().size(); ++particle) {
        assert(first.particles()[particle].position == second.particles()[particle].position);
        assert(first.particles()[particle].velocity == second.particles()[particle].velocity);
    }
}

void test_all_axis_walls_and_multiple_obstacles() {
    GasSolver solver;
    GasConfig config = make_config();
    config.maximum_displacement_fraction = 1.0f;
    assert(solver.initialize(config));
    const std::vector<GasObstacle> obstacles = {
        {{{-0.15f, 0.0f, -0.35f}, {0.15f, 2.5f, 0.35f}}},
        {{{0.45f, 0.0f, -0.35f}, {0.8f, 2.5f, 0.35f}}}
    };
    assert(solver.set_obstacles(obstacles));
    assert(solver.add_particle(make_particle({-1.9f, 0.10f, -1.9f}, {-3.0f, -3.0f, -3.0f})));
    assert(solver.add_particle(make_particle({1.9f, 3.90f, 1.9f}, {3.0f, 3.0f, 3.0f})));
    assert(solver.add_particle(make_particle({-0.235f, 1.5f, 0.0f}, {1.0f, 0.0f, 0.0f})));
    for (int step = 0; step < 4; ++step) assert(solver.step(config.fixed_time_step_seconds));
    for (const GasParticle& particle : solver.particles()) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            assert(particle.position[axis] - particle.radius_m >= config.container.minimum[axis] - 1.0e-5f);
            assert(particle.position[axis] + particle.radius_m <= config.container.maximum[axis] + 1.0e-5f);
        }
        for (const GasObstacle& obstacle : solver.obstacles()) {
            const Vec3 closest{
                std::clamp(particle.position[0], obstacle.bounds.minimum[0], obstacle.bounds.maximum[0]),
                std::clamp(particle.position[1], obstacle.bounds.minimum[1], obstacle.bounds.maximum[1]),
                std::clamp(particle.position[2], obstacle.bounds.minimum[2], obstacle.bounds.maximum[2])};
            const float dx = particle.position[0] - closest[0];
            const float dy = particle.position[1] - closest[1];
            const float dz = particle.position[2] - closest[2];
            assert(dx * dx + dy * dy + dz * dz >= particle.radius_m * particle.radius_m - 1.0e-5f);
        }
    }
}

void test_atomic_failure_and_extreme_inputs() {
    GasSolver solver;
    assert(solver.initialize(make_config()));
    assert(solver.add_particle(make_particle({-0.5f, 1.0f, 0.0f})));
    assert(solver.add_particle(make_particle({0.5f, 1.0f, 0.0f}, {100.0f, 0.0f, 0.0f})));
    const auto before = solver.particles();
    assert(!solver.step(1.0f / 120.0f));
    assert(solver.particles().size() == before.size());
    for (std::size_t i = 0; i < before.size(); ++i) {
        assert(solver.particles()[i].position == before[i].position);
        assert(solver.particles()[i].velocity == before[i].velocity);
    }

    for (std::size_t axis = 0; axis < 3; ++axis) {
        GasConfig invalid = make_config();
        invalid.gravity_mps2[axis] = std::numeric_limits<float>::quiet_NaN();
        assert(!solver.initialize(invalid));
        assert(solver.particles().size() == before.size());
        invalid = make_config();
        invalid.container.maximum[axis] = std::numeric_limits<float>::infinity();
        assert(!solver.initialize(invalid));
        GasParticle bad = make_particle({0.0f, 2.0f, 0.0f});
        bad.position[axis] = std::numeric_limits<float>::quiet_NaN();
        assert(!solver.add_particle(bad));
        assert(solver.particles().size() == before.size());
    }
    GasConfig extreme = make_config();
    extreme.fixed_time_step_seconds = std::numeric_limits<float>::max();
    assert(!solver.initialize(extreme));
    assert(solver.particles().size() == before.size());
    GasParticle extreme_particle = make_particle({0.0f, 2.0f, 0.0f});
    extreme_particle.temperature_kelvin = std::numeric_limits<float>::max();
    assert(!solver.add_particle(extreme_particle));
    extreme_particle = make_particle({0.0f, 2.0f, 0.0f});
    extreme_particle.radius_m = std::numeric_limits<float>::denorm_min();
    assert(!solver.add_particle(extreme_particle));
}

void test_job_system_parallel_matches_serial() {
    prism::jobsystem::JobSchedulerConfig jobs_config{};
    jobs_config.core_thread_count = 2;
    jobs_config.max_thread_count = 2;
    const bool owns_jobs = prism::jobsystem::JobSystem::Get() == nullptr;
    if (owns_jobs) assert(prism::jobsystem::JobSystem::Initialize(jobs_config));
    GasConfig config = make_config();
    GasSolver parallel;
    assert(parallel.initialize(config));
    std::vector<GasParticle> particles;
    for (int index = 0; index < 64; ++index) {
        const float x = -1.0f + 0.025f * static_cast<float>(index);
        particles.push_back(make_particle({x, 1.0f, 0.5f}, {0.01f, 0.02f, -0.01f}, 300.0f));
    }
    for (const GasParticle& particle : particles) assert(parallel.add_particle(particle));
    assert(parallel.step(config.fixed_time_step_seconds));
    if (owns_jobs) prism::jobsystem::JobSystem::Shutdown();
    GasSolver serial;
    assert(serial.initialize(config));
    for (const GasParticle& particle : particles) assert(serial.add_particle(particle));
    assert(serial.step(config.fixed_time_step_seconds));
    assert(parallel.particles().size() == serial.particles().size());
    for (std::size_t i = 0; i < particles.size(); ++i) {
        assert(parallel.particles()[i].position == serial.particles()[i].position);
        assert(parallel.particles()[i].velocity == serial.particles()[i].velocity);
    }
}

} // namespace

int main() {
    test_closed_container_and_mass();
    test_rejection_and_reset();
    test_determinism();
    test_all_axis_walls_and_multiple_obstacles();
    test_atomic_failure_and_extreme_inputs();
    test_job_system_parallel_matches_serial();
    std::puts("Gas solver CPU reference checks passed");
    return 0;
}

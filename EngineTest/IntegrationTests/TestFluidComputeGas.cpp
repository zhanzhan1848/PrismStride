#include "Engine/Fluid/GasSolver.h"
#include "Graphics/Fluid/FluidCompute.h"
#include "FluidTestDevices.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace prism::fluid;
using namespace prism::graphics::fluid;
using namespace prism::graphics::rhi;

namespace {

GasConfig fixture_config() {
    GasConfig config;
    config.container = {{-2.0f, 0.0f, -2.0f}, {2.0f, 4.0f, 2.0f}};
    config.fixed_time_step_seconds = 1.0f / 120.0f;
    config.particle_radius_m = 0.08f;
    config.linear_drag_per_second = 0.05f;
    config.restitution = 0.3f;
    return config;
}

bool check_cpu_gpu_step(RHIDeviceBase& device) {
    GasConfig config = fixture_config();
    const std::vector<GasObstacle> obstacles = {
        {{{-0.2f, 0.0f, -0.2f}, {0.2f, 2.0f, 0.2f}}}
    };
    const std::vector<GasParticle> initial = {
        {{-0.28f, 1.0f, 0.0f}, {0.6f, 0.0f, 0.0f}, 0.02f, 0.08f, 293.15f},
        {{0.8f, 2.5f, 0.1f}, {0.0f, 0.05f, 0.0f}, 0.03f, 0.08f, 340.0f},
        {{-0.9f, 3.2f, -0.6f}, {0.1f, -0.2f, 0.0f}, 0.015f, 0.08f, 300.0f}
    };
    std::vector<GasParticle> gpu_particles;
    const FluidComputeReport report = DispatchGasStep(device, config, obstacles, initial,
                                                      gpu_particles);
    if (report.status != FluidComputeStatus::success) {
        std::fprintf(stderr, "[FluidCompute] GPU gas dispatch unavailable: %s\n",
                     report.detail.c_str());
        return false;
    }
    std::printf("[FluidCompute] backend device: %s\n", report.device_name.c_str());

    GasSolver cpu;
    if (!cpu.initialize(config) || !cpu.set_obstacles(obstacles)) return false;
    for (const GasParticle& particle : initial)
        if (!cpu.add_particle(particle)) return false;
    if (!cpu.step(config.fixed_time_step_seconds) || gpu_particles.size() != cpu.particles().size())
        return false;

    float maximum_error = 0.0f;
    bool changed = false;
    for (std::size_t index = 0; index < gpu_particles.size(); ++index) {
        const GasParticle& actual = gpu_particles[index];
        const GasParticle& expected = cpu.particles()[index];
        for (std::size_t axis = 0; axis < 3; ++axis) {
            maximum_error = std::max(maximum_error,
                                     std::abs(actual.position[axis] - expected.position[axis]));
            maximum_error = std::max(maximum_error,
                                     std::abs(actual.velocity[axis] - expected.velocity[axis]));
            changed |= actual.position[axis] != initial[index].position[axis] ||
                       actual.velocity[axis] != initial[index].velocity[axis];
        }
        if (actual.mass_kg != initial[index].mass_kg ||
            actual.temperature_kelvin != initial[index].temperature_kelvin) return false;
    }
    if (!changed || maximum_error > 2.0e-4f) {
        std::fprintf(stderr, "[FluidCompute] CPU/GPU max error %.9g, changed=%d\n",
                     maximum_error, changed ? 1 : 0);
        return false;
    }

    std::vector<GasObstacle> unsupported_obstacles = obstacles;
    unsupported_obstacles.push_back({{{1.0f, 0.2f, 1.0f}, {1.5f, 0.8f, 1.5f}}});
    const FluidComputeReport obstacle_report = DispatchGasStep(
        device, config, unsupported_obstacles, initial, gpu_particles);
    if (obstacle_report.status != FluidComputeStatus::unsupported_obstacle_count) return false;
    if (!cpu.step(config.fixed_time_step_seconds)) return false; // explicit CPU fallback remains usable

    std::vector<GasParticle> oversized(257, initial.front());
    const FluidComputeReport capacity_report = DispatchGasStep(device, config, {}, oversized,
                                                               gpu_particles);
    if (capacity_report.status != FluidComputeStatus::unsupported_particle_count) return false;

    GasConfig unstable = config;
    unstable.fixed_time_step_seconds = 1.0f;
    const FluidComputeReport unstable_report = DispatchGasStep(device, unstable, {}, initial,
                                                               gpu_particles);
    if (unstable_report.status != FluidComputeStatus::invalid_input) return false;

    std::printf("[FluidCompute] CPU/GPU gas step PASS, max component error %.9g\n",
                maximum_error);
    return true;
}

} // namespace

int main() { return RunFluidDevices(check_cpu_gpu_step); }

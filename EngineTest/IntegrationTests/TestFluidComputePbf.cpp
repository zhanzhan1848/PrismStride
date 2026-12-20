#include "Engine/Fluid/LiquidSolver.h"
#include "Engine/Fluid/LiquidDropImpact.h"
#include "Engine/Fluid/CoupledWaterSphere.h"
#include "Graphics/Fluid/FluidCompute.h"
#include "Graphics/Fluid/FluidExtrasCompute.h"
#include "FluidTestDevices.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

using namespace prism::fluid;
using namespace prism::graphics::fluid;
using namespace prism::graphics::rhi;

namespace {

LiquidConfig fixture_config() {
    LiquidConfig config;
    config.bounds = {{-1.0f, 0.0f, -1.0f}, {1.0f, 2.0f, 1.0f}};
    config.restDensityKgPerM3 = 1000.0f;
    config.smoothingRadiusMeters = 0.22f;
    config.particleRadiusMeters = 0.05f;
    config.maximumStepSeconds = 1.0f / 120.0f;
    config.solverIterations = 4;
    config.collisionDamping = 0.08f;
    return config;
}

SphereObstacle predict_coupled_sphere_obstacle(const CoupledWaterSphereConfig& config,
                                                const CoupledWaterSphereState& state) {
    const float dt = static_cast<float>(CoupledWaterSphere::FixedTimeStepSeconds());
    Vec3 velocity = state.sphereVelocityMetersPerSecond;
    velocity[1] += config.liquid.gravityMetersPerSecond2[1] * dt;
    Vec3 position{
        state.spherePositionMeters[0] + velocity[0] * dt,
        state.spherePositionMeters[1] + velocity[1] * dt,
        state.spherePositionMeters[2] + velocity[2] * dt};
    const float horizontalLimit = config.poolRadiusMeters - state.sphereRadiusMeters * 0.25f;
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
    if (position[1] < state.sphereRadiusMeters) {
        position[1] = state.sphereRadiusMeters;
        if (velocity[1] < 0.0f) velocity[1] *= -0.08f;
    }
    Vec3 obstacleVelocity{};
    for (std::size_t axis = 0; axis < 3; ++axis)
        obstacleVelocity[axis] = (state.sphereVelocityMetersPerSecond[axis] + velocity[axis]) * 0.5f;
    return {position, state.sphereRadiusMeters, obstacleVelocity, true};
}

bool check_coupled_dynamic_obstacle_probe(RHIDeviceBase& device) {
    // Isolate PBF's moving-sphere contact response. A CPU coupled-water run
    // supplies one deterministic sphere pose per step; both standalone PBF
    // solvers receive that exact obstacle pose and the same initial basin.
    CoupledWaterSphere reference;
    CoupledWaterSphereConfig config;
    std::string error;
    if (!reference.Configure(config, error)) {
        std::fprintf(stderr, "[FluidCompute] coupled probe seed failed: %s\n", error.c_str());
        return false;
    }
    config = reference.config();
    LiquidSolver cpu;
    if (!cpu.Configure(config.liquid) || !cpu.AddParticles(reference.waterParticles())) return false;
    std::vector<Particle> gpuParticles = reference.waterParticles();
    FluidComputeSession gpu;
    constexpr unsigned steps = 36;
    double maximumPositionError = 0.0;
    double maximumVelocityError = 0.0;
    double maximumContactImpulseError = 0.0;
    double positionSquaredError = 0.0;
    double velocitySquaredError = 0.0;
    std::size_t positionComponents = 0, velocityComponents = 0;
    unsigned firstDifferentStep = steps;
    std::size_t firstDifferentParticle = 0;
    int firstDifferentField = -1;
    float firstCpuValue = 0.0f, firstGpuValue = 0.0f;
    for (unsigned step = 0; step < steps; ++step) {
        const SphereObstacle obstacle = predict_coupled_sphere_obstacle(config, reference.state());
        if (!cpu.SetObstacles({obstacle}) ||
            !cpu.Step(config.liquid.maximumStepSeconds)) return false;
        std::vector<Particle> gpuNext;
        std::vector<Vec3> gpuContact;
        const FluidComputeReport report = gpu.DispatchLiquidStep(
            device, config.liquid, {obstacle}, gpuParticles, gpuNext, &gpuContact);
        if (report.status != FluidComputeStatus::success || gpuNext.size() != gpuParticles.size() ||
            gpuContact.size() != 1) {
            std::fprintf(stderr, "[FluidCompute] coupled dynamic PBF probe step %u failed: %s\n",
                         step, report.detail.c_str());
            return false;
        }
        for (std::size_t particle = 0; particle < gpuNext.size(); ++particle) {
            for (std::size_t axis = 0; axis < 3; ++axis) {
                const float posError = std::abs(cpu.particles()[particle].position[axis] -
                                                gpuNext[particle].position[axis]);
                const float velError = std::abs(cpu.particles()[particle].velocity[axis] -
                                                gpuNext[particle].velocity[axis]);
                maximumPositionError = std::max(maximumPositionError, double(posError));
                maximumVelocityError = std::max(maximumVelocityError, double(velError));
                positionSquaredError += double(posError) * posError;
                velocitySquaredError += double(velError) * velError;
                ++positionComponents;
                ++velocityComponents;
                if (firstDifferentStep == steps &&
                    (posError != 0.0f || velError != 0.0f)) {
                    firstDifferentStep = step;
                    firstDifferentParticle = particle;
                    firstDifferentField = posError != 0.0f ? int(axis) : int(axis + 3);
                    firstCpuValue = posError != 0.0f ? cpu.particles()[particle].position[axis]
                                                     : cpu.particles()[particle].velocity[axis];
                    firstGpuValue = posError != 0.0f ? gpuNext[particle].position[axis]
                                                     : gpuNext[particle].velocity[axis];
                }
            }
        }
        const auto& cpuContact = cpu.lastObstacleImpulsesNewtonSeconds();
        if (cpuContact.size() != 1) return false;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float errorValue = std::abs(cpuContact[0][axis] - gpuContact[0][axis]);
            maximumContactImpulseError = std::max(maximumContactImpulseError, double(errorValue));
            if (firstDifferentStep == steps && errorValue != 0.0f) {
                firstDifferentStep = step;
                firstDifferentParticle = gpuNext.size();
                firstDifferentField = int(axis + 6);
                firstCpuValue = cpuContact[0][axis];
                firstGpuValue = gpuContact[0][axis];
            }
        }
        gpuParticles.swap(gpuNext);
        if (!reference.AdvanceFixedStep(error)) {
            std::fprintf(stderr, "[FluidCompute] coupled reference trajectory failed: %s\n", error.c_str());
            return false;
        }
    }
    std::printf("[FluidCompute] dynamic-sphere PBF probe device=\"%s\" particles=%zu steps=%u "
                "maxPositionError=%.9g m maxVelocityError=%.9g m/s "
                "maxContactImpulseError=%.9g Ns positionRms=%.9g m velocityRms=%.9g m/s "
                "firstDifferentStep=%u particle=%zu field=%d cpu=%a gpu=%a\n",
                device.GetDeviceInfo().deviceName, gpuParticles.size(), steps,
                maximumPositionError, maximumVelocityError, maximumContactImpulseError,
                std::sqrt(positionSquaredError / std::max<std::size_t>(1, positionComponents)),
                std::sqrt(velocitySquaredError / std::max<std::size_t>(1, velocityComponents)),
                firstDifferentStep, firstDifferentParticle, firstDifferentField,
                firstCpuValue, firstGpuValue);
    return true;
}

bool check_full_coupled_cpu_gpu_probe(RHIDeviceBase& device) {
    CoupledWaterSphere cpu, gpu;
    CoupledWaterSphereConfig config;
    std::string error;
    if (!cpu.Configure(config, error) || !gpu.Configure(config, error)) {
        std::fprintf(stderr, "[FluidCompute] full coupled probe seed failed: %s\n", error.c_str());
        return false;
    }
    prism::graphics::fluid::FluidComputeSession liquidGpu;
    prism::graphics::fluid::FluidExtrasComputeSession extrasGpu;
    constexpr unsigned steps = 36;
    double maxWaterPositionError = 0.0, maxWaterVelocityError = 0.0;
    double maxSpherePositionError = 0.0, maxSphereVelocityError = 0.0;
    double maxReactionImpulseError = 0.0, maxHydrodynamicForceError = 0.0;
    double maxSurfaceError = 0.0, maxSubmergedFractionError = 0.0;
    unsigned firstDifferentStep = steps;
    std::size_t firstDifferentParticle = 0;
    int firstDifferentField = -1;
    float firstCpuValue = 0.0f, firstGpuValue = 0.0f;
    for (unsigned step = 0; step < steps; ++step) {
        if (!cpu.AdvanceFixedStep(error) ||
            !gpu.AdvanceFixedStepGpu(device, liquidGpu, extrasGpu, error)) {
            std::fprintf(stderr, "[FluidCompute] full coupled probe step %u failed: %s\n",
                         step, error.c_str());
            return false;
        }
        const auto& cpuWater = cpu.waterParticles();
        const auto& gpuWater = gpu.waterParticles();
        if (cpuWater.size() != gpuWater.size()) return false;
        for (std::size_t particle = 0; particle < cpuWater.size(); ++particle) {
            for (std::size_t axis = 0; axis < 3; ++axis) {
                const float posError = std::abs(cpuWater[particle].position[axis] -
                                                gpuWater[particle].position[axis]);
                const float velError = std::abs(cpuWater[particle].velocity[axis] -
                                                gpuWater[particle].velocity[axis]);
                maxWaterPositionError = std::max(maxWaterPositionError, double(posError));
                maxWaterVelocityError = std::max(maxWaterVelocityError, double(velError));
                if (firstDifferentStep == steps && (posError != 0.0f || velError != 0.0f)) {
                    firstDifferentStep = step;
                    firstDifferentParticle = particle;
                    firstDifferentField = posError != 0.0f ? int(axis) : int(axis + 3);
                    firstCpuValue = posError != 0.0f ? cpuWater[particle].position[axis]
                                                     : cpuWater[particle].velocity[axis];
                    firstGpuValue = posError != 0.0f ? gpuWater[particle].position[axis]
                                                     : gpuWater[particle].velocity[axis];
                }
            }
        }
        const auto& cpuBody = cpu.state();
        const auto& gpuBody = gpu.state();
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float posError = std::abs(cpuBody.spherePositionMeters[axis] -
                                            gpuBody.spherePositionMeters[axis]);
            const float velError = std::abs(cpuBody.sphereVelocityMetersPerSecond[axis] -
                                            gpuBody.sphereVelocityMetersPerSecond[axis]);
            maxSpherePositionError = std::max(maxSpherePositionError, double(posError));
            maxSphereVelocityError = std::max(maxSphereVelocityError, double(velError));
            if (firstDifferentStep == steps && (posError != 0.0f || velError != 0.0f)) {
                firstDifferentStep = step;
                firstDifferentParticle = cpuWater.size();
                firstDifferentField = posError != 0.0f ? int(axis + 6) : int(axis + 9);
                firstCpuValue = posError != 0.0f ? cpuBody.spherePositionMeters[axis]
                                                 : cpuBody.sphereVelocityMetersPerSecond[axis];
                firstGpuValue = posError != 0.0f ? gpuBody.spherePositionMeters[axis]
                                                 : gpuBody.sphereVelocityMetersPerSecond[axis];
            }
            const float reactionError = std::abs(cpuBody.waterReactionImpulseNewtonSeconds[axis] -
                                                 gpuBody.waterReactionImpulseNewtonSeconds[axis]);
            maxReactionImpulseError = std::max(maxReactionImpulseError, double(reactionError));
            if (firstDifferentStep == steps && reactionError != 0.0f) {
                firstDifferentStep = step;
                firstDifferentParticle = cpuWater.size();
                firstDifferentField = int(axis + 12);
                firstCpuValue = cpuBody.waterReactionImpulseNewtonSeconds[axis];
                firstGpuValue = gpuBody.waterReactionImpulseNewtonSeconds[axis];
            }
            const float forceError = std::abs(cpuBody.sphereHydrodynamicForceNewtons[axis] -
                                              gpuBody.sphereHydrodynamicForceNewtons[axis]);
            maxHydrodynamicForceError = std::max(maxHydrodynamicForceError, double(forceError));
            if (firstDifferentStep == steps && forceError != 0.0f) {
                firstDifferentStep = step;
                firstDifferentParticle = cpuWater.size();
                firstDifferentField = int(axis + 15);
                firstCpuValue = cpuBody.sphereHydrodynamicForceNewtons[axis];
                firstGpuValue = gpuBody.sphereHydrodynamicForceNewtons[axis];
            }
        }
        const float surfaceError = std::abs(cpuBody.localWaterSurfaceYMeters -
                                            gpuBody.localWaterSurfaceYMeters);
        const float submergedError = std::abs(cpuBody.submergedFraction - gpuBody.submergedFraction);
        maxSurfaceError = std::max(maxSurfaceError, double(surfaceError));
        maxSubmergedFractionError = std::max(maxSubmergedFractionError, double(submergedError));
        if (firstDifferentStep == steps && surfaceError != 0.0f) {
            firstDifferentStep = step;
            firstDifferentParticle = cpuWater.size();
            firstDifferentField = 18;
            firstCpuValue = cpuBody.localWaterSurfaceYMeters;
            firstGpuValue = gpuBody.localWaterSurfaceYMeters;
        }
        if (firstDifferentStep == steps &&
            submergedError != 0.0f) {
            firstDifferentStep = step;
            firstDifferentParticle = cpuWater.size();
            firstDifferentField = 19;
            firstCpuValue = cpuBody.submergedFraction;
            firstGpuValue = gpuBody.submergedFraction;
        }
    }
    std::printf("[FluidCompute] full-coupled CPU/GPU probe device=\"%s\" particles=%zu steps=%u "
                "maxWaterPositionError=%.9g m maxWaterVelocityError=%.9g m/s "
                "maxSpherePositionError=%.9g m maxSphereVelocityError=%.9g m/s "
                "maxReactionImpulseError=%.9g Ns maxHydrodynamicForceError=%.9g N "
                "maxSurfaceError=%.9g m maxSubmergedFractionError=%.9g "
                "firstDifferentStep=%u particle=%zu field=%d cpu=%a gpu=%a\n",
                device.GetDeviceInfo().deviceName, cpu.waterParticles().size(), steps,
                maxWaterPositionError, maxWaterVelocityError, maxSpherePositionError,
                maxSphereVelocityError, maxReactionImpulseError, maxHydrodynamicForceError,
                maxSurfaceError, maxSubmergedFractionError,
                firstDifferentStep, firstDifferentParticle,
                firstDifferentField, firstCpuValue, firstGpuValue);
    return true;
}

bool check_cpu_gpu_step(RHIDeviceBase& device) {
    const LiquidConfig config = fixture_config();
    const std::vector<SphereObstacle> obstacles = {{{0.25f, 0.65f, 0.0f}, 0.13f}};
    const std::vector<Particle> initial = {
        {{0.10f, 0.65f, 0.0f}, {0.0f, 0.0f, 0.0f}, 0.025f},
        {{0.30f, 0.65f, 0.0f}, {0.0f, 0.0f, 0.0f}, 0.025f},
        {{0.10f, 0.85f, 0.0f}, {0.0f, -0.02f, 0.0f}, 0.025f},
        {{0.30f, 0.85f, 0.0f}, {0.0f, -0.02f, 0.0f}, 0.025f}
    };
    std::vector<Particle> gpu_particles;
    const FluidComputeReport report = DispatchLiquidStep(device, config, obstacles, initial,
                                                        gpu_particles);
    if (report.status != FluidComputeStatus::success) {
        std::fprintf(stderr, "[FluidCompute] GPU PBF dispatch unavailable: %s\n",
                     report.detail.c_str());
        return false;
    }
    std::printf("[FluidCompute] PBF device: %s\n", report.device_name.c_str());

    LiquidSolver cpu;
    if (!cpu.Configure(config) || !cpu.SetObstacles(obstacles) ||
        !cpu.AddParticles(initial) || !cpu.Step(config.maximumStepSeconds) ||
        gpu_particles.size() != cpu.particles().size()) return false;
    float maximum_error = 0.0f;
    bool changed = false;
    for (std::size_t index = 0; index < gpu_particles.size(); ++index) {
        const Particle& actual = gpu_particles[index];
        const Particle& expected = cpu.particles()[index];
        for (std::size_t axis = 0; axis < 3; ++axis) {
            maximum_error = std::max(maximum_error,
                std::abs(actual.position[axis] - expected.position[axis]));
            maximum_error = std::max(maximum_error,
                std::abs(actual.velocity[axis] - expected.velocity[axis]));
            changed |= actual.position[axis] != initial[index].position[axis] ||
                       actual.velocity[axis] != initial[index].velocity[axis];
        }
        if (actual.massKg != initial[index].massKg) return false;
    }
    if (!changed || maximum_error > 5.0e-3f) {
        std::fprintf(stderr, "[FluidCompute] CPU/GPU PBF max error %.9g, changed=%d\n",
                     maximum_error, changed ? 1 : 0);
        return false;
    }

    std::vector<SphereObstacle> too_many_obstacles(5, obstacles.front());
    if (DispatchLiquidStep(device, config, too_many_obstacles, initial, gpu_particles).status !=
        FluidComputeStatus::unsupported_obstacle_count) return false;

    std::printf("[FluidCompute] CPU/GPU PBF step PASS, max component error %.9g\n",
                maximum_error);
    return true;
}

bool check_high_resolution_water(RHIDeviceBase& device) {
    LiquidConfig config;
    config.bounds = {{-0.6f, 0.0f, -0.6f}, {0.6f, 2.0f, 0.6f}};
    config.smoothingRadiusMeters = 0.048f;
    config.particleRadiusMeters = 0.0075f;
    config.maximumStepSeconds = 1.0f / 120.0f;
    config.solverIterations = 5;
    std::vector<Particle> initial;
    const float spacing = 0.024f;
    const float mass = config.restDensityKgPerM3 * spacing * spacing * spacing;
    AppendDropImpactParticles(initial, 0.48f, 0.082f, 0.175f, spacing,
                              config.particleRadiusMeters, mass, 0.25f, 3.15f);
    if (initial.size() != 7464) {
        std::fprintf(stderr, "[FluidCompute] high-resolution fixture identity count changed: %zu\n",
                     initial.size());
        return false;
    }
    std::vector<Particle> gpuParticles = initial;
    LiquidSolver cpu;
    if (!cpu.Configure(config) || !cpu.AddParticles(initial)) return false;
    constexpr unsigned steps = 10;
    std::vector<double> cpuMilliseconds, gpuMilliseconds;
    cpuMilliseconds.reserve(steps);
    gpuMilliseconds.reserve(steps);
    float maximumPositionError = 0.0f;
    for (unsigned step = 0; step < steps; ++step) {
        const auto cpuStart = std::chrono::steady_clock::now();
        if (!cpu.Step(config.maximumStepSeconds)) return false;
        cpuMilliseconds.push_back(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - cpuStart).count());

        std::vector<Particle> next;
        const auto gpuStart = std::chrono::steady_clock::now();
        const FluidComputeReport report = DispatchLiquidStep(
            device, config, {}, gpuParticles, next);
        gpuMilliseconds.push_back(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - gpuStart).count());
        if (report.status != FluidComputeStatus::success || next.size() != gpuParticles.size()) {
            std::fprintf(stderr, "[FluidCompute] high-resolution PBF step %u failed: %s\n",
                         step, report.detail.c_str());
            return false;
        }
        for (std::size_t i = 0; i < next.size(); ++i) {
            if (next[i].massKg != gpuParticles[i].massKg) return false;
            for (std::size_t axis = 0; axis < 3; ++axis)
                maximumPositionError = std::max(maximumPositionError,
                    std::abs(cpu.particles()[i].position[axis] - next[i].position[axis]));
        }
        gpuParticles.swap(next);
    }
    std::sort(cpuMilliseconds.begin(), cpuMilliseconds.end());
    std::sort(gpuMilliseconds.begin(), gpuMilliseconds.end());
    const double cpuMedian = cpuMilliseconds[cpuMilliseconds.size() / 2];
    const double gpuMedian = gpuMilliseconds[gpuMilliseconds.size() / 2];
    std::printf("[FluidCompute] high-resolution water device=%s particles=%zu steps=%u "
                "maxPositionError=%.9g m CPU median=%.3fms GPU median=%.3fms\n",
                device.GetDeviceInfo().deviceName, initial.size(), steps,
                maximumPositionError, cpuMedian, gpuMedian);
    if (maximumPositionError > 0.01f) return false;

    std::vector<Particle> beyondLimit(100001, initial.front());
    const FluidComputeReport unsupported = DispatchLiquidStep(
        device, config, {}, beyondLimit, gpuParticles);
    return unsupported.status == FluidComputeStatus::unsupported_particle_count;
}

} // namespace

int main() {
    return RunFluidDevices([](RHIDeviceBase& device) {
        return check_cpu_gpu_step(device) && check_high_resolution_water(device) &&
               check_coupled_dynamic_obstacle_probe(device) &&
               check_full_coupled_cpu_gpu_probe(device);
    });
}

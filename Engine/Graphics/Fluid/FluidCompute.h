#pragma once

#include "Engine/Fluid/GasSolver.h"
#include "Engine/Fluid/LiquidSolver.h"
#include "Graphics/RHI/Core/RHIDevice.h"

#include <string>
#include <memory>
#include <vector>

namespace prism::graphics::fluid {

enum class FluidComputeStatus {
    success,
    unsupported_backend,
    unsupported_particle_count,
    unsupported_obstacle_count,
    invalid_input,
    shader_unavailable,
    device_resource_failure,
    command_failure
};

struct FluidComputeReport {
    FluidComputeStatus status{FluidComputeStatus::invalid_input};
    std::string device_name;
    std::string detail;
};

// Per-simulation GPU resources. Pipelines, descriptors, upload/readback buffers
// and the command buffer are owned by this object and tied to the first RHI
// device used. Sessions never share device handles. Every dispatch waits for
// its completion before reusing host-visible buffers or publishing readback.
class FluidComputeSession {
public:
    FluidComputeSession();
    ~FluidComputeSession();
    FluidComputeSession(FluidComputeSession&&) noexcept;
    FluidComputeSession& operator=(FluidComputeSession&&) noexcept;
    FluidComputeSession(const FluidComputeSession&) = delete;
    FluidComputeSession& operator=(const FluidComputeSession&) = delete;

    FluidComputeReport DispatchGasStep(
        rhi::RHIDeviceBase& device,
        const prism::fluid::GasConfig& config,
        const std::vector<prism::fluid::GasObstacle>& obstacles,
        const std::vector<prism::fluid::GasParticle>& particles,
        std::vector<prism::fluid::GasParticle>& gpu_particles);
    FluidComputeReport DispatchLiquidStep(
        rhi::RHIDeviceBase& device,
        const prism::fluid::LiquidConfig& config,
        const std::vector<prism::fluid::SphereObstacle>& obstacles,
        const std::vector<prism::fluid::Particle>& particles,
        std::vector<prism::fluid::Particle>& gpu_particles,
        std::vector<prism::fluid::Vec3>* obstacle_impulses_newton_seconds = nullptr);
    void Reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Executes one gas step through the active RHI and returns the GPU readback.
// Unsupported inputs fail explicitly so the caller can retain the CPU path.
FluidComputeReport DispatchGasStep(
    rhi::RHIDeviceBase& device,
    const prism::fluid::GasConfig& config,
    const std::vector<prism::fluid::GasObstacle>& obstacles,
    const std::vector<prism::fluid::GasParticle>& particles,
    std::vector<prism::fluid::GasParticle>& gpu_particles);

// The small PBF path shares particle positions and multipliers across one
// 64-lane workgroup. Larger particle sets use a spatial-grid multi-pass path.
FluidComputeReport DispatchLiquidStep(
    rhi::RHIDeviceBase& device,
    const prism::fluid::LiquidConfig& config,
    const std::vector<prism::fluid::SphereObstacle>& obstacles,
    const std::vector<prism::fluid::Particle>& particles,
    std::vector<prism::fluid::Particle>& gpu_particles,
    std::vector<prism::fluid::Vec3>* obstacle_impulses_newton_seconds = nullptr);

} // namespace prism::graphics::fluid

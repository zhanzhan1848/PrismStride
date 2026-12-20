#pragma once

#include "Engine/Fluid/CoupledWaterSphere.h"
#include "Engine/Fluid/OceanSurface.h"
#include "Graphics/RHI/Core/RHIDevice.h"

#include <array>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace prism::graphics::fluid {

struct FluidExtrasReport {
    bool success{false};
    std::string deviceName;
    std::string detail;
};

// Owns the GPU resources for auxiliary fluid solvers. Each instance is tied to
// the first RHI device passed to it and must be destroyed before that device.
class FluidExtrasComputeSession {
public:
    FluidExtrasComputeSession();
    ~FluidExtrasComputeSession();
    FluidExtrasComputeSession(FluidExtrasComputeSession&&) noexcept;
    FluidExtrasComputeSession& operator=(FluidExtrasComputeSession&&) noexcept;
    FluidExtrasComputeSession(const FluidExtrasComputeSession&) = delete;
    FluidExtrasComputeSession& operator=(const FluidExtrasComputeSession&) = delete;

    FluidExtrasReport DispatchOceanGrid(
        rhi::RHIDeviceBase& device, float originX, float originZ,
        float stepX, float stepZ, std::uint32_t nx, std::uint32_t nz,
        std::span<const prism::fluid::OceanWave> waves, float depthMeters,
        float flowX, float flowZ, double seconds,
        const prism::fluid::OceanFlowMap* flowMap,
        std::vector<prism::fluid::OceanSample>& samples);

    FluidExtrasReport DispatchOceanSamples(
        rhi::RHIDeviceBase& device,
        std::span<const std::array<float, 2>> coordinates,
        std::span<const prism::fluid::OceanWave> waves, float depthMeters,
        float flowX, float flowZ, double seconds,
        const prism::fluid::OceanFlowMap* flowMap,
        std::vector<prism::fluid::OceanSample>& samples);

    FluidExtrasReport DispatchCoupledSphereStep(
        rhi::RHIDeviceBase& device,
        const prism::fluid::CoupledWaterSphereConfig& config,
        const prism::fluid::CoupledWaterSphereState& currentState,
        float initialWaterSurfaceYMeters,
        const std::vector<prism::fluid::Particle>& gpuSolvedWater,
        float deltaSeconds,
        std::vector<prism::fluid::Particle>& waterWithReaction,
        prism::fluid::CoupledWaterSphereState& nextState,
        const prism::fluid::CoupledWaterSphereState& previousState,
        const prism::fluid::Vec3& contactImpulseNewtonSeconds = {});

    void Reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace prism::graphics::fluid

#pragma once

#include "CommonHeaders.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Utilities/MathTypes.h"

#include <array>
#include <span>
#include <vector>

namespace prism::graphics::fluid {

struct FluidParams {
    math::v4 CameraPos;
    math::v4 ScreenParams;       // width, height, inverse width, inverse height
    math::v4 InvViewProj[4];
    math::v4 ViewProj[4];
    math::v4 FluidParams1;       // particle radius, splat scale, absorption, index of refraction
    math::v4 FluidParams2;       // depth smoothing sigma, iterations, light direction x/y
    math::v4 FluidParams3;       // light direction z, light color rgb
    math::v4 DepthParams;        // near, far, particle count, reserved
    math::v4 VolumeOriginEnabled; // xyz world metres, w=volume mode
    math::v4 VolumeExtent;        // xyz world metres
    math::v4 VolumeAppearance;    // density extinction, heat emission, march samples, reserved
};

static_assert(sizeof(FluidParams) == 272, "FluidParams GPU layout mismatch");

struct FluidVolumeCell {
    float densityKgPerM3 = 0.0f;
    float temperatureKelvin = 293.15f;
};

struct FluidVolumeGrid {
    std::array<u32, 3> dimensions{};
    math::v3 originMeters{};
    math::v3 extentMeters{};
    std::span<const FluidVolumeCell> cells;
    float extinctionSquareMetersPerKg = 0.25f;
    float heatEmissionScale = 1.0f;
    // Optional offset from a world position to the noise material coordinate
    // transported with each cell. The span follows the same x-fastest order.
    std::span<const std::array<float, 3>> materialOffsetMeters;
};

struct FluidParticle {
    math::v3 position{};         // world metres
    float radius = 0.1f;         // metres
    float extinction_per_meter = 0.0f; // smoke-only Beer-Lambert coefficient, 1/metre
};

struct FluidConfig {
    float particle_radius = 0.1f;
    float splat_scale = 1.5f;
    float absorption = 2.0f;
    float ior = 1.33f;
    float smooth_sigma_depth = 1.0f;
    u32 smooth_iterations = 2;
    u32 maximum_particle_count = 4096;
};

} // namespace prism::graphics::fluid

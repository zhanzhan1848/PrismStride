#pragma once

#include "Engine/Fluid/LiquidSurfaceMesh.h"

#include <cstdint>

namespace prism::fluid {

enum class FluidReferenceQuality : std::uint8_t {
    Standard,
    High
};

struct WaterReferenceResolution {
    float particleSpacingMeters{};
    LiquidSurfaceMeshConfig surfaceMesh{};
};

constexpr WaterReferenceResolution WaterDropReferenceResolution(FluidReferenceQuality quality) {
    return quality == FluidReferenceQuality::High
        ? WaterReferenceResolution{0.042f, {0.017f, 0.096f, 0.65f}}
        : WaterReferenceResolution{0.065f, {0.032f, 0.140f, 0.65f}};
}

constexpr WaterReferenceResolution FloatingSphereReferenceResolution(FluidReferenceQuality quality) {
    const float spacing = quality == FluidReferenceQuality::High ? 0.082f : 0.105f;
    return {spacing, {quality == FluidReferenceQuality::High ? 0.033f : 0.043f,
                      1.95f * spacing, 0.65f}};
}

constexpr WaterReferenceResolution WaterFountainReferenceResolution(FluidReferenceQuality quality) {
    return quality == FluidReferenceQuality::High
        ? WaterReferenceResolution{0.055f, {0.023f, 0.099f, 0.72f}}
        : WaterReferenceResolution{0.070f, {0.030f, 0.125f, 0.72f}};
}

constexpr WaterReferenceResolution DamBreakReferenceResolution(FluidReferenceQuality quality) {
    return quality == FluidReferenceQuality::High
        ? WaterReferenceResolution{0.070f, {0.032f, 0.140f, 0.65f}}
        : WaterReferenceResolution{0.090f, {0.040f, 0.175f, 0.65f}};
}

} // namespace prism::fluid

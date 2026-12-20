#pragma once

#include "Engine/Fluid/LiquidSolver.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace prism::fluid {

struct LiquidSurfaceVertex {
    Vec3 positionMeters{};
    Vec3 normal{};
    std::array<float, 2> uv{};
    float normalThicknessMeters{};
};

struct LiquidSurfaceMeshData {
    std::vector<LiquidSurfaceVertex> vertices;
    std::vector<std::uint32_t> indices;
    Bounds sampleBounds{};
    float cellSizeMeters{0.0f};
    float isoValue{0.0f};
};

struct LiquidSurfaceMeshConfig {
    float cellSizeMeters{0.04f};
    float supportRadiusMeters{0.14f};
    float isoValue{0.65f};
    std::uint32_t maximumGridSamples{1u << 20};
    std::uint32_t maximumVertices{1u << 20};
    // Zero keeps the legacy isotropic reconstruction. Positive values use
    // compact ellipsoids aligned with local particle neighborhoods.
    float anisotropyStrength{0.0f};
};

// Reconstructs a closed indexed surface from SI-space PBF particle positions.
// A compact smooth scalar kernel keeps the field zero at the sample-box edges.
// Output is unchanged on validation or capacity failure.
bool BuildLiquidSurfaceMesh(const std::vector<Particle>& particles,
                            const LiquidSurfaceMeshConfig& config,
                            LiquidSurfaceMeshData& output,
                            std::string* error = nullptr);

// Checks finite vertices, outward normals, valid non-degenerate triangles and
// two incident triangles on every undirected edge.
bool ValidateClosedLiquidSurface(const LiquidSurfaceMeshData& mesh,
                                 std::string* error = nullptr);

} // namespace prism::fluid

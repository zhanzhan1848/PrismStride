#include "Engine/Fluid/LiquidSurfaceMesh.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {
using prism::fluid::BuildLiquidSurfaceMesh;
using prism::fluid::LiquidSurfaceMeshConfig;
using prism::fluid::LiquidSurfaceMeshData;
using prism::fluid::LiquidConfig;
using prism::fluid::LiquidSolver;
using prism::fluid::Particle;
using prism::fluid::ValidateClosedLiquidSurface;

bool build_block(std::uint32_t side, LiquidSurfaceMeshData& mesh,
                 std::string& error) {
    std::vector<Particle> particles;
    particles.reserve(std::size_t(side) * side * side);
    for (std::uint32_t z = 0; z < side; ++z) {
        for (std::uint32_t y = 0; y < side; ++y) {
            for (std::uint32_t x = 0; x < side; ++x) {
                particles.push_back({
                    {-0.5f * float(side - 1) * 0.08f + float(x) * 0.08f,
                     0.5f + float(y) * 0.08f,
                     -0.5f * float(side - 1) * 0.08f + float(z) * 0.08f},
                    {0.0f, 0.0f, 0.0f},
                    0.512f});
            }
        }
    }
    LiquidSurfaceMeshConfig config;
    return BuildLiquidSurfaceMesh(particles, config, mesh, &error);
}

bool validate_moving_dense_release(std::string& error) {
    LiquidSolver solver;
    LiquidConfig solverConfig;
    solverConfig.bounds = {{-0.60f,0.0f,-0.60f},{0.60f,2.0f,0.60f}};
    solverConfig.smoothingRadiusMeters = 0.16f;
    solverConfig.particleRadiusMeters = 0.025f;
    solverConfig.maximumStepSeconds = 1.0f / 120.0f;
    if (!solver.Configure(solverConfig)) {
        error = "dense release solver configuration failed";
        return false;
    }

    std::vector<Particle> particles;
    particles.reserve(7u * 7u * 7u);
    for (std::uint32_t y = 0; y < 7; ++y) {
        for (std::uint32_t x = 0; x < 7; ++x) {
            for (std::uint32_t z = 0; z < 7; ++z) {
                particles.push_back({
                    {-0.51f + float(x) * 0.08f,
                     0.65f + float(y) * 0.08f,
                     -0.24f + float(z) * 0.08f},
                    {0.7f, 0.0f, 0.0f}, 0.512f});
            }
        }
    }
    if (!solver.AddParticles(particles)) {
        error = "dense release particles could not be seeded";
        return false;
    }

    LiquidSurfaceMeshConfig meshConfig;
    std::size_t minimumTriangles = std::numeric_limits<std::size_t>::max();
    std::size_t maximumTriangles = 0;
    for (std::uint32_t step = 0; step <= 192; ++step) {
        const float seconds = float(step) / 120.0f;
        if (step > 0 &&
            (!solver.SetObstacles({{{0.12f * std::sin(seconds), 0.22f, 0.0f}, 0.15f}}) ||
             !solver.Step(1.0f / 120.0f))) {
            error = "dense release solver step failed at frame " + std::to_string(step);
            return false;
        }

        LiquidSurfaceMeshData frameMesh;
        std::string frameError;
        if (!BuildLiquidSurfaceMesh(solver.particles(), meshConfig,
                                    frameMesh, &frameError) ||
            !ValidateClosedLiquidSurface(frameMesh, &frameError)) {
            error = "dense release surface failed at frame " +
                std::to_string(step) + ": " + frameError;
            return false;
        }
        minimumTriangles = std::min(minimumTriangles, frameMesh.indices.size() / 3);
        maximumTriangles = std::max(maximumTriangles, frameMesh.indices.size() / 3);
        for (const auto& vertex : frameMesh.vertices) {
            const float lengthSquared = vertex.normal[0] * vertex.normal[0] +
                                        vertex.normal[1] * vertex.normal[1] +
                                        vertex.normal[2] * vertex.normal[2];
            if (!std::isfinite(lengthSquared) ||
                std::abs(lengthSquared - 1.0f) > 1.0e-4f) {
                error = "dense release surface has a non-unit normal at frame " +
                    std::to_string(step);
                return false;
            }
        }
    }
    std::printf("moving release frames=193 triangles=[%zu,%zu] normals=unit closed=yes\n",
                minimumTriangles, maximumTriangles);
    return true;
}

std::vector<Particle> make_sheet_particles() {
    std::vector<Particle> particles;
    constexpr std::uint32_t side = 11;
    particles.reserve(side * side);
    for (std::uint32_t z = 0; z < side; ++z) {
        for (std::uint32_t x = 0; x < side; ++x) {
            particles.push_back({{-0.375f + float(x) * 0.075f, 0.60f,
                                  -0.375f + float(z) * 0.075f},
                                 {0.0f, 0.0f, 0.0f}, 0.512f});
        }
    }
    return particles;
}

std::vector<Particle> make_filament_particles() {
    std::vector<Particle> particles;
    for (std::uint32_t i = 0; i < 31; ++i) {
        particles.push_back({{-0.525f + float(i) * 0.035f, 0.60f, 0.0f},
                             {0.0f, 0.0f, 0.0f}, 0.512f});
    }
    return particles;
}

double mesh_volume(const LiquidSurfaceMeshData& mesh) {
    double volume = 0.0;
    for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
        const auto& a = mesh.vertices[mesh.indices[i]].positionMeters;
        const auto& b = mesh.vertices[mesh.indices[i + 1]].positionMeters;
        const auto& c = mesh.vertices[mesh.indices[i + 2]].positionMeters;
        volume += double(a[0]) * (double(b[1]) * c[2] - double(b[2]) * c[1]) +
                  double(a[1]) * (double(b[2]) * c[0] - double(b[0]) * c[2]) +
                  double(a[2]) * (double(b[0]) * c[1] - double(b[1]) * c[0]);
    }
    return std::abs(volume / 6.0);
}

std::array<float, 3> mesh_extent(const LiquidSurfaceMeshData& mesh) {
    std::array<float, 3> minimum{
        std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max()};
    std::array<float, 3> maximum{
        std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest()};
    for (const auto& vertex : mesh.vertices) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            minimum[axis] = std::min(minimum[axis], vertex.positionMeters[axis]);
            maximum[axis] = std::max(maximum[axis], vertex.positionMeters[axis]);
        }
    }
    return {maximum[0] - minimum[0], maximum[1] - minimum[1],
            maximum[2] - minimum[2]};
}

bool validate_opt_in_anisotropy(std::string& error) {
    LiquidSurfaceMeshConfig standard;
    standard.cellSizeMeters = 0.025f;
    standard.supportRadiusMeters = 0.14f;
    standard.isoValue = 0.65f;
    LiquidSurfaceMeshConfig high = standard;
    high.anisotropyStrength = 0.75f;

    for (const auto& [label, particles] : {
             std::pair{"sheet", make_sheet_particles()},
             std::pair{"filament", make_filament_particles()}}) {
        LiquidSurfaceMeshData isotropic, anisotropic;
        if (!BuildLiquidSurfaceMesh(particles, standard, isotropic, &error) ||
            !ValidateClosedLiquidSurface(isotropic, &error)) {
            error = std::string(label) + " isotropic mesh: " + error;
            return false;
        }
        if (!BuildLiquidSurfaceMesh(particles, high, anisotropic, &error) ||
            !ValidateClosedLiquidSurface(anisotropic, &error)) {
            error = std::string(label) + " anisotropic mesh: " + error;
            return false;
        }
        for (const auto& vertex : anisotropic.vertices) {
            if (!std::isfinite(vertex.normalThicknessMeters) ||
                vertex.normalThicknessMeters <= 0.0f) {
                error = std::string(label) + " anisotropic mesh has invalid thickness";
                return false;
            }
        }
        const auto standardExtent = mesh_extent(isotropic);
        const auto highExtent = mesh_extent(anisotropic);
        const double standardVolume = mesh_volume(isotropic);
        const double highVolume = mesh_volume(anisotropic);
        std::printf("anisotropy %s extent=(%.3f,%.3f,%.3f)->(%.3f,%.3f,%.3f) volume=%.5f->%.5f\n",
                    label, standardExtent[0], standardExtent[1], standardExtent[2],
                    highExtent[0], highExtent[1], highExtent[2],
                    standardVolume, highVolume);
        if (!(standardVolume > 0.0) || !(highVolume > 0.0) ||
            !std::isfinite(standardVolume) || !std::isfinite(highVolume) ||
            highVolume / standardVolume < 0.60 ||
            highVolume / standardVolume > 1.40) {
            error = std::string(label) + " reconstructed volume changed excessively";
            return false;
        }
        if (std::string(label) == "sheet" &&
            !(highExtent[1] < standardExtent[1] * 0.90f)) {
            error = "anisotropic sheet did not become thinner than isotropic sheet";
            return false;
        }
        if (std::string(label) == "filament" &&
            !(highExtent[0] > standardExtent[0] * 1.05f)) {
            error = "anisotropic filament did not extend along its particle direction";
            return false;
        }
    }

    const std::vector<Particle> isolated{{{0.0f, 0.6f, 0.0f},
                                          {0.0f, 0.0f, 0.0f}, 0.512f}};
    LiquidSurfaceMeshData standardIsolated, highIsolated;
    if (!BuildLiquidSurfaceMesh(isolated, standard, standardIsolated, &error) ||
        !BuildLiquidSurfaceMesh(isolated, high, highIsolated, &error) ||
        !ValidateClosedLiquidSurface(highIsolated, &error)) {
        error = "isolated particle reconstruction: " + error;
        return false;
    }
    const auto standardExtent = mesh_extent(standardIsolated);
    const auto highExtent = mesh_extent(highIsolated);
    const double standardVolume = mesh_volume(standardIsolated);
    const double highVolume = mesh_volume(highIsolated);
    if (std::abs(highExtent[0] - standardExtent[0]) > 0.06f ||
        std::abs(highExtent[1] - standardExtent[1]) > 0.06f ||
        std::abs(highExtent[2] - standardExtent[2]) > 0.06f ||
        highVolume / standardVolume < 0.75 || highVolume / standardVolume > 1.25) {
        error = "isolated particle did not retain the isotropic fallback shape";
        return false;
    }

    // Dense, near-isotropic interiors that exceed the neighborhood budget
    // must use the isotropic kernel instead of a traversal-order biased sample.
    std::vector<Particle> denseVolume;
    for (std::uint32_t z = 0; z < 7; ++z) {
        for (std::uint32_t y = 0; y < 7; ++y) {
            for (std::uint32_t x = 0; x < 7; ++x) {
                denseVolume.push_back({{-0.24f + float(x) * 0.08f,
                                        0.36f + float(y) * 0.08f,
                                        -0.24f + float(z) * 0.08f},
                                       {0.0f, 0.0f, 0.0f}, 0.512f});
            }
        }
    }
    LiquidSurfaceMeshData standardDense, highDense;
    if (!BuildLiquidSurfaceMesh(denseVolume, standard, standardDense, &error) ||
        !BuildLiquidSurfaceMesh(denseVolume, high, highDense, &error) ||
        !ValidateClosedLiquidSurface(highDense, &error)) {
        error = "dense volume reconstruction: " + error;
        return false;
    }
    const auto standardDenseExtent = mesh_extent(standardDense);
    const auto highDenseExtent = mesh_extent(highDense);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (std::abs(highDenseExtent[axis] - standardDenseExtent[axis]) > 0.07f) {
            error = "dense isotropic volume acquired a directional extent bias";
            return false;
        }
    }
    return true;
}
} // namespace

int main() {
    LiquidSurfaceMeshData sparse{};
    std::string error;
    if (!build_block(3, sparse, error) ||
        !ValidateClosedLiquidSurface(sparse, &error)) {
        std::fprintf(stderr, "3x3x3 liquid surface: %s\n", error.c_str());
        return 1;
    }
    if (sparse.vertices.size() < 100 ||
        sparse.indices.size() / 3 < 100) {
        std::fprintf(stderr, "3x3x3 liquid surface is unexpectedly sparse\n");
        return 2;
    }

    LiquidSurfaceMeshData dense{};
    if (!build_block(7, dense, error) ||
        !ValidateClosedLiquidSurface(dense, &error)) {
        std::fprintf(stderr, "7x7x7 liquid surface: %s\n", error.c_str());
        return 3;
    }
    if (dense.vertices.size() <= sparse.vertices.size() ||
        dense.indices.size() <= sparse.indices.size()) {
        std::fprintf(stderr, "dense liquid surface did not add geometry\n");
        return 4;
    }
    std::size_t outwardTopNormals = 0;
    std::size_t outwardBottomNormals = 0;
    bool measuredBlockInterior = false;
    for (const auto& vertex : dense.vertices) {
        const float lengthSquared = vertex.normal[0] * vertex.normal[0] +
                                    vertex.normal[1] * vertex.normal[1] +
                                    vertex.normal[2] * vertex.normal[2];
        if (!std::isfinite(lengthSquared) || std::abs(lengthSquared - 1.0f) > 1.0e-4f) {
            std::fprintf(stderr, "liquid vertex has a non-unit normal\n");
            return 5;
        }
        if (vertex.positionMeters[1] > 0.96f && vertex.normal[1] > 0.0f)
            ++outwardTopNormals;
        if (vertex.positionMeters[1] < 0.52f && vertex.normal[1] < 0.0f)
            ++outwardBottomNormals;
        if (!std::isfinite(vertex.normalThicknessMeters) || vertex.normalThicknessMeters <= 0.0f)
            return 8;
        if (vertex.normal[1] > 0.98f && std::abs(vertex.positionMeters[0]) < 0.12f &&
            std::abs(vertex.positionMeters[2]) < 0.12f &&
            vertex.normalThicknessMeters > 0.44f && vertex.normalThicknessMeters < 0.68f)
            measuredBlockInterior = true;
    }
    if (!measuredBlockInterior) {
        std::fprintf(stderr, "liquid transmission did not span the measured block interior\n");
        return 8;
    }
    if (outwardTopNormals == 0 || outwardBottomNormals == 0) {
        std::fprintf(stderr, "liquid top/bottom normals do not point out of the surface\n");
        return 7;
    }
    if (!validate_moving_dense_release(error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 6;
    }
    if (!validate_opt_in_anisotropy(error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 9;
    }

    std::printf("sparse particles=27 vertices=%zu triangles=%zu\n",
                sparse.vertices.size(), sparse.indices.size() / 3);
    std::printf("dense particles=343 vertices=%zu triangles=%zu outwardNormals(top/bottom)=%zu/%zu\n",
                dense.vertices.size(), dense.indices.size() / 3,
                outwardTopNormals, outwardBottomNormals);
    return 0;
}

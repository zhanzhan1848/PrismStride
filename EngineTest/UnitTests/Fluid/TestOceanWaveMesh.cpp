#include "Engine/Fluid/OceanWaveMesh.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace prism::fluid;

namespace {

bool finite_vertex(const LiquidSurfaceVertex& vertex) {
    for (float value : vertex.positionMeters) if (!std::isfinite(value)) return false;
    for (float value : vertex.normal) if (!std::isfinite(value)) return false;
    for (float value : vertex.uv) if (!std::isfinite(value)) return false;
    return std::isfinite(vertex.normalThicknessMeters);
}

} // namespace

int main() {
    OceanWaveMeshConfig config;
    std::string error;
    OceanWaveMesh ocean;
    if (!ocean.Configure(config, error) || !ocean.Update(kOceanReferenceWaves, 0.0, error)) return 1;
    const auto& first = ocean.data();
    const std::uint32_t columns = static_cast<std::uint32_t>(
        std::ceil(config.widthMeters / config.sampleSpacingMeters)) + 1;
    const std::uint32_t rows = static_cast<std::uint32_t>(
        std::ceil(config.lengthMeters / config.sampleSpacingMeters)) + 1;
    if (first.vertices.size() != std::size_t(columns) * rows ||
        first.indices.size() != std::size_t(columns - 1) * (rows - 1) * 6) return 2;
    std::vector<Vec3> initialPositions;
    initialPositions.reserve(first.vertices.size());
    for (const auto& vertex : first.vertices) initialPositions.push_back(vertex.positionMeters);

    for (const auto& vertex : first.vertices) {
        if (!finite_vertex(vertex) || vertex.normal[1] <= 0.0f ||
            vertex.uv[0] < 0.0f || vertex.uv[0] > 1.0f ||
            vertex.uv[1] < 0.0f || vertex.uv[1] > 1.0f) return 3;
        const float magnitude = std::sqrt(vertex.normal[0] * vertex.normal[0] +
                                          vertex.normal[1] * vertex.normal[1] +
                                          vertex.normal[2] * vertex.normal[2]);
        if (std::abs(magnitude - 1.0f) > 1.0e-4f) return 4;
    }

    for (std::size_t i = 0; i < first.indices.size(); i += 3) {
        const auto& a = first.vertices[first.indices[i]].positionMeters;
        const auto& b = first.vertices[first.indices[i + 1]].positionMeters;
        const auto& c = first.vertices[first.indices[i + 2]].positionMeters;
        const float abX = b[0] - a[0], abY = b[1] - a[1], abZ = b[2] - a[2];
        const float acX = c[0] - a[0], acY = c[1] - a[1], acZ = c[2] - a[2];
        const float normalY = abZ * acX - abX * acZ;
        if (normalY <= 0.0f) return 5;
        (void)abY;
        (void)acY;
    }

    const auto* indices = first.indices.data();
    const auto indexCount = first.indices.size();
    const auto initialBounds = first.sampleBounds;
    if (!ocean.Update(kOceanReferenceWaves, 1.25, error)) return 6;
    const auto& later = ocean.data();
    if (later.indices.data() != indices || later.indices.size() != indexCount) return 10;
    bool moved = false;
    Vec3 minimum{INFINITY, INFINITY, INFINITY};
    Vec3 maximum{-INFINITY, -INFINITY, -INFINITY};
    for (std::size_t i = 0; i < later.vertices.size(); ++i) {
        moved |= initialPositions[i] != later.vertices[i].positionMeters;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            minimum[axis] = std::min(minimum[axis], later.vertices[i].positionMeters[axis]);
            maximum[axis] = std::max(maximum[axis], later.vertices[i].positionMeters[axis]);
        }
    }
    if (!moved) return 7;
    if (later.sampleBounds.minimum != minimum || later.sampleBounds.maximum != maximum ||
        later.sampleBounds.minimum == initialBounds.minimum) return 11;

    OceanFlowMap currents{-8.0f, 8.0f, -8.0f, 8.0f,
        {{{-0.04f, 0.0f}, {0.04f, 0.01f}, {-0.03f, 0.02f}, {0.05f, 0.03f}}}};
    config.flowXMetersPerSecond = 0.15f;
    OceanWaveMesh withFlow;
    if (!withFlow.Configure(config, error) ||
        !withFlow.Update(kOceanReferenceWaves, 1.25, error, &currents)) return 8;
    if (withFlow.data().vertices.size() != first.vertices.size()) return 9;

    const auto unchanged = later.vertices.front().positionMeters;
    const OceanWave overturning{0.5f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f};
    if (ocean.Update({&overturning, 1}, 0.0, error) ||
        later.vertices.front().positionMeters != unchanged || error.empty()) return 10;

    OceanWaveMesh highQuality;
    const auto& highConfig = kOceanHighQualityMeshConfig;
    if (!highQuality.Configure(highConfig, error) ||
        !highQuality.Update(kOceanHighQualityWaves, 0.0, error)) return 12;
    const auto highCell = std::max(highConfig.widthMeters / float(
        std::ceil(highConfig.widthMeters / highConfig.sampleSpacingMeters)),
        highConfig.lengthMeters / float(
        std::ceil(highConfig.lengthMeters / highConfig.sampleSpacingMeters)));
    const auto shortestWave = std::min_element(kOceanHighQualityWaves.begin(),
        kOceanHighQualityWaves.end(), [](const auto& a, const auto& b) {
            return a.wavelength < b.wavelength;
        });
    if (highQuality.data().vertices.size() < first.vertices.size() * 3.8 ||
        shortestWave == kOceanHighQualityWaves.end() ||
        shortestWave->wavelength / highCell < 4.9f) return 13;
    bool foundHighBandDetail = false;
    for (std::size_t i = 0; i < first.vertices.size(); ++i) {
        const float x = -0.5f * config.widthMeters +
            float(i % columns) * config.widthMeters / float(columns - 1);
        const float z = -0.5f * config.lengthMeters +
            float(i / columns) * config.lengthMeters / float(rows - 1);
        OceanSample standard{}, detailed{};
        if (!SampleOcean(kOceanReferenceWaves, config.waterDepthMeters,
                         config.flowXMetersPerSecond, config.flowZMetersPerSecond,
                         x, z, 0.0, standard) ||
            !SampleOcean(kOceanHighQualityWaves, highConfig.waterDepthMeters,
                         highConfig.flowXMetersPerSecond, highConfig.flowZMetersPerSecond,
                         x, z, 0.0, detailed)) return 14;
        foundHighBandDetail |= std::abs(detailed.position[1] - standard.position[1]) > 0.001f;
    }
    if (!foundHighBandDetail) return 15;
    return 0;
}

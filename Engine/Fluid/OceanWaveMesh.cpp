#include "Engine/Fluid/OceanWaveMesh.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace prism::fluid {
namespace {

bool valid_config(const OceanWaveMeshConfig& config) {
    return std::isfinite(config.widthMeters) && config.widthMeters > 0.0f &&
           std::isfinite(config.lengthMeters) && config.lengthMeters > 0.0f &&
           std::isfinite(config.sampleSpacingMeters) && config.sampleSpacingMeters > 0.0f &&
           std::isfinite(config.waterDepthMeters) && config.waterDepthMeters > 0.0f &&
           std::isfinite(config.flowXMetersPerSecond) &&
           std::isfinite(config.flowZMetersPerSecond) && config.maximumVertices >= 4;
}

bool fail(std::string& error, const char* message) {
    error = message;
    return false;
}

} // namespace

bool OceanWaveMesh::Configure(const OceanWaveMeshConfig& config, std::string& error) {
    if (!valid_config(config)) return fail(error, "Invalid ocean wave mesh configuration");

    const double columnsDouble = std::ceil(double(config.widthMeters) /
                                            config.sampleSpacingMeters) + 1.0;
    const double rowsDouble = std::ceil(double(config.lengthMeters) /
                                         config.sampleSpacingMeters) + 1.0;
    if (columnsDouble < 2.0 || rowsDouble < 2.0 ||
        columnsDouble > config.maximumVertices || rowsDouble > config.maximumVertices)
        return fail(error, "Ocean wave mesh exceeds its vertex capacity");

    const auto columns = static_cast<std::uint32_t>(columnsDouble);
    const auto rows = static_cast<std::uint32_t>(rowsDouble);
    const std::uint64_t vertexCount = std::uint64_t(columns) * rows;
    const std::uint64_t indexCount = std::uint64_t(columns - 1) * (rows - 1) * 6;
    if (vertexCount > config.maximumVertices ||
        vertexCount > std::numeric_limits<std::uint32_t>::max() ||
        indexCount > std::numeric_limits<std::uint32_t>::max())
        return fail(error, "Ocean wave mesh exceeds its vertex capacity");

    OceanWaveMeshConfig nextConfig = config;
    LiquidSurfaceMeshData nextMesh;
    std::vector<LiquidSurfaceVertex> nextVertices;
    nextMesh.vertices.resize(static_cast<std::size_t>(vertexCount));
    nextMesh.indices.reserve(static_cast<std::size_t>(indexCount));
    nextVertices.resize(static_cast<std::size_t>(vertexCount));
    for (std::uint32_t z = 0; z + 1 < rows; ++z) {
        for (std::uint32_t x = 0; x + 1 < columns; ++x) {
            const std::uint32_t a = z * columns + x;
            const std::uint32_t b = a + 1;
            const std::uint32_t c = a + columns;
            const std::uint32_t d = c + 1;
            // The grid's +X then +Z winding points toward +Y.
            nextMesh.indices.insert(nextMesh.indices.end(), {a, c, b, b, c, d});
        }
    }

    nextMesh.cellSizeMeters = std::max(config.widthMeters / float(columns - 1),
                                       config.lengthMeters / float(rows - 1));
    nextMesh.isoValue = 0.0f;
    nextMesh.sampleBounds.minimum = {-0.5f * config.widthMeters, 0.0f,
                                     -0.5f * config.lengthMeters};
    nextMesh.sampleBounds.maximum = {0.5f * config.widthMeters, 0.0f,
                                     0.5f * config.lengthMeters};

    config_ = nextConfig;
    mesh_ = std::move(nextMesh);
    nextVertices_ = std::move(nextVertices);
    columns_ = columns;
    rows_ = rows;
    stepX_ = config.widthMeters / float(columns - 1);
    stepZ_ = config.lengthMeters / float(rows - 1);
    configured_ = true;
    error.clear();
    return true;
}

bool OceanWaveMesh::Update(std::span<const OceanWave> waves, double seconds,
                           std::string& error, const OceanFlowMap* flowMap) {
    if (!configured_) return fail(error, "Ocean wave mesh is not configured");
    if (waves.empty() || !std::isfinite(seconds))
        return fail(error, "Invalid ocean wave update");

    Vec3 minimum{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                 std::numeric_limits<float>::max()};
    Vec3 maximum{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                 std::numeric_limits<float>::lowest()};
    for (std::uint32_t zIndex = 0; zIndex < rows_; ++zIndex) {
        const float z = -0.5f * config_.lengthMeters + float(zIndex) * stepZ_;
        for (std::uint32_t xIndex = 0; xIndex < columns_; ++xIndex) {
            const float x = -0.5f * config_.widthMeters + float(xIndex) * stepX_;
            OceanSample sample{};
            if (!SampleOcean(waves, config_.waterDepthMeters,
                             config_.flowXMetersPerSecond, config_.flowZMetersPerSecond,
                             x, z, seconds, sample, flowMap))
                return fail(error, "Ocean wave spectrum produced an invalid sample");
            const std::array<float, 2> uv{float(xIndex) / float(columns_ - 1),
                                          float(zIndex) / float(rows_ - 1)};
            const std::size_t index = std::size_t(zIndex) * columns_ + xIndex;
            nextVertices_[index] = {sample.position, sample.normal, uv, 0.0f};
            for (std::size_t axis = 0; axis < 3; ++axis) {
                minimum[axis] = std::min(minimum[axis], sample.position[axis]);
                maximum[axis] = std::max(maximum[axis], sample.position[axis]);
            }
        }
    }

    mesh_.vertices.swap(nextVertices_);
    mesh_.sampleBounds.minimum = minimum;
    mesh_.sampleBounds.maximum = maximum;
    error.clear();
    return true;
}

} // namespace prism::fluid

#include "Engine/Fluid/LiquidSurfaceMesh.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>

namespace prism::fluid {
namespace {

struct GridShape {
    Vec3 minimum{};
    Vec3 maximum{};
    std::array<std::uint32_t, 3> dimensions{};
    std::size_t sampleCount{0};
};

struct NeighborCell {
    std::int64_t x{}, y{}, z{};
    bool operator==(const NeighborCell&) const = default;
};

struct NeighborCellHash {
    std::size_t operator()(const NeighborCell& cell) const noexcept {
        std::uint64_t hash = std::uint64_t(cell.x) * 0x9e3779b185ebca87ull;
        hash ^= std::uint64_t(cell.y) * 0xc2b2ae3d27d4eb4full;
        hash ^= std::uint64_t(cell.z) * 0x165667b19e3779f9ull;
        hash ^= hash >> 29;
        return static_cast<std::size_t>(hash);
    }
};

struct ParticleKernel {
    std::array<Vec3, 3> axes{{
        Vec3{1.0f, 0.0f, 0.0f},
        Vec3{0.0f, 1.0f, 0.0f},
        Vec3{0.0f, 0.0f, 1.0f}}};
    Vec3 scale{1.0f, 1.0f, 1.0f};
};

struct EdgeKey {
    std::uint32_t a{0};
    std::uint32_t b{0};
    bool operator==(const EdgeKey&) const = default;
};

struct EdgeKeyHash {
    std::size_t operator()(const EdgeKey& key) const noexcept {
        const std::uint64_t value = (std::uint64_t(key.a) << 32) | key.b;
        return std::hash<std::uint64_t>{}(value);
    }
};

bool finite_vec(const Vec3& value) {
    return std::isfinite(value[0]) && std::isfinite(value[1]) &&
           std::isfinite(value[2]);
}

bool fail(std::string* error, const char* reason) {
    if (error) *error = reason;
    return false;
}

std::size_t index_of(const GridShape& grid, std::uint32_t x,
                     std::uint32_t y, std::uint32_t z) {
    return (std::size_t(z) * grid.dimensions[1] + y) * grid.dimensions[0] + x;
}

NeighborCell neighbor_cell(const Vec3& position, const Vec3& origin, float width) {
    return {static_cast<std::int64_t>(std::floor((position[0] - origin[0]) / width)),
            static_cast<std::int64_t>(std::floor((position[1] - origin[1]) / width)),
            static_cast<std::int64_t>(std::floor((position[2] - origin[2]) / width))};
}

ParticleKernel fit_particle_kernel(const std::vector<Particle>& particles,
                                   const std::vector<std::uint32_t>& nearby,
                                   float strength) {
    ParticleKernel result;
    if (strength <= 0.0f || nearby.size() < 8) return result;

    Vec3 center{};
    for (std::uint32_t index : nearby) {
        for (std::size_t axis = 0; axis < 3; ++axis)
            center[axis] += particles[index].position[axis];
    }
    for (float& component : center) component /= float(nearby.size());

    double covariance[3][3]{};
    for (std::uint32_t index : nearby) {
        Vec3 offset{};
        for (std::size_t axis = 0; axis < 3; ++axis)
            offset[axis] = particles[index].position[axis] - center[axis];
        for (std::size_t row = 0; row < 3; ++row)
            for (std::size_t column = row; column < 3; ++column)
                covariance[row][column] += double(offset[row]) * offset[column];
    }
    const double inverseCount = 1.0 / double(nearby.size());
    for (std::size_t row = 0; row < 3; ++row)
        for (std::size_t column = row; column < 3; ++column)
            covariance[row][column] *= inverseCount;
    for (std::size_t row = 0; row < 3; ++row)
        for (std::size_t column = row + 1; column < 3; ++column)
            covariance[column][row] = covariance[row][column];

    double eigenvectors[3][3]{{1.0, 0.0, 0.0},
                              {0.0, 1.0, 0.0},
                              {0.0, 0.0, 1.0}};
    constexpr std::array<std::array<std::size_t, 2>, 3> pairs{{
        {{0, 1}}, {{0, 2}}, {{1, 2}}}};
    for (int sweep = 0; sweep < 10; ++sweep) {
        for (const auto& pair : pairs) {
            const std::size_t p = pair[0], q = pair[1];
            const double offDiagonal = covariance[p][q];
            if (std::abs(offDiagonal) <= 1.0e-14) continue;
            const double tau = (covariance[q][q] - covariance[p][p]) /
                               (2.0 * offDiagonal);
            const double sign = tau < 0.0 ? -1.0 : 1.0;
            const double tangent = sign /
                (std::abs(tau) + std::sqrt(1.0 + tau * tau));
            const double cosine = 1.0 / std::sqrt(1.0 + tangent * tangent);
            const double sine = tangent * cosine;
            const double pp = covariance[p][p], qq = covariance[q][q];
            covariance[p][p] = pp - tangent * offDiagonal;
            covariance[q][q] = qq + tangent * offDiagonal;
            covariance[p][q] = covariance[q][p] = 0.0;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                if (axis != p && axis != q) {
                    const double ap = covariance[axis][p];
                    const double aq = covariance[axis][q];
                    covariance[axis][p] = covariance[p][axis] = cosine * ap - sine * aq;
                    covariance[axis][q] = covariance[q][axis] = sine * ap + cosine * aq;
                }
                const double vp = eigenvectors[axis][p];
                const double vq = eigenvectors[axis][q];
                eigenvectors[axis][p] = cosine * vp - sine * vq;
                eigenvectors[axis][q] = sine * vp + cosine * vq;
            }
        }
    }

    std::array<std::size_t, 3> order{0, 1, 2};
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return covariance[a][a] > covariance[b][b];
    });
    const double largest = std::max(0.0, covariance[order[0]][order[0]]);
    const double smallest = std::max(0.0, covariance[order[2]][order[2]]);
    if (!(largest > 1.0e-10) || smallest > 0.55 * largest) return result;

    std::array<double, 3> logarithmicScale{};
    double meanLog = 0.0;
    const double floorEigenvalue = std::max(smallest, largest * 0.02);
    for (std::size_t axis = 0; axis < 3; ++axis)
        meanLog += std::log(std::max(covariance[order[axis]][order[axis]],
                                     floorEigenvalue));
    meanLog /= 3.0;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const double eigenvalue = std::max(covariance[order[axis]][order[axis]],
                                           floorEigenvalue);
        logarithmicScale[axis] = 0.5 * strength * (std::log(eigenvalue) - meanLog);
    }

    constexpr double minimumLogScale = -0.48;
    constexpr double maximumLogScale = 0.40;
    double low = -2.0, high = 2.0;
    for (int iteration = 0; iteration < 28; ++iteration) {
        const double offset = 0.5 * (low + high);
        double sum = 0.0;
        for (double value : logarithmicScale)
            sum += std::clamp(value - offset, minimumLogScale, maximumLogScale);
        if (sum > 0.0) low = offset;
        else high = offset;
    }
    const double offset = 0.5 * (low + high);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        result.scale[axis] = float(std::exp(std::clamp(
            logarithmicScale[axis] - offset, minimumLogScale, maximumLogScale)));
        for (std::size_t component = 0; component < 3; ++component)
            result.axes[axis][component] = float(eigenvectors[component][order[axis]]);
    }
    return result;
}

std::vector<ParticleKernel> build_particle_kernels(
    const std::vector<Particle>& particles, const LiquidSurfaceMeshConfig& config,
    const GridShape& grid) {
    std::vector<ParticleKernel> kernels(particles.size());
    if (config.anisotropyStrength <= 0.0f) return kernels;

    const float neighborhoodRadius = 2.0f * config.supportRadiusMeters;
    std::unordered_map<NeighborCell, std::vector<std::uint32_t>, NeighborCellHash> cells;
    cells.reserve(particles.size() * 2);
    for (std::uint32_t index = 0; index < particles.size(); ++index)
        cells[neighbor_cell(particles[index].position, grid.minimum,
                            neighborhoodRadius)].push_back(index);

    const float neighborhoodSquared = neighborhoodRadius * neighborhoodRadius;
    constexpr std::size_t maximumKernelNeighbors = 128;
    std::vector<std::uint32_t> nearby;
    nearby.reserve(maximumKernelNeighbors);
    for (std::uint32_t index = 0; index < particles.size(); ++index) {
        nearby.clear();
        bool neighborhoodOverflow = false;
        const NeighborCell center = neighbor_cell(particles[index].position,
                                                   grid.minimum, neighborhoodRadius);
        for (std::int64_t z = center.z - 1; z <= center.z + 1 && !neighborhoodOverflow; ++z) {
            for (std::int64_t y = center.y - 1; y <= center.y + 1 && !neighborhoodOverflow; ++y) {
                for (std::int64_t x = center.x - 1; x <= center.x + 1 && !neighborhoodOverflow; ++x) {
                    const auto found = cells.find({x, y, z});
                    if (found == cells.end()) continue;
                    const auto& bucket = found->second;
                    // Saturated neighborhoods fall back to the isotropic kernel.
                    // Truncating them would make hash traversal order look like a
                    // preferred direction in a uniform dense volume.
                    if (bucket.size() > maximumKernelNeighbors) {
                        neighborhoodOverflow = true;
                        break;
                    }
                    for (std::uint32_t candidate : bucket) {
                        const Vec3& a = particles[index].position;
                        const Vec3& b = particles[candidate].position;
                        const float dx = a[0] - b[0];
                        const float dy = a[1] - b[1];
                        const float dz = a[2] - b[2];
                        if (dx * dx + dy * dy + dz * dz >= neighborhoodSquared)
                            continue;
                        if (nearby.size() == maximumKernelNeighbors) {
                            neighborhoodOverflow = true;
                            break;
                        }
                        nearby.push_back(candidate);
                    }
                }
            }
        }
        if (neighborhoodOverflow) {
            kernels[index] = ParticleKernel{};
            continue;
        }
        std::sort(nearby.begin(), nearby.end());
        kernels[index] = fit_particle_kernel(particles, nearby,
                                              config.anisotropyStrength);
    }
    return kernels;
}

bool make_grid(const std::vector<Particle>& particles,
               const LiquidSurfaceMeshConfig& config,
               GridShape& grid) {
    const float maximumScale = config.anisotropyStrength > 0.0f ? 1.5f : 1.0f;
    const float margin = config.supportRadiusMeters * maximumScale +
                         config.cellSizeMeters * 2.0f;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        float minimum = std::numeric_limits<float>::max();
        float maximum = std::numeric_limits<float>::lowest();
        for (const Particle& particle : particles) {
            minimum = std::min(minimum, particle.position[axis]);
            maximum = std::max(maximum, particle.position[axis]);
        }
        grid.minimum[axis] = minimum - margin;
        grid.maximum[axis] = maximum + margin;
        const double intervals = std::ceil(
            (double(grid.maximum[axis]) - grid.minimum[axis]) /
            config.cellSizeMeters);
        if (!std::isfinite(intervals) || intervals < 1.0 ||
            intervals >= std::numeric_limits<std::uint32_t>::max()) return false;
        grid.dimensions[axis] = static_cast<std::uint32_t>(intervals) + 1;
    }

    const std::uint64_t maximumSamples = config.maximumGridSamples;
    std::uint64_t count = grid.dimensions[0];
    if (count > maximumSamples / grid.dimensions[1]) return false;
    count *= grid.dimensions[1];
    if (count > maximumSamples / grid.dimensions[2]) return false;
    count *= grid.dimensions[2];
    if (count > std::numeric_limits<std::uint32_t>::max()) return false;
    grid.sampleCount = static_cast<std::size_t>(count);
    return true;
}

void accumulate_field(const std::vector<Particle>& particles,
                      const LiquidSurfaceMeshConfig& config,
                      const GridShape& grid,
                      const std::vector<ParticleKernel>& kernels,
                      std::vector<float>& field) {
    const float inverseCell = 1.0f / config.cellSizeMeters;
    const float radiusSquared = config.supportRadiusMeters *
                                config.supportRadiusMeters;

    for (std::size_t particleIndex = 0; particleIndex < particles.size(); ++particleIndex) {
        const Particle& particle = particles[particleIndex];
        const ParticleKernel& particleKernel = kernels[particleIndex];
        const Vec3 supportRadii{
            config.supportRadiusMeters * particleKernel.scale[0],
            config.supportRadiusMeters * particleKernel.scale[1],
            config.supportRadiusMeters * particleKernel.scale[2]};
        const std::int32_t reachX = static_cast<std::int32_t>(
            std::ceil(supportRadii[0] * inverseCell));
        const std::int32_t reachY = static_cast<std::int32_t>(
            std::ceil(supportRadii[1] * inverseCell));
        const std::int32_t reachZ = static_cast<std::int32_t>(
            std::ceil(supportRadii[2] * inverseCell));
        std::array<std::int32_t, 3> center{};
        for (std::size_t axis = 0; axis < 3; ++axis) {
            center[axis] = static_cast<std::int32_t>(std::lround(
                (particle.position[axis] - grid.minimum[axis]) * inverseCell));
        }
        const std::int32_t lowX = std::max(0, center[0] - reachX);
        const std::int32_t lowY = std::max(0, center[1] - reachY);
        const std::int32_t lowZ = std::max(0, center[2] - reachZ);
        const std::int32_t highX = std::min(
            std::int32_t(grid.dimensions[0]) - 1, center[0] + reachX);
        const std::int32_t highY = std::min(
            std::int32_t(grid.dimensions[1]) - 1, center[1] + reachY);
        const std::int32_t highZ = std::min(
            std::int32_t(grid.dimensions[2]) - 1, center[2] + reachZ);

        for (std::int32_t z = lowZ; z <= highZ; ++z) {
            for (std::int32_t y = lowY; y <= highY; ++y) {
                for (std::int32_t x = lowX; x <= highX; ++x) {
                    const float dx = grid.minimum[0] + float(x) *
                        config.cellSizeMeters - particle.position[0];
                    const float dy = grid.minimum[1] + float(y) *
                        config.cellSizeMeters - particle.position[1];
                    const float dz = grid.minimum[2] + float(z) *
                        config.cellSizeMeters - particle.position[2];
                    float normalizedDistance = 0.0f;
                    if (config.anisotropyStrength <= 0.0f ||
                        particleKernel.scale == Vec3{1.0f, 1.0f, 1.0f}) {
                        const float distanceSquared = dx * dx + dy * dy + dz * dz;
                        if (distanceSquared >= radiusSquared) continue;
                        normalizedDistance = distanceSquared / radiusSquared;
                    } else {
                        for (std::size_t axis = 0; axis < 3; ++axis) {
                            const Vec3& direction = particleKernel.axes[axis];
                            const float projection = dx * direction[0] +
                                dy * direction[1] + dz * direction[2];
                            const float radius = supportRadii[axis];
                            normalizedDistance += projection * projection / (radius * radius);
                        }
                        if (normalizedDistance >= 1.0f) continue;
                    }
                    const float remaining = 1.0f - normalizedDistance;
                    const float kernel = remaining * remaining * remaining;
                    field[index_of(grid, std::uint32_t(x), std::uint32_t(y),
                                   std::uint32_t(z))] += kernel;
                }
            }
        }
    }
}

void perturb_iso_ties(std::vector<float>& field, float isoValue) {
    const float epsilon = std::max(1.0e-6f, std::abs(isoValue) * 1.0e-5f);
    for (std::size_t node = 0; node < field.size(); ++node) {
        if (std::abs(field[node] - isoValue) > epsilon) continue;
        std::uint32_t hash = static_cast<std::uint32_t>(node) * 0x9e3779b9u;
        hash ^= hash >> 16u;
        hash *= 0x7feb352du;
        hash ^= hash >> 15u;
        field[node] = isoValue + ((hash & 1u) ? epsilon : -epsilon);
    }
}

std::vector<Vec3> compute_gradients(const GridShape& grid,
                                    const std::vector<float>& field,
                                    float cellSize) {
    std::vector<Vec3> gradients(grid.sampleCount);
    const std::uint32_t xSize = grid.dimensions[0];
    const std::uint32_t ySize = grid.dimensions[1];
    const std::uint32_t zSize = grid.dimensions[2];

    for (std::uint32_t z = 0; z < zSize; ++z) {
        for (std::uint32_t y = 0; y < ySize; ++y) {
            for (std::uint32_t x = 0; x < xSize; ++x) {
                const std::uint32_t xLow = x == 0 ? x : x - 1;
                const std::uint32_t xHigh = std::min(x + 1, xSize - 1);
                const std::uint32_t yLow = y == 0 ? y : y - 1;
                const std::uint32_t yHigh = std::min(y + 1, ySize - 1);
                const std::uint32_t zLow = z == 0 ? z : z - 1;
                const std::uint32_t zHigh = std::min(z + 1, zSize - 1);
                const float xSpan = float(xHigh - xLow) * cellSize;
                const float ySpan = float(yHigh - yLow) * cellSize;
                const float zSpan = float(zHigh - zLow) * cellSize;
                const std::size_t index = index_of(grid, x, y, z);
                gradients[index] = {
                    xSpan > 0.0f ? (field[index_of(grid, xHigh, y, z)] -
                                    field[index_of(grid, xLow, y, z)]) / xSpan : 0.0f,
                    ySpan > 0.0f ? (field[index_of(grid, x, yHigh, z)] -
                                    field[index_of(grid, x, yLow, z)]) / ySpan : 0.0f,
                    zSpan > 0.0f ? (field[index_of(grid, x, y, zHigh)] -
                                    field[index_of(grid, x, y, zLow)]) / zSpan : 0.0f
                };
            }
        }
    }
    return gradients;
}

bool normalize(Vec3& value) {
    const float magnitudeSquared = value[0] * value[0] +
                                   value[1] * value[1] +
                                   value[2] * value[2];
    if (!std::isfinite(magnitudeSquared) || magnitudeSquared < 1.0e-16f)
        return false;
    const float inverseLength = 1.0f / std::sqrt(magnitudeSquared);
    for (float& component : value) component *= inverseLength;
    return true;
}

struct SurfaceBuilder {
    const GridShape& grid;
    const std::vector<float>& field;
    const std::vector<Vec3>& gradients;
    const LiquidSurfaceMeshConfig& config;
    LiquidSurfaceMeshData& mesh;
    std::unordered_map<EdgeKey, std::uint32_t, EdgeKeyHash> edgeVertices;

    // Intersect the opposite isosurface in the nearest grid-axis direction.
    // Project that chord onto the normal so a sloping sheet remains optically thin.
    float normal_thickness(std::uint32_t inner, const std::array<std::uint32_t, 3>& cell,
                           const LiquidSurfaceVertex& vertex) const {
        const Vec3& n = vertex.normal;
        std::size_t axis = std::abs(n[1]) > std::abs(n[0]) ? 1 : 0;
        if (std::abs(n[2]) > std::abs(n[axis])) axis = 2;
        const int direction = n[axis] > 0.0f ? -1 : 1;
        const std::ptrdiff_t strides[] = {1, std::ptrdiff_t(grid.dimensions[0]),
            std::ptrdiff_t(grid.dimensions[0]) * std::ptrdiff_t(grid.dimensions[1])};
        const auto stride = strides[axis] * direction;
        auto index = std::ptrdiff_t(inner);
        int coordinate = static_cast<int>(cell[axis]);
        const int end = direction < 0 ? 0 : static_cast<int>(grid.dimensions[axis]) - 1;
        while (coordinate != end && field[index + stride] >= config.isoValue) {
            coordinate += direction;
            index += stride;
        }
        float crossing = float(coordinate);
        if (coordinate != end) {
            const float inside = field[index];
            crossing += direction * (inside - config.isoValue) / (inside - field[index + stride]);
        }
        const float exit = grid.minimum[axis] + crossing * config.cellSizeMeters;
        return std::max(0.25f * config.cellSizeMeters,
                        (vertex.positionMeters[axis] - exit) * n[axis]);
    }

    std::uint32_t edge_vertex(std::uint32_t first, std::uint32_t second) {
        const float firstValue = field[first];
        const float secondValue = field[second];
        const float denominator = secondValue - firstValue;
        float amount = std::clamp(
            (config.isoValue - firstValue) /
                (std::abs(denominator) < 1.0e-12f ? 0.5f : denominator),
            0.0f, 1.0f);
        EdgeKey key{std::min(first, second), std::max(first, second)};
        if (const auto found = edgeVertices.find(key); found != edgeVertices.end())
            return found->second;

        const std::uint32_t xSize = grid.dimensions[0];
        const std::uint32_t ySize = grid.dimensions[1];
        auto coordinates = [&](std::uint32_t index) {
            const std::uint32_t x = index % xSize;
            const std::uint32_t yz = index / xSize;
            const std::uint32_t y = yz % ySize;
            const std::uint32_t z = yz / ySize;
            return std::array<std::uint32_t, 3>{x, y, z};
        };
        const auto a = coordinates(first);
        const auto b = coordinates(second);
        LiquidSurfaceVertex vertex{};
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float gridCoordinate = float(a[axis]) +
                (float(b[axis]) - float(a[axis])) * amount;
            vertex.positionMeters[axis] =
                grid.minimum[axis] + gridCoordinate * config.cellSizeMeters;
            vertex.normal[axis] = gradients[first][axis] +
                (gradients[second][axis] - gradients[first][axis]) * amount;
        }
        vertex.normal[0] = -vertex.normal[0];
        vertex.normal[1] = -vertex.normal[1];
        vertex.normal[2] = -vertex.normal[2];
        if (!normalize(vertex.normal)) vertex.normal = {0.0f, 1.0f, 0.0f};
        vertex.normalThicknessMeters = firstValue >= config.isoValue
            ? normal_thickness(first, a, vertex) : normal_thickness(second, b, vertex);
        vertex.uv = {vertex.positionMeters[0], vertex.positionMeters[2]};

        const std::uint32_t result = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back(vertex);
        edgeVertices.emplace(key, result);
        return result;
    }

    void triangle(std::uint32_t a, std::uint32_t b, std::uint32_t c, bool flipWinding) {
        if (a == b || b == c || c == a) return;
        const Vec3& pa = mesh.vertices[a].positionMeters;
        const Vec3& pb = mesh.vertices[b].positionMeters;
        const Vec3& pc = mesh.vertices[c].positionMeters;
        const Vec3 ab{pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        const Vec3 ac{pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]};
        Vec3 face{
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0]
        };
        const float areaSquared = face[0] * face[0] + face[1] * face[1] +
                                  face[2] * face[2];
        if (!std::isfinite(areaSquared) || areaSquared == 0.0f) return;
        if (flipWinding) std::swap(b, c);
        mesh.indices.push_back(a);
        mesh.indices.push_back(b);
        mesh.indices.push_back(c);
    }

    void tetrahedron(const std::array<std::uint32_t, 4>& nodes) {
        std::array<std::uint32_t, 4> inside{};
        std::array<std::uint32_t, 4> outside{};
        std::uint32_t insideCount = 0;
        std::uint32_t outsideCount = 0;
        // The six reference tetrahedra have positive orientation. Moving each
        // inside corner ahead of the preceding outside corners changes winding
        // once per swap. This keeps neighbouring faces consistently oriented
        // even where the smoothed shading normal differs from the local plane.
        bool flipWinding = false;
        for (std::uint32_t node : nodes) {
            if (field[node] >= config.isoValue) {
                if (outsideCount % 2) flipWinding = !flipWinding;
                inside[insideCount++] = node;
            } else {
                outside[outsideCount++] = node;
            }
        }
        if (insideCount == 0 || insideCount == 4) return;

        if (insideCount == 1 || insideCount == 3) {
            const bool reverse = insideCount == 3;
            const std::uint32_t pivot = reverse ? outside[0] : inside[0];
            const auto& targets = reverse ? inside : outside;
            const std::uint32_t a = edge_vertex(pivot, targets[0]);
            const std::uint32_t b = edge_vertex(pivot, targets[1]);
            const std::uint32_t c = edge_vertex(pivot, targets[2]);
            triangle(a, b, c, flipWinding);
            return;
        }

        const std::uint32_t ac = edge_vertex(inside[0], outside[0]);
        const std::uint32_t ad = edge_vertex(inside[0], outside[1]);
        const std::uint32_t bc = edge_vertex(inside[1], outside[0]);
        const std::uint32_t bd = edge_vertex(inside[1], outside[1]);
        triangle(ac, ad, bd, flipWinding);
        triangle(ac, bd, bc, flipWinding);
    }

    bool build() {
        constexpr std::array<std::array<std::uint8_t, 4>, 6> tetrahedra{{
            {{0, 1, 3, 7}}, {{0, 3, 2, 7}}, {{0, 2, 6, 7}},
            {{0, 6, 4, 7}}, {{0, 4, 5, 7}}, {{0, 5, 1, 7}}
        }};
        constexpr std::array<std::array<std::uint8_t, 3>, 8> cornerOffsets{{
            {{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}, {{1, 1, 0}},
            {{0, 0, 1}}, {{1, 0, 1}}, {{0, 1, 1}}, {{1, 1, 1}}
        }};

        const std::uint32_t xSize = grid.dimensions[0];
        const std::uint32_t ySize = grid.dimensions[1];
        const std::uint32_t zSize = grid.dimensions[2];
        for (std::uint32_t z = 0; z + 1 < zSize; ++z) {
            for (std::uint32_t y = 0; y + 1 < ySize; ++y) {
                for (std::uint32_t x = 0; x + 1 < xSize; ++x) {
                    std::array<std::uint32_t, 8> corners{};
                    for (std::size_t corner = 0; corner < corners.size(); ++corner) {
                        const auto& offset = cornerOffsets[corner];
                        corners[corner] = static_cast<std::uint32_t>(index_of(
                            grid, x + offset[0], y + offset[1], z + offset[2]));
                    }
                    for (const auto& tetrahedronCorners : tetrahedra) {
                        std::array<std::uint32_t, 4> nodes{};
                        for (std::size_t i = 0; i < nodes.size(); ++i)
                            nodes[i] = corners[tetrahedronCorners[i]];
                        tetrahedron(nodes);
                        if (mesh.vertices.size() > config.maximumVertices)
                            return false;
                    }
                }
            }
        }
        return true;
    }
};

} // namespace

bool BuildLiquidSurfaceMesh(const std::vector<Particle>& particles,
                            const LiquidSurfaceMeshConfig& config,
                            LiquidSurfaceMeshData& output,
                            std::string* error) {
    if (particles.empty() || particles.size() > 65536)
        return fail(error, "particle count must be between 1 and 65536");
    if (!std::isfinite(config.cellSizeMeters) ||
        !std::isfinite(config.supportRadiusMeters) ||
        !std::isfinite(config.isoValue) ||
        !std::isfinite(config.anisotropyStrength) ||
        config.anisotropyStrength < 0.0f || config.anisotropyStrength > 1.0f ||
        config.cellSizeMeters <= 0.0f ||
        config.supportRadiusMeters <= config.cellSizeMeters ||
        config.isoValue <= 0.0f || config.maximumGridSamples < 8 ||
        config.maximumVertices < 3)
        return fail(error, "invalid liquid surface reconstruction settings");
    for (const Particle& particle : particles) {
        if (!finite_vec(particle.position))
            return fail(error, "particle position must be finite");
    }

    GridShape grid{};
    if (!make_grid(particles, config, grid))
        return fail(error, "liquid surface sample grid exceeds its configured limit");
    const auto particleKernels = build_particle_kernels(particles, config, grid);

    LiquidSurfaceMeshData next{};
    next.sampleBounds = {grid.minimum, grid.maximum};
    next.cellSizeMeters = config.cellSizeMeters;
    next.isoValue = config.isoValue;
    std::vector<float> field(grid.sampleCount, 0.0f);
    accumulate_field(particles, config, grid, particleKernels, field);
    perturb_iso_ties(field, config.isoValue);
    const auto gradients = compute_gradients(grid, field, config.cellSizeMeters);
    SurfaceBuilder builder{grid, field, gradients, config, next, {}};
    if (!builder.build())
        return fail(error, "liquid surface exceeds its configured vertex limit");
    if (next.indices.empty())
        return fail(error, "particles did not produce a closed liquid surface");
    output = std::move(next);
    if (error) error->clear();
    return true;
}

bool ValidateClosedLiquidSurface(const LiquidSurfaceMeshData& mesh,
                                 std::string* error) {
    if (mesh.vertices.empty() || mesh.indices.empty() ||
        mesh.indices.size() % 3 != 0)
        return fail(error, "surface has no complete triangles");

    struct UndirectedEdge {
        std::uint32_t low;
        std::uint32_t high;
        bool operator==(const UndirectedEdge&) const = default;
    };
    struct UndirectedEdgeHash {
        std::size_t operator()(const UndirectedEdge& edge) const noexcept {
            return EdgeKeyHash{}({edge.low, edge.high});
        }
    };
    struct EdgeUsage { unsigned count = 0; int orientation = 0; };
    std::unordered_map<UndirectedEdge, EdgeUsage, UndirectedEdgeHash> edgeUse;
    edgeUse.reserve(mesh.indices.size());
    for (const LiquidSurfaceVertex& vertex : mesh.vertices) {
        Vec3 normal = vertex.normal;
        if (!finite_vec(vertex.positionMeters) || !finite_vec(vertex.normal) ||
            !normalize(normal))
            return fail(error, "surface contains a non-finite or zero normal");
    }

    for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
        const std::uint32_t a = mesh.indices[i];
        const std::uint32_t b = mesh.indices[i + 1];
        const std::uint32_t c = mesh.indices[i + 2];
        if (a >= mesh.vertices.size() || b >= mesh.vertices.size() ||
            c >= mesh.vertices.size() || a == b || b == c || c == a)
            return fail(error, "surface contains an invalid triangle index");
        const Vec3& pa = mesh.vertices[a].positionMeters;
        const Vec3& pb = mesh.vertices[b].positionMeters;
        const Vec3& pc = mesh.vertices[c].positionMeters;
        const Vec3 ab{pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        const Vec3 ac{pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]};
        const float areaSquared =
            std::pow(ab[1] * ac[2] - ab[2] * ac[1], 2.0f) +
            std::pow(ab[2] * ac[0] - ab[0] * ac[2], 2.0f) +
            std::pow(ab[0] * ac[1] - ab[1] * ac[0], 2.0f);
        if (!std::isfinite(areaSquared) || areaSquared == 0.0f)
            return fail(error, "surface contains a degenerate triangle");
        for (const auto [x, y] : {std::pair{a, b}, std::pair{b, c}, std::pair{c, a}}) {
            const UndirectedEdge edge{std::min(x, y), std::max(x, y)};
            auto& usage = edgeUse[edge];
            ++usage.count;
            usage.orientation += x < y ? 1 : -1;
        }
    }
    for (const auto& [edge, uses] : edgeUse) {
        if (uses.count != 2 || uses.orientation != 0) {
            if (error) {
                *error = "surface edge " + std::to_string(edge.low) + "-" +
                    std::to_string(edge.high) + " has " + std::to_string(uses.count) +
                    " incident triangles (signed sum " + std::to_string(uses.orientation) + ") at (" +
                    std::to_string(mesh.vertices[edge.low].positionMeters[0]) + "," +
                    std::to_string(mesh.vertices[edge.low].positionMeters[1]) + "," +
                    std::to_string(mesh.vertices[edge.low].positionMeters[2]) + ") -> (" +
                    std::to_string(mesh.vertices[edge.high].positionMeters[0]) + "," +
                    std::to_string(mesh.vertices[edge.high].positionMeters[1]) + "," +
                    std::to_string(mesh.vertices[edge.high].positionMeters[2]) + ")";
            }
            return false;
        }
    }
    if (error) error->clear();
    return true;
}

} // namespace prism::fluid

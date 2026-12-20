#include "LiquidSolver.h"
#if !defined(PRIMAL_FLUID_SERIAL)
#include "JobSystem/JobSystem.h"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <utility>

namespace prism::fluid {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kPositionGridMeters = 0x1p-16f;
constexpr float kCompressionTolerance = 0.02f;

bool finite(float value) { return std::isfinite(value); }
bool finite(const Vec3& value) {
    return finite(value[0]) && finite(value[1]) && finite(value[2]);
}
Vec3 add(const Vec3& a, const Vec3& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
Vec3 subtract(const Vec3& a, const Vec3& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
Vec3 multiply(const Vec3& a, float value) {
    return {a[0] * value, a[1] * value, a[2] * value};
}
float dot(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
float length(const Vec3& value) { return std::sqrt(dot(value, value)); }
Vec3 normalized(const Vec3& value, float magnitude) {
    if (magnitude > 1.0e-8f) return multiply(value, 1.0f / magnitude);
    return {0.0f, 1.0f, 0.0f};
}
float quantize_grid(float value, float quantum) {
    const float rounded = std::floor(std::abs(value) / quantum + 0.5f) * quantum;
    return std::copysign(rounded, value);
}
Vec3 quantize_position(const Vec3& position) {
    return {quantize_grid(position[0], kPositionGridMeters),
            quantize_grid(position[1], kPositionGridMeters),
            quantize_grid(position[2], kPositionGridMeters)};
}

bool valid_config(const LiquidConfig& config) {
    if (!(finite(config.bounds.minimum) && finite(config.bounds.maximum) &&
           config.bounds.minimum[0] < config.bounds.maximum[0] &&
           config.bounds.minimum[1] < config.bounds.maximum[1] &&
           config.bounds.minimum[2] < config.bounds.maximum[2] &&
           finite(config.restDensityKgPerM3) && config.restDensityKgPerM3 >= 1.0e-3f &&
           config.restDensityKgPerM3 <= 1.0e7f &&
           finite(config.smoothingRadiusMeters) && config.smoothingRadiusMeters >= 1.0e-3f &&
           config.smoothingRadiusMeters <= 100.0f &&
           finite(config.particleRadiusMeters) && config.particleRadiusMeters > 0.0f &&
           config.particleRadiusMeters < config.smoothingRadiusMeters * 0.5f &&
           finite(config.maximumStepSeconds) && config.maximumStepSeconds > 0.0f &&
           config.maximumStepSeconds <= 0.1f &&
           config.solverIterations > 0 && config.solverIterations <= 32 &&
           finite(config.gravityMetersPerSecond2) && finite(config.collisionDamping) &&
           config.collisionDamping >= 0.0f && config.collisionDamping <= 1.0f &&
           config.bounds.maximum[0] - config.bounds.minimum[0] > 2.0f * config.particleRadiusMeters &&
           config.bounds.maximum[1] - config.bounds.minimum[1] > 2.0f * config.particleRadiusMeters &&
           config.bounds.maximum[2] - config.bounds.minimum[2] > 2.0f * config.particleRadiusMeters))
        return false;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const float span = config.bounds.maximum[axis] - config.bounds.minimum[axis];
        if (!finite(span) || span > 1.0e6f || std::abs(config.gravityMetersPerSecond2[axis]) > 1000.0f ||
            std::abs(config.bounds.minimum[axis]) > 1.0e6f ||
            std::abs(config.bounds.maximum[axis]) > 1.0e6f) return false;
    }
    return config.particleRadiusMeters >= 1.0e-5f;
}

bool valid_particle(const Particle& particle) {
    return finite(particle.position) && finite(particle.velocity) && finite(particle.massKg) &&
           particle.massKg >= 1.0e-9f && particle.massKg <= 1.0e6f;
}

bool particle_inside_bounds(const Particle& particle, const LiquidConfig& config) {
    const float radius = config.particleRadiusMeters;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (particle.position[axis] < config.bounds.minimum[axis] + radius ||
            particle.position[axis] > config.bounds.maximum[axis] - radius)
            return false;
    }
    return true;
}

template <typename Function>
void parallel_for(std::size_t count, Function&& function) {
#if !defined(PRIMAL_FLUID_SERIAL)
    if (count >= 64 && count <= std::numeric_limits<std::uint32_t>::max() &&
        jobsystem::JobSystem::Get() && jobsystem::JobSystem::IsRunning()) {
        const auto job = jobsystem::JobSystem::ParallelFor(
            static_cast<std::uint32_t>(count), std::forward<Function>(function));
        jobsystem::JobSystem::Wait(job);
        return;
    }
#endif
    for (std::size_t index = 0; index < count; ++index) function(index);
}

bool position_is_feasible(const Vec3& position, float radius, const LiquidConfig& config,
                          const std::vector<SphereObstacle>& obstacles, float tolerance = 1.0e-5f) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (position[axis] < config.bounds.minimum[axis] + radius - tolerance ||
            position[axis] > config.bounds.maximum[axis] - radius + tolerance) return false;
    }
    for (const SphereObstacle& obstacle : obstacles) {
        const float separation = obstacle.radiusMeters + radius;
        if (length(subtract(position, obstacle.center)) < separation - tolerance) return false;
    }
    return finite(position);
}

bool project_position_constraints(Vec3& position, float radius, const LiquidConfig& config,
                                  const std::vector<SphereObstacle>& obstacles) {
    constexpr std::uint32_t kProjectionIterations = 64;
    for (std::uint32_t iteration = 0; iteration < kProjectionIterations; ++iteration) {
        const Vec3 before = position;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            position[axis] = std::clamp(position[axis], config.bounds.minimum[axis] + radius,
                                        config.bounds.maximum[axis] - radius);
        }
        for (const SphereObstacle& obstacle : obstacles) {
            Vec3 offset = subtract(position, obstacle.center);
            const float distance = length(offset);
            const float minimumDistance = obstacle.radiusMeters + radius;
            if (!finite(distance)) return false;
            if (distance < minimumDistance) {
                const Vec3 normal = normalized(offset, distance);
                position = add(obstacle.center, multiply(normal, minimumDistance));
            }
        }
        // Resolve a sphere cap against the basin floor analytically. Alternating
        // sphere and floor projections converge too slowly near their tangent
        // circle after position quantization, which can leave a particle a few
        // micrometres below the valid floor on WebAssembly.
        const float floorY = config.bounds.minimum[1] + radius;
        if (position[1] <= floorY + 1.0e-4f) {
            position[1] = std::max(position[1], floorY);
            for (const SphereObstacle& obstacle : obstacles) {
                const float separation = obstacle.radiusMeters + radius;
                const float centerToFloor = floorY - obstacle.center[1];
                if (centerToFloor >= 0.0f || centerToFloor <= -separation) continue;
                const float minimumHorizontal = std::sqrt(std::max(
                    0.0f, separation * separation - centerToFloor * centerToFloor));
                const float dx = position[0] - obstacle.center[0];
                const float dz = position[2] - obstacle.center[2];
                const float horizontal = std::hypot(dx, dz);
                if (horizontal >= minimumHorizontal) continue;
                const float inverse = horizontal > 1.0e-8f ? 1.0f / horizontal : 0.0f;
                const float outX = horizontal > 1.0e-8f ? dx * inverse : 1.0f;
                const float outZ = horizontal > 1.0e-8f ? dz * inverse : 0.0f;
                position[0] = obstacle.center[0] + outX * minimumHorizontal;
                position[2] = obstacle.center[2] + outZ * minimumHorizontal;
            }
        }
        if (!finite(position)) return false;
        if (position_is_feasible(position, radius, config, obstacles)) return true;
        const Vec3 motion = subtract(position, before);
        if (dot(motion, motion) <= 1.0e-14f) break;
    }
    return position_is_feasible(position, radius, config, obstacles);
}

float poly6(float distanceSquared, float radius) {
    const float radiusSquared = radius * radius;
    if (distanceSquared >= radiusSquared) return 0.0f;
    const float term = radiusSquared - distanceSquared;
    const float coefficient = 315.0f / (64.0f * kPi * std::pow(radius, 9.0f));
    return coefficient * term * term * term;
}

Vec3 spiky_gradient(const Vec3& difference, float distance, float radius) {
    if (distance <= 1.0e-6f || distance >= radius) return {0.0f, 0.0f, 0.0f};
    const float coefficient = -45.0f / (kPi * std::pow(radius, 6.0f));
    const float scale = coefficient * (radius - distance) * (radius - distance) / distance;
    return multiply(difference, scale);
}

struct NeighborCell {
    std::int64_t x{0}, y{0}, z{0};
    bool operator==(const NeighborCell&) const = default;
};

struct NeighborCellHash {
    std::size_t operator()(const NeighborCell& cell) const noexcept {
        const auto mix = [](std::uint64_t value) {
            value ^= value >> 30;
            value *= 0xbf58476d1ce4e5b9ull;
            value ^= value >> 27;
            value *= 0x94d049bb133111ebull;
            return value ^ (value >> 31);
        };
        const std::uint64_t x = mix(static_cast<std::uint64_t>(cell.x));
        const std::uint64_t y = mix(static_cast<std::uint64_t>(cell.y));
        const std::uint64_t z = mix(static_cast<std::uint64_t>(cell.z));
        return static_cast<std::size_t>(x ^ (y + 0x9e3779b97f4a7c15ull +
                                              (x << 6) + (x >> 2)) ^
                                        (z + 0x517cc1b727220a95ull +
                                              (y << 6) + (y >> 2)));
    }
};

struct NeighborWorkspace {
    std::vector<NeighborCell> particleCells;
    std::vector<std::uint32_t> cellCounts;
    std::vector<std::uint32_t> cellOffsets;
    std::vector<std::uint32_t> cellWriteHeads;
    std::vector<std::uint32_t> particleIndices;
};

NeighborCell neighbor_cell(const Vec3& position, float cellWidth) {
    return {static_cast<std::int64_t>(std::floor(position[0] / cellWidth)),
            static_cast<std::int64_t>(std::floor(position[1] / cellWidth)),
            static_cast<std::int64_t>(std::floor(position[2] / cellWidth))};
}

// Preserve particle-index order so each sum retains the former floating-point
// accumulation order. The compact kernels return exactly zero outside this
// support; spatial cells only skip those zero-contribution pairs.
void build_neighbors(const std::vector<Vec3>& positions, float radius,
                     std::vector<std::vector<std::uint32_t>>& neighbors,
                     NeighborWorkspace& workspace) {
    const std::size_t count = positions.size();
    if (neighbors.size() != count) neighbors.resize(count);
    for (auto& list : neighbors) list.clear();
    if (count < 64) {
        for (std::size_t i = 0; i < count; ++i) {
            neighbors[i].reserve(count - 1);
            for (std::size_t j = 0; j < count; ++j)
                if (i != j) neighbors[i].push_back(static_cast<std::uint32_t>(j));
        }
        return;
    }

    workspace.particleCells.resize(count);
    NeighborCell minimum = neighbor_cell(positions[0], radius);
    NeighborCell maximum = minimum;
    for (std::size_t i = 0; i < count; ++i) {
        const NeighborCell cell = neighbor_cell(positions[i], radius);
        workspace.particleCells[i] = cell;
        minimum.x = std::min(minimum.x, cell.x);
        minimum.y = std::min(minimum.y, cell.y);
        minimum.z = std::min(minimum.z, cell.z);
        maximum.x = std::max(maximum.x, cell.x);
        maximum.y = std::max(maximum.y, cell.y);
        maximum.z = std::max(maximum.z, cell.z);
    }

    // Bounded water bodies occupy a compact area. Counting into flat cells
    // avoids hashing 27 neighboring cells for every particle while preserving
    // ascending particle IDs within each cell. Very sparse or unbounded scenes
    // retain the hash-grid fallback to avoid memory proportional to empty space.
    constexpr std::size_t kMaxDenseCells = 1u << 20;
    const auto padded_span = [](std::int64_t minCell, std::int64_t maxCell) {
        if (maxCell < minCell || minCell == std::numeric_limits<std::int64_t>::min() ||
            maxCell == std::numeric_limits<std::int64_t>::max()) return kMaxDenseCells + 1;
        // Unsigned subtraction gives the ordered signed distance without
        // overflowing when the endpoints have different signs. Reject wide
        // extents before narrowing to size_t (which may be 32-bit in WASM).
        const std::uint64_t distance = static_cast<std::uint64_t>(maxCell) -
                                       static_cast<std::uint64_t>(minCell);
        if (distance > static_cast<std::uint64_t>(kMaxDenseCells - 3u))
            return kMaxDenseCells + 1;
        return static_cast<std::size_t>(distance + 3u); // Include one padding cell on either side.
    };
    const std::size_t spanX = padded_span(minimum.x, maximum.x);
    const std::size_t spanY = padded_span(minimum.y, maximum.y);
    const std::size_t spanZ = padded_span(minimum.z, maximum.z);
    const std::size_t sizeMax = std::numeric_limits<std::size_t>::max();
    const std::size_t maxAffordableCells = count > (sizeMax - 4096u) / 16u
        ? sizeMax : count * 16u + 4096u;
    const bool multiplicationSafe = spanX <= kMaxDenseCells / spanY &&
                                    spanX * spanY <= kMaxDenseCells / spanZ;
    const std::size_t denseCellCount = multiplicationSafe ? spanX * spanY * spanZ : 0;
    const bool useDenseGrid = multiplicationSafe && denseCellCount <= maxAffordableCells;

    if (useDenseGrid) {
        const std::int64_t originX = minimum.x - 1;
        const std::int64_t originY = minimum.y - 1;
        const std::int64_t originZ = minimum.z - 1;
        const auto cell_index = [=](std::int64_t x, std::int64_t y, std::int64_t z) {
            const std::size_t ix = static_cast<std::size_t>(x - originX);
            const std::size_t iy = static_cast<std::size_t>(y - originY);
            const std::size_t iz = static_cast<std::size_t>(z - originZ);
            return (iy * spanZ + iz) * spanX + ix;
        };
        workspace.cellCounts.assign(denseCellCount, 0);
        for (const NeighborCell& cell : workspace.particleCells)
            ++workspace.cellCounts[cell_index(cell.x, cell.y, cell.z)];

        workspace.cellOffsets.resize(denseCellCount + 1);
        workspace.cellOffsets[0] = 0;
        for (std::size_t i = 0; i < denseCellCount; ++i)
            workspace.cellOffsets[i + 1] = workspace.cellOffsets[i] + workspace.cellCounts[i];
        workspace.cellWriteHeads.assign(workspace.cellOffsets.begin(),
                                         workspace.cellOffsets.end() - 1);
        workspace.particleIndices.resize(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            const NeighborCell& cell = workspace.particleCells[i];
            workspace.particleIndices[workspace.cellWriteHeads[cell_index(cell.x, cell.y, cell.z)]++] = i;
        }

        for (std::uint32_t i = 0; i < count; ++i) {
            const NeighborCell& center = workspace.particleCells[i];
            auto& result = neighbors[i];
            for (std::int64_t z = center.z - 1; z <= center.z + 1; ++z) {
                for (std::int64_t y = center.y - 1; y <= center.y + 1; ++y) {
                    for (std::int64_t x = center.x - 1; x <= center.x + 1; ++x) {
                        const std::size_t cell = cell_index(x, y, z);
                        result.insert(result.end(),
                            workspace.particleIndices.begin() + workspace.cellOffsets[cell],
                            workspace.particleIndices.begin() + workspace.cellOffsets[cell + 1]);
                    }
                }
            }
            std::sort(result.begin(), result.end());
            result.erase(std::remove(result.begin(), result.end(), i), result.end());
        }
        return;
    }

    std::unordered_map<NeighborCell, std::vector<std::uint32_t>, NeighborCellHash> cells;
    cells.reserve(count * 2);
    for (std::uint32_t i = 0; i < count; ++i)
        cells[workspace.particleCells[i]].push_back(i);

    for (std::uint32_t i = 0; i < count; ++i) {
        const NeighborCell center = workspace.particleCells[i];
        auto& result = neighbors[i];
        for (std::int64_t z = center.z - 1; z <= center.z + 1; ++z) {
            for (std::int64_t y = center.y - 1; y <= center.y + 1; ++y) {
                for (std::int64_t x = center.x - 1; x <= center.x + 1; ++x) {
                    const auto found = cells.find({x, y, z});
                    if (found != cells.end()) result.insert(result.end(),
                        found->second.begin(), found->second.end());
                }
            }
        }
        std::sort(result.begin(), result.end());
        result.erase(std::remove(result.begin(), result.end(), i), result.end());
    }
}

bool finite_particles(const std::vector<Particle>& particles) {
    for (const Particle& particle : particles) {
        if (!valid_particle(particle)) return false;
    }
    return true;
}

float sphere_submerged_fraction(float centerY, float radius, float surfaceY) {
    const float capHeight = std::clamp(surfaceY - (centerY - radius), 0.0f, 2.0f * radius);
    const float sphereVolume = (4.0f / 3.0f) * kPi * radius * radius * radius;
    const float capVolume = kPi * capHeight * capHeight * (radius - capHeight / 3.0f);
    return capVolume / sphereVolume;
}

} // namespace

bool LiquidSolver::Configure(const LiquidConfig& config) {
    if (!valid_config(config)) { error_ = LiquidError::invalid_configuration; return false; }
    for (const Particle& particle : particles_) {
        const float r = config.particleRadiusMeters;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            if (particle.position[axis] < config.bounds.minimum[axis] + r ||
                particle.position[axis] > config.bounds.maximum[axis] - r) {
                error_ = LiquidError::invalid_configuration;
                return false;
            }
        }
    }
    config_ = config;
    lastMaxDensityError_ = 0.0f;
    error_ = LiquidError::none;
    return true;
}

bool LiquidSolver::SetObstacles(const std::vector<SphereObstacle>& obstacles) {
    for (const SphereObstacle& obstacle : obstacles) {
        if (!finite(obstacle.center) || !finite(obstacle.velocityMetersPerSecond) ||
            !finite(obstacle.radiusMeters) ||
            std::abs(obstacle.center[0]) > 1.0e6f || std::abs(obstacle.center[1]) > 1.0e6f ||
            std::abs(obstacle.center[2]) > 1.0e6f || obstacle.radiusMeters <= 0.0f ||
            obstacle.radiusMeters > 1.0e5f) {
            error_ = LiquidError::invalid_obstacle;
            return false;
        }
    }
    obstacles_ = obstacles;
    error_ = LiquidError::none;
    return true;
}

bool LiquidSolver::AddParticles(const std::vector<Particle>& particles) {
    if (!finite_particles(particles)) { error_ = LiquidError::invalid_particle; return false; }
    for (const Particle& particle : particles) {
        if (!particle_inside_bounds(particle,config_)) {
            error_ = LiquidError::invalid_particle;
            return false;
        }
    }
    particles_.insert(particles_.end(), particles.begin(), particles.end());
    error_ = LiquidError::none;
    return true;
}

bool LiquidSolver::SetParticleState(std::size_t particleIndex, const Particle& particle) {
    if (particleIndex >= particles_.size() || !valid_particle(particle)) {
        error_ = LiquidError::invalid_particle;
        return false;
    }
    if (!particle_inside_bounds(particle,config_)) {
        error_ = LiquidError::invalid_particle;
        return false;
    }
    particles_[particleIndex] = particle;
    error_ = LiquidError::none;
    return true;
}

bool LiquidSolver::ApplyParticleImpulse(std::size_t particleIndex,
                                       const Vec3& impulseNewtonSeconds) {
    if (particleIndex >= particles_.size() || !finite(impulseNewtonSeconds)) return false;
    Particle& particle = particles_[particleIndex];
    const Vec3 velocity = add(particle.velocity, multiply(impulseNewtonSeconds, 1.0f / particle.massKg));
    if (!finite(velocity)) return false;
    particle.velocity = velocity;
    return true;
}

bool LiquidSolver::Step(float deltaSeconds) {
    if (!finite(deltaSeconds) || deltaSeconds <= 0.0f || deltaSeconds > config_.maximumStepSeconds ||
        particles_.empty()) {
        error_ = LiquidError::unstable_step;
        return false;
    }
    if (!finite_particles(particles_)) { error_ = LiquidError::non_finite_state; return false; }

    const std::vector<Particle> original = particles_;
    lastObstacleImpulsesNewtonSeconds_.assign(obstacles_.size(), Vec3{0.0f, 0.0f, 0.0f});
    std::vector<Vec3> predicted(original.size());
    std::vector<Vec3> previous(original.size());
    const std::size_t count = original.size();
    const float h = config_.smoothingRadiusMeters;
    const float targetDensity = config_.restDensityKgPerM3;
    std::vector<float> density(count, 0.0f);
    std::vector<float> lambda(count, 0.0f);
    std::vector<Vec3> correction(count);
    std::vector<std::vector<std::uint32_t>> neighbors;
    NeighborWorkspace neighborWorkspace;

    for (std::size_t i = 0; i < count; ++i) {
        previous[i] = original[i].position;
        predicted[i] = add(add(original[i].position,
                               multiply(original[i].velocity, deltaSeconds)),
                           multiply(config_.gravityMetersPerSecond2,
                                    deltaSeconds * deltaSeconds));
        if (!finite(predicted[i])) { error_ = LiquidError::non_finite_state; return false; }
    }

    const float poly6Self = poly6(0.0f, h);
    const float epsilon = 1.0e-6f;
    for (std::uint32_t iteration = 0; iteration < config_.solverIterations; ++iteration) {
        build_neighbors(predicted, h, neighbors, neighborWorkspace);
        parallel_for(count, [&](std::size_t i) {
            float sum = original[i].massKg * poly6Self;
            for (const std::uint32_t j : neighbors[i]) {
                const Vec3 difference = subtract(predicted[i], predicted[j]);
                sum += original[j].massKg * poly6(dot(difference, difference), h);
            }
            density[i] = sum;
        });

        parallel_for(count, [&](std::size_t i) {
            // A regular particle lattice slightly overestimates its continuum
            // density under the truncated poly6 support. Ignore this small
            // discretization error so free surfaces do not expand in flight.
            const float constraint = density[i] / targetDensity - (1.0f + kCompressionTolerance);
            Vec3 gradientSum{0.0f, 0.0f, 0.0f};
            float gradientSquares = 0.0f;
            for (const std::uint32_t j : neighbors[i]) {
                const Vec3 gradient = multiply(
                    spiky_gradient(subtract(predicted[i], predicted[j]),
                                   length(subtract(predicted[i], predicted[j])), h),
                    original[j].massKg / targetDensity);
                gradientSum = add(gradientSum, gradient);
                gradientSquares += dot(gradient, gradient);
            }
            gradientSquares += dot(gradientSum, gradientSum);
            // A free surface has fewer neighbours. Only compression generates
            // pressure; treating missing exterior mass as tension can accelerate
            // isolated particles across the tank.
            lambda[i] = -std::max(0.0f, constraint) / (gradientSquares + epsilon);
        });

        parallel_for(count, [&](std::size_t i) {
            Vec3 delta{0.0f, 0.0f, 0.0f};
            for (const std::uint32_t j : neighbors[i]) {
                const Vec3 difference = subtract(predicted[i], predicted[j]);
                const float distance = length(difference);
                if (distance >= h) continue;
                const float reference = poly6((0.3f * h) * (0.3f * h), h);
                // Keep a small anti-clumping term, but keep it well below the
                // compression correction so it cannot inflate a uniform block.
                const float ratio = poly6(distance * distance, h) / std::max(reference, epsilon);
                const float ratioSquared = ratio * ratio;
                const float ratioFourth = ratioSquared * ratioSquared;
                const float artificialPressure = -0.00001f * ratioFourth;
                const float pressure = lambda[i] + lambda[j] + artificialPressure;
                delta = add(delta, multiply(spiky_gradient(difference, distance, h),
                                            original[j].massKg * pressure / targetDensity));
            }
            correction[i] = delta;
        });

        std::vector<std::uint8_t> constraintFailures(count, 0);
        parallel_for(count, [&](std::size_t i) {
            predicted[i] = add(predicted[i], correction[i]);
            if (!project_position_constraints(predicted[i], config_.particleRadiusMeters, config_, obstacles_))
                constraintFailures[i] = 1;
            if (!constraintFailures[i]) {
                predicted[i] = quantize_position(predicted[i]);
                if (!project_position_constraints(predicted[i], config_.particleRadiusMeters, config_, obstacles_))
                    constraintFailures[i] = 1;
            }
        });
        for (const std::uint8_t failed : constraintFailures) {
            if (failed) { error_ = LiquidError::constraint_failure; return false; }
        }
    }

    build_neighbors(predicted, h, neighbors, neighborWorkspace);
    parallel_for(count, [&](std::size_t i) {
        float sum = original[i].massKg * poly6Self;
        for (const std::uint32_t j : neighbors[i]) {
            const Vec3 difference = subtract(predicted[i], predicted[j]);
            sum += original[j].massKg * poly6(dot(difference, difference), h);
        }
        density[i] = sum;
    });
    float maximumDensityError = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        if (!finite(density[i])) { error_ = LiquidError::non_finite_state; return false; }
        maximumDensityError = std::max(maximumDensityError,
            std::abs(density[i] - targetDensity) / targetDensity);
    }

    std::vector<Particle> result = original;
    for (std::size_t i = 0; i < count; ++i) {
        result[i].position = predicted[i];
        result[i].velocity = multiply(subtract(predicted[i], previous[i]), 1.0f / deltaSeconds);
        for (std::size_t obstacleIndex = 0; obstacleIndex < obstacles_.size(); ++obstacleIndex) {
            const SphereObstacle& obstacle = obstacles_[obstacleIndex];
            const Vec3 offset = subtract(predicted[i], obstacle.center);
            const float distance = length(offset);
            if (distance <= obstacle.radiusMeters + config_.particleRadiusMeters + 1.0e-5f) {
                const Vec3 normal = normalized(offset, distance);
                if (obstacle.dynamic) {
                    const float incomingNormalVelocity = dot(
                        subtract(original[i].velocity, obstacle.velocityMetersPerSecond), normal);
                    if (incomingNormalVelocity < 0.0f) {
                        const float impulseMagnitude = -original[i].massKg *
                            (1.0f + config_.collisionDamping) * incomingNormalVelocity;
                        const Vec3 impulse = multiply(normal, impulseMagnitude);
                        result[i].velocity = add(result[i].velocity,
                            multiply(impulse, 1.0f / original[i].massKg));
                        lastObstacleImpulsesNewtonSeconds_[obstacleIndex] = subtract(
                            lastObstacleImpulsesNewtonSeconds_[obstacleIndex], impulse);
                    }
                    continue;
                }
                const float normalVelocity = dot(result[i].velocity, normal);
                if (normalVelocity < 0.0f) {
                    result[i].velocity = subtract(result[i].velocity,
                        multiply(normal, (1.0f + config_.collisionDamping) * normalVelocity));
                }
            }
        }
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float low = config_.bounds.minimum[axis] + config_.particleRadiusMeters;
            const float high = config_.bounds.maximum[axis] - config_.particleRadiusMeters;
            if ((predicted[i][axis] <= low + 1.0e-5f && result[i].velocity[axis] < 0.0f) ||
                (predicted[i][axis] >= high - 1.0e-5f && result[i].velocity[axis] > 0.0f))
                result[i].velocity[axis] *= -config_.collisionDamping;
        }
        if (!valid_particle(result[i])) {
            error_ = LiquidError::non_finite_state;
            return false;
        }
        if (!position_is_feasible(result[i].position, config_.particleRadiusMeters, config_, obstacles_)) {
            error_ = LiquidError::constraint_failure;
            return false;
        }
    }

    particles_.swap(result);
    lastMaxDensityError_ = maximumDensityError;
    error_ = LiquidError::none;
    return true;
}

void LiquidSolver::Reset() {
    particles_.clear();
    obstacles_.clear();
    lastMaxDensityError_ = 0.0f;
    lastObstacleImpulsesNewtonSeconds_.clear();
    error_ = LiquidError::none;
}

float LiquidSolver::total_mass_kg() const {
    float mass = 0.0f;
    for (const Particle& particle : particles_) mass += particle.massKg;
    return mass;
}

BuoyancyResult ComputeSphereBuoyancy(const Vec3& centerMeters,
                                     float sphereRadiusMeters,
                                     float freeSurfaceYMeters,
                                     float fluidDensityKgPerM3,
                                     float bodyMassKg,
                                     const Vec3& gravityMetersPerSecond2,
                                     float deltaSeconds) {
    BuoyancyResult result;
    if (!finite(centerMeters) || std::abs(centerMeters[0]) > 1.0e6f ||
        std::abs(centerMeters[1]) > 1.0e6f || std::abs(centerMeters[2]) > 1.0e6f ||
        !finite(sphereRadiusMeters) || sphereRadiusMeters < 1.0e-5f || sphereRadiusMeters > 1.0e3f ||
        !finite(freeSurfaceYMeters) || std::abs(freeSurfaceYMeters) > 1.0e6f ||
        !finite(fluidDensityKgPerM3) || fluidDensityKgPerM3 < 1.0e-3f || fluidDensityKgPerM3 > 1.0e7f ||
        !finite(bodyMassKg) || bodyMassKg < 1.0e-9f || bodyMassKg > 1.0e9f ||
        !finite(gravityMetersPerSecond2) ||
        !finite(deltaSeconds) || deltaSeconds <= 0.0f || deltaSeconds > 0.1f) return result;
    const float gravity = length(gravityMetersPerSecond2);
    if (!finite(gravity) || gravity <= 0.0f || gravity > 1000.0f) return result;
    result.submergedFraction = sphere_submerged_fraction(centerMeters[1], sphereRadiusMeters,
                                                         freeSurfaceYMeters);
    const float volume = (4.0f / 3.0f) * kPi * sphereRadiusMeters * sphereRadiusMeters * sphereRadiusMeters;
    result.upwardForceNewtons = fluidDensityKgPerM3 * volume * result.submergedFraction * gravity;
    result.upwardImpulseNewtonSeconds = result.upwardForceNewtons * deltaSeconds;
    return result;
}

bool SphereFloatingCenterY(float sphereRadiusMeters,
                           float displacedVolumeFraction,
                           float freeSurfaceYMeters,
                           float& centerY) {
    if (!finite(sphereRadiusMeters) || sphereRadiusMeters < 1.0e-5f || sphereRadiusMeters > 1.0e3f ||
        !finite(displacedVolumeFraction) || displacedVolumeFraction < 0.0f ||
        displacedVolumeFraction > 1.0f || !finite(freeSurfaceYMeters) ||
        std::abs(freeSurfaceYMeters) > 1.0e6f) return false;
    float low = freeSurfaceYMeters - sphereRadiusMeters;
    float high = freeSurfaceYMeters + sphereRadiusMeters;
    for (int iteration = 0; iteration < 40; ++iteration) {
        const float middle = 0.5f * (low + high);
        const float fraction = sphere_submerged_fraction(middle, sphereRadiusMeters, freeSurfaceYMeters);
        if (fraction > displacedVolumeFraction) low = middle;
        else high = middle;
    }
    centerY = 0.5f * (low + high);
    return true;
}

} // namespace prism::fluid

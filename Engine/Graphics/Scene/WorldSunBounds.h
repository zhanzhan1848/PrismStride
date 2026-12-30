#pragma once
#include "Utilities/MathTypes.h"
#include <array>
#include <atomic>
#include <functional>
#include <span>
#include <vector>

namespace prism::graphics {
namespace ray_geometry { struct SceneBVH; }
// Five vec4s encode the sun basis, grid and optional table offsets, followed
// by two corner-depth bounds per cell. The optional suffix holds cell ranges,
// projected triangles, packed indices and the original instance/triangle IDs.
// Empty or inconclusive data leaves visibility to the full scene query.
using WorldSunBounds = std::vector<std::array<float, 4>>;
inline constexpr int kWorldSunGridSide = 256;
inline constexpr int kWorldSunGridRecords = 5 + 2 * kWorldSunGridSide * kWorldSunGridSide;

// Without an interval grid the cascade shader can classify foreground as
// blocked. That approximation is only valid for the explicit cascade path.
// Pending, cancelled and rejected interval builds must use the scene BVH.
constexpr bool CanPublishWorldSun(bool useIntervals, u64 records) {
    return !useIntervals || records >= kWorldSunGridRecords;
}

// Hint only. Every candidate is re-intersected against the current GPU scene.
std::vector<u32> BuildSunBlockerWitness(const ray_geometry::SceneBVH& geometry,
    std::span<const math::m4x4> transforms, math::v3 towardSun, u32 sunIndex, u32 sunId, u32 lightCount);

// Used only with the verified static identity roots in the owner map.
std::vector<u32> BuildWorldSunCells(const ray_geometry::SceneBVH& geometry,
    std::span<const u32> slots, math::v3 towardSun, math::v3 anchor,
    void (*run)(u32, const std::function<void(u32)>&) = nullptr);
std::vector<u32> BuildWorldPointCells(const ray_geometry::SceneBVH& geometry,
    std::span<const u32> slots, math::v3 position, float radius,
    void (*run)(u32, const std::function<void(u32)>&) = nullptr,
    std::vector<u32> data = {}, bool* overBudget = nullptr);

WorldSunBounds BuildWorldSunBounds(const ray_geometry::SceneBVH& geometry,
                                  std::span<const math::m4x4> transforms,
                                  math::v3 towardSun, const std::atomic_bool* cancel=nullptr);
}

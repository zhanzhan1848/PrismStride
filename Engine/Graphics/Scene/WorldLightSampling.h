#pragma once

#include "Graphics/Scene/WorldLightSnapshot.h"
#include "Graphics/Scene/WorldLightBinding.h"
#include <algorithm>
#include <vector>

namespace primal::graphics {

// Optional WLG1 suffix for the Vulkan deferred pass. All indices refer to the
// uploaded snapshot. No reordering of shadow owners or changes to grid slices.
inline SampledPointGroup AppendWorldLightSampling(std::vector<u32>& grid, std::span<const WorldLightRecord> lights,
                                                u32 seed) {
    constexpr u32 samples = 8;
    if (grid.empty() || lights.size() <= samples + 1) return {};

    struct Point {
        u32 index, sortKey;
        double power;
    };
    std::vector<Point> points;
    points.reserve(lights.size());
    for (u32 i = 0; i < lights.size(); ++i) {
        const auto& light = lights[i];
        if (light.identity[1] != 1u) continue;
        const auto& c = light.color_intensity;
        const float peak = std::max({c.x, c.y, c.z, 0.f});
        points.push_back({i, peak == c.x ? 0u : peak == c.y ? 1u : 2u, double(peak) * c.w});
    }
    if (points.size() <= samples + 1) return {};

    // Keep the strongest point and every other light type exact.
    auto strongest = std::max_element(points.begin(), points.end(), [&](const Point& a, const Point& b) {
        if (a.power != b.power) return a.power < b.power;
        return lights[a.index].identity[0] > lights[b.index].identity[0];
    });
    const u32 hero = strongest->index;
    points.erase(strongest);
    double total = 0;
    SampledPointGroup group{float(points.front().power), true};
    for (const auto& p : points) {
        total += p.power;
        const auto& id = lights[p.index].identity;
        if (!id[3] || float(p.power) != group.common_power) group.common_power = 0.f;
        if (id[2]) group.unshadowed = false;
    }
    if (total == 0) return {};

    // Keep the primary colour strata, then group nearby receivers' light
    // sources within each stratum. Only the proposal order changes.
    {
        auto low = lights[points.front().index].position_range;
        auto high = low;
        for (const auto& p : points) {
            const auto& v = lights[p.index].position_range;
            low.x = std::min(low.x, v.x); high.x = std::max(high.x, v.x);
            low.y = std::min(low.y, v.y); high.y = std::max(high.y, v.y);
            low.z = std::min(low.z, v.z); high.z = std::max(high.z, v.z);
        }
        // Spread ten position bits into every third bit of a Morton key.
        const auto spread = [](double x, double lo, double hi) {
            u32 b = hi > lo ? u32((x - lo) * 1023.0 / (hi - lo)) : 0u;
            b = (b | (b << 16)) & 0x030000ffu;
            b = (b | (b <<  8)) & 0x0300f00fu;
            b = (b | (b <<  4)) & 0x030c30c3u;
            return (b | (b << 2)) & 0x09249249u;
        };
        for (auto& p : points) {
            const auto& v = lights[p.index].position_range;
            p.sortKey = (p.sortKey << 30) | spread(v.x, low.x, high.x) |
                        (spread(v.y, low.y, high.y) << 1) | (spread(v.z, low.z, high.z) << 2);
        }
    }

    // Adjacent CDF intervals of similar colour reduce chromatic noise when
    // stratifying. The 10% uniform component preserves support for every point.
    std::stable_sort(points.begin(), points.end(), [](const Point& a, const Point& b) {
        return a.sortKey < b.sortKey;
    });
    grid.reserve(grid.size() + 3 + lights.size() + points.size());
    grid.insert(grid.end(), {0x574c5331u, u32(lights.size() - points.size()), seed}); // WLS1
    for (u32 i = 0; i < lights.size(); ++i)
        if (i == hero || lights[i].identity[1] != 1u) grid.push_back(i);

    // Store exclusive ends on an integer lattice. The shader weights by the
    // actual interval length after rounding. 8 strata of 2^24 outcomes each.
    constexpr u32 ticks = samples << 24;
    const u32 count = u32(points.size());
    bool uniform = group.common_power > 0.f && count <= 4096u;
    double prefix = 0;
    for (u32 j = 0; j < points.size(); ++j) {
        prefix += points[j].power;
        const double cdf = 0.9 * (prefix / total) + 0.1 * (j + 1) / points.size();
        const u32 end = j + 1 == count ? ticks : u32(cdf * ticks);
        // Test the actual quantized CDF. Equal float powers alone do not
        // guarantee the same integer boundaries after prefix accumulation.
        if (uniform && end != u64(j + 1) * ticks / count) uniform = false;
        grid.push_back(end);
        grid.push_back(points[j].index);
    }
    if (uniform) {
        // Round the fractional width up. For j <= count <= 4096 the error
        // in j * step is < j/2^24 <= 1/count, so no floor boundary moves.
        const u64 fraction = u64(ticks % count) << 24;
        group.uniform_step = 1u + u32((fraction + count - 1u) / count);
    }
    return group;
}

} // namespace primal::graphics

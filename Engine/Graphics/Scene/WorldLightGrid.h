#pragma once

#include "Graphics/Scene/RenderSceneSnapshot.h"
#include "Graphics/Scene/WorldLightSnapshot.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <vector>

namespace primal::graphics {

// Flattened std430 words shared with WorldLightGrid.glsl. Off-grid receivers
// and overflowing cells use the complete light snapshot, in submission order.
inline std::vector<u32> BuildWorldLightGrid(std::span<const InstanceData> instances,
                                            std::span<const WorldLightRecord> lights, u32 capacity) {
    constexpr u32 side = 8;
    constexpr u32 cellCount = side * side * side;
    constexpr u32 headerWords = 20;
    std::vector<u32> words(headerWords + 2 * cellCount);
    if (instances.empty()) return {};

    constexpr float limit = std::numeric_limits<float>::max();
    std::array<float,3> low{limit, limit, limit};
    std::array<float,3> high{-limit, -limit, -limit};
    // Under fast-math the optimizer can fold even a bit_cast finiteness check.
    // Read back integer bits before using these bounds in floating-point arithmetic.
    const auto finite = [](float value) {
        const volatile u32 bits = std::bit_cast<u32>(value);
        return (bits & 0x7f800000u) != 0x7f800000u;
    };
    for (const auto& instance : instances) {
        const float centre[]{instance.bounds_center.x, instance.bounds_center.y, instance.bounds_center.z};
        const float radius = instance.bounds_radius;
        if (!finite(radius) || radius < 0) return {};
        for (u32 axis = 0; axis < 3; ++axis) {
            if (!finite(centre[axis]) || std::abs(double(centre[axis])) + double(radius) > limit) return {};
            low[axis] = std::min(low[axis], centre[axis] - radius);
            high[axis] = std::max(high[axis], centre[axis] + radius);
        }
    }
    words[0] = 0x574c4731u;
    words[1] = side;
    words[2] = capacity;
    words[3] = u32(lights.size());
    float step[3], cellPadding[3];
    for (u32 axis = 0; axis < 3; ++axis) {
        // Include receiver bias, boundary rounding and flat geometry.
        low[axis] -= .01f;
        high[axis] += .01f;
        const double extent = double(high[axis]) - double(low[axis]);
        if (extent <= 0 || extent > limit) return {};
        step[axis] = float(extent) / side;
        // Receiver lookup subtracts the origin and multiplies by the stored
        // reciprocal. Those rounded operations can assign a boundary point
        // to the adjacent cell. Fixed millimetre padding rounds away on large scenes.
        const float scale = std::max({std::abs(low[axis]), std::abs(high[axis]), float(extent)});
        cellPadding[axis] = std::max(.001f, 8 * std::numeric_limits<float>::epsilon() * scale);
        words[4+axis] = std::bit_cast<u32>(low[axis]);
        words[8+axis] = std::bit_cast<u32>(1.f / step[axis]);
    }

    // Test one light against eight X cells together. A full cell stays
    // closed after overflow because the shader falls back to the full list.
    constexpr u32 rows = side * side;
    std::array<u32, rows> open;
    open.fill((1u << side) - 1u);
    // Temporary cell slices keep light indices in submission order. Compact
    // only the non-overflowing slices into the existing WLG1 layout below.
    const auto stride = std::min<std::size_t>(capacity, lights.size());
    std::vector<u32> indices(stride * cellCount);
    float cellLow[3][side], cellHigh[3][side];
    for (u32 axis = 0; axis < 3; ++axis) {
        for (u32 c = 0; c < side; ++c) {
            cellLow[axis][c] = low[axis] + c * step[axis] - cellPadding[axis];
            cellHigh[axis][c] = low[axis] + (c+1) * step[axis] + cellPadding[axis];
        }
    }
    for (u32 i = 0; i < lights.size() && words[11] < cellCount; ++i) {
        const auto& light = lights[i];
        const auto& p = light.position_range;
        const float centre[]{p.x, p.y, p.z};
        float radius = p.w;
        const bool bounded = light.identity[1] != 0u && radius > 0;
        // Rectangle range applies around each sampled emitter point.
        if (bounded && light.identity[1] == 3u) {
            const auto length = [](const math::v4& v) { return std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z); };
            radius += length(light.half_right_area) + length(light.half_up_sides);
        }
        const float radiusSquared = radius * radius;
        float distance[3][side];
        for (u32 axis = 0; axis < 3; ++axis) {
            for (u32 c = 0; c < side; ++c)
                distance[axis][c] = std::max({cellLow[axis][c] - centre[axis], 0.f, centre[axis] - cellHigh[axis][c]});
        }
        for (u32 z = 0; z < side; ++z) {
            const float dz = distance[2][z];
            if (bounded && dz*dz > radiusSquared) continue;
            for (u32 y = 0; y < side; ++y) {
                const auto row = z * side + y;
                const float dy = distance[1][y];
                if (!open[row] || (bounded && dy*dy > radiusSquared)) continue;
                u32 hits = 0;
                for (u32 x = 0; x < side; ++x) {
                    const float dx = distance[0][x];
                    if (bounded && dx*dx + dy*dy + dz*dz > radiusSquared) continue;
                    hits |= 1u << x;
                }
                for (hits &= open[row]; hits; hits &= hits - 1) {
                    const u32 x = std::countr_zero(hits);
                    const u32 cell = row * side + x;
                    auto& count = words[headerWords + 2*cell + 1];
                    if (count == capacity) {
                        count = ~u32(0);
                        ++words[11];
                        open[row] &= ~(1u << x);
                    } else {
                        indices[cell * stride + count++] = i;
                    }
                }
            }
        }
    }
    for (u32 cell = 0; cell < cellCount; ++cell) {
        words[headerWords + 2*cell] = u32(words.size());
        const auto count = words[headerWords + 2*cell + 1];
        if (!count || count == ~u32(0)) continue;
        const auto begin = indices.begin() + cell * stride;
        words.insert(words.end(), begin, begin + count);
        words[12] = std::max(words[12], count);
    }
    words[13] = u32(words.size()) - headerWords - cellCount*2;
    return words;
}

} // namespace primal::graphics

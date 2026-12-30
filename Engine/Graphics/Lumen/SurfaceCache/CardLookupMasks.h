#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <vector>

namespace prism::graphics::lumen::lookup_masks {
// Each axis stores 31 ordered split keys and 32 bitsets in lookup order.
constexpr uint32_t bins = 32;
inline uint32_t AxisWords(uint32_t count) {
    return bins - 1 + bins * ((count + 31u) / 32u);
}

// Preserve float order without CPU/GPU rounding at cell edges. Coalesce signed
// zeros and subnormals so flushing to zero can only add candidates.
inline uint32_t Key(float value, uint32_t nanKey) {
    const auto bits = std::bit_cast<uint32_t>(value);
    const auto magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return nanKey;
    if (magnitude < 0x00800000u) return 0x80000000u;
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

template<class Lookup>
void Append(std::span<const Lookup> rows, std::vector<uint32_t>& data) {
    const uint32_t words = (uint32_t(rows.size()) + 31u) / 32u;
    std::vector<uint32_t> edges;
    edges.reserve(2 * rows.size());
    for (uint32_t axis = 0; axis < 3; ++axis) {
        const auto component = [axis](const auto& v) { return axis == 0 ? v.x : axis == 1 ? v.y : v.z; };
        edges.clear();
        for (const auto& row : rows) {
            if (!row.card_count) continue;
            edges.push_back(Key(component(row.aabb_min), 0u));
            edges.push_back(Key(component(row.aabb_max), 0xffffffffu));
        }
        // Quantiles keep thin surfaces in the distribution. Both endpoints
        // use upper_bound, including ties and zero-thickness boxes.
        std::sort(edges.begin(), edges.end());
        const size_t base = data.size();
        data.resize(base + AxisWords(uint32_t(rows.size())));
        if (edges.empty()) continue;
        auto* cuts = data.data() + base;
        for (uint32_t i = 1; i < bins; ++i) cuts[i-1] = edges[edges.size() * i / bins];
        const auto bin = [cuts](uint32_t key) {
            return uint32_t(std::upper_bound(cuts, cuts + bins - 1, key) - cuts);
        };
        auto* masks = cuts + bins - 1;
        for (uint32_t i = 0; i < rows.size(); ++i) {
            if (!rows[i].card_count) continue;
            const auto lo = bin(Key(component(rows[i].aabb_min), 0u));
            const auto hi = bin(Key(component(rows[i].aabb_max), 0xffffffffu));
            for (uint32_t b = lo; b <= hi; ++b)
                masks[b * words + i / 32u] |= 1u << (i % 32u);
        }
    }
}
}

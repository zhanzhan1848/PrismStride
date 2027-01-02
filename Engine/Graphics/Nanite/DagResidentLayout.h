#pragma once

#include "CommonHeaders.h"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <map>
#include <vector>

namespace prism::graphics::nanite {

// Offsets are in u32 indices, triangle bytes and vertices respectively.
// Each geometry owns one independent region per stream. Both attribute
// buffers use the same vertex offset. No shader indirection is required.
struct DagRegion {
    u32 index{}, triangle{}, vertex{};
    u64 Bytes() const { return u64(index) * 4 + triangle + u64(vertex) * 36; }
};

struct DagMeshRange {
    DagRegion offset, count;
};

struct DagUploadPatch {
    u32 mesh{};
    DagRegion staging;
};

// Describes the contents of one physical set of buffers, including when
// that set has missed several publications. The active set is never patched.
struct DagResidentLayout {
    std::vector<u32> resident;
    std::vector<DagMeshRange> meshes;
    DagRegion capacity, live;
    // Physical offsets below this boundary belong to eager (skinned) geometry.
    // This region is never part of a worker patch or a free interval.
    DagRegion pinned{};

    // After dense packing there are no holes. Growth reserve is only a
    // request for a new allocation, not part of the upload to a spare.
    bool FitsDense(const DagRegion& have) const noexcept {
        return live.index <= have.index && live.triangle <= have.triangle && live.vertex <= have.vertex;
    }
};

// Preserve the sort order across fields, including ties, when vertex
// placement is deferred until the remap knows its exact row counts.
inline bool PlaceDagPatches(DagResidentLayout& next, const std::vector<u8>& dirty,
                            std::vector<u32>& order, std::initializer_list<u32 DagRegion::*> fields) {
    // Reclaim the complement of all retained intervals, independently for
    // each stream. Best-fit prevents a small mesh from consuming a large gap.
    std::vector<u64> used;
    used.reserve(next.meshes.size());
    for (auto field : fields) {
        const u32 capacity = next.capacity.*field;
        if (next.live.*field > capacity) return false;
        used.clear();
        for (size_t i = 0; i < next.meshes.size(); ++i) {
            const auto& mesh = next.meshes[i];
            if (dirty[i] || !(mesh.count.*field)) continue;
            used.push_back((u64(mesh.offset.*field) << 32) | (mesh.count.*field));
        }
        std::sort(used.begin(), used.end());
        std::multimap<u32, u32> gaps;
        u32 end = next.pinned.*field;
        if (end > capacity) return false;
        for (u64 key : used) {
            const u32 offset = static_cast<u32>(key >> 32), count = static_cast<u32>(key);
            if (offset < end || offset > capacity || count > capacity - offset) return false;
            if (offset > end) gaps.emplace(offset - end, end);
            end = offset + count;
        }
        if (end < capacity) gaps.emplace(capacity - end, end);
        std::sort(order.begin(), order.end(), [&](u32 a, u32 b) {
            return next.meshes[a].count.*field > next.meshes[b].count.*field;
        });
        for (u32 i : order) {
            auto& mesh = next.meshes[i];
            const u32 count = mesh.count.*field;
            if (!count) continue;
            const auto it = gaps.lower_bound(count);
            if (it == gaps.end()) return false;
            auto [size, first] = *it;
            gaps.erase(it);
            mesh.offset.*field = first;
            if (size > count) gaps.emplace(size - count, first + count);
        }
    }
    return true;
}

} // namespace prism::graphics::nanite

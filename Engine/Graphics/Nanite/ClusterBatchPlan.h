#pragma once

#include "GeometryUpload.h"
#include "../Scene/RenderSceneSnapshot.h"
#include <algorithm>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace prism::graphics::nanite {

struct ClusterSegment {
    u32 source_instance;
    u32 first_in_asset;
    u32 local_base;
    u32 count;
};

struct ClusterBatch {
    u64 global_base{};
    u32 cluster_count{};
    std::vector<ClusterSegment> segments;

    // Slice the validated meshlet column of the merged draw map. Each
    // segment keeps the global asset offset but uses a batch-local owner.
    bool Pack(std::span<const InstanceData> instances, std::span<const u32> meshlets,
              std::span<InstanceData> localInstances, std::span<ClusterMapEntry> localMap) const {
        // The current R32 visibility target reserves eight bits for the
        // primitive. Reject an unrepresentable map before packing batch zero.
        if (meshlets.size() > (1u << 24) ||
            localInstances.size() < segments.size() || localMap.size() < cluster_count ||
            global_base > meshlets.size() || cluster_count > meshlets.size() - global_base) return false;
        for (u32 owner = 0; owner < segments.size(); ++owner) {
            const auto& part = segments[owner];
            if (part.source_instance >= instances.size() || u64(part.local_base) + part.count > cluster_count)
                return false;
            auto& inst = localInstances[owner];
            inst = instances[part.source_instance];
            if (u64(inst.cluster_map_base) + part.first_in_asset != global_base + part.local_base ||
                u64(part.first_in_asset) + part.count > inst.cluster_count) return false;
            inst.cluster_start = inst.cluster_map_base = part.local_base;
            inst.cluster_count = part.count;
            const u32 material = inst.material_id == id::invalid_id ? 0u : inst.material_id;
            for (u32 i = 0; i < part.count; ++i) {
                const u32 local = part.local_base + i;
                localMap[local] = {meshlets[global_base + local], owner, material, 0u};
            }
        }
        return true;
    }
};

// The caller supplies the effective per-dispatch limits and a single
// snapshot. The batch is borrowed only for the duration of the callback.
template<class Consume, class PageKey = std::nullptr_t>
bool ForEachClusterBatch(std::span<const InstanceData> instances, u64 clusterCount,
                         u32 instanceCapacity, u32 clusterCapacity, Consume consume, PageKey pageKey = nullptr) {
    if (instances.size() > std::numeric_limits<u32>::max() ||
        (clusterCount && (!instanceCapacity || !clusterCapacity))) return false;

    // Validate the entire range before emitting a prefix. At most UINT32_MAX
    // input records with u32 counts can be summed exactly in u64.
    u64 total = 0;
    for (const auto& inst : instances) {
        if (!inst.cluster_count) continue;
        if (inst.cluster_start != total || inst.cluster_map_base != total) return false;
        total += inst.cluster_count;
    }
    if (total != clusterCount) return false;

    ClusterBatch batch;
    auto flush = [&] {
        if (!consume(std::as_const(batch))) return false;
        batch.global_base += batch.cluster_count;
        batch.cluster_count = 0;
        batch.segments.clear();
        return true;
    };
    u32 pages = 0;
    for (u32 owner = 0; owner < instances.size(); ++owner) {
        const u32 count = instances[owner].cluster_count;
        if (!count) continue;
        // Preserve draw order. A texture page switch ends a batch even if
        // another instance with the previous bindings occurs later.
        if constexpr (!std::is_same_v<PageKey, std::nullptr_t>) {
            // Mixed static rendering also splits at owner coverage changes,
            // including animated instances sharing a material with rigid ones.
            const auto material = instances[owner].material_id;
            u32 next;
            if constexpr (std::is_invocable_v<PageKey, u32, u32>) next = pageKey(material, owner);
            else next = pageKey(material);
            if (batch.cluster_count && pages != next && !flush()) return false;
            pages = next;
        }
        for (u32 first = 0; first < count;) {
            const u32 length = std::min(count - first, clusterCapacity - batch.cluster_count);
            batch.segments.push_back({owner, first, batch.cluster_count, length});
            first += length;
            batch.cluster_count += length;
            if ((batch.cluster_count == clusterCapacity || batch.segments.size() == instanceCapacity) &&
                !flush()) return false;
        }
    }
    return !batch.cluster_count || consume(std::as_const(batch));
}

} // namespace prism::graphics::nanite

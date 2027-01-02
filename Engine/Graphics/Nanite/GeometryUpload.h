#pragma once

#include "../RHI/Core/RHITypes.h"
#include "../../Common/Id.h"
#include "../../Utilities/Vector.h"
#include <cstring>
#include <unordered_map>

namespace prism::graphics::nanite {

// Binding 12 is shared by culling and rasterization.
struct ClusterMapEntry {
    u32 globalMeshletIndex;
    u32 instanceIndex;
    u32 materialID;
    u32 padding;
};
static_assert(sizeof(ClusterMapEntry) == 16);

// Packed MSHL indices are relative to a single meshlet, even when the
// next vertex is addressable in the merged buffer. Skip any alignment tail.
inline bool ValidLocalTriangleIndices(const u8* triangles, u64 bytes, u32 offset,
                                      u32 triangleCount, u32 vertexCount) {
    const u64 end = u64(offset) + 3ull * triangleCount;
    if (!triangles || end > bytes) return false;
    for (u64 i = offset; i < end; ++i)
        if (triangles[i] >= vertexCount) return false;
    return true;
}

// Append each geometry once, in first-use order. A range must fit its own
// asset, even when a neighboring geometry would make the global index valid.
// Both outputs are scratch data until the whole build succeeds.
template<class Instances, class KeyFn, class AppendGeometry>
bool BuildMergedInstanceMeshletBases(const Instances& instances, u32 clusterCount, KeyFn keyOf, AppendGeometry append,
                                utl::vector<u32>& bases) {
    struct Range { u32 base, count; };
    std::unordered_map<u64, Range> ranges;
    bases.resize(instances.size());
    u32 covered = 0;
    u32 next = 0;
    for (u32 i = 0; i < instances.size(); ++i) {
        const auto& instance = instances[i];
        const u32 count = instance.cluster_count;
        bases[i] = 0;
        if (!count) continue;
        if (instance.cluster_map_base != covered || count > clusterCount - covered)
            return false;
        const u64 key = keyOf(instance);
        auto [it, first] = ranges.try_emplace(key, Range{next, count});
        if (first) {
            if (append(instance, key) != count) return false;
            next += count;
        } else if (it->second.count != count) {
            return false;
        }
        bases[i] = it->second.base;
        covered += count;
    }
    return covered == clusterCount;
}

template<class Instances, class AppendGeometry>
bool BuildMergedClusterMap(const Instances& instances, u32 clusterCount, AppendGeometry append,
                           utl::vector<ClusterMapEntry>& entries, utl::vector<u32>& meshlets) {
    utl::vector<u32> bases;
    if (!BuildMergedInstanceMeshletBases(
        instances, clusterCount,
        [](const auto& instance) -> u64 { return static_cast<u64>(instance.geometry_id); },
        [&](const auto& instance, u64) -> u32 { return append(instance.geometry_id); },
        bases)) return false;
    entries.clear();
    meshlets.clear();
    for (u32 i = 0; i < instances.size(); ++i) {
        const auto& instance = instances[i];
        const auto material = instance.material_id == id::invalid_id ? 0u : instance.material_id;
        for (u32 j = 0; j < instance.cluster_count; ++j) {
            entries.push_back({bases[i] + j, i, material, 0u});
            meshlets.push_back(bases[i] + j);
        }
    }
    return true;
}

// Merged geometry uses host-visible buffers where available. Device-local
// buffers (Vulkan Static geometry or D3D12 UAV default heaps) skip host
// mapping and use the device staging path directly.
template<class Device>
bool UploadGeometryBuffer(Device& device, rhi::ResourceHandle buffer,
                          const void* data, u64 bytes, u64 capacity,
                          bool preferHostMap = true) {
    if (buffer == rhi::handles::INVALID_RESOURCE || !data || !bytes || bytes > capacity)
        return false;
    if (preferHostMap) {
        if (void* dst = device.MapBuffer(buffer)) {
            std::memcpy(dst, data, bytes);
            device.UnmapBuffer(buffer);
            return true;
        }
    }
    return device.UpdateBufferData(buffer, data, bytes, 0);
}

} // namespace prism::graphics::nanite

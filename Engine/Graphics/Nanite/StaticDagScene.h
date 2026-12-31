#pragma once
#include "GeometryUpload.h"
#include "../RHI/Core/RHIMeshAsset.h"
#include "../Scene/RenderSceneSnapshot.h"
#include <span>
#include <memory>
#include <vector>

namespace prism::graphics::rhi { class RHIDeviceBase; }

namespace prism::graphics::nanite {

// Only the Player main view can name the appended DAG rows. All other
// consumers keep their original meshlet counts, instance ranges and IDs.
struct StaticDagPages;
struct StaticDagScene {
    rhi::ResourceHandle hierarchy{rhi::handles::INVALID_RESOURCE};
    std::vector<u8> eligible;
    u32 tasks{}, meshlets{}, originals{};
    float pixelError{};
    std::shared_ptr<StaticDagPages> pages;
    u32 reservedIndices{}, reservedBytes{};
    u64 generation{};

    // Only the serialized main view may change these shared suffixes.
    bool Publish(rhi::RHIDeviceBase& device, std::span<const InstanceData> instances,
                 const math::m4x4& view, rhi::ResourceHandle headers, rhi::ResourceHandle indices,
                 rhi::ResourceHandle triangles, u64 frame);

    void Build(rhi::RHIDeviceBase& device, const char* directory, std::span<const InstanceData> instances,
               utl::vector<rhi::RHIMeshlet>& headers, utl::vector<u32>& vertices, utl::vector<u8>& triangles,
               utl::vector<ClusterMapEntry>& map);
    void Release(rhi::RHIDeviceBase& device);
};
} // namespace prism::graphics::nanite

#pragma once
#include "GeometryUpload.h"
#include "../RHI/Core/RHIMeshAsset.h"
#include "../Scene/RenderSceneSnapshot.h"
#include <span>
#include <vector>

namespace prism::graphics::rhi { class RHIDeviceBase; }

namespace prism::graphics::nanite {

// Only the Player main view can name the appended DAG rows. All other
// consumers keep their original meshlet counts, instance ranges and IDs.
struct StaticDagScene {
    rhi::ResourceHandle hierarchy{rhi::handles::INVALID_RESOURCE};
    std::vector<u8> eligible;
    u32 tasks{}, meshlets{}, originals{};
    float pixelError{};

    void Build(rhi::RHIDeviceBase& device, const char* directory, std::span<const InstanceData> instances,
               utl::vector<rhi::RHIMeshlet>& headers, utl::vector<u32>& vertices, utl::vector<u8>& triangles,
               utl::vector<ClusterMapEntry>& map);
    void Release(rhi::RHIDeviceBase& device);
};
} // namespace prism::graphics::nanite

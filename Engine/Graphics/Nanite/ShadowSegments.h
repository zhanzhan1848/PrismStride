#pragma once

#include <cstdint>
#include <vector>

namespace prism::graphics::nanite::shadow_segments {

// Same encoding as stage6_pack_visible_clusters in GPUCullingPipeline.wgsl.
// The instance index in a shadow draw addresses one complete-triangle segment.
inline constexpr std::uint32_t kClusterLimit = 1u << 24;
inline constexpr std::uint32_t kVertices = 63;
inline constexpr std::uint32_t kTriangleLimit = 128;
inline constexpr std::uint32_t kTriangles = kVertices / 3;
static_assert(kVertices % 3 == 0 && kTriangleLimit <= kTriangles * 256);

inline bool AppendPair(std::uint32_t owner, std::uint32_t cluster, std::uint32_t triangleCount,
                   std::vector<std::uint32_t>& stream) {
    if (cluster >= kClusterLimit || triangleCount > kTriangleLimit) return false;
    const auto count = (triangleCount + kTriangles - 1) / kTriangles;
    for (std::uint32_t segment = 0; segment < count; ++segment) {
        stream.push_back(owner);
        stream.push_back(cluster | (segment << 24));
    }
    return true;
}

} // namespace prism::graphics::nanite::shadow_segments

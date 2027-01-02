#pragma once
#include <array>
#include <cstdint>

namespace prism::graphics {

// CPU identity of one published opaque depth cascade, scoped to one frame slot.
struct WorldCascadeSource {
    uint64_t sceneEpoch{}, geometryDigest{}, shadowLodConfig{};
    uint32_t sunId{UINT32_MAX};
    // Actual cluster, instance, meshlet, index and position buffers read by raster.
    std::array<uint64_t, 5> casterBuffers{};
    uint64_t pipeline{}, depthTarget{}, sampledDepth{};
    std::array<uint32_t, 16> projection{};
    bool disableFrustumCull{};
    bool operator==(const WorldCascadeSource&) const = default;
};

struct WorldCascadeResidency {
    WorldCascadeSource source{};
    uint64_t completionSerial{};
    bool encoded{};

    bool Matches(const WorldCascadeSource& requested, bool complete) const {
        return encoded && complete && requested.sceneEpoch && requested.geometryDigest && source == requested;
    }
};
}

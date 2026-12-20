#pragma once

#include "../Common/PrismNamespace.h"
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace prism::fluid {

struct PointCacheFrame {
    std::vector<std::array<float, 3>> positions;
    std::uint32_t frameId{0};
    bool hasFrame{false};
};

// Replays PCH1 point caches at their authored frame IDs. This is a cache
// reader, not a simulation solver: missing IDs produce an empty frame and the
// last authored frame is held after the cache ends.
class PointCachePlayback {
public:
    static constexpr std::uint32_t MaxPoints = 4096;

    PointCachePlayback();
    ~PointCachePlayback();
    PointCachePlayback(const PointCachePlayback&) = delete;
    PointCachePlayback& operator=(const PointCachePlayback&) = delete;

    bool Load(const char* path, float fps, float metersPerUnit,
              const char* upAxis, std::string& error);
    bool Sample(double seconds, PointCacheFrame& frame, std::string& error) const;
    void Reset();

    bool loaded() const;
    std::uint32_t frameCount() const;
    std::uint32_t pointCount() const;
    std::uint32_t firstFrameId() const;
    std::uint32_t lastFrameId() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace prism::fluid

#ifdef NDEBUG
#undef NDEBUG
#endif

#include "Engine/Fluid/PointCachePlayback.h"
#include "Engine/ParticleFX/interop/GeometryCache.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using prism::fluid::PointCacheFrame;
using prism::fluid::PointCachePlayback;
using prism::pfx::interop::geometry_cache;

namespace {
bool make_cache(const std::filesystem::path& path, std::uint32_t point_count,
                bool sparse, std::string& error) {
    geometry_cache cache;
    std::vector<float> points(std::size_t(point_count) * 3);
    for (std::uint32_t i = 0; i < point_count; ++i) {
        points[i * 3 + 0] = float(i + 1);
        points[i * 3 + 1] = float(i + 2);
        points[i * 3 + 2] = float(i + 3);
    }
    if (cache.add_frame_at(sparse ? 10u : 0u, points.data(), point_count) == UINT32_MAX)
        return false;
    if (sparse) {
        points[0] = 4.0f;
        points[1] = 5.0f;
        points[2] = 6.0f;
        if (cache.add_frame_at(12u, points.data(), point_count) == UINT32_MAX) return false;
        points[0] = 7.0f;
        points[1] = 8.0f;
        points[2] = 9.0f;
        if (cache.add_frame_at(15u, points.data(), point_count) == UINT32_MAX) return false;
    }
    return cache.save(path.string().c_str(), error);
}

void test_sparse_frames_axis_conversion_and_last_frame_hold(const std::filesystem::path& dir) {
    const auto path = dir / "sparse.pcache";
    std::string error;
    assert(make_cache(path, 2, true, error));

    PointCachePlayback playback;
    assert(playback.Load(path.string().c_str(), 2.0f, 2.0f, "Z", error));
    assert(playback.frameCount() == 3);
    assert(playback.pointCount() == 2);
    assert(playback.firstFrameId() == 10 && playback.lastFrameId() == 15);

    PointCacheFrame frame;
    assert(playback.Sample(4.5, frame, error)); // ID 9 precedes the cache.
    assert(!frame.hasFrame && frame.positions.empty());
    assert(playback.Sample(5.0, frame, error)); // ID 10.
    assert(frame.hasFrame && frame.frameId == 10 && frame.positions.size() == 2);
    assert(frame.positions[0] == (std::array<float, 3>{2.0f, 6.0f, -4.0f}));

    assert(playback.Sample(5.5, frame, error)); // ID 11 is a real gap.
    assert(!frame.hasFrame && frame.frameId == 11 && frame.positions.empty());
    assert(playback.Sample(6.0, frame, error)); // ID 12.
    assert(frame.hasFrame && frame.frameId == 12);
    assert(frame.positions[0] == (std::array<float, 3>{8.0f, 12.0f, -10.0f}));

    assert(playback.Sample(8.0, frame, error)); // Past ID 15: hold actual last frame.
    assert(frame.hasFrame && frame.frameId == 15);
    assert(frame.positions[0] == (std::array<float, 3>{14.0f, 18.0f, -16.0f}));
    assert(!playback.Sample(-0.1, frame, error));

    assert(playback.Load(path.string().c_str(), 240.0f, 2.0f, "Y", error));
    assert(playback.Sample(0.05, frame, error) && frame.hasFrame && frame.frameId == 12);
    assert(playback.Load(path.string().c_str(), 30.f, 1.f, "Y", error));
    assert(playback.Sample(10.0/30.0, frame, error) && frame.hasFrame && frame.frameId == 10);
    assert(playback.Sample(10.0/30.0 - 1e-8, frame, error) && !frame.hasFrame);
    assert(playback.Load(path.string().c_str(), 2.0f, 2.0f, "Y", error));
    assert(playback.Sample(5.0, frame, error));
    assert(frame.positions[0] == (std::array<float, 3>{2.0f, 4.0f, 6.0f}));
}

void test_invalid_path_and_capacity(const std::filesystem::path& dir) {
    std::string error;
    PointCachePlayback playback;
    assert(!playback.Load((dir / "missing.pcache").string().c_str(), 24.0f, 1.0f, "Y", error));
    assert(!error.empty());

    const auto oversized = dir / "oversized-points.pcache";
    assert(make_cache(oversized, PointCachePlayback::MaxPoints + 1, false, error));
    assert(!playback.Load(oversized.string().c_str(), 24.0f, 1.0f, "Y", error));
    assert(error.find("4096") != std::string::npos);
}
} // namespace

int main() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::temp_directory_path() / ("primal_point_cache_" + std::to_string(stamp));
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    assert(!ec);
    test_sparse_frames_axis_conversion_and_last_frame_hold(dir);
    test_invalid_path_and_capacity(dir);
    std::filesystem::remove_all(dir, ec);
    std::puts("Point cache playback CPU checks passed");
    return 0;
}

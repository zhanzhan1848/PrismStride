#include "PointCachePlayback.h"

#ifndef DISABLE_PARTICLE_FX
#include "ParticleFX/interop/GeometryCache.h"
#endif

#include <algorithm>
#include <cmath>
#include <limits>

namespace prism::fluid {

struct PointCachePlayback::Impl {
#ifndef DISABLE_PARTICLE_FX
    prism::pfx::interop::geometry_cache cache;
#endif
    float fps{0.0f};
    float metersPerUnit{1.0f};
    bool zUp{false};
    std::uint32_t frameCount{0};
    std::uint32_t pointCount{0};
    std::uint32_t firstFrameId{0};
    std::uint32_t lastFrameId{0};
};

PointCachePlayback::PointCachePlayback() = default;
PointCachePlayback::~PointCachePlayback() = default;

bool PointCachePlayback::Load(const char* path, float fps, float metersPerUnit,
                              const char* upAxis, std::string& error) {
    if (!path || !*path) { error = "Choose a .pcache file"; return false; }
    if (!std::isfinite(fps) || fps <= 0.0f ||
        !std::isfinite(metersPerUnit) || metersPerUnit < 1e-6f || metersPerUnit > 1e6f) {
        error = "Point cache fps and metersPerUnit must be finite and in range";
        return false;
    }
    if (!upAxis || (std::string(upAxis) != "Y" && std::string(upAxis) != "Z")) {
        error = "Point cache upAxis must be Y or Z";
        return false;
    }
#ifdef DISABLE_PARTICLE_FX
    error = "Point cache playback is unavailable because PFX support is disabled";
    return false;
#else
    auto next = std::make_unique<Impl>();
    constexpr pfx::interop::geometry_cache_limits limits{1'000'000, MaxPoints, 512ull * 1024 * 1024};
    if (!next->cache.load(path, error, limits)) return false;
    const auto frames = next->cache.frame_count();
    const auto points = next->cache.point_count();
    if (!next->cache.frame_id_at(0, next->firstFrameId) ||
        !next->cache.frame_id_at(frames - 1, next->lastFrameId)) {
        error = "Point cache contains no usable frame IDs";
        return false;
    }
    next->fps = fps;
    next->metersPerUnit = metersPerUnit;
    next->zUp = std::string(upAxis) == "Z";
    next->frameCount = frames;
    next->pointCount = points;
    impl_ = std::move(next);
    error.clear();
    return true;
#endif
}

bool PointCachePlayback::Sample(double seconds, PointCacheFrame& frame,
                                std::string& error) const {
    frame = {};
    if (!impl_) { error = "Point cache playback is not loaded"; return false; }
    if (!std::isfinite(seconds) || seconds < 0.0) {
        error = "Point cache playback time must be finite and nonnegative";
        return false;
    }
#ifdef DISABLE_PARTICLE_FX
    error = "Point cache playback is unavailable because PFX support is disabled";
    return false;
#else
    // A timestamp obtained as frame / fps can be a few ULPs below its frame
    // boundary. Preserve that frame while keeping the authored gaps discrete.
    const double scaled = seconds * double(impl_->fps);
    const double boundary = std::round(scaled);
    const double tolerance = 4 * std::numeric_limits<double>::epsilon() * std::max(1.0, scaled);
    const double rawFrame = std::abs(scaled - boundary) <= tolerance ? boundary : std::floor(scaled);
    std::uint32_t requested = rawFrame >= std::numeric_limits<std::uint32_t>::max()
        ? impl_->lastFrameId : static_cast<std::uint32_t>(rawFrame);
    if (requested > impl_->lastFrameId) requested = impl_->lastFrameId;
    frame.frameId = requested;
    if (requested < impl_->firstFrameId) {
        error.clear();
        return true;
    }

    std::vector<prism::math::v3> raw(impl_->pointCount);
    if (!impl_->cache.sample_frame(requested, raw.data(), impl_->pointCount, error)) {
        if (error == "pcache frame ID is missing") {
            // A real timeline gap is intentionally empty. Do not synthesize or
            // interpolate a frame that the cache did not author.
            error.clear();
            return true;
        }
        return false;
    }

    frame.positions.reserve(raw.size());
    for (const auto& p : raw) {
        const float x = p.x * impl_->metersPerUnit;
        const float y = (impl_->zUp ? p.z : p.y) * impl_->metersPerUnit;
        const float z = (impl_->zUp ? -p.y : p.z) * impl_->metersPerUnit;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            frame = {};
            error = "Scaled point cache position is non-finite";
            return false;
        }
        frame.positions.push_back({x, y, z});
    }
    frame.hasFrame = true;
    error.clear();
    return true;
#endif
}

void PointCachePlayback::Reset() { impl_.reset(); }
bool PointCachePlayback::loaded() const { return bool(impl_); }
std::uint32_t PointCachePlayback::frameCount() const { return impl_ ? impl_->frameCount : 0; }
std::uint32_t PointCachePlayback::pointCount() const { return impl_ ? impl_->pointCount : 0; }
std::uint32_t PointCachePlayback::firstFrameId() const { return impl_ ? impl_->firstFrameId : 0; }
std::uint32_t PointCachePlayback::lastFrameId() const { return impl_ ? impl_->lastFrameId : 0; }

} // namespace prism::fluid

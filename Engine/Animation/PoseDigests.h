#pragma once
#include "AnimationAssets.h"
#include <cstring>
#include <memory>
#include <span>

namespace prism::animation {

// A skeleton owns one immutable sorted table. A change of clip, loop phase,
// layering or IK is harmless: the complete evaluated matrices are the key.
class PoseDigestTable {
public:
    static std::shared_ptr<const PoseDigestTable> load(const char* skeletonPath,
        std::span<const u8> skeletonBytes, const skeleton_data& skeleton);
    static std::shared_ptr<const PoseDigestTable> decode(std::span<const u8> file,
        std::span<const u8> skeletonBytes, const skeleton_data& skeleton);

    u32 count() const { return count_; }
    u64 find(u64 bindDigest, std::span<const f32> matrices) const {
        if (bindDigest != geometry_ || matrices.size_bytes() != keyBytes_) return 0;
        size_t lo = 0, hi = count_;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            const auto* entry = rows_.data() + mid * (keyBytes_ + sizeof(u64));
            const int cmp = std::memcmp(matrices.data(), entry, keyBytes_);
            if (cmp == 0) {
                u64 digest;
                std::memcpy(&digest, entry + keyBytes_, sizeof(digest));
                return digest;
            }
            if (cmp < 0) hi = mid;
            else lo = mid + 1;
        }
        return 0;
    }
private:
    u64 geometry_{};
    u32 keyBytes_{}, count_{};
    std::vector<u8> rows_;
};

// Offline only. Sample the same fixed tick, FK and position stream as Play.
bool bake_pose_digests(const skeleton_data&, std::span<const clip_data>,
    std::span<const float> bindPositions, u64 geometryDigest,
    std::span<const u8> skeletonBytes, std::vector<u8>& output);

} // namespace prism::animation

#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>

namespace prism::player {
struct VisualWorkPolicy {
    std::uint32_t targetWorkUs{};
    std::uint32_t recoveryFrames{};
    std::uint32_t materialBatchesPerFrame{};
    std::uint32_t pressureSpriteLimit{std::numeric_limits<std::uint32_t>::max()};
};

// One material batch binds one entity's complete set of up to three textures.
// Scene geometry, entity creation and gameplay always run before optional work.
class VisualWorkBudget {
public:
    explicit VisualWorkBudget(VisualWorkPolicy policy) : policy_(policy) {}
    void BeginFrame(std::size_t pending, std::uint64_t previousWorkUs) {
        if (!policy_.targetWorkUs) return;
        if (pending || previousWorkUs > policy_.targetWorkUs) {
            pressured_ = true;
            healthyFrames_ = 0;
        } else if (pressured_ && ++healthyFrames_ >= policy_.recoveryFrames) {
            pressured_ = false;
        }
    }
    bool Pressured() const { return pressured_; }
    std::uint32_t SpriteLimit() const {
        return pressured_ ? policy_.pressureSpriteLimit : std::numeric_limits<std::uint32_t>::max();
    }
    std::size_t MaterialAllowance(std::size_t pending) const {
        return std::min<std::size_t>(pending, policy_.materialBatchesPerFrame);
    }
private:
    VisualWorkPolicy policy_;
    bool pressured_{};
    std::uint32_t healthyFrames_{};
};
}

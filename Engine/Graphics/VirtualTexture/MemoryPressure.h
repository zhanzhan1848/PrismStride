#pragma once

#include <algorithm>
#include <cstdint>

namespace primal::graphics::vt {

// One call per rendered frame. The caller supplies a single accounting domain
// (device budget, or an explicit local cap and that pool's own byte count).
// A decision never changes resources. Shadow users only record the result.
class MemoryPressure {
public:
    using Bytes = std::uint64_t;
    using Count = std::uint32_t;
    struct Decision {
        Count limit;
        Bytes expected; // potentially withdrawable, never credited as released
    };

    explicit MemoryPressure(Count capacity) : maximum_(capacity), limit_(capacity) {}

    Decision step(Bytes used, Bytes budget, Bytes block, Count allocated, bool allowRecovery = true) {
        const bool shock = previousBudget_ && budget < previousBudget_ &&
                           previousBudget_ - budget >= previousBudget_ / 5 && used > budget;
        previousBudget_ = budget;
        if (!budget) {
            high_ = low_ = 0;
            return {limit_, 0};
        }

        const Bytes safe = budget * 85 / 100;
        high_ = used > safe ? high_ + 1 : 0;
        low_ = used * 10 < budget * 7 ? low_ + 1 : 0;
        const Count middle = std::max(1u, maximum_ / 2);
        if (shock || high_ >= 120) {
            // Reclaim optional blocks first. An unaffordable middle tier
            // falls directly to the pinned root block.
            const Bytes possible = allocated > middle ? (allocated - middle) * block : 0;
            const Count target = used - safe <= possible ? middle : 1;
            limit_ = std::min(limit_, target);
            high_ = low_ = 0;
        } else if (allowRecovery && low_ >= 300 && limit_ < maximum_) {
            // Rebuilding a tier must not immediately put us back over budget.
            const Count next = limit_ < middle ? middle : maximum_;
            const Bytes growth = next > allocated ? (next - allocated) * block : 0;
            if (used + growth <= safe) {
                limit_ = next;
                low_ = 0;
            }
        }
        return {limit_, allocated > limit_ ? (allocated - limit_) * block : 0};
    }

    // If a granted growth fails, hold the actual tier until another full
    // low-water interval has elapsed. Keep the real budget for shock detection.
    Count recoveryFailed(Count retainedLimit) {
        limit_ = std::min(limit_, retainedLimit);
        low_ = 0;
        return limit_;
    }

private:
    Count maximum_, limit_, high_{}, low_{};
    Bytes previousBudget_{};
};
} // namespace primal::graphics::vt

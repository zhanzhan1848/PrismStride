#pragma once

#include "AdaptiveRenderShadow.h"
#include "GIAdaptiveGovernor.h"

namespace primal::graphics {

// Optional Sponza policy. Owns no rendering state. P7 runs first, then
// the host grants one change and reports what was actually submitted.
class AdaptiveQuality {
public:
    using Frame = std::uint64_t;
    struct Input {
        Frame frame{}, used{}, budget{};
        bool restricted{}, poolChanged{}, moving{}, lightLocked{};
        bool active{}, proposed{};
    };
    struct Grant {
        bool temporal{};
        GIAdaptiveGovernor::Permission gi{};
        const char* reason{};
        Frame cooldown{};
    };

    bool Cooling(Frame frame) const { return frame < next_; }

    Grant Decide(const Input& in) {
        if (!in.proposed) rejected_ = false;
        using Permission = GIAdaptiveGovernor::Permission;
        const auto remaining = Cooling(in.frame) ? next_ - in.frame : 0;
        const bool fits = AdaptiveRenderShadow::FitsBudget(in.used, in.budget, in.active);
        const char* veto = in.lightLocked ? "manual" : in.restricted ? "pool_limit" :
            in.poolChanged ? "pool_action" : !in.budget ? "no_budget" : !fits ? "headroom" :
            in.moving ? "motion" : rejected_ ? "unavailable" :
            remaining && !in.active ? "cooldown" : nullptr;
        const bool want = in.proposed && !veto;
        // Never defer a safety exit. Retaining an existing history is free
        // of new reservations. A GI lock is handled by the governor itself.
        const bool hold = in.poolChanged || remaining || want != in.active;
        const bool noGrowth = in.restricted || !AdaptiveRenderShadow::FitsBudget(in.used, in.budget, true);
        return {want, hold ? Permission::Hold : noGrowth ? Permission::ReduceOnly : Permission::Normal,
                veto ? veto : want ? (in.active ? "retain" : "direct_cost") :
                in.active ? "constraint" : "observe", remaining};
    }

    void Committed(Frame frame, bool changed, bool rejected = false) {
        // A failed cold request must not keep clearing the GI dwell counter.
        if (rejected) rejected_ = true;
        if (changed) next_ = frame + 1 + 16; // one fresh cost window
    }

private:
    Frame next_{};
    bool rejected_{};
};

} // namespace primal::graphics

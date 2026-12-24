#pragma once

#include "Graphics/Nanite/NanitePoolPressure.h"
#include "Graphics/Nanite/NaniteStreamingManager.h"
#include "Graphics/RenderPipeline/Modules/AdaptiveQuality.h"
#include "SponzaAdaptiveShadow.h"  // shared host budget and workload types
#include "Engine/Common/CoreLogStream.h"

namespace primal::test {

// SingleList already polls graphics completion on slot reuse. Use the last
// published prefix before recording, without draining outstanding frames.
class SponzaAdaptiveQuality {
    using Quality = graphics::AdaptiveQuality;
    using Pool = graphics::nanite::NanitePoolPressure;
    using Pipeline = graphics::StandardRenderPipeline;
    Pool pressure_;
    Quality policy_;
    Quality::Input input_{};
    Quality::Grant grant_{};
    Pool::Result receipt_{};
    std::array<float, 6> pose_{};
    u64 completed_{}, nativeBudget_{};
    float priorScale_{};
    unsigned limit_{2};

public:
    bool Moving() const { return input_.moving; }
    bool Restricted() const { return input_.restricted; }

    bool Begin(Pipeline& p, u64 frame, std::array<float, 6> pose, bool proposed,
               bool inject, graphics::rhi::hangdiag::LocalBudgetSample& budget) {
        const auto* lights = p.GetDeferredLightingModule();
        priorScale_ = p.GetGIGovernor().Scale();
        input_ = {};
        input_.frame = frame;
        input_.moving = !frame || pose != pose_;
        pose_ = pose;
        input_.active = lights && lights->TemporalSelected();
        input_.lightLocked = !lights || !lights->CanSwitchLights();
        input_.proposed = proposed;

        receipt_ = {};
        const auto ticket = p.ResourceSubmissions().Completed();
        // Only the device-local heap count is reused for the P8B gate.
        // P7 uses a fresh sample of the actual pool heap.
        if (budget.heaps) {
            periodic_ = budget;
            sampled_ = frame;
        }
        auto* manager = p.GetStreamingManager();
        if (manager && !manager->IsOnDemandPagePoolEnabled()) {
            auto s = pressure_.Read(*manager);
            nativeBudget_ = s.budget;
            // Test-only budget shock. The driver and measured usage are untouched.
            if (inject && frame >= 192 && frame < 196 && s.used > (128ull << 20))
                s.budget = std::min(s.budget, s.used - (u64(128) << 20));
            budget = {s.used, periodic_.heaps == 1 ? s.budget : 0, periodic_.heaps};
            if (ticket > completed_) {
                completed_ = ticket;
                const bool live = manager->IsPagePoolAllocated();
                receipt_ = pressure_.Apply(*manager, ticket, s, input_.active, !policy_.Cooling(frame));
                limit_ = receipt_.limit;
                input_.poolChanged = live != manager->IsPagePoolAllocated();
            }
        } else {
            // A manual pool lock does not lock the lighting policy. Reuse
            // only fresh periodic diagnostics, never tick P7 from them.
            budget = frame - sampled_ < 30 ? periodic_ : decltype(periodic_){};
            nativeBudget_ = budget.heaps == 1 ? budget.budget : 0;
        }
        input_.restricted = limit_ < 2;
        input_.used = budget.used;
        input_.budget = budget.heaps == 1 ? budget.budget : 0;
        grant_ = policy_.Decide(input_);
        p.SetNextGIPermission(grant_.gi);
        return grant_.temporal;
    }

    void Finish(const Pipeline& p) {
        const auto scale = p.GetGIGovernor().Scale();
        const auto* lights = p.GetDeferredLightingModule();
        const bool temporal = lights && lights->TemporalSelected();
        const bool giChanged = priorScale_ != scale;
        const bool switched = input_.active != temporal;
        const bool rejected = grant_.temporal && !temporal;
        policy_.Committed(input_.frame, input_.poolChanged || giChanged || switched, rejected && !input_.active);
        const auto* action = input_.poolChanged ? receipt_.action :
            switched ? (temporal ? "temporal" : "exact") :
            giChanged ? (scale > priorScale_ ? "gi_up" : "gi_down") : "none";
        PRIMAL_LOG_STREAM(Info, "Render") << "[P8D] frame=" << input_.frame
            << " prefix=" << completed_ << " native=" << nativeBudget_ << " used=" << input_.used
            << " budget=" << input_.budget << " limit=" << limit_ << " pool=" << receipt_.action
            << " returned=" << receipt_.returned << " before=" << receipt_.before << " after=" << receipt_.after
            << " moving=" << int(input_.moving) << " proposed=" << int(input_.proposed)
            << " granted=" << int(grant_.temporal) << " reason=" << grant_.reason
            << " cooldown=" << grant_.cooldown << " gi_grant=" << unsigned(grant_.gi)
            << " gi_permission=" << unsigned(p.GetGIGovernor().LastPermission())
            << " rejected=" << int(rejected) << " manual_sampled=" << int(p.SampledLightingConfigured())
            << " scale=" << scale << " temporal=" << int(temporal) << " action=" << action
            << " changes=" << (unsigned(input_.poolChanged) + giChanged + switched);
    }

private:
    graphics::rhi::hangdiag::LocalBudgetSample periodic_{};
    u64 sampled_{};
};

} // namespace primal::test

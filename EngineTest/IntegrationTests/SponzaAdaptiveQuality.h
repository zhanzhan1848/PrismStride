#pragma once

#include <algorithm>
#include <bit>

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
    u64 completed_{}, nativeBudget_{}, poolNative_{}, poolBudget_{};
    int heap_{-1}, poolHeap_{-1};
    float priorScale_{};
    unsigned limit_{2};

public:
    // Private P8D atlas PSO. Only its reader understands WLD1 (WLS1 + bounds).
    static Pipeline::AdaptiveLightVariant DensePoints() {
        return {"Forward/DeferredLighting_world_atlas_p8d_dense_temporal_sample",
                [](std::vector<u32>& words, std::size_t base, std::span<const graphics::WorldLightRecord> lights) {
            if (lights.size() <= 32 || lights.front().identity[1] != 0u) return;
            auto low = lights[1].position_range, high = low;
            for (const auto& light : lights.subspan(1)) {
                if (light.identity[1] != 1u || light.identity[2] || !light.identity[3]) return;
                const auto& p = light.position_range;
                low.x = std::min(low.x, p.x); high.x = std::max(high.x, p.x);
                low.y = std::min(low.y, p.y); high.y = std::max(high.y, p.y);
                low.z = std::min(low.z, p.z); high.z = std::max(high.z, p.z);
            }
            words[base] = 0x574c4431u;
            for (float v : {low.x, low.y, low.z, high.x, high.y, high.z})
                words.push_back(std::bit_cast<u32>(v));
        }};
    }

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
        // The lighting history uses the primary heap estimate. P7 always
        // controls the heap that actually backs the pool.
        if (budget.heap >= 0) {
            periodic_ = budget;
            sampled_ = frame;
        }
        auto primary = frame - sampled_ < 30 ? periodic_ : decltype(periodic_){};
        nativeBudget_ = primary.budget;
        poolHeap_ = -1;
        poolNative_ = poolBudget_ = 0;
        auto* manager = p.GetStreamingManager();
        if (manager && !manager->IsOnDemandPagePoolEnabled()) {
            auto s = pressure_.Read(*manager);
            poolHeap_ = s.heap;
            poolNative_ = s.budget;
            // Test-only budget shock. The driver and measured usage are untouched.
            if (inject && frame >= 192 && frame < 196 && s.used > (128ull << 20))
                s.budget = std::min(s.budget, s.used - (u64(128) << 20));
            poolBudget_ = s.budget;
            // Publish a fresh lighting sample only if both heap IDs match.
            // Passing a cached periodic value back would also reset its age.
            if (s.heap >= 0 && s.heap == periodic_.heap) {
                nativeBudget_ = poolNative_;
                budget = primary = {s.used, s.budget, s.heap, periodic_.capacity};
            }
            if (ticket > completed_) {
                completed_ = ticket;
                const bool live = manager->IsPagePoolAllocated();
                receipt_ = pressure_.Apply(*manager, ticket, s, input_.active, !policy_.Cooling(frame));
                limit_ = receipt_.limit;
                input_.poolChanged = live != manager->IsPagePoolAllocated();
            }
        }
        input_.restricted = limit_ < 2;
        heap_ = primary.heap;
        input_.used = primary.used;
        input_.budget = primary.budget;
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
            << " heap=" << heap_ << " pool_heap=" << poolHeap_
            << " pool_native=" << poolNative_ << " pool_budget=" << poolBudget_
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

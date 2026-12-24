#pragma once

#include <array>
#include <bit>
#include <cstdint>

namespace primal::graphics {

// CPU-only. The result is diagnostic, with no handle to a renderer or pool.
// Initial calibration: 1080p exact Vulkan WLG1, 30 fps Sponza workload.
class AdaptiveRenderShadow {
public:
    using Counter = std::uint64_t;
    struct Inputs {
        Counter frame{}, lightIds{};
        double renderCpuMs{};
        float giScale{};
        bool giFixed{};
        bool wantsMultiBounce{}, configuredMultiBounce{};
        bool samplingLocked{}, compatible{}, temporalActive{};
        unsigned litPoints{}, overflowCells{};
        Counter usedBytes{}, budgetBytes{};
        unsigned budgetAge{};
        bool motionVeto{};
        bool poolRestricted{}; // external P7 proposal, never credits expected releases
    };
    struct Gpu {
        Counter source{};
        double frameMs{-1}, directMs{-1}, bounceMs{-1};
    };
    struct Advice {
        bool evaluateTemporal{};
        const char* reason{};
        const char* giOwner{};
        const char* bounce{};
        unsigned samples{}, votes{};
    };

    static bool FitsBudget(Counter used, Counter budget, bool active) {
        const Counter safe = budget * 85 / 100;
        // The measured heap delta is an entry allowance, not a second
        // reservation on top of an already allocated pair of reservoirs.
        return used < safe && (active || safe - used >= (512ull << 20));
    }

    Advice Observe(const Inputs& now, const Gpu& gpu) {
        const auto& source = history_[gpu.source % history_.size()];
        const bool matched = gpu.source < now.frame && now.frame - gpu.source <= 3 &&
                             source.frame == gpu.source && gpu.frameMs > 0 && gpu.directMs >= 0 &&
                             gpu.directMs <= gpu.frameMs;
        const auto* hold = Constraint(now);
        if (!hold && !matched) hold = "missing_gpu";
        // Never treat a faster sampled frame as evidence that exact became
        // affordable. Stay until a workload or resource constraint changes.
        history_[now.frame % history_.size()] = now;
        if (now.temporalActive) {
            samples_ = votes_ = 0;
            evaluating_ = false;
            return {!hold, hold ? hold : "retain_temporal", now.giFixed ? "fixed" : "governor",
                    "keep", 0, 0};
        }
        if (!hold && source.temporalActive) hold = "sampled_source";
        // A cycle with the same period as the GPU delay can otherwise match
        // the source while mixing votes across different owners or light sets.
        const auto& previous = history_[(now.frame - 1) % history_.size()];
        if (!hold && (source.lightIds != now.lightIds || previous.lightIds != now.lightIds))
            hold = "light_transition";
        if (!hold && (source.giScale != now.giScale || source.giFixed != now.giFixed ||
                      previous.giScale != now.giScale || previous.giFixed != now.giFixed))
            hold = "gi_transition";
        if (!hold && Constraint(source)) hold = "source_ineligible";
        if (!hold && source.renderCpuMs >= gpu.frameMs) hold = "cpu_render_dominant";

        if (hold || (samples_ && gpu.source != lastSource_ + 1)) {
            votes_ = samples_ = 0;
            evaluating_ = false;
        }
        if (!hold) {
            lastSource_ = gpu.source;
            const bool expensive = gpu.frameMs > 33.4 && gpu.directMs >= 16.7;
            votes_ = ((votes_ << 1) | unsigned(expensive)) & 0xffffu;
            if (samples_ < 16) ++samples_;
            if (samples_ == 16) {
                if (std::popcount(votes_) >= 12) evaluating_ = true;
                if (std::popcount(votes_) <= 4) evaluating_ = false;
            }
        }
        const char* reason = hold ? hold : evaluating_ ? "direct_over_budget" :
                             samples_ < 16 ? "collecting" : "insufficient_cost";
        return {evaluating_, reason, now.giFixed ? "fixed" : "governor",
                now.configuredMultiBounce ? "manual" :
                now.wantsMultiBounce ? "unmet_unqualified" : "keep",
                samples_, unsigned(std::popcount(votes_))};
    }

private:
    static const char* Constraint(const Inputs& in) {
        if (in.samplingLocked) return "manual_sampling";
        if (in.poolRestricted) return "pool_restricted";
        if (!in.budgetBytes || in.budgetAge >= 30) return "missing_budget";
        if (!FitsBudget(in.usedBytes, in.budgetBytes, in.temporalActive)) return "headroom";
        if (in.motionVeto) return "motion";
        if (in.litPoints < 128) return "few_points";
        if (!in.compatible || in.configuredMultiBounce) return "incompatible";
        if (in.overflowCells < 256) return "low_overlap";
        return nullptr;
    }

    std::array<Inputs, 4> history_{};
    Counter lastSource_{};
    unsigned samples_{}, votes_{};
    bool evaluating_{};
};

} // namespace primal::graphics

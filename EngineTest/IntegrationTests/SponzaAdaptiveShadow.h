#pragma once

#include "Graphics/RenderPipeline/Modules/AdaptiveRenderShadow.h"
#include "Graphics/RenderPipeline/StandardRenderPipeline.h"
#include "Graphics/RHI/Core/RHIPassTimestampAudit.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanHangDiag.h"
#include "Engine/Common/CoreLogStream.h"

namespace primal::test {

// Vulkan diagnostic host only. Sample on successful EndFrame, outside the
// render timers. The original FRAME_TIMING receipt supplies probe/page counts.
class SponzaAdaptiveShadow {
    using Shadow = graphics::AdaptiveRenderShadow;
    Shadow shadow_;
    graphics::rhi::hangdiag::LocalBudgetSample budget_{};
    std::uint64_t sampleFrame_{};

public:
    bool Record(const graphics::StandardRenderPipeline& pipeline, const graphics::rhi::RHIDeviceBase& device,
                std::uint64_t frame, double cpuMs, const graphics::rhi::hangdiag::LocalBudgetSample& sample,
                const graphics::rhi::pass_timestamp::FrameCosts& costs,
                bool poolRestricted = false, bool moving = false) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        if (sample.heap >= 0) {
            budget_ = sample;
            sampleFrame_ = frame;
        }
        const auto& p = pipeline.GetWorldLightProfile();
        const auto& governor = pipeline.GetGIGovernor();
        const auto* deferred = pipeline.GetDeferredLightingModule();
        const auto [width, height] = pipeline.RenderExtent();
        static const bool locked = std::getenv("PRIMAL_VK_LIGHT_SAMPLING") != nullptr;
        static const bool screenOrAudit = [] {
            for (auto key : {"PRIMAL_VK_SUN_SCREEN_CACHE", "PRIMAL_P4_LIGHT_AUDIT"}) {
                if (const auto* v = std::getenv(key); v && !std::strcmp(v, "1")) return true;
            }
            return false;
        }();
        static const bool wantsMulti = graphics::WorldBounceReference::RequestedOrder() !=
                                       graphics::WorldBounceReference::Order::One;
        const bool history = deferred && deferred->HasLightHistory();
        const bool sampled = pipeline.SampledLightingConfigured();
        Shadow::Inputs in;
        in.frame = frame;
        in.lightIds = p.ids;
        in.renderCpuMs = cpuMs;
        in.giScale = governor.Scale();
        in.giFixed = governor.FixedScale() > 0;
        in.wantsMultiBounce = wantsMulti;
        in.configuredMultiBounce = pipeline.MultiBounceConfigured();
        const bool adaptive = deferred && deferred->CanSwitchLights();
        in.temporalActive = adaptive && deferred->TemporalSelected();
        in.samplingLocked = locked || sampled;
        in.compatible = p.enabled && p.geometry && !std::strcmp(p.path, "wlg1") && p.capacity == 32 &&
                        !p.projected && !p.pages && !screenOrAudit && deferred && (adaptive || !history) && p.packed <= 4096 &&
                        width == 1920 && height == 1080 && device.SupportsFragmentStorageWrites();
        in.litPoints = p.litPoints;
        in.overflowCells = p.overflow;
        in.usedBytes = budget_.used;
        in.budgetBytes = budget_.budget;
        in.budgetAge = unsigned(frame - sampleFrame_);
        in.poolRestricted = poolRestricted;
        in.motionVeto = moving;
        const Shadow::Gpu gpu{costs.source, costs.frameMs, costs.directMs, costs.bounceMs};
        const auto prepared = Clock::now();
        const auto advice = shadow_.Observe(in, gpu);
        const auto done = Clock::now();
        using Ns = std::chrono::nanoseconds;
        PRIMAL_LOG_STREAM(Info, "Render") << "[P8Shadow] frame=" << frame
            << " source=" << gpu.source << " gpu_ms=" << gpu.frameMs << " direct_ms=" << gpu.directMs
            << " bounce_ms=" << gpu.bounceMs << " points=" << p.litPoints << " compatible=" << in.compatible
            << " heap=" << budget_.heap << " used=" << in.usedBytes << " budget=" << in.budgetBytes << " age=" << in.budgetAge
            << " gi_owner=" << advice.giOwner << " scale=" << in.giScale << " ema_ms=" << governor.EmaMs()
            << " bounce=" << advice.bounce << " sampled=" << sampled << " history=" << history
            << " samples=" << advice.samples << " votes=" << advice.votes
            << " advice=" << (advice.evaluateTemporal ? "evaluate_temporal" : "hold")
            << " reason=" << advice.reason
            << " decision_ns=" << std::chrono::duration_cast<Ns>(done-prepared).count()
            << " total_ns=" << std::chrono::duration_cast<Ns>(done-start).count();
        return advice.evaluateTemporal;
    }
};

} // namespace primal::test

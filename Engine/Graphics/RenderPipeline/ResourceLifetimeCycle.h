#pragma once

#include "Graphics/RenderPipeline/StandardRenderPipeline.h"

namespace prism::graphics::diagnostics {

// Shared script for the two opt-in test hosts. The caller owns submission,
// validation and completion. This helper neither waits nor reports success.
class ResourceLifetimeCycle {
    RenderPipelineSettings previous_{};

public:
    static constexpr u32 warmup = 8, steps = 16;
    void Apply(StandardRenderPipeline& pipeline, u32 step) {
        switch (step) {
        case 0: case 2:
            pipeline.SetPassDebugView(u32(PassDebugView::SCIndirect));
            break;
        case 1: case 3:
            pipeline.SetPassDebugView(u32(PassDebugView::Off));
            pipeline.SetEditorMode(false);
            break;
        case 4: pipeline.SetP1CandidateConfig({false, false}); break;
        case 5: pipeline.SetP1CandidateConfig({true, true}); break;
        case 6: {
            previous_ = pipeline.GetSettings();
            auto low = previous_;
            low.quality.enable_ddgi = low.quality.enable_surface_cache = false;
            low.quality.enable_screen_probes = low.quality.enable_ssgi = low.quality.enable_ssr = false;
            // High/Ultra implicitly activate WRC, whose trace requires SC.
            low.lumen.quality = lumen::LumenQualityPreset::Low;
            low.lumen.wrc_enable = false;
            low.quality.render_scale *= 0.75f;
            pipeline.UpdateSettings(low);
            break;
        }
        case 7:
            pipeline.UpdateSettings(previous_);
            pipeline.ResetComparisonGIHistory();
            break;
        // Keep the original 0..9 sequence. Flip exactly one policy at a time
        // after restoration, then allow two stable frames before the drain.
        case 10: pipeline.SetP1CandidateConfig({true, false}); break;
        case 11: pipeline.SetP1CandidateConfig({false, false}); break;
        case 12: pipeline.SetP1CandidateConfig({false, true}); break;
        case 13: pipeline.SetP1CandidateConfig({true, true}); break;
        }
    }
};

} // namespace prism::graphics::diagnostics

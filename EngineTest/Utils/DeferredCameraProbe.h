#pragma once

#include "Graphics/RenderPipeline/StandardRenderPipeline.h"
#include "Graphics/Scene/RenderSceneSnapshot.h"
#include "Graphics/RenderView.h"

namespace prism::graphics {

// Test hosts only. Temporarily withhold proof of the last submission and
// request a different view. No command or synthetic completion is submitted.
struct DeferredCameraProbe {
    static bool Run(StandardRenderPipeline& pipeline, RenderScene& scene) {
        auto* snapshot = pipeline.scene_snapshot_.get();
        if (!snapshot || !pipeline.resource_submissions_.Pending()) return false;
        RenderView view;
        view.SetIsEditorCamera(true);
        auto moved = pipeline.FrameViewMatrix();
        math::set_elem(moved, 3, 0, math::elem(moved, 3, 0) + 4.f);
        view.SetViewMatrix(moved);
        view.SetProjectionMatrix(pipeline.FrameProjectionMatrix());

        const bool dirty = snapshot->NeedsFullRebuild();
        const auto fence = pipeline.latest_graphics_fence_;
        const auto epoch = pipeline.surface_scene_epoch_;
        snapshot->MarkFullRebuild();
        pipeline.latest_graphics_fence_ = rhi::handles::INVALID_SYNC;
        const auto slot = static_cast<u32>(pipeline.GetFrameCount() % 3);
        const bool accepted = pipeline.UpdatePerFrame(scene, view, true, slot);
        pipeline.latest_graphics_fence_ = fence;
        const bool deferred = !accepted && snapshot->NeedsFullRebuild() &&
                              epoch == pipeline.surface_scene_epoch_;
        if (!dirty) snapshot->ClearFullRebuildFlag();
        return deferred;
    }
};

} // namespace prism::graphics

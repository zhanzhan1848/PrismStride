#pragma once

#include "CommonHeaders.h"

namespace prism::graphics {
    class RenderScene;

    namespace scene_sync {

        // Build a complete snapshot of enabled lights from ECS and publish it to the renderer.
        // Invoke on the scene thread, after transform updates and outside entity mutation.
        void SyncLightsFromECS(RenderScene& scene);

    } // namespace scene_sync
} // namespace prism::graphics

#pragma once

#include "Graphics/VirtualTexture/VirtualTextureSystem.h"

namespace Engine::Test {
enum class PrefetchState { Complete, Incomplete, Pending, WorkerTimeout };

// No synthetic feedback or retries. Each tick still uses the configured
// upload budget. An idle worker does not imply that the GPU upload ran.
inline PrefetchState DrivePrefetch(primal::graphics::vt::virtual_texture_system& sys,
                                   u32 firstFrame, u32 maxUpdates, u32 expectedPages) {
    for (u32 i = 0; i < maxUpdates; ++i) {
        if (!sys.wait_for_streaming(1000)) return PrefetchState::WorkerTimeout;
        sys.update(firstFrame + i);
        if (!sys.stats().pending_requests)
            return sys.stats().resident_pages == expectedPages
                ? PrefetchState::Complete : PrefetchState::Incomplete;
    }
    return PrefetchState::Pending;
}
} // namespace Engine::Test

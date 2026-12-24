#pragma once

#include "../RHI/Core/RHITypes.h"
#include <cstdlib>
#include <cstring>

namespace prism::graphics::nanite {

// Immutable during a run: set layout creation and later writes must agree.
inline bool ExactNaniteComputeViews(rhi::RHIPlatform platform) {
    if (platform != rhi::RHIPlatform::D3D12) return false;
    static const bool enabled = [] {
        const char* value = std::getenv("PRIMAL_P1_D3D12_EXACT_NANITE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

} // namespace prism::graphics::nanite

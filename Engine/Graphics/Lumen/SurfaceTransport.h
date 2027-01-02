#pragma once

#include "Graphics/RHI/Core/RHITypes.h"
#include <cstdlib>
#include <cstring>

namespace prism::graphics::lumen {
// The transport variants share mode 7's measured-depth convention. In
// particular they cannot consume mode 8's SDF shell or a legacy ray stream.
inline bool UseSurfaceTransport(rhi::RHIPlatform platform) {
    const auto enabled = [](const char* name, const char* value) {
        const char* setting = std::getenv(name);
        return setting && std::strcmp(setting, value) == 0;
    };
    return platform == rhi::RHIPlatform::Vulkan &&
           enabled("PRIMAL_DDGI_SURFACE_TRANSPORT", "1") &&
           enabled("DDGI_RAY_SAMPLE", "7") && enabled("DDGI_MEASURED_GEOMETRY", "1");
}
inline bool UseDepthUpsample(rhi::RHIPlatform platform) {
    const char* guided = std::getenv("PRIMAL_DDGI_DEPTH_UPSAMPLE");
    return guided && std::strcmp(guided, "1") == 0 && UseSurfaceTransport(platform);
}
} // namespace prism::graphics::lumen

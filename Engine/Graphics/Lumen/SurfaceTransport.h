#pragma once

#include "Graphics/RHI/Core/RHITypes.h"
#include "LumenTypes.h"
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
inline bool ConfigFlag(const char* name, bool fallback) {
    const char* value = std::getenv(name);
    if (value && std::strcmp(value, "0") == 0) return false;
    if (value && std::strcmp(value, "1") == 0) return true;
    return fallback;
}

inline bool UseSurfaceTransport(rhi::RHIPlatform platform, const LumenConfig& config) {
    return platform == rhi::RHIPlatform::Vulkan &&
        ((config.ddgi_use_surface_transport && ConfigFlag("PRIMAL_DDGI_SURFACE_TRANSPORT", true)) ||
         UseSurfaceTransport(platform));
}

// Mode 7 consumes exactly 128 rays. Leave authored volume overrides and preset
// values intact, and derive the runtime budget only for the opt-in Vulkan path.
inline u32 DerivedDDGIRaysPerProbe(rhi::RHIPlatform platform, const LumenConfig& config) {
    return config.ddgi_use_surface_transport && UseSurfaceTransport(platform, config)
        ? 128u : config.ddgi_rays_per_probe;
}

inline bool UseDepthUpsample(rhi::RHIPlatform platform, const LumenConfig& config) {
    const char* guided = std::getenv("PRIMAL_DDGI_DEPTH_UPSAMPLE");
    return guided && std::strcmp(guided, "1") == 0 && UseSurfaceTransport(platform, config);
}
} // namespace prism::graphics::lumen

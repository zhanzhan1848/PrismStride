#pragma once

#include "SmokeVolume.h"

#include <string_view>

namespace prism::fluid {

inline bool ParseSmokeVolumeStyle(std::string_view name, SmokeVolumeField::Style& result) {
    using Style = SmokeVolumeField::Style;
    if (name == "mushroom") result = Style::Mushroom;
    else if (name == "trail-burst") result = Style::TrailBurst;
    else if (name == "cluster-bloom") result = Style::ClusterBloom;
    else return false;
    return true;
}

inline SmokeVolumeField::Config DesktopSmokeVolumeConfig(SmokeVolumeField::Style style) {
    SmokeVolumeField::Config config;
    config.style = style;
    if (style != SmokeVolumeField::Style::Mushroom) {
        // These shorter plumes can spend the desktop volume budget on smaller cubic cells.
        config.extentMeters[1] = 6.3f;
        config.resolutionX = config.resolutionZ = 120;
        config.resolutionY = 140;
    }
    return config;
}

} // namespace prism::fluid

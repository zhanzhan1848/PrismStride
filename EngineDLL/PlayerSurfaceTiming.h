#pragma once
#include "Engine/Graphics/Utilities/CommandGpuTiming.h"

namespace prism::engine_dll {

// The Player presents after the render audit scope has closed. Associate the
// GPU timestamps with the original present ID, not the next acquisition.
struct PlayerSurfaceTiming {
    graphics::CommandGpuTiming query;
    u64 presentId = 0;

    void Resolve(graphics::rhi::RHIDeviceBase& device) {
        if (!presentId) return;
        u64 ticks[2]{};
        if (query.Read(device, ticks)) {
            std::ostringstream out;
            out << "[Player.SurfaceGPU] id=" << presentId << " start=" << ticks[0]
                << " end=" << ticks[1] << " period_ns=" << std::setprecision(12) << device.GetTimestampPeriod();
            diag::Emit(diag::kLevelInfo, "Player", out.str().c_str());
        }
        presentId = 0;
    }

    void Shutdown(graphics::rhi::RHIDeviceBase& device) {
        Resolve(device);
        query.Shutdown(device);
    }
};

} // namespace prism::engine_dll

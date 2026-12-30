#pragma once
#include "Engine/Graphics/Utilities/CommandGpuTiming.h"
#if defined(_WIN32)
#include <Windows.h>
#include <cstdlib>
#include <cstring>
#endif

namespace prism::engine_dll {

// PresentMon's v1 QPC is the start of a present, not a display timestamp.
// Keep the API interval so asynchronous or missing events cannot shift frame IDs.
template<class Present>
bool PresentPlayerFrame([[maybe_unused]] u64 id, Present present) {
#if defined(_WIN32)
    static const bool trace = [] {
        const char* value = std::getenv("PRIMAL_PLAYER_PRESENT_QPC");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (trace) {
        LARGE_INTEGER begin{}, end{}, frequency{};
        QueryPerformanceFrequency(&frequency);
        QueryPerformanceCounter(&begin);
        const bool ok = present();
        QueryPerformanceCounter(&end);
        std::ostringstream line;
        line << "[Player.PresentQPC] id=" << id << " pid=" << GetCurrentProcessId()
             << " begin=" << begin.QuadPart << " end=" << end.QuadPart
             << " hz=" << frequency.QuadPart << " ok=" << ok;
        diag::Emit(diag::kLevelInfo, "Player", line.str().c_str());
        return ok;
    }
#endif
    return present();
}

// The Player presents after the render audit scope has closed. Associate the
// GPU timestamps with the original present ID, not the next acquisition.
struct PlayerSurfaceTiming {
    graphics::CommandGpuTiming query;
    u64 presentId = 0;
    u64 ticket = 0;

    void Resolve(graphics::rhi::RHIDeviceBase& device) {
        if (!presentId) return;
        u64 ticks[2]{};
        if (query.Read(device, ticks)) {
            std::ostringstream out;
            out << "[Player.SurfaceGPU] id=" << presentId << " start=" << ticks[0]
                << " end=" << ticks[1] << " period_ns=" << std::setprecision(12) << device.GetTimestampPeriod();
            if (graphics::CommandGpuTiming::WholeFrameRequested()) out << " ticket=" << ticket;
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

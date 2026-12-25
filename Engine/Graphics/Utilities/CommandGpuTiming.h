#pragma once

#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/Utilities/CPUStallAudit.h"
#include <iomanip>
#include <sstream>

namespace prism::graphics {

// One query pair per serial stream. The owner must confirm completion
// before reusing it (render fence or reacquisition of a surface image).
class CommandGpuTiming {
public:
    static bool Requested() {
        static const bool enabled = cpu_stall_audit::Flag("PRIMAL_FRAME_TIMING") && cpu_stall_audit::Timing();
        return enabled;
    }

    void Begin(rhi::RHIDeviceBase& device, rhi::RHICommandBuffer& cmd) {
        if (!Requested() || device.GetPlatform() == rhi::RHIPlatform::Metal) return;
        if (pool_ == rhi::handles::INVALID_QUERY_POOL) {
            rhi::QueryPoolDesc desc;
            desc.queryCount = 2;
            pool_ = device.CreateQueryPool(desc);
        }
        if (pool_ != rhi::handles::INVALID_QUERY_POOL) {
            cmd.ResetQueryPool(pool_, 0, 2);
            cmd.WriteTimestamp(pool_, 0);
        }
    }

    void End(rhi::RHICommandBuffer& cmd) const {
        if (pool_ != rhi::handles::INVALID_QUERY_POOL)
            cmd.WriteTimestamp(pool_, 1);
    }

    bool Read(rhi::RHIDeviceBase& device, u64 (&ticks)[2]) const {
        return pool_ != rhi::handles::INVALID_QUERY_POOL &&
            device.GetQueryPoolResults(pool_, 0, 2, ticks, sizeof(u64)) && ticks[0] && ticks[1] > ticks[0];
    }

    void AfterWait(rhi::RHIDeviceBase& device, const rhi::RHICommandBuffer& cmd,
                   rhi::CommandBufferHandle handle, const char* kind) const {
        if (!Requested() || !cpu_stall_audit::state.active) return;
        std::ostringstream out;
        out << "[GPU_COMMAND] {\"frame\":" << cpu_stall_audit::state.frame
            << ",\"command\":" << handle << ",\"kind\":" << std::quoted(kind) << std::setprecision(12);
        if (device.GetPlatform() == rhi::RHIPlatform::Metal) {
            // WaitForCompletion has already sampled GPUStartTime and GPUEndTime.
            const auto& stats = cmd.GetStats();
            if (stats.gpuStartSeconds > 0 && stats.gpuEndSeconds > stats.gpuStartSeconds)
                out << std::setprecision(17) << ",\"start\":" << stats.gpuStartSeconds
                    << ",\"end\":" << stats.gpuEndSeconds << ",\"period_ns\":1000000000";
        } else {
            u64 ticks[2]{};
            if (Read(device, ticks))
                out << ",\"start\":" << ticks[0] << ",\"end\":" << ticks[1]
                    << ",\"period_ns\":" << device.GetTimestampPeriod();
        }
        out << '}';
        prism::diag::Emit(prism::diag::kLevelInfo, "Render", out.str().c_str());
    }

    void Shutdown(rhi::RHIDeviceBase& device) {
        if (pool_ != rhi::handles::INVALID_QUERY_POOL) device.DestroyQueryPool(pool_);
        pool_ = rhi::handles::INVALID_QUERY_POOL;
    }

private:
    rhi::QueryPoolHandle pool_{rhi::handles::INVALID_QUERY_POOL};
};

} // namespace prism::graphics

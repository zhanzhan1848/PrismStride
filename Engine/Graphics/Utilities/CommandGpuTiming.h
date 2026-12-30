#pragma once

#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/Utilities/CPUStallAudit.h"
#include <atomic>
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

    static bool WholeFrameRequested() {
        static const bool enabled = Requested() && cpu_stall_audit::Flag("PRIMAL_PLAYER_FRAME_GPU");
        return enabled;
    }

    // One standalone Player, one device. A gap reveals an unmeasured submission
    // even if it ran on a separate Metal queue. Never use this to wait on work.
    static u64 NextMetalTicket() {
        static std::atomic<u64> serial{};
        return WholeFrameRequested() ? 1 + serial.fetch_add(1, std::memory_order_relaxed) : 0;
    }

    // Synchronous Vulkan uploads can precede RunGuard (e.g. a new entity).
    // Capture the latest render ordinal and phase, not a guessed next frame.
    static rhi::QueryPoolHandle AcquireUploadPool(rhi::RHIDeviceBase& device) {
        if (!WholeFrameRequested() || device.GetPlatform() != rhi::RHIPlatform::Vulkan ||
            cpu_stall_audit::state.start == cpu_stall_audit::Clock::time_point{})
            return rhi::handles::INVALID_QUERY_POOL;
        const auto cached = device.TakeUploadQueries();
        if (cached != rhi::handles::INVALID_QUERY_POOL) return cached;
        rhi::QueryPoolDesc desc;
        desc.queryCount = 2;
        return device.CreateQueryPool(desc);
    }

    static void UploadAfterWait(rhi::RHIDeviceBase& device, rhi::QueryPoolHandle pool,
                                u64 ticket, const char* source) {
        if (pool == rhi::handles::INVALID_QUERY_POOL) return;
        const auto& audit = cpu_stall_audit::state;
        std::ostringstream out;
        out << "[GPU_UPLOAD] {\"render_id\":" << audit.frame << ",\"in_render\":" << int(audit.active)
            << ",\"source\":" << std::quoted(source) << ",\"completed\":1,\"ticket\":" << ticket;
        u64 ticks[2]{};
        if (device.GetQueryPoolResults(pool, 0, 2, ticks, sizeof(u64)))
            out << ",\"start\":" << ticks[0] << ",\"end\":" << ticks[1]
                << ",\"period_ns\":" << std::setprecision(12) << device.GetTimestampPeriod();
        out << '}';
        prism::diag::Emit(prism::diag::kLevelInfo, "Render", out.str().c_str());
    }

    bool BeginCommand(rhi::RHIDeviceBase& device, rhi::RHICommandBuffer& cmd) {
        if (WholeFrameRequested() && device.GetPlatform() == rhi::RHIPlatform::Vulkan) {
            // beginImpl/endImpl also encode uploads, outside the caller's markers.
            EnsurePool(device);
            cmd.SetGpuCommandPool(pool_);
            return cmd.Begin();
        }
        if (!cmd.Begin()) return false;
        Begin(device, cmd);
        return true;
    }

    void Begin(rhi::RHIDeviceBase& device, rhi::RHICommandBuffer& cmd) {
        if (!Requested() || device.GetPlatform() == rhi::RHIPlatform::Metal) return;
        EnsurePool(device);
        if (pool_ != rhi::handles::INVALID_QUERY_POOL) {
            cmd.ResetQueryPool(pool_, 0, 2);
            cmd.WriteTimestamp(pool_, 0);
        }
    }

    void End(rhi::RHICommandBuffer& cmd) const {
        if (pool_ != rhi::handles::INVALID_QUERY_POOL &&
            cmd.GetStats().gpuCommandPool == rhi::handles::INVALID_QUERY_POOL)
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
        if (WholeFrameRequested()) out << ",\"ticket\":" << cmd.GetStats().gpuSubmissionTicket;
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
    void EnsurePool(rhi::RHIDeviceBase& device) {
        if (pool_ != rhi::handles::INVALID_QUERY_POOL) return;
        rhi::QueryPoolDesc desc;
        desc.queryCount = 2;
        pool_ = device.CreateQueryPool(desc);
    }

    rhi::QueryPoolHandle pool_{rhi::handles::INVALID_QUERY_POOL};
};

} // namespace prism::graphics

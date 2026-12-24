#pragma once

#include "Engine/Common/CommonHeaders.h"

#include <cstdint>

namespace prism::graphics::rhi::metal {

enum class MetalEncoderKind : u8 {
    Render = 0,
    Compute = 1,
    Blit = 2
};

enum class MetalTimingStatus : u8 {
    Valid = 0,
    Unsupported = 1,
    InvalidSample = 2
};

struct MetalEncoderTimingCapabilities {
    bool supportsStageBoundary = false;
    bool supportsDrawBoundary = false;
    bool supportsDispatchBoundary = false;
    bool supportsBlitBoundary = false;

    bool SupportsEncoder(MetalEncoderKind kind) const {
        switch (kind) {
            case MetalEncoderKind::Render:
                return supportsStageBoundary || supportsDrawBoundary;
            case MetalEncoderKind::Compute:
                return supportsStageBoundary || supportsDispatchBoundary;
            case MetalEncoderKind::Blit:
                return supportsStageBoundary || supportsBlitBoundary;
        }
        return false;
    }
};

struct MetalEncoderTimingRecord {
    MetalEncoderKind kind = MetalEncoderKind::Render;
    const char* label = "";
    MetalTimingStatus status = MetalTimingStatus::InvalidSample;
    double durationMs = 0.0;
};

/// Tracks whole MTLCommandBuffer GPU window (GPUStartTime..GPUEndTime) alongside
/// per-encoder (render/compute/blit) counter sampling intervals with capability checks.
class MetalEncoderTimingTracker {
public:
    explicit MetalEncoderTimingTracker(MetalEncoderTimingCapabilities caps = {})
        : caps_(caps) {}

    void BeginFrame(u64 frameIndex) {
        frameIndex_ = frameIndex;
        commandBufferGpuMs_ = 0.0;
        records_.clear();
    }

    void RecordCommandBufferGpuWindow(double gpuStartSeconds, double gpuEndSeconds) {
        if (gpuEndSeconds >= gpuStartSeconds && gpuStartSeconds > 0.0) {
            commandBufferGpuMs_ = (gpuEndSeconds - gpuStartSeconds) * 1000.0;
        } else {
            commandBufferGpuMs_ = 0.0;
        }
    }

    bool RecordEncoderSample(MetalEncoderKind kind,
                             const char* label,
                             u64 startTick,
                             u64 endTick,
                             u64 tickFreqHz) {
        MetalEncoderTimingRecord rec{};
        rec.kind = kind;
        rec.label = label ? label : "";

        if (!caps_.SupportsEncoder(kind)) {
            rec.status = MetalTimingStatus::Unsupported;
            records_.push_back(rec);
            return false;
        }
        if (tickFreqHz == 0 || endTick < startTick) {
            rec.status = MetalTimingStatus::InvalidSample;
            records_.push_back(rec);
            return false;
        }

        rec.status = MetalTimingStatus::Valid;
        rec.durationMs = static_cast<double>(endTick - startTick) * (1000.0 / static_cast<double>(tickFreqHz));
        records_.push_back(rec);
        return true;
    }

    u64 GetFrameIndex() const { return frameIndex_; }
    double GetCommandBufferGpuMs() const { return commandBufferGpuMs_; }
    const MetalEncoderTimingCapabilities& GetCapabilities() const { return caps_; }
    const primal::utl::vector<MetalEncoderTimingRecord>& GetRecords() const { return records_; }

private:
    MetalEncoderTimingCapabilities caps_{};
    u64 frameIndex_ = 0;
    double commandBufferGpuMs_ = 0.0;
    primal::utl::vector<MetalEncoderTimingRecord> records_;
};

} // namespace prism::graphics::rhi::metal

#if defined(__APPLE__) && defined(METAL_CPP_AVAILABLE)
#include <Metal/Metal.hpp>

namespace prism::graphics::rhi::metal {

inline MetalEncoderTimingCapabilities QueryMetalEncoderTimingCapabilities(MTL::Device* device) {
    MetalEncoderTimingCapabilities caps{};
    if (!device) return caps;
    caps.supportsStageBoundary = device->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary);
    caps.supportsDrawBoundary = device->supportsCounterSampling(MTL::CounterSamplingPointAtDrawBoundary);
    caps.supportsDispatchBoundary = device->supportsCounterSampling(MTL::CounterSamplingPointAtDispatchBoundary);
    caps.supportsBlitBoundary = device->supportsCounterSampling(MTL::CounterSamplingPointAtBlitBoundary);
    return caps;
}

} // namespace prism::graphics::rhi::metal
#endif

#pragma once

#include "CommonHeaders.h"
#include "Utilities/Vector.h"

#include <cstdint>
#include <string>

namespace prism::graphics::rhi {

enum class TelemetrySampleStatus : u8 {
    Valid = 0,
    NotInstrumented,
    Unsupported,
    InvalidSample,
    NotImplemented,
    Unavailable
};

inline const char* TelemetrySampleStatusName(TelemetrySampleStatus status) {
    switch (status) {
        case TelemetrySampleStatus::Valid:           return "ok";
        case TelemetrySampleStatus::NotInstrumented: return "not_instrumented";
        case TelemetrySampleStatus::Unsupported:     return "unsupported";
        case TelemetrySampleStatus::InvalidSample:   return "invalid_sample";
        case TelemetrySampleStatus::NotImplemented:  return "not_implemented";
        case TelemetrySampleStatus::Unavailable:
        default:                                     return "unavailable";
    }
}

enum class TelemetryInvalidReason : u8 {
    None = 0,
    OutOfOrderCompletion,
    DroppedFrame,
    InvalidQueueFrequency,
    IncompleteReadback,
    NegativeDuration,
    FrameMismatch
};

inline const char* TelemetryInvalidReasonName(TelemetryInvalidReason reason) {
    switch (reason) {
        case TelemetryInvalidReason::None:                  return "";
        case TelemetryInvalidReason::OutOfOrderCompletion:  return "out_of_order_completion";
        case TelemetryInvalidReason::DroppedFrame:          return "dropped_frame";
        case TelemetryInvalidReason::InvalidQueueFrequency: return "invalid_queue_frequency";
        case TelemetryInvalidReason::IncompleteReadback:    return "incomplete_readback";
        case TelemetryInvalidReason::NegativeDuration:      return "negative_duration";
        case TelemetryInvalidReason::FrameMismatch:         return "frame_mismatch";
        default:                                            return "unknown";
    }
}

enum class PassQueueKind : u8 {
    Graphics = 0,
    Compute = 1,
    Transfer = 2
};

struct PassGpuInterval {
    std::string passName;
    PassQueueKind queueKind = PassQueueKind::Graphics;
    u64 startTick = 0;
    u64 endTick = 0;
    u64 queueFrequencyHz = 0; // 0 = invalid frequency
    bool readbackComplete = true;
    double durationMs = 0.0;
    TelemetrySampleStatus status = TelemetrySampleStatus::Valid;
    TelemetryInvalidReason invalidReason = TelemetryInvalidReason::None;
};

struct FrameTimingSample {
    u64 frameId = 0;
    u64 completedFrameId = 0;
    double cpuRenderMs = 0.0;
    double graphBuildMs = 0.0;
    double recordMs = 0.0;
    double submitMs = 0.0;
    double acquireMs = 0.0;
    double fenceWaitMs = 0.0;
    double gpuFrameMs = 0.0;
    double presentMs = 0.0;
    bool gpuReadbackComplete = true;
    u64 gpuQueueFrequencyHz = 1000000000ULL;
    TelemetrySampleStatus status = TelemetrySampleStatus::Valid;
    TelemetryInvalidReason invalidReason = TelemetryInvalidReason::None;
    primal::utl::vector<PassGpuInterval> passIntervals;
};

struct LoadStreamingEvent {
    bool isWarmLoad = false;
    u64 firstValidFrame = 0;
    u64 completedPayloadBytes = 0;
    double windowMs = 0.0;
    u32 batchCount = 0;
    u32 submitCount = 0;
    u32 waitIdleCount = 0;
    double waitIdleMs = 0.0;
    u64 ringHighWaterBytes = 0;
    u32 overflowCount = 0;
    std::string payloadHash;

    double EffectiveThroughputMiBPerSec() const {
        if (windowMs <= 0.0 || completedPayloadBytes == 0) return 0.0;
        const double mib = static_cast<double>(completedPayloadBytes) / (1024.0 * 1024.0);
        return mib / (windowMs / 1000.0);
    }
};

struct WorkloadLightingStreamingSample {
    u64 frameId = 0;
    // RenderGraph & execution workload
    u32 activePasses = 0;
    u32 culledPasses = 0;
    u32 physicalObjects = 0;
    u32 poolHits = 0;
    u32 poolMisses = 0;
    u64 compatibleOverlapBytes = 0;
    u32 barrierCount = 0;
    double queueWaitMs = 0.0;
    u32 drawCount = 0;
    u32 dispatchCount = 0;
    // Lighting & GI
    u32 lightCandidates = 0;
    u32 lightOverflowCount = 0;
    u32 shadowPages = 0;
    u64 actualRays = 0;
    double linearRoiMean = 0.0;
    u32 t90Frames = 0;
    // Streaming / VT / Budget
    u32 vtRequests = 0;
    u32 vtEvictions = 0;
    u32 vtReloads = 0;
    double budgetDeficitMiB = 0.0;
};

struct TimingSummaryStats {
    u64 validCount = 0;
    u64 invalidCount = 0;
    u64 droppedFrameCount = 0;
    double p50Ms = 0.0;
    double p95Ms = 0.0;
    double p99Ms = 0.0;
    double maxMs = 0.0;
    u64 maxFrameId = 0;
    u64 over33msCount = 0;
    u64 over50msCount = 0;
};

class RHIFrameTelemetry {
public:
    RHIFrameTelemetry() = default;

    void Reset();

    /// 评估单条 pass GPU 区间（支持异步队列各自频率与完成状态）。
    static PassGpuInterval EvaluatePassInterval(const std::string& passName,
                                                PassQueueKind queueKind,
                                                u64 startTick, u64 endTick,
                                                u64 queueFrequencyHz,
                                                bool readbackComplete);

    /// 记录帧样本并执行有效性校验（乱序完成、丢帧、无效队列频率、未完成读回、负时长）。
    TelemetrySampleStatus RecordFrame(FrameTimingSample sample);

    void RecordLoadEvent(const LoadStreamingEvent& ev);
    void RecordWorkloadSample(const WorkloadLightingStreamingSample& sample);

    TimingSummaryStats ComputeGpuSummary() const;
    TimingSummaryStats ComputeCpuSummary() const;

    const primal::utl::vector<FrameTimingSample>& Frames() const { return frames_; }
    const primal::utl::vector<LoadStreamingEvent>& LoadEvents() const { return loadEvents_; }
    const primal::utl::vector<WorkloadLightingStreamingSample>& WorkloadSamples() const { return workloadSamples_; }

    std::string ExportFramesJsonl() const;

private:
    static TimingSummaryStats SummarizeField(const primal::utl::vector<FrameTimingSample>& frames,
                                             bool useGpuField,
                                             u64 droppedCount);

    primal::utl::vector<FrameTimingSample> frames_;
    primal::utl::vector<LoadStreamingEvent> loadEvents_;
    primal::utl::vector<WorkloadLightingStreamingSample> workloadSamples_;
    bool hasLastFrame_ = false;
    u64 lastFrameId_ = 0;
    u64 droppedFrames_ = 0;
};

} // namespace prism::graphics::rhi

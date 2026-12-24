#include "RHIFrameTelemetry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace prism::graphics::rhi {

void RHIFrameTelemetry::Reset() {
    frames_.clear();
    loadEvents_.clear();
    workloadSamples_.clear();
    hasLastFrame_ = false;
    lastFrameId_ = 0;
    droppedFrames_ = 0;
}

PassGpuInterval RHIFrameTelemetry::EvaluatePassInterval(const std::string& passName,
                                                        PassQueueKind queueKind,
                                                        u64 startTick, u64 endTick,
                                                        u64 queueFrequencyHz,
                                                        bool readbackComplete) {
    PassGpuInterval out{};
    out.passName = passName;
    out.queueKind = queueKind;
    out.startTick = startTick;
    out.endTick = endTick;
    out.queueFrequencyHz = queueFrequencyHz;
    out.readbackComplete = readbackComplete;

    if (!readbackComplete) {
        out.status = TelemetrySampleStatus::InvalidSample;
        out.invalidReason = TelemetryInvalidReason::IncompleteReadback;
        return out;
    }
    if (queueFrequencyHz == 0) {
        out.status = TelemetrySampleStatus::InvalidSample;
        out.invalidReason = TelemetryInvalidReason::InvalidQueueFrequency;
        return out;
    }
    if (endTick < startTick) {
        out.status = TelemetrySampleStatus::InvalidSample;
        out.invalidReason = TelemetryInvalidReason::NegativeDuration;
        return out;
    }

    const double ticks = static_cast<double>(endTick - startTick);
    out.durationMs = (ticks * 1000.0) / static_cast<double>(queueFrequencyHz);
    out.status = TelemetrySampleStatus::Valid;
    out.invalidReason = TelemetryInvalidReason::None;
    return out;
}

TelemetrySampleStatus RHIFrameTelemetry::RecordFrame(FrameTimingSample sample) {
    if (sample.completedFrameId != 0 && sample.completedFrameId != sample.frameId) {
        sample.status = TelemetrySampleStatus::InvalidSample;
        sample.invalidReason = TelemetryInvalidReason::FrameMismatch;
    } else if (hasLastFrame_ && sample.frameId <= lastFrameId_) {
        sample.status = TelemetrySampleStatus::InvalidSample;
        sample.invalidReason = TelemetryInvalidReason::OutOfOrderCompletion;
    } else {
        if (hasLastFrame_ && sample.frameId > lastFrameId_ + 1) {
            droppedFrames_ += (sample.frameId - lastFrameId_ - 1);
        }
        hasLastFrame_ = true;
        lastFrameId_ = sample.frameId;

        if (!sample.gpuReadbackComplete) {
            sample.status = TelemetrySampleStatus::InvalidSample;
            sample.invalidReason = TelemetryInvalidReason::IncompleteReadback;
        } else if (sample.gpuQueueFrequencyHz == 0) {
            sample.status = TelemetrySampleStatus::InvalidSample;
            sample.invalidReason = TelemetryInvalidReason::InvalidQueueFrequency;
        } else if (sample.gpuFrameMs < 0.0 || sample.cpuRenderMs < 0.0 ||
                   !std::isfinite(sample.gpuFrameMs) || !std::isfinite(sample.cpuRenderMs)) {
            sample.status = TelemetrySampleStatus::InvalidSample;
            sample.invalidReason = TelemetryInvalidReason::NegativeDuration;
        } else {
            sample.status = TelemetrySampleStatus::Valid;
            sample.invalidReason = TelemetryInvalidReason::None;
        }
    }

    const TelemetrySampleStatus st = sample.status;
    frames_.push_back(std::move(sample));
    return st;
}

void RHIFrameTelemetry::RecordLoadEvent(const LoadStreamingEvent& ev) {
    loadEvents_.push_back(ev);
}

void RHIFrameTelemetry::RecordWorkloadSample(const WorkloadLightingStreamingSample& sample) {
    workloadSamples_.push_back(sample);
}

static double PercentileSorted(const primal::utl::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    const double idx = q * static_cast<double>(sorted.size() - 1);
    const u64 lo = static_cast<u64>(std::floor(idx));
    const u64 hi = static_cast<u64>(std::ceil(idx));
    if (lo == hi) return sorted[lo];
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

TimingSummaryStats RHIFrameTelemetry::SummarizeField(const primal::utl::vector<FrameTimingSample>& frames,
                                                     bool useGpuField,
                                                     u64 droppedCount) {
    TimingSummaryStats stats{};
    stats.droppedFrameCount = droppedCount;

    primal::utl::vector<double> values;
    values.reserve(frames.size());
    for (u64 i = 0; i < frames.size(); ++i) {
        const auto& f = frames[i];
        if (f.status != TelemetrySampleStatus::Valid) {
            stats.invalidCount++;
            continue;
        }
        const double v = useGpuField ? f.gpuFrameMs : f.cpuRenderMs;
        values.push_back(v);
        stats.validCount++;
        if (v > 33.33) stats.over33msCount++;
        if (v > 50.0) stats.over50msCount++;
        if (stats.validCount == 1 || v > stats.maxMs) {
            stats.maxMs = v;
            stats.maxFrameId = f.frameId;
        }
    }

    if (!values.empty()) {
        std::sort(values.begin(), values.end());
        stats.p50Ms = PercentileSorted(values, 0.50);
        stats.p95Ms = PercentileSorted(values, 0.95);
        stats.p99Ms = PercentileSorted(values, 0.99);
    }
    return stats;
}

TimingSummaryStats RHIFrameTelemetry::ComputeGpuSummary() const {
    return SummarizeField(frames_, true, droppedFrames_);
}

TimingSummaryStats RHIFrameTelemetry::ComputeCpuSummary() const {
    return SummarizeField(frames_, false, droppedFrames_);
}

std::string RHIFrameTelemetry::ExportFramesJsonl() const {
    std::string out;
    out.reserve(frames_.size() * 256);
    char buf[512];
    for (u64 i = 0; i < frames_.size(); ++i) {
        const auto& f = frames_[i];
        int n = std::snprintf(
            buf, sizeof(buf),
            "{\"frame_id\":%llu,\"completed_frame_id\":%llu,\"cpu_render_ms\":%.4f,"
            "\"graph_build_ms\":%.4f,\"record_ms\":%.4f,\"submit_ms\":%.4f,"
            "\"acquire_ms\":%.4f,\"fence_wait_ms\":%.4f,\"gpu_frame_ms\":%.4f,"
            "\"present_ms\":%.4f,\"gpu_queue_freq_hz\":%llu,\"readback_complete\":%s,"
            "\"status\":\"%s\",\"reason\":\"%s\"}\n",
            static_cast<unsigned long long>(f.frameId),
            static_cast<unsigned long long>(f.completedFrameId),
            f.cpuRenderMs,
            f.graphBuildMs,
            f.recordMs,
            f.submitMs,
            f.acquireMs,
            f.fenceWaitMs,
            f.gpuFrameMs,
            f.presentMs,
            static_cast<unsigned long long>(f.gpuQueueFrequencyHz),
            f.gpuReadbackComplete ? "true" : "false",
            TelemetrySampleStatusName(f.status),
            TelemetryInvalidReasonName(f.invalidReason));
        if (n > 0) {
            out.append(buf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1))));
        }
    }
    return out;
}

} // namespace prism::graphics::rhi

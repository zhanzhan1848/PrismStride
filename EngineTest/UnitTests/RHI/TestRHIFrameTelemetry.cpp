/**
 * @file TestRHIFrameTelemetry.cpp
 * @brief P0 帧时/载入/工作量/光照/流送采集器单元测试与故障注入测试
 */

#include "../TestFramework.h"
#include "Graphics/RHI/Core/RHIFrameTelemetry.h"

#include <cmath>

using namespace primal::graphics::rhi;
using namespace Engine::Test;

TestResult TestFrameTelemetryFaultInjectionAndStats() {
    RHIFrameTelemetry tel;

    FrameTimingSample f1{};
    f1.frameId = 1;
    f1.completedFrameId = 1;
    f1.cpuRenderMs = 8.0;
    f1.gpuFrameMs = 12.0;
    f1.gpuQueueFrequencyHz = 1000000000ULL;
    f1.gpuReadbackComplete = true;
    f1.passIntervals.push_back(RHIFrameTelemetry::EvaluatePassInterval(
        "GBuffer", PassQueueKind::Graphics, 1000, 3500000, 1000000000ULL, true));
    TEST_ASSERT(tel.RecordFrame(f1) == TelemetrySampleStatus::Valid, "Frame 1 valid");

    // 错误队列频率 (0 Hz)
    FrameTimingSample f2 = f1;
    f2.frameId = 2;
    f2.completedFrameId = 2;
    f2.gpuQueueFrequencyHz = 0;
    TEST_ASSERT(tel.RecordFrame(f2) == TelemetrySampleStatus::InvalidSample,
                "Zero queue frequency must mark InvalidSample");
    TEST_ASSERT(tel.Frames()[1].invalidReason == TelemetryInvalidReason::InvalidQueueFrequency,
                "Reason must be InvalidQueueFrequency");

    // 未完成读回
    FrameTimingSample f3 = f1;
    f3.frameId = 3;
    f3.completedFrameId = 3;
    f3.gpuReadbackComplete = false;
    TEST_ASSERT(tel.RecordFrame(f3) == TelemetrySampleStatus::InvalidSample,
                "Incomplete readback must mark InvalidSample");
    TEST_ASSERT(tel.Frames()[2].invalidReason == TelemetryInvalidReason::IncompleteReadback,
                "Reason must be IncompleteReadback");

    // 丢帧 (跳过 4、5) + >33.33ms
    FrameTimingSample f6 = f1;
    f6.frameId = 6;
    f6.completedFrameId = 6;
    f6.gpuFrameMs = 40.0;
    TEST_ASSERT(tel.RecordFrame(f6) == TelemetrySampleStatus::Valid, "Frame 6 valid despite gap");

    // 乱序到达
    FrameTimingSample f5 = f1;
    f5.frameId = 5;
    f5.completedFrameId = 5;
    TEST_ASSERT(tel.RecordFrame(f5) == TelemetrySampleStatus::InvalidSample,
                "Out-of-order frame must mark InvalidSample");
    TEST_ASSERT(tel.Frames()[4].invalidReason == TelemetryInvalidReason::OutOfOrderCompletion,
                "Reason must be OutOfOrderCompletion");

    // 异步 pass 故障检查
    auto badFreq = RHIFrameTelemetry::EvaluatePassInterval("AsyncCompute", PassQueueKind::Compute, 100, 200, 0, true);
    TEST_ASSERT(badFreq.status == TelemetrySampleStatus::InvalidSample &&
                badFreq.invalidReason == TelemetryInvalidReason::InvalidQueueFrequency,
                "Pass zero frequency invalid");
    auto badRead = RHIFrameTelemetry::EvaluatePassInterval("AsyncCopy", PassQueueKind::Transfer, 100, 200, 1000000ULL, false);
    TEST_ASSERT(badRead.status == TelemetrySampleStatus::InvalidSample &&
                badRead.invalidReason == TelemetryInvalidReason::IncompleteReadback,
                "Pass incomplete readback invalid");
    auto badDelta = RHIFrameTelemetry::EvaluatePassInterval("AsyncWrap", PassQueueKind::Compute, 500, 200, 1000000ULL, true);
    TEST_ASSERT(badDelta.status == TelemetrySampleStatus::InvalidSample &&
                badDelta.invalidReason == TelemetryInvalidReason::NegativeDuration,
                "Pass negative tick delta invalid");

    // 载入有效吞吐校验
    LoadStreamingEvent load{};
    load.isWarmLoad = false;
    load.firstValidFrame = 3;
    load.completedPayloadBytes = 64ULL * 1024 * 1024;
    load.windowMs = 500.0;
    load.payloadHash = "sha256:test";
    tel.RecordLoadEvent(load);
    TEST_ASSERT(std::fabs(load.EffectiveThroughputMiBPerSec() - 128.0) < 1e-3,
                "Effective throughput = 64 MiB / 0.5 s = 128 MiB/s");

    TimingSummaryStats gpuStats = tel.ComputeGpuSummary();
    TEST_ASSERT(gpuStats.validCount == 2, "Only frames 1 and 6 are valid");
    TEST_ASSERT(gpuStats.invalidCount == 3, "Frames 2, 3, 5 are invalid");
    TEST_ASSERT(gpuStats.droppedFrameCount == 2, "Frames 4 and 5 were dropped before frame 6");
    TEST_ASSERT(gpuStats.over33msCount == 1 && gpuStats.over50msCount == 0, "Frame 6 exceeded 33.33ms");
    TEST_ASSERT(gpuStats.maxFrameId == 6 && std::fabs(gpuStats.maxMs - 40.0) < 1e-6, "Max frame is 6 at 40ms");

    std::string jsonl = tel.ExportFramesJsonl();
    TEST_ASSERT(jsonl.find("\"invalid_queue_frequency\"") != std::string::npos, "JSONL has invalid_queue_frequency");
    TEST_ASSERT(jsonl.find("\"out_of_order_completion\"") != std::string::npos, "JSONL has out_of_order_completion");
    return TestResult::Passed;
}

int main() {
    auto suite = std::make_shared<TestSuite>("RHIFrameTelemetryTests");
    suite->AddTestCase(TestCase("FrameTelemetryFaultInjectionAndStats", TestFrameTelemetryFaultInjectionAndStats));
    TestRunner::RegisterTestSuite(suite);
    const auto stats = TestRunner::RunAllSuites();
    return stats.failedTests == 0 ? 0 : 1;
}

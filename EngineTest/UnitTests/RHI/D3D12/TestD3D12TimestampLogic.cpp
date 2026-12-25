/**
 * @file TestD3D12TimestampLogic.cpp
 * @brief P0 D3D12 GPU 时间戳平台中立核单测（全平台编译运行）
 * @details 覆盖 query heap 范围、resolve 区间推导、队列频率换算、fence 完成后读回、
 *          原帧号错配、未完成 resolve、零频率与负增量故障注入。
 */

#include "../../TestFramework.h"
#include "Graphics/RHI/Platforms/D3D12/D3D12TimestampLogic.h"

#include <cmath>

using namespace primal::graphics::rhi::d3d12;
using namespace Engine::Test;

TestResult TestD3D12TimestampHappyPath() {
    // 10 MHz GPU timestamp queue frequency -> 100 ns/tick
    D3D12TimestampTracker tracker(64, 10000000ULL);
    TEST_ASSERT(std::fabs(tracker.TimestampPeriodNs() - 100.0) < 1e-6, "10 MHz -> 100 ns/tick");

    TEST_ASSERT(tracker.RecordWrite(2), "Write slot 2");
    TEST_ASSERT(tracker.RecordWrite(3), "Write slot 3");
    TEST_ASSERT(tracker.RecordWrite(8), "Write slot 8");
    TEST_ASSERT(tracker.RecordWrite(9), "Write slot 9");

    u32 first = 0, count = 0;
    TEST_ASSERT(tracker.ComputePendingResolveRange(first, count), "Pending range should exist");
    TEST_ASSERT(first == 2 && count == 8, "Bounding resolve range should be [2, 10)");

    TEST_ASSERT(tracker.MarkResolved(first, count, /*frameId=*/101, /*fenceTarget=*/55),
                "MarkResolved should succeed");

    TEST_ASSERT(tracker.FindPendingResolveRange(0, first, count) && first == 2 && count == 2,
                "Resolve only the first pair");
    TEST_ASSERT(tracker.FindPendingResolveRange(4, first, count) && first == 8 && count == 2,
                "Skip unwritten queries between the timestamp pairs");
    TEST_ASSERT(!tracker.FindPendingResolveRange(10, first, count), "No writes after the final pair");
    TEST_ASSERT(tracker.ValidateReadback(4, 1, 101, 55) == D3D12TimestampStatus::NotResolved,
                "Unwritten queries cannot be read back");
    TEST_ASSERT(tracker.ValidateReadback(8, 2, 101, 55) == D3D12TimestampStatus::Valid,
                "Both resolved spans are readable");

    // fence 完成后读回：15000 ticks @ 10 MHz = 1.5 ms
    auto eval = tracker.EvaluateInterval(100000ULL, 115000ULL, 101, 55, 2, 3);
    TEST_ASSERT(eval.status == D3D12TimestampStatus::Valid, "Valid after fence completion");
    TEST_ASSERT(eval.deltaTicks == 15000ULL, "Delta ticks = 15000");
    TEST_ASSERT(std::fabs(eval.durationMs - 1.5) < 1e-6, "Duration = 1.5 ms");
    return TestResult::Passed;
}

TestResult TestD3D12TimestampFaultGuards() {
    D3D12TimestampTracker tracker(16, 10000000ULL);
    TEST_ASSERT(!tracker.RecordWrite(16), "Out-of-range write rejected");
    TEST_ASSERT(tracker.RecordWrite(0), "Write 0");
    TEST_ASSERT(tracker.RecordWrite(1), "Write 1");

    // 未 resolve 前读回必须报 NotResolved
    TEST_ASSERT(tracker.ValidateReadback(0, 2, 10, 100) == D3D12TimestampStatus::NotResolved,
                "Unread/unresolved range must report NotResolved");

    TEST_ASSERT(tracker.MarkResolved(0, 2, /*frameId=*/10, /*fenceTarget=*/20), "MarkResolved");

    // fence 未到 target -> ResolveNotCompleted
    TEST_ASSERT(tracker.ValidateReadback(0, 2, 10, 19) == D3D12TimestampStatus::ResolveNotCompleted,
                "Incomplete fence must report ResolveNotCompleted");
    TEST_ASSERT(tracker.ValidateReadback(0, 2, 10, ~0ull) == D3D12TimestampStatus::ResolveNotCompleted,
                "A removed device cannot confirm query completion");

    // 跨帧错配 -> FrameMismatch
    TEST_ASSERT(tracker.ValidateReadback(0, 2, 11, 20) == D3D12TimestampStatus::FrameMismatch,
                "Wrong frameId must report FrameMismatch");

    // 负 tick 增量 -> NegativeDelta
    auto neg = tracker.EvaluateInterval(500, 400, 10, 20, 0, 1);
    TEST_ASSERT(neg.status == D3D12TimestampStatus::NegativeDelta, "Negative tick delta rejected");

    // 错误队列频率 (0 Hz) -> InvalidFrequency
    tracker.SetQueueFrequency(0);
    TEST_ASSERT(tracker.TimestampPeriodNs() == 0.0, "Zero frequency -> 0 ns period");
    TEST_ASSERT(tracker.ValidateReadback(0, 2, 10, 20) == D3D12TimestampStatus::InvalidFrequency,
                "Zero frequency must report InvalidFrequency");

    // ResetRange 清空后不应有待 resolve 区间
    tracker.SetQueueFrequency(10000000ULL);
    tracker.ResetRange(0, 16);
    u32 f = 0, c = 0;
    TEST_ASSERT(!tracker.ComputePendingResolveRange(f, c), "No pending writes after ResetRange");
    return TestResult::Passed;
}

int main() {
    auto suite = std::make_shared<TestSuite>("D3D12TimestampLogicTests");
    suite->AddTestCase(TestCase("D3D12TimestampHappyPath", TestD3D12TimestampHappyPath));
    suite->AddTestCase(TestCase("D3D12TimestampFaultGuards", TestD3D12TimestampFaultGuards));
    TestRunner::RegisterTestSuite(suite);
    const auto stats = TestRunner::RunAllSuites();
    return stats.failedTests == 0 ? 0 : 1;
}

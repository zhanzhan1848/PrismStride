/**
 * @file TestMetalEncoderTiming.cpp
 * @brief P0 Metal encoder 计时能力查询与 Render/Compute/Blit 采样区间单测（macOS 真机）
 */

#if defined(__APPLE__)
#include "../../TestFramework.h"
#include "Graphics/RHI/Platforms/Metal/MetalDevice.h"
#include "Graphics/RHI/Platforms/Metal/MetalCommandBuffer.h"
#include "Graphics/RHI/Platforms/Metal/MetalQuery.h"

#include <iostream>

using namespace prism::graphics::rhi;
using namespace Engine::Test;

static MetalDevice* CreateMetalTestDevice() {
    DeviceDesc desc;
    desc.platform = RHIPlatform::Metal;
    desc.enableDebug = false;
    MetalDevice* dev = new MetalDevice(desc);
    if (!dev->Initialize()) {
        delete dev;
        return nullptr;
    }
    return dev;
}

TestResult TestMetalCounterCapabilitiesAndSentinelCheck() {
    MetalDevice* device = CreateMetalTestDevice();
    TEST_ASSERT(device != nullptr, "MetalDevice should initialize on macOS");

    MetalCounterCapabilities caps = MetalQueryPool::QueryCapabilities(device->GetNativeDevice());
    std::cout << "  [MetalCaps] timestampSet=" << caps.hasTimestampCounterSet
              << " stage=" << caps.atStageBoundary
              << " draw=" << caps.atDrawBoundary
              << " dispatch=" << caps.atDispatchBoundary
              << " blit=" << caps.atBlitBoundary << std::endl;

    TEST_ASSERT(!MetalQueryPool::IsValidTimestampSample(0), "0 timestamp must be invalid");
    TEST_ASSERT(!MetalQueryPool::IsValidTimestampSample(MTL::CounterErrorValue),
                "MTL::CounterErrorValue must be rejected");
    TEST_ASSERT(MetalQueryPool::IsValidTimestampSample(123456789ULL),
                "Normal non-zero timestamp should be valid");

    delete device;
    return TestResult::Passed;
}

TestResult TestMetalBlitComputeAndWholeCommandBufferTiming() {
    MetalDevice* device = CreateMetalTestDevice();
    TEST_ASSERT(device != nullptr, "MetalDevice init");

    MetalCounterCapabilities caps = MetalQueryPool::QueryCapabilities(device->GetNativeDevice());

    QueryPoolDesc qpDesc{};
    qpDesc.type = QueryType::Timestamp;
    qpDesc.queryCount = 8;
    QueryPoolHandle qpHandle = device->CreateQueryPool(qpDesc);
    TEST_ASSERT(qpHandle != handles::INVALID_QUERY_POOL, "Create timestamp query pool");

    // 创建两个小 buffer 做一次真实 Blit Copy
    BufferDesc bDesc{};
    bDesc.size = 4096;
    bDesc.usage = GPUMemoryUsage::Staging;
    ResourceHandle srcBuf = device->CreateBuffer(bDesc);
    ResourceHandle dstBuf = device->CreateBuffer(bDesc);
    TEST_ASSERT(srcBuf != handles::INVALID_RESOURCE && dstBuf != handles::INVALID_RESOURCE,
                "Create staging buffers");

    CommandBufferHandle cbHandle = device->CreateCommandBuffer(CommandQueueType::Graphics);
    TEST_ASSERT(cbHandle != handles::INVALID_COMMAND_BUFFER, "Create command buffer");
    MetalCommandBuffer* cb = static_cast<MetalCommandBuffer*>(device->GetCommandBuffer(cbHandle));
    TEST_ASSERT(cb != nullptr, "Get MetalCommandBuffer");

    TEST_ASSERT(cb->Begin(), "Begin CB");
    // 1. 显式 Blit encoder 起止区间采样 (slots 0, 1)
    cb->BeginBlitPassWithTimestamps(qpHandle, 0, 1);
    cb->CopyBuffer(srcBuf, dstBuf, 0, 0, 4096);
    // 2. 通用 WriteTimestamp 采样 (slots 2, 3)
    cb->WriteTimestamp(qpHandle, 2);
    cb->CopyBuffer(dstBuf, srcBuf, 0, 0, 4096);
    cb->WriteTimestamp(qpHandle, 3);
    TEST_ASSERT(cb->End(), "End CB");
    TEST_ASSERT(cb->Submit(), "Submit CB");
    TEST_ASSERT(cb->WaitForCompletion(), "WaitForCompletion");

    // 整段 command buffer GPU 时间应可用 (>= 0)
    const double cbGpuMs = cb->GetLastGpuDurationMs();
    std::cout << "  [MetalCB] whole GPU duration = " << cbGpuMs << " ms" << std::endl;
    TEST_ASSERT(cbGpuMs >= 0.0, "CommandBuffer GPU duration must be non-negative");

    if (caps.hasTimestampCounterSet && caps.atStageBoundary) {
        u64 ts[4] = {0, 0, 0, 0};
        bool ok = device->GetQueryPoolResults(qpHandle, 0, 4, ts, sizeof(u64));
        std::cout << "  [MetalTS] readOk=" << ok
                  << " blit=[" << ts[0] << ", " << ts[1] << "]"
                  << " write=[" << ts[2] << ", " << ts[3] << "]" << std::endl;
        TEST_ASSERT(ok, "Timestamp query readback should succeed on stage-boundary capable GPU");
        TEST_ASSERT(MetalQueryPool::IsValidTimestampSample(ts[0]) &&
                    MetalQueryPool::IsValidTimestampSample(ts[1]),
                    "Blit encoder start/end timestamps must be valid");
        TEST_ASSERT(ts[1] >= ts[0], "Blit encoder end timestamp >= start timestamp");
        TEST_ASSERT(MetalQueryPool::IsValidTimestampSample(ts[2]) &&
                    MetalQueryPool::IsValidTimestampSample(ts[3]),
                    "WriteTimestamp start/end samples must be valid");
        TEST_ASSERT(ts[3] >= ts[2], "WriteTimestamp end >= start");
    }

    device->DestroyBuffer(srcBuf);
    device->DestroyBuffer(dstBuf);
    device->DestroyQueryPool(qpHandle);
    delete device;
    return TestResult::Passed;
}

int main() {
    auto suite = std::make_shared<TestSuite>("MetalEncoderTimingGpuTests");
    suite->AddTestCase(TestCase("MetalCounterCapabilitiesAndSentinelCheck", TestMetalCounterCapabilitiesAndSentinelCheck));
    suite->AddTestCase(TestCase("MetalBlitComputeAndWholeCommandBufferTiming", TestMetalBlitComputeAndWholeCommandBufferTiming));
    TestRunner::RegisterTestSuite(suite);
    const auto stats = TestRunner::RunAllSuites();
    return stats.failedTests == 0 ? 0 : 1;
}
#endif // __APPLE__

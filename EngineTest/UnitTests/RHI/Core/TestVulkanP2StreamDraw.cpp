#include "../../TestFramework.h"
#include "P2StreamDrawHost.h"
#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RHI/Core/P2GeometryLoadBatch.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "Graphics/RHI/Platforms/Vulkan/VulkanDevice.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#endif

#include <cstring>
#include <iostream>
#include <vector>

using namespace primal::graphics::rhi;
using namespace primal::graphics::rhi::p2_geometry;
using namespace primal::graphics::rhi::p2_stream_draw;
using namespace primal::graphics::rhi::p2_upload;
using namespace Engine::Test;

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN

namespace {

struct DeviceFixture {
    RHIDeviceBase* base{nullptr};
    VulkanDevice* vk{nullptr};
    ~DeviceFixture() {
        if (base) base->Shutdown();
    }
    bool Init() {
        DeviceDesc desc{};
        desc.platform = RHIPlatform::Vulkan;
        desc.enableValidation = true;
        desc.enableDebug = true;
        base = CreateRHIDevice(desc);
        if (!base) return false;
        vk = static_cast<VulkanDevice*>(base);
        return true;
    }
};

TestResult TestBatchUploadReadbackAndStreamDraw() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");

    std::vector<u8> src(64);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<u8>(i + 1);

    BufferDesc vbDesc{};
    vbDesc.size = 256;
    vbDesc.type = BufferType::Vertex;
    vbDesc.memoryUsage = GPUMemoryUsage::Static;
    vbDesc.bindFlags = static_cast<u32>(ResourceUsage::VertexBuffer) |
                       static_cast<u32>(ResourceUsage::CopyDest) |
                       static_cast<u32>(ResourceUsage::CopySource);
    vbDesc.name = "P2BatchVB";
    const ResourceHandle vb = fx.base->CreateBuffer(vbDesc);
    TEST_ASSERT(vb != handles::INVALID_RESOURCE, "Create vertex buffer");
    const u32 generation = static_cast<u32>(vb >> 32);
    TEST_ASSERT(generation != 0, "buffer generation");

    u64 capacity = 0;
    TEST_ASSERT(fx.base->GetBufferByteSize(vb, capacity) && capacity >= src.size(), "buffer size");

    GeometryBatchItem item{};
    item.resourceId = 1;
    item.generation = generation;
    item.buffer = vb;
    item.dstOffset = 0;
    item.dstCapacity = capacity;
    item.src = src.data();
    item.srcBytes = src.size();
    item.payloadBytes = src.size();
    const auto report = RunGeometryLoadBatch(fx.base, &item, 1, P2GeometryPagePool::ConfigDesktop());
    TEST_ASSERT(report.ok, "batch ok");
    TEST_ASSERT(report.batched == 1 && report.submitCount == 1, "one batch submit");
    TEST_ASSERT(report.ticket != 0 && report.poolTicket != 0 && report.pageId != 0, "batch tickets");

    BufferDesc readbackDesc{};
    readbackDesc.size = 256;
    readbackDesc.type = BufferType::Raw;
    readbackDesc.memoryUsage = GPUMemoryUsage::Readback;
    readbackDesc.bindFlags = static_cast<u32>(ResourceUsage::CopyDest);
    readbackDesc.name = "P2BatchReadback";
    const ResourceHandle readback = fx.base->CreateBuffer(readbackDesc);
    TEST_ASSERT(readback != handles::INVALID_RESOURCE, "Create readback");

    const CommandBufferHandle cmdHandle = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    VulkanCommandBuffer* cmd = fx.vk->GetCommandBuffer(cmdHandle);
    TEST_ASSERT(cmd, "command buffer");
    TEST_ASSERT(cmd->Reset() && cmd->Begin(), "begin readback");
    cmd->MemoryBarrier(PipelineStage::VertexInput, PipelineStage::Transfer,
                       AccessFlag::VertexAttributeRead, AccessFlag::TransferRead);
    cmd->CopyBuffer(vb, readback, 0, 0, src.size());
    cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                       AccessFlag::TransferWrite, AccessFlag::HostRead);
    TEST_ASSERT(cmd->End() && cmd->Submit(0) && cmd->WaitForCompletion(), "readback submit");

    void* mapped = fx.base->MapBuffer(readback, 0, src.size());
    TEST_ASSERT(mapped, "map readback");
    TEST_ASSERT(std::memcmp(mapped, src.data(), src.size()) == 0, "batch bytes match");
    fx.base->UnmapBuffer(readback);

    const StreamProofResult proof = RunProof(*fx.vk);
    TEST_ASSERT(proof.ok, "stream draw ok");
    TEST_ASSERT(proof.pixelMatched, "sentinel pixel");
    TEST_ASSERT(proof.proof.firstUse == 1, "first use");
    TEST_ASSERT(proof.proof.ticket != 0, "draw ticket");
    TEST_ASSERT(proof.proof.generation != 0, "draw generation");
    TEST_ASSERT(proof.proof.frame == 45, "proof frame");
    TEST_ASSERT(proof.pixelR == proof.proof.sentinel, "pixel matches sentinel");
    char line[512];
    FormatStreamDrawLine(proof.proof, line, sizeof(line));
    TEST_ASSERT(std::strstr(line, "consumer=RenderMesh::Draw") != nullptr, "consumer token");
    TEST_ASSERT(std::strstr(line, "DrawIndirect") == nullptr, "not DrawIndirect");
    std::cout << line << std::endl;

    fx.base->DestroyCommandBuffer(cmdHandle);
    fx.base->DestroyBuffer(readback);
    fx.base->DestroyBuffer(vb);
    return TestResult::Passed;
}

TestResult TestFullSlotsGeometryBatchWithinBudget() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");
    auto& ring = fx.vk->GetStagingAllocator();
    const u64 budgetCap = ring.GetPhysicalBudgetBytes();
    TEST_ASSERT(budgetCap > 0 && budgetCap == ring.GetTotalAllocatedBytes(), "physical budget equals ring cap");

    constexpr u32 kCount = 16;
    constexpr u64 kChunk = 256 * 1024;
    constexpr u64 kTotal = kCount * kChunk; // 4 MiB
    std::vector<std::vector<u8>> payloads(kCount);
    for (u32 i = 0; i < kCount; ++i) {
        payloads[i].assign(kChunk, static_cast<u8>(0x20u + i));
    }

    BufferDesc desc{};
    desc.size = kTotal;
    desc.type = BufferType::Vertex;
    desc.memoryUsage = GPUMemoryUsage::Static;
    desc.bindFlags = static_cast<u32>(ResourceUsage::VertexBuffer) |
                     static_cast<u32>(ResourceUsage::CopyDest) |
                     static_cast<u32>(ResourceUsage::CopySource);
    desc.name = "P2FullSlotsVB";
    const ResourceHandle vb = fx.base->CreateBuffer(desc);
    TEST_ASSERT(vb != handles::INVALID_RESOURCE, "create 4MiB vb");

    BufferDesc rbDesc{};
    rbDesc.size = kTotal;
    rbDesc.type = BufferType::Raw;
    rbDesc.memoryUsage = GPUMemoryUsage::Readback;
    rbDesc.bindFlags = static_cast<u32>(ResourceUsage::CopyDest);
    rbDesc.name = "P2FullSlotsRB";
    const ResourceHandle rb = fx.base->CreateBuffer(rbDesc);
    TEST_ASSERT(rb != handles::INVALID_RESOURCE, "create 4MiB readback");

    std::vector<GeometryBatchItem> items(kCount);
    for (u32 i = 0; i < kCount; ++i) {
        auto& x = items[i];
        x.resourceId = 1;
        x.generation = static_cast<u32>(vb >> 32);
        x.buffer = vb;
        x.dstOffset = i * kChunk;
        x.dstCapacity = desc.size;
        x.src = payloads[i].data();
        x.srcBytes = kChunk;
        x.payloadBytes = kChunk;
    }

    const CommandBufferHandle cmdHandle = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    VulkanCommandBuffer* cmd = fx.vk->GetCommandBuffer(cmdHandle);
    TEST_ASSERT(cmd != nullptr, "readback cmd");

    auto verifyReadback = [&](u8 bias) -> bool {
        if (!cmd->Reset() || !cmd->Begin()) return false;
        cmd->MemoryBarrier(PipelineStage::VertexInput, PipelineStage::Transfer,
                           AccessFlag::VertexAttributeRead, AccessFlag::TransferRead);
        cmd->CopyBuffer(vb, rb, 0, 0, kTotal);
        cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                           AccessFlag::TransferWrite, AccessFlag::HostRead);
        if (!cmd->End() || !cmd->Submit(0) || !cmd->WaitForCompletion()) return false;
        const u8* mapped = static_cast<const u8*>(fx.base->MapBuffer(rb, 0, kTotal));
        if (!mapped) return false;
        bool ok = true;
        for (u32 i = 0; i < kCount && ok; ++i) {
            const u8 expected = static_cast<u8>(bias + i);
            const u8* slice = mapped + i * kChunk;
            if (slice[0] != expected || slice[kChunk / 2] != expected || slice[kChunk - 1] != expected) {
                ok = false;
            }
        }
        fx.base->UnmapBuffer(rb);
        return ok;
    };

    // Case A: Idle slots (0 occupied).
    const auto idleReport = RunGeometryLoadBatch(fx.base, items.data(), kCount, P2GeometryPagePool::ConfigDesktop());
    TEST_ASSERT(idleReport.ok && idleReport.batched == kCount && idleReport.fallback == 0, "idle batch ok");
    TEST_ASSERT(ring.GetPhysicalPeakBytes() <= budgetCap, "idle physical peak within budget");
    TEST_ASSERT(verifyReadback(0x20u), "idle readback matches");

    // Case B: All 4 slots occupied with 64 KiB canary allocations (disjoint tail borrow).
    struct Canary { void* ptr; u8 byte; };
    std::vector<Canary> canaries;
    constexpr u64 kCanaryBytes = 65536;
    for (u32 i = 0; i < VulkanStagingAllocator::FRAME_COUNT; ++i) {
        ring.BeginFrame();
        auto a = ring.Allocate(kCanaryBytes, 256);
        TEST_ASSERT(!a.overflow && a.cpuPtr != nullptr, "allocate 64 KiB canary in every slot");
        const u8 fill = static_cast<u8>(0xC0u + i);
        std::memset(a.cpuPtr, fill, kCanaryBytes);
        canaries.push_back({a.cpuPtr, fill});
    }
    for (u32 i = 0; i < kCount; ++i) {
        std::fill(payloads[i].begin(), payloads[i].end(), static_cast<u8>(0x40u + i));
    }
    const auto fullReport = RunGeometryLoadBatch(fx.base, items.data(), kCount, P2GeometryPagePool::ConfigDesktop());
    TEST_ASSERT(fullReport.ok && fullReport.batched == kCount && fullReport.fallback == 0, "full-slots batch ok");
    TEST_ASSERT(ring.GetPhysicalPeakBytes() <= budgetCap, "full-slots physical peak strictly <= budget");
    TEST_ASSERT(verifyReadback(0x40u), "full-slots readback matches");
    for (const auto& c : canaries) {
        const u8* p = static_cast<const u8*>(c.ptr);
        TEST_ASSERT(p[0] == c.byte && p[kCanaryBytes - 1] == c.byte,
                    "existing slot allocations untouched by disjoint tail borrow");
    }

    // Case C: Extreme pressure — all 4 slots 90% full (remaining tail < 4 MiB -> bounded chunked ring).
    const u64 heavyFill = (ring.GetPoolCapacity() * 9u) / 10u;
    for (u32 i = 0; i < VulkanStagingAllocator::FRAME_COUNT; ++i) {
        ring.BeginFrame();
        auto a = ring.Allocate(heavyFill, 256);
        TEST_ASSERT(!a.overflow, "90% fill in every slot");
    }
    for (u32 i = 0; i < kCount; ++i) {
        std::fill(payloads[i].begin(), payloads[i].end(), static_cast<u8>(0x60u + i));
    }
    const auto chunkedReport = RunGeometryLoadBatch(fx.base, items.data(), kCount, P2GeometryPagePool::ConfigDesktop());
    TEST_ASSERT(chunkedReport.ok && chunkedReport.batched == kCount && chunkedReport.fallback == 0,
                "chunked resident-ring batch ok under 90% slot pressure");
    TEST_ASSERT(ring.GetPhysicalPeakBytes() <= budgetCap, "chunked physical peak strictly <= budget");
    TEST_ASSERT(verifyReadback(0x60u), "chunked readback matches");

    std::cout << "[P2FullSlotsBudget] status=verified budget_bytes=" << budgetCap
              << " staging_physical_peak_bytes=" << ring.GetPhysicalPeakBytes() << std::endl;

    fx.base->DestroyCommandBuffer(cmdHandle);
    fx.base->DestroyBuffer(rb);
    fx.base->DestroyBuffer(vb);
    return TestResult::Passed;
}

void RegisterTests() {
    auto suite = std::make_shared<TestSuite>("VulkanP2StreamDraw");
    suite->AddTestCase(TestCase("BatchUploadReadbackAndStreamDraw", TestBatchUploadReadbackAndStreamDraw));
    suite->AddTestCase(TestCase("FullSlotsGeometryBatchWithinBudget", TestFullSlotsGeometryBatchWithinBudget));
    TestRunner::RegisterTestSuite(suite);
}

} // namespace

int main() {
    RegisterTests();
    const auto stats = TestRunner::RunAllSuites();
    return stats.failedTests == 0 ? 0 : 1;
}

#else

int main() {
    std::cout << "[TestVulkanP2StreamDraw] ENABLE_VULKAN not defined\n";
    return 0;
}

#endif

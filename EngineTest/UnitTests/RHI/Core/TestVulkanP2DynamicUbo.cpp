#include "../../TestFramework.h"
#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RHI/Core/P2DynamicUbo.h"
#include "P2DynamicUboReadbackSpv.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "Graphics/RHI/Platforms/Vulkan/VulkanDevice.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanBuffer.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#include <vulkan/vulkan.h>
#endif

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#if !defined(_WIN32)
#include <cstdlib>
#endif

using namespace primal::graphics::rhi;
using namespace primal::graphics::rhi::p2_ubo;
using namespace Engine::Test;

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN

namespace {

struct GpuRecord {
    float color[4];
    float matrix[16];
    std::uint32_t tail;
    std::uint32_t debug_mode;
    float jitter_x;
    float prev_jitter_y;
};
static_assert(sizeof(GpuRecord) == 96, "std430 readback record");
static_assert(offsetof(GpuRecord, tail) == 80, "tail follows the matrix");

struct DeviceFixture {
    RHIDeviceBase* base{nullptr};
    VulkanDevice* vk{nullptr};
    ~DeviceFixture() {
        if (base) base->Shutdown();
    }
    bool Init() {
#if defined(_WIN32)
        _putenv_s("PRIMAL_VULKAN_SYNC_VALIDATION", "1");
#else
        setenv("PRIMAL_VULKAN_SYNC_VALIDATION", "1", 1);
#endif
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

Stage3DrawConstants MakeConstants(float id, std::uint32_t tail) {
    Stage3DrawConstants dc{};
    for (int i = 0; i < 16; ++i) dc.view_matrix[i] = id * 100.f + static_cast<float>(i);
    dc.world_matrix[0] = id;
    dc.world_matrix[1] = id + 1.f;
    dc.world_matrix[2] = id + 2.f;
    dc.world_matrix[3] = 1.f;
    dc.tail_sentinel = tail;
    dc.debug_mode = tail ^ 0xA5A5A5A5u;
    dc.jitter_x = id * 0.01f;
    dc.prev_jitter_y = -id * 0.02f;
    return dc;
}

bool SameBits(float a, float b) {
    std::uint32_t ia = 0;
    std::uint32_t ib = 0;
    std::memcpy(&ia, &a, sizeof(ia));
    std::memcpy(&ib, &b, sizeof(ib));
    return ia == ib;
}

bool RecordMatches(const GpuRecord& got, const Stage3DrawConstants& dc) {
    if (std::memcmp(got.color, dc.world_matrix, sizeof(got.color)) != 0) return false;
    if (std::memcmp(got.matrix, dc.view_matrix, sizeof(got.matrix)) != 0) return false;
    if (got.tail != dc.tail_sentinel || got.debug_mode != dc.debug_mode) return false;
    return SameBits(got.jitter_x, dc.jitter_x) && SameBits(got.prev_jitter_y, dc.prev_jitter_y);
}

void DumpMismatch(const char* name, const GpuRecord& got, const Stage3DrawConstants& dc) {
    std::cerr << "[P2DynamicUbo] mismatch " << name
              << " color=" << got.color[0] << "," << got.color[1] << "," << got.color[2] << "," << got.color[3]
              << " expected=" << dc.world_matrix[0] << "," << dc.world_matrix[1] << ","
              << dc.world_matrix[2] << "," << dc.world_matrix[3]
              << " tail=" << got.tail << " expected=" << dc.tail_sentinel
              << " debug=" << got.debug_mode << " expected=" << dc.debug_mode
              << " jitter=" << got.jitter_x << " expected=" << dc.jitter_x
              << " prev_y=" << got.prev_jitter_y << " expected=" << dc.prev_jitter_y
              << std::endl;
}

TestResult TestDynamicUboReadback() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");
    TEST_ASSERT(fx.vk->HasActiveValidation(), "validation messenger");
    TEST_ASSERT(fx.vk->SyncValidationEnabled(), "synchronization validation");
    ResetVulkanValidationCounts();

    const u32 alignment = QueryMinUniformBufferOffsetAlignment(fx.base);
    UboPoolConfig cfg;
    cfg.alignment = alignment == 0u ? 256u : alignment;
    cfg.payloadBytes = kStage3DrawConstantsBytes;
    cfg.budgetBytes = kDynamicUboBudgetBytes;
    cfg.snapshotCount = 4;
    cfg.pageBytes = static_cast<u64>(AlignUpU32(cfg.payloadBytes, cfg.alignment)) * 2ull;
    P2DynamicUboPool pool(cfg);
    TEST_ASSERT(pool.ConfigOk(), "pool config");
    TEST_ASSERT(pool.MaxLegalOffset() != 0u, "page holds a non-zero max offset");
    TEST_ASSERT(pool.PageBytes() <= kDynamicUboBudgetBytes, "one page fits the budget");

    ReserveDesc reserve;
    reserve.bindingHash = 1;
    Slice first{};
    Slice second{};
    TEST_ASSERT(pool.Reserve(reserve, first) == ReserveStatus::Ok, "reserve first slice");
    TEST_ASSERT(pool.Commit(first, 1), "commit first while the next reserve is in flight");
    TEST_ASSERT(pool.Reserve(reserve, second) == ReserveStatus::Ok, "reserve second slice");
    TEST_ASSERT(second.pageId == first.pageId, "same-frame slices share a page");
    TEST_ASSERT(second.dynamicOffset == pool.MaxLegalOffset(), "second slice is the max offset");
    TEST_ASSERT(second.dynamicOffset != first.dynamicOffset && second.dynamicOffset != 0u, "non-zero offset");
    TEST_ASSERT(second.descriptorBase == 0u, "descriptor base stays 0");
    TEST_ASSERT(second.cacheHit && !second.descriptorWrite, "same page reuses the snapshot");
    TEST_ASSERT(pool.Commit(second, 1), "commit second");

    auto makeUbo = [&](const char* name) {
        BufferDesc desc{};
        desc.size = pool.PageBytes();
        desc.type = BufferType::Constant;
        desc.memoryUsage = GPUMemoryUsage::Dynamic;
        desc.bindFlags = static_cast<u32>(BufferUsageFlags::Uniform);
        desc.name = name;
        return fx.base->CreateBuffer(desc);
    };
    auto makeSsbo = [&](const char* name) {
        BufferDesc desc{};
        desc.size = 256;
        desc.type = BufferType::Raw;
        desc.memoryUsage = GPUMemoryUsage::Dynamic;
        desc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
        desc.name = name;
        return fx.base->CreateBuffer(desc);
    };

    const ResourceHandle page0 = makeUbo("P2DynUboPage0");
    const ResourceHandle ssboA = makeSsbo("P2DynUboOutA");
    const ResourceHandle ssboB = makeSsbo("P2DynUboOutB");
    const ResourceHandle ssboC = makeSsbo("P2DynUboOutC");
    TEST_ASSERT(page0 != handles::INVALID_RESOURCE && ssboA != handles::INVALID_RESOURCE &&
                    ssboB != handles::INVALID_RESOURCE && ssboC != handles::INVALID_RESOURCE,
                "create page0 and ssbos");
    VulkanBuffer* page0Native = fx.vk->GetBuffer(page0);
    TEST_ASSERT(page0Native && (page0Native->UsageFlags() & VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT),
                "UBO slice is Uniform-capable");

    void* poisoned = fx.base->MapBuffer(page0, 0, pool.PageBytes());
    TEST_ASSERT(poisoned, "map page0");
    std::memset(poisoned, 0xA5, static_cast<size_t>(pool.PageBytes()));
    fx.base->UnmapBuffer(page0);

    const Stage3DrawConstants constantsA = MakeConstants(1.f, 0x11111111u);
    const Stage3DrawConstants constantsB = MakeConstants(2.f, 0x22222222u);
    const Stage3DrawConstants constantsC = MakeConstants(3.f, 0x33333333u);
    void* mappedA = fx.base->MapBuffer(page0, first.dynamicOffset, first.logicalBytes);
    TEST_ASSERT(mappedA, "map slice A");
    std::memcpy(mappedA, &constantsA, sizeof(constantsA));
    fx.base->UnmapBuffer(page0);
    void* mappedB = fx.base->MapBuffer(page0, second.dynamicOffset, second.logicalBytes);
    TEST_ASSERT(mappedB, "map slice B");
    std::memcpy(mappedB, &constantsB, sizeof(constantsB));
    if (pool.Stride() > kStage3DrawConstantsBytes) {
        auto* base = static_cast<std::uint8_t*>(mappedB) - second.dynamicOffset;
        TEST_ASSERT(base[first.dynamicOffset + first.logicalBytes] == 0xA5, "stride gap after A");
        TEST_ASSERT(base[second.dynamicOffset + second.logicalBytes] == 0xA5, "stride gap after B");
    }
    fx.base->UnmapBuffer(page0);

    DescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = DescriptorType::UniformBufferDynamic;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = ShaderStage::Compute;
    bindings[1].binding = 1;
    bindings[1].descriptorType = DescriptorType::StorageBuffer;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = ShaderStage::Compute;
    DescriptorSetLayoutDesc layoutDesc;
    layoutDesc.bindingCount = 2;
    layoutDesc.bindings = bindings;
    const DescriptorSetLayoutHandle setLayout = fx.base->CreateDescriptorSetLayout(layoutDesc);
    PipelineLayoutDesc pipelineLayoutDesc;
    pipelineLayoutDesc.setLayoutCount = 1;
    pipelineLayoutDesc.setLayouts = &setLayout;
    const PipelineLayoutHandle pipelineLayout = fx.base->CreatePipelineLayout(pipelineLayoutDesc);
    const ShaderHandle shader = fx.base->CreateShader(
        kP2DynamicUboReadbackSpv, kP2DynamicUboReadbackSpvBytes, ShaderStage::Compute, "main");
    ComputePipelineDesc pipelineDesc;
    pipelineDesc.computeShader = shader;
    pipelineDesc.layout = pipelineLayout;
    pipelineDesc.threadGroupSize = {1, 1, 1};
    const PipelineHandle pipeline = fx.base->CreateComputePipeline(pipelineDesc);
    DescriptorSetDesc setDesc;
    setDesc.layout = setLayout;
    const DescriptorSetHandle setA = fx.base->CreateDescriptorSet(setDesc);
    const DescriptorSetHandle setB = fx.base->CreateDescriptorSet(setDesc);
    const DescriptorSetHandle setC = fx.base->CreateDescriptorSet(setDesc);
    TEST_ASSERT(setLayout != handles::INVALID_DESCRIPTOR_SET_LAYOUT &&
                    pipelineLayout != handles::INVALID_PIPELINE_LAYOUT &&
                    shader != handles::INVALID_SHADER && pipeline != handles::INVALID_PIPELINE &&
                    setA != handles::INVALID_DESCRIPTOR_SET && setB != handles::INVALID_DESCRIPTOR_SET &&
                    setC != handles::INVALID_DESCRIPTOR_SET,
                "shader and descriptor setup");

    auto updateSet = [&](DescriptorSetHandle set, ResourceHandle ubo, ResourceHandle ssbo) {
        DescriptorBufferInfo uboInfo{ubo, 0, kStage3DrawConstantsBytes};
        DescriptorBufferInfo ssboInfo{ssbo, 0, sizeof(GpuRecord)};
        WriteDescriptorSet writes[2]{};
        writes[0].dstSet = set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = DescriptorType::UniformBufferDynamic;
        writes[0].bufferInfo = &uboInfo;
        writes[1].dstSet = set;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = DescriptorType::StorageBuffer;
        writes[1].bufferInfo = &ssboInfo;
        fx.base->UpdateDescriptorSets(2, writes);
    };
    // Both same-page sets are written before either submit. Later submits only change the dynamic offset.
    updateSet(setA, page0, ssboA);
    updateSet(setB, page0, ssboB);

    auto record = [&](VulkanCommandBuffer* cmd, DescriptorSetHandle set, u32 dynamicOffset) {
        if (!cmd || !cmd->Reset() || !cmd->Begin()) return false;
        cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::ComputeShader,
                           AccessFlag::HostWrite, AccessFlag::UniformRead);
        cmd->BindComputePipeline(pipeline);
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, pipelineLayout, 0, 1, &set, 1, &dynamicOffset);
        cmd->Dispatch(1, 1, 1);
        cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Host,
                           AccessFlag::ShaderWrite, AccessFlag::HostRead);
        return cmd->End();
    };

    const CommandBufferHandle cmdAHandle = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    const CommandBufferHandle cmdBHandle = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    const CommandBufferHandle cmdCHandle = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    VulkanCommandBuffer* cmdA = fx.vk->GetCommandBuffer(cmdAHandle);
    VulkanCommandBuffer* cmdB = fx.vk->GetCommandBuffer(cmdBHandle);
    VulkanCommandBuffer* cmdC = fx.vk->GetCommandBuffer(cmdCHandle);
    TEST_ASSERT(record(cmdA, setA, first.dynamicOffset), "record slice A");
    TEST_ASSERT(record(cmdB, setB, second.dynamicOffset), "record max-offset slice B");

    TEST_ASSERT(VulkanValidationErrorCount() == 0, "setup produced no validation errors");
    ResetVulkanValidationCounts();
    TEST_ASSERT(cmdA->Submit(0), "submit A and leave it in flight");

    Slice third{};
    TEST_ASSERT(pool.SnapshotBusy(first.snapshotId), "first snapshot still in flight");
    TEST_ASSERT(pool.Reserve(reserve, third) == ReserveStatus::Ok, "reserve cross-page slice");
    TEST_ASSERT(third.pageId != first.pageId, "cross-page uses a different buffer");
    TEST_ASSERT(third.snapshotId != first.snapshotId, "cross-page uses a fresh snapshot");
    TEST_ASSERT(third.descriptorWrite && third.crossPage, "cross-page requires a descriptor write");
    TEST_ASSERT(pool.Stats().uboPageSwitches == 2, "page switches are not binding misses");
    TEST_ASSERT(pool.Stats().descriptorCacheMisses == 0, "binding hash did not change");
    TEST_ASSERT(pool.ResidentBytes() <= kDynamicUboBudgetBytes, "pool resident budget");

    const ResourceHandle page1 = makeUbo("P2DynUboPage1");
    TEST_ASSERT(page1 != handles::INVALID_RESOURCE, "create page1");
    VulkanBuffer* page1Native = fx.vk->GetBuffer(page1);
    TEST_ASSERT(page1Native && (page1Native->UsageFlags() & VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT),
                "page1 is Uniform-capable");
    u64 page0Bytes = 0;
    u64 page1Bytes = 0;
    TEST_ASSERT(fx.base->GetBufferByteSize(page0, page0Bytes) && fx.base->GetBufferByteSize(page1, page1Bytes),
                "query page sizes");
    TEST_ASSERT(page0Bytes + page1Bytes <= kDynamicUboBudgetBytes, "GPU UBO resident <= 1 MiB");

    void* mappedC = fx.base->MapBuffer(page1, third.dynamicOffset, third.logicalBytes);
    TEST_ASSERT(mappedC, "map cross-page slice");
    std::memcpy(mappedC, &constantsC, sizeof(constantsC));
    fx.base->UnmapBuffer(page1);
    // setA is in flight. Only the new snapshot is updated.
    updateSet(setC, page1, ssboC);
    TEST_ASSERT(record(cmdC, setC, third.dynamicOffset), "record cross-page slice");
    TEST_ASSERT(cmdB->Submit(0) && cmdC->Submit(0), "submit B and C");
    TEST_ASSERT(cmdA->WaitForCompletion() && cmdB->WaitForCompletion() && cmdC->WaitForCompletion(),
                "wait for the three dispatches");

    auto readRecord = [&](ResourceHandle ssbo, GpuRecord& out) {
        void* mapped = fx.base->MapBuffer(ssbo, 0, sizeof(GpuRecord));
        if (!mapped) return false;
        std::memcpy(&out, mapped, sizeof(GpuRecord));
        fx.base->UnmapBuffer(ssbo);
        return true;
    };
    GpuRecord gotA{};
    GpuRecord gotB{};
    GpuRecord gotC{};
    TEST_ASSERT(readRecord(ssboA, gotA) && readRecord(ssboB, gotB) && readRecord(ssboC, gotC), "map readback");
    if (!RecordMatches(gotA, constantsA)) DumpMismatch("A", gotA, constantsA);
    if (!RecordMatches(gotB, constantsB)) DumpMismatch("B", gotB, constantsB);
    if (!RecordMatches(gotC, constantsC)) DumpMismatch("C", gotC, constantsC);
    TEST_ASSERT(RecordMatches(gotA, constantsA), "slice A color/matrix/tail/jitter");
    TEST_ASSERT(RecordMatches(gotB, constantsB), "max-offset slice B color/matrix/tail/jitter");
    TEST_ASSERT(RecordMatches(gotC, constantsC), "cross-page slice C color/matrix/tail/jitter");
    TEST_ASSERT(gotA.tail != gotB.tail && gotB.tail != gotC.tail, "slices returned different sentinels");

    if (pool.Stride() > kStage3DrawConstantsBytes) {
        void* after = fx.base->MapBuffer(page0, 0, pool.PageBytes());
        TEST_ASSERT(after, "remap page0 after GPU idle");
        auto* bytes = static_cast<std::uint8_t*>(after);
        TEST_ASSERT(bytes[first.dynamicOffset + first.logicalBytes] == 0xA5, "gap A survived GPU read");
        TEST_ASSERT(bytes[second.dynamicOffset + second.logicalBytes] == 0xA5, "gap B survived GPU read");
        fx.base->UnmapBuffer(page0);
    }

    const u32 hazards = VulkanSyncHazardCount();
    const u32 errors = VulkanValidationErrorCount();
    TEST_ASSERT(hazards == 0, "no SYNC-HAZARD");
    TEST_ASSERT(errors == 0, "no validation errors during submit");

    fx.base->DestroyCommandBuffer(cmdAHandle);
    fx.base->DestroyCommandBuffer(cmdBHandle);
    fx.base->DestroyCommandBuffer(cmdCHandle);
    fx.base->DestroyPipeline(pipeline);
    fx.base->DestroyShader(shader);
    fx.base->DestroyDescriptorSet(setA);
    fx.base->DestroyDescriptorSet(setB);
    fx.base->DestroyDescriptorSet(setC);
    fx.base->DestroyPipelineLayout(pipelineLayout);
    fx.base->DestroyDescriptorSetLayout(setLayout);
    fx.base->DestroyBuffer(ssboA);
    fx.base->DestroyBuffer(ssboB);
    fx.base->DestroyBuffer(ssboC);
    fx.base->DestroyBuffer(page0);
    fx.base->DestroyBuffer(page1);
    std::cout << "[P2DynamicUbo] gpu readback stride=" << pool.Stride()
              << " max_offset=" << second.dynamicOffset
              << " cross_page=" << third.pageId
              << " cross_offset=" << third.dynamicOffset
              << " resident=" << (page0Bytes + page1Bytes)
              << std::endl;
    return TestResult::Passed;
}

void RegisterTests() {
    auto suite = std::make_shared<TestSuite>("VulkanP2DynamicUbo");
    suite->AddTestCase(TestCase("DynamicUboReadback", TestDynamicUboReadback));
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
    std::cout << "[TestVulkanP2DynamicUbo] ENABLE_VULKAN not defined\n";
    return 0;
}

#endif

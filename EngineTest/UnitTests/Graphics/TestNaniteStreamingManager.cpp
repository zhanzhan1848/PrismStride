#include "../TestFramework.h"
#include "Engine/Common/PrimitiveTypes.h"
#include "Engine/Common/Id.h"
#include "Engine/Graphics/Nanite/NaniteStreamingManager.h"
#include "Engine/Graphics/Nanite/NanitePoolPressure.h"
#include "MockStreamingDevice.h"
#include "Engine/Graphics/Nanite/GeometryUpload.h"
#include "Engine/Graphics/Nanite/DagResidentLayout.h"
#include <iostream>
#include <cstring>

using namespace Engine::Test;
using namespace primal::graphics::nanite;
using namespace primal::graphics;
using Engine::Test::TestResult;
using Engine::Test::TestSuite;
using Engine::Test::TestCase;

// Only the two driver calls are replaced. Exercise the production P7/P8C
// controller, pool retirement, allocation and queued requests on the CPU.
namespace prism::graphics::rhi {
PoolBudget ReadVulkanPoolBudget(RHIDeviceBase&, ResourceHandle, PoolBudget previous) {
    return previous;
}

bool ReturnVulkanPoolBuffer(RHIDeviceBase& device, ResourceHandle handle, u64 last, u64 completed,
                            int, u64& before, u64& after) {
    if (!last || last > completed) return false;
    before = static_cast<MockRHIDeviceForStreaming&>(device).bufferStorage_.at(handle).size();
    device.DestroyBuffer(handle);
    after = 0;
    return true;
}
} // namespace prism::graphics::rhi

namespace {
    void SetupMockResourceManager(NaniteStreamingManager& manager) {
        manager.SetClusterSource([](void*, primal::id::id_type, u32 index, rhi::RHIMeshlet& header) {
            header.triangle_count = index + 1;
            header.vertex_count = 3;
            return true;
        }, nullptr);
    }

    bool ProcessAndComplete(NaniteStreamingManager& manager, MockRHIDeviceForStreaming& device, u64 frame);
}

bool test_streaming_manager_initialization() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    config.page_size_bytes = 128 * 1024;
    config.max_requests_per_frame = 50;
    config.eviction_threshold = 0.75f;
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    const StreamingStats& stats = manager.GetStats();
    if (stats.current_resident_clusters != 0) {
        std::cout << "  FAILED: Initial resident count should be 0\n";
        return false;
    }
    manager.Shutdown();
    std::cout << "  PASSED: Initialization test\n";
    return true;
}

bool test_configurable_pool_size() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 32 * 1024 * 1024;
    config.page_size_bytes = 64 * 1024;
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization with custom pool size failed\n";
        return false;
    }
    const NaniteStreamingConfig& retrieved_config = manager.GetConfig();
    if (retrieved_config.page_pool_size_bytes != 32 * 1024 * 1024) {
        std::cout << "  FAILED: Pool size mismatch\n";
        return false;
    }
    if (retrieved_config.page_size_bytes != 64 * 1024) {
        std::cout << "  FAILED: Page size mismatch\n";
        return false;
    }
    manager.Shutdown();
    std::cout << "  PASSED: Configurable pool size test\n";
    return true;
}

bool test_lru_eviction_correctness() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 4 * 1024;
    config.page_size_bytes = 1 * 1024;
    config.eviction_threshold = 0.5f;
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    for (u32 i = 0; i < 10; ++i) {
        manager.RequestCluster(1, i, 100 - i, camera_pos);
    }
    if (!ProcessAndComplete(manager, device, 1)) return false;
    manager.UpdateLRU(1, camera_pos);
    manager.Shutdown();
    std::cout << "  PASSED: LRU eviction correctness test\n";
    return true;
}

bool test_cluster_residency_bitmap() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 4 * 1024 * 1024;
    config.page_size_bytes = 256 * 1024;
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    SetupMockResourceManager(manager);
    if (manager.IsClusterResident(1, 0)) {
        std::cout << "  FAILED: Cluster should not be resident initially\n";
        return false;
    }
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    manager.RequestCluster(1, 0, 100, camera_pos);
    if (!ProcessAndComplete(manager, device, 1)) return false;
    if (!manager.IsClusterResident(1, 0)) {
        std::cout << "  FAILED: Cluster should be resident after loading\n";
        manager.Shutdown();
        return false;
    }
    manager.Shutdown();
    std::cout << "  PASSED: Cluster residency bitmap test\n";
    return true;
}

bool test_max_requests_per_frame_limit() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 16 * 1024 * 1024;
    config.page_size_bytes = 256 * 1024;
    config.max_requests_per_frame = 5;
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    for (u32 i = 0; i < 20; ++i) {
        manager.RequestCluster(1, i, i, camera_pos);
    }
    if (!ProcessAndComplete(manager, device, 1)) return false;
    const StreamingStats& stats = manager.GetStats();
    manager.Shutdown();
    std::cout << "  PASSED: Max requests per frame limit test\n";
    return true;
}

bool test_null_device_initialization() {
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    
    if (manager.Initialize(nullptr, config)) {
        std::cout << "  FAILED: Should return false with null device\n";
        return false;
    }
    
    std::cout << "  PASSED: Null device initialization test\n";
    return true;
}

bool test_zero_pool_size_initialization() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 0;
    config.page_size_bytes = 128 * 1024;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  PASSED: Zero pool size initialization correctly rejected\n";
        return true;
    }
    
    manager.Shutdown();
    std::cout << "  FAILED: Should reject zero pool size\n";
    return false;
}

bool test_zero_page_size_initialization() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    config.page_size_bytes = 0;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  PASSED: Zero page size initialization correctly rejected\n";
        return true;
    }
    
    manager.Shutdown();
    std::cout << "  FAILED: Should reject zero page size\n";
    return false;
}

bool test_double_initialization() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: First initialization failed\n";
        return false;
    }
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Second initialization should return true (idempotent)\n";
        manager.Shutdown();
        return false;
    }
    
    manager.Shutdown();
    std::cout << "  PASSED: Double initialization test\n";
    return true;
}

bool test_double_shutdown() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    
    manager.Shutdown();
    manager.Shutdown();
    
    std::cout << "  PASSED: Double shutdown test\n";
    return true;
}

bool test_use_after_shutdown() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    
    manager.Shutdown();
    
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    if (manager.RequestCluster(1, 0, 100, camera_pos)) {
        std::cout << "  FAILED: RequestCluster should return false after shutdown\n";
        return false;
    }
    
    std::cout << "  PASSED: Use after shutdown test\n";
    return true;
}

bool test_eviction_at_threshold() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 4 * 1024;
    config.page_size_bytes = 1 * 1024;
    config.eviction_threshold = 0.5f;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    SetupMockResourceManager(manager);
    
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
    for (u32 i = 0; i < 3; ++i) {
        manager.RequestCluster(1, i, 100 - i, camera_pos);
    }
    if (!ProcessAndComplete(manager, device, 1)) return false;
    
    manager.UpdateLRU(1, camera_pos);
    
    const StreamingStats& stats_after = manager.GetStats();
    
    if (stats_after.eviction_count == 0) {
        std::cout << "  FAILED: No eviction occurred when above threshold\n";
        manager.Shutdown();
        return false;
    }
    
    if (stats_after.total_clusters_evicted == 0) {
        std::cout << "  FAILED: Eviction count not updated\n";
        manager.Shutdown();
        return false;
    }
    
    manager.Shutdown();
    std::cout << "  PASSED: Eviction at threshold test\n";
    return true;
}

bool test_lru_ordering_correctness() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 4 * 1024;
    config.page_size_bytes = 1 * 1024;
    config.eviction_threshold = 0.75f;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    SetupMockResourceManager(manager);
    
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
    for (u32 i = 0; i < 4; ++i) {
        manager.RequestCluster(1, i, 100, camera_pos);
    }
    if (!ProcessAndComplete(manager, device, 1)) return false;
    
    manager.RequestCluster(1, 2, 200, camera_pos);
    manager.RequestCluster(1, 3, 200, camera_pos);
    
    manager.RequestCluster(1, 4, 100, camera_pos);
    if (!ProcessAndComplete(manager, device, 4)) return false;
    manager.UpdateLRU(4, camera_pos);
    
    const StreamingStats& stats = manager.GetStats();
    
    if (stats.eviction_count == 0) {
        std::cout << "  FAILED: No eviction occurred\n";
        manager.Shutdown();
        return false;
    }
    
    if (manager.IsClusterResident(1, 2) && manager.IsClusterResident(1, 3)) {
        std::cout << "  PASSED: LRU ordering correctness test\n";
        manager.Shutdown();
        return true;
    }
    
    std::cout << "  FAILED: Recently accessed clusters were evicted\n";
    manager.Shutdown();
    return false;
}

bool test_max_requests_limit_enforcement() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    config.page_size_bytes = 256 * 1024;
    config.max_requests_per_frame = 5;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    SetupMockResourceManager(manager);
    
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
    for (u32 i = 0; i < 20; ++i) {
        manager.RequestCluster(1, i, i, camera_pos);
    }
    
    if (!ProcessAndComplete(manager, device, 1)) return false;
    
    const StreamingStats& stats_after = manager.GetStats();
    
    if (stats_after.total_clusters_streamed > 5) {
        std::cout << "  FAILED: Processed more than max_requests_per_frame (processed: " 
                  << stats_after.total_clusters_streamed << ")\n";
        manager.Shutdown();
        return false;
    }
    
    if (stats_after.total_clusters_streamed != 5) {
        std::cout << "  FAILED: Should have processed exactly 5 requests (processed: " 
                  << stats_after.total_clusters_streamed << ")\n";
        manager.Shutdown();
        return false;
    }
    
    manager.Shutdown();
    std::cout << "  PASSED: Max requests limit enforcement test\n";
    return true;
}

bool test_statistics_tracking() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 4 * 1024 * 1024;
    config.page_size_bytes = 256 * 1024;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    SetupMockResourceManager(manager);
    
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
    const StreamingStats& initial_stats = manager.GetStats();
    if (initial_stats.total_clusters_streamed != 0 || 
        initial_stats.current_resident_clusters != 0) {
        std::cout << "  FAILED: Initial statistics not zero\n";
        manager.Shutdown();
        return false;
    }
    
    manager.RequestCluster(1, 0, 100, camera_pos);
    manager.RequestCluster(1, 1, 90, camera_pos);
    manager.RequestCluster(1, 2, 80, camera_pos);
    if (!ProcessAndComplete(manager, device, 1)) return false;
    
    const StreamingStats& after_load = manager.GetStats();
    
    if (after_load.total_clusters_streamed != 3) {
        std::cout << "  FAILED: total_clusters_streamed should be 3 (got: " 
                  << after_load.total_clusters_streamed << ")\n";
        manager.Shutdown();
        return false;
    }
    
    if (after_load.current_resident_clusters != 3) {
        std::cout << "  FAILED: current_resident_clusters should be 3 (got: " 
                  << after_load.current_resident_clusters << ")\n";
        manager.Shutdown();
        return false;
    }
    
    if (after_load.pending_requests_count != 0) {
        std::cout << "  FAILED: pending_requests_count should be 0 after processing\n";
        manager.Shutdown();
        return false;
    }
    
    manager.Shutdown();
    std::cout << "  PASSED: Statistics tracking test\n";
    return true;
}

bool test_pool_usage_tracking() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 4 * 1024;
    config.page_size_bytes = 1 * 1024;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    SetupMockResourceManager(manager);
    
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
    manager.RequestCluster(1, 0, 100, camera_pos);
    manager.RequestCluster(1, 1, 90, camera_pos);
    if (!ProcessAndComplete(manager, device, 1)) return false;
    
    manager.UpdateLRU(1, camera_pos);
    
    const StreamingStats& stats = manager.GetStats();
    
    if (stats.page_pool_usage < 40 || stats.page_pool_usage > 60) {
        std::cout << "  FAILED: page_pool_usage should be ~50% (got: " 
                  << stats.page_pool_usage << "%)\n";
        manager.Shutdown();
        return false;
    }
    
    manager.Shutdown();
    std::cout << "  PASSED: Pool usage tracking test\n";
    return true;
}

bool test_buffer_handles_valid() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    
    rhi::ResourceHandle residency = manager.GetResidencyBuffer();
    rhi::ResourceHandle request = manager.GetRequestBuffer();
    rhi::ResourceHandle feedback = manager.GetFeedbackBuffer();
    
    if (residency == rhi::handles::INVALID_RESOURCE) {
        std::cout << "  FAILED: Residency buffer is invalid\n";
        manager.Shutdown();
        return false;
    }
    
    if (request == rhi::handles::INVALID_RESOURCE) {
        std::cout << "  FAILED: Request buffer is invalid\n";
        manager.Shutdown();
        return false;
    }
    
    if (feedback == rhi::handles::INVALID_RESOURCE) {
        std::cout << "  FAILED: Feedback buffer is invalid\n";
        manager.Shutdown();
        return false;
    }
    
    manager.Shutdown();
    std::cout << "  PASSED: Buffer handles valid test\n";
    return true;
}

bool test_large_cluster_index() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
    u32 large_index = 1000000;
    if (!manager.RequestCluster(1, large_index, 100, camera_pos)) {
        const StreamingStats& stats = manager.GetStats();
        if (stats.pending_requests_count != 1) {
            std::cout << "  FAILED: Large cluster index should be queued\n";
            manager.Shutdown();
            return false;
        }
    }
    
    manager.Shutdown();
    std::cout << "  PASSED: Large cluster index test\n";
    return true;
}

bool test_empty_pool_handling() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 1 * 1024;
    config.page_size_bytes = 1 * 1024;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    SetupMockResourceManager(manager);
    
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
    manager.RequestCluster(1, 0, 100, camera_pos);
    if (!ProcessAndComplete(manager, device, 1)) return false;
    
    if (!manager.IsClusterResident(1, 0)) {
        std::cout << "  FAILED: First cluster should be resident\n";
        manager.Shutdown();
        return false;
    }
    
    manager.RequestCluster(1, 1, 90, camera_pos);
    if (!ProcessAndComplete(manager, device, 2)) return false;
    
    const StreamingStats& stats = manager.GetStats();
    if (stats.eviction_count == 0) {
        std::cout << "  FAILED: Should evict when pool is full\n";
        manager.Shutdown();
        return false;
    }
    
    manager.Shutdown();
    std::cout << "  PASSED: Empty pool handling test\n";
    return true;
}

bool test_residency_bitmap_manipulation() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    SetupMockResourceManager(manager);
    
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
    manager.RequestCluster(1, 0, 100, camera_pos);
    if (!ProcessAndComplete(manager, device, 1)) return false;
    
    if (!manager.IsClusterResident(1, 0)) {
        std::cout << "  FAILED: Cluster should be resident after loading\n";
        manager.Shutdown();
        return false;
    }
    
    manager.Shutdown();
    std::cout << "  PASSED: Residency bitmap manipulation test\n";
    return true;
}

bool test_resource_manager_dependency() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: Initialization failed\n";
        return false;
    }
    
    primal::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    manager.RequestCluster(1, 0, 100, camera_pos);
    if (!ProcessAndComplete(manager, device, 1)) return false;
    
    if (manager.IsClusterResident(1, 0)) {
        std::cout << "  FAILED: Cluster should not load without resource manager\n";
        manager.Shutdown();
        return false;
    }
    
    std::cout << "  PASSED: Resource manager dependency test\n";
    manager.Shutdown();
    return true;
}

namespace {
using namespace primal::graphics::rhi;

class StreamingCommands : public RHICommandBuffer {
public:
    MockRHIDeviceForStreaming& mock;
    u32 copies{};
    bool hostBarrier{}, vertexBarrier{};

    explicit StreamingCommands(MockRHIDeviceForStreaming& device) : RHICommandBuffer(device, CommandQueueType::Graphics), mock(device) {}
    void BeginRenderPass(const RenderPassDesc& desc) override {}
    void BeginRenderPass(RenderPassHandle renderPass) override {}
    void EndRenderPass() override {}
    void SetViewport(const ViewportDesc& viewport) override {}
    void SetScissor(const Rect& scissor) override {}
    void BindGraphicsPipeline(PipelineHandle pipeline) override {}
    void BindVertexBuffers(uint32_t firstSlot, uint32_t slotCount, const ResourceHandle* buffers, const uint64_t* offsets) override {}
    void BindIndexBuffer(ResourceHandle buffer, DataFormat format, uint64_t offset) override {}
    void BindDescriptorSets(PipelineBindPoint bindPoint, PipelineLayoutHandle pipelineLayout, uint32_t firstSet, uint32_t setCount, const DescriptorSetHandle* descriptorSets, uint32_t dynamicOffsetCount, const uint32_t* dynamicOffsets) override {}
    void Draw(uint32_t vertexCount, uint32_t startVertex, uint32_t instanceCount, uint32_t startInstance) override {}
    void DrawIndexed(uint32_t indexCount, uint32_t startIndex, uint32_t baseVertex, uint32_t instanceCount, uint32_t startInstance) override {}
    void DrawIndirect(ResourceHandle buffer, uint64_t offset, uint32_t drawCount) override {}
    void BindComputePipeline(PipelineHandle pipeline) override {}
    void Dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) override {}
    void DispatchIndirect(ResourceHandle buffer, uint64_t offset) override {}
    void CopyBuffer(ResourceHandle src, ResourceHandle dst, u64 srcOffset, u64 dstOffset, u64 size) override {
        auto& from = mock.bufferStorage_.at(src);
        auto& to = mock.bufferStorage_.at(dst);
        if (hostBarrier && srcOffset + size <= from.size() && dstOffset + size <= to.size()) {
            std::memcpy(to.data() + dstOffset, from.data() + srcOffset, size);
            ++copies;
        }
    }
    void CopyBufferToTexture(ResourceHandle srcBuffer, ResourceHandle dstTexture, const BufferTextureCopyRegion* regions, uint32_t regionCount) override {}
    void CopyTextureToBuffer(ResourceHandle srcTexture, ResourceHandle dstBuffer, const BufferTextureCopyRegion* regions, uint32_t regionCount) override {}
    void BlitTexture(ResourceHandle src, ResourceHandle dst, const TextureBlitRegion* regions, uint32_t regionCount, FilterMode filter) override {}
    void GenerateMipmaps(ResourceHandle texture) override {}
    void InsertBarrier(const ResourceBarrier* barriers, uint32_t barrierCount) override {}
    void WriteTimestamp(QueryPoolHandle queryPool, uint32_t queryIndex) override {}
    void ResetQueryPool(QueryPoolHandle,uint32_t,uint32_t) override {}
    void PushConstants(PipelineLayoutHandle layout, ShaderStage stageFlags,
                               uint32_t offset, uint32_t size, const void* pValues) override {}
    void SetComputeBytes(uint32_t index, const void* data, uint32_t size) override {}
    void MemoryBarrier(PipelineStage src, PipelineStage dst, AccessFlag write, AccessFlag read) override {
        if (src == PipelineStage::Host && dst == PipelineStage::Transfer &&
            write == AccessFlag::HostWrite && read == AccessFlag::TransferRead) hostBarrier = true;
        if (copies && src == PipelineStage::Transfer && dst == PipelineStage::VertexShader &&
            write == AccessFlag::TransferWrite && read == AccessFlag::ShaderRead) vertexBarrier = true;
    }
    bool Initialize() override { return true; }
protected:
    bool resetImpl() override { return true; }
    bool beginImpl() override { return true; }
    bool endImpl() override { return true; }
    bool submitImpl(uint32_t waitFlags) override { return true; }
    bool waitForCompletionImpl() override { return true; }
};

bool ProcessAndComplete(NaniteStreamingManager& manager, MockRHIDeviceForStreaming& device, u64 frame) {
    StreamingCommands commands(device);
    if (!commands.Begin()) return false;
    if (!manager.ProcessRequests(frame, commands, 0)) return true;
    if (!commands.End() || !commands.Submit() || !manager.OnDrawSubmitted(frame, 0, frame) ||
        !commands.WaitForCompletion()) return false;
    manager.OnFenceCompleted(frame, frame);
    return true;
}

TestResult TestPressureProtection() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config{};
    config.page_pool_size_bytes = 1024;
    config.page_size_bytes = 256;
    config.enable_meshlet_page_draw = true;
    TEST_ASSERT(manager.Initialize(&device, config) && !manager.CanWithdrawPagePool(), "no completion");
    manager.OnFenceCompleted(1, 1);
    TEST_ASSERT(manager.CanWithdrawPagePool(), "cold pool at a completed boundary");
    StreamingCommands commands(device);
    RHIMeshlet header{};
    TEST_ASSERT(commands.Begin() && manager.RecordMeshletPage(commands, 5, 1, {&header, 1}, 2, 0).range &&
                !manager.CanWithdrawPagePool(), "protect recorded table");
    manager.RecordPageDraw(0);
    TEST_ASSERT(commands.End() && commands.Submit() && manager.OnDrawSubmitted(2, 0, 2) &&
                !manager.CanWithdrawPagePool() && commands.WaitForCompletion(), "protect in-flight use");
    manager.OnFenceCompleted(2, 2);
    TEST_ASSERT(manager.CanWithdrawPagePool(), "completed merged headers are reconstructible");
    SetupMockResourceManager(manager);
    manager.RequestCluster(5, 1, 1, {});
    TEST_ASSERT(!manager.CanWithdrawPagePool(), "queued asset request");
    TEST_ASSERT(ProcessAndComplete(manager, device, 3) && manager.IsClusterResident(5, 1) &&
                !manager.CanWithdrawPagePool(), "asset-local page remains protected");
    TEST_ASSERT(manager.Shutdown(), "shutdown after completed upload");
    return TestResult::Passed;
}

TestResult TestPressureRecovery() {
    struct PoolDevice : MockRHIDeviceForStreaming {
        RHIPlatform GetPlatform() const override { return RHIPlatform::Vulkan; }
    } device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config{};
    config.page_pool_size_bytes = 1024;
    config.page_size_bytes = 256;
    config.enable_meshlet_page_draw = true;
    TEST_ASSERT(manager.Initialize(&device, config), "eager pool");
    SetupMockResourceManager(manager);
    NanitePoolPressure pressure;
    u64 ticket = 0;
    const auto tick = [&](u64 budget = 8192) {
        ++ticket;
        manager.OnFenceCompleted(ticket, ticket);
        return pressure.Apply(manager, ticket, {3072, budget, config.page_pool_size_bytes, 0});
    };
    tick();
    TEST_ASSERT(tick(2048).returned == config.page_pool_size_bytes && !manager.IsPagePoolAllocated(),
                "budget shock withdraws the pool");
    manager.RequestCluster(5, 1, 1, {});
    TEST_ASSERT(ProcessAndComplete(manager, device, ticket) && !manager.IsPagePoolAllocated() &&
                manager.GetStats().pending_requests_count == 1, "suspended uploads stay queued");

    device.failAt = device.createCalls + 1;
    for (int i = 0; i < 299; ++i) tick();
    const auto failed = tick();
    TEST_ASSERT(failed.limit == 1 && !std::strcmp(failed.action, "restore_failed") &&
                device.createCalls == device.failAt, "failed allocation rolls back the grant");
    StreamingCommands commands(device);
    RHIMeshlet header{};
    TEST_ASSERT(commands.Begin() && !manager.RecordMeshletPage(commands, 5, 1, {&header, 1}, ticket, 0).range &&
                !manager.ProcessRequests(ticket, commands, 0) && commands.End(),
                "draw fallback and queued uploads stay suspended after failure");
    for (int i = 0; i < 299; ++i) tick();
    TEST_ASSERT(device.createCalls == device.failAt && !manager.IsPagePoolAllocated(),
                "no new allocation before a fresh low-water interval");
    TEST_ASSERT(tick().limit == 2 && manager.IsPagePoolAllocated() && manager.GetPagePoolGeneration() == 2,
                "restore after cooldown");
    TEST_ASSERT(ProcessAndComplete(manager, device, ticket + 1) && manager.IsClusterResident(5, 1),
                "queued asset survives suspension and retry");
    TEST_ASSERT(manager.Shutdown() && device.bufferStorage_.empty() && !device.doubleDestroy, "release once");
    return TestResult::Passed;
}

TestResult TestP1QueuedRequests() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config{};
    config.page_pool_size_bytes = 512;
    config.page_size_bytes = 256;
    config.max_requests_per_frame = 2;
    config.on_demand_page_pool = true;
    TEST_ASSERT(manager.Initialize(&device, config), "initialize on demand");
    SetupMockResourceManager(manager);
    StreamingCommands commands(device);
    manager.RequestCluster(7, 1, 10, {});
    manager.RequestCluster(7, 2, 20, {});
    manager.RequestCluster(7, 3, 30, {});
    manager.RequestCluster(7, 1, 40, {});
    manager.ProcessRequests(1);
    const auto& stats = manager.GetStats();
    TEST_ASSERT(!manager.ProcessRequests(1, commands, 1) && stats.pending_requests_count == 3 &&
                !manager.IsPagePoolAllocated(), "deduplicate and retain until recording");
    TEST_ASSERT(commands.Begin() && manager.ProcessRequests(2, commands, 1) && commands.copies == 2 &&
                !manager.IsClusterResident(7, 1) && !stats.current_resident_clusters &&
                !manager.ProcessRequests(2, commands, 1), "record once without claiming residency");
    manager.CancelDraw(1);
    TEST_ASSERT(commands.Reset() && commands.Begin() && stats.pending_requests_count == 3 &&
                device.bufferStorage_.size() == 6, "cancellation releases staging and preserves requests");
    device.failUpload = true;
    TEST_ASSERT(!manager.ProcessRequests(3, commands, 1) && stats.pending_requests_count == 3,
                "failed staging retains requests");
    device.failUpload = false;
    TEST_ASSERT(manager.ProcessRequests(4, commands, 1) && commands.End() && commands.Submit() &&
                manager.OnDrawSubmitted(4, 1, 8), "resubmit batch");
    TEST_ASSERT(manager.IsClusterResident(7, 1) && manager.IsClusterResident(7, 3) &&
                !manager.IsClusterResident(7, 2) && stats.pending_requests_count == 1 &&
                !stats.submitted_page_draws && device.bufferStorage_.size() == 8, "priority, cap and staging lifetime");
    manager.UpdateLRU(5, {});
    TEST_ASSERT(!stats.total_clusters_evicted && !manager.Shutdown() && commands.WaitForCompletion(),
                "unconfirmed pages cannot be reused");
    manager.OnFenceCompleted(8, 5);
    TEST_ASSERT(!manager.VerifyPagePayloadForDraw(7, 1, 8) && device.bufferStorage_.size() == 6 &&
                ProcessAndComplete(manager, device, 9) && manager.IsClusterResident(7, 2) &&
                !stats.pending_requests_count && stats.total_clusters_evicted == 1,
                "upload alone is not a draw, reuse slots only after completion");
    TEST_ASSERT(manager.Shutdown() && device.bufferStorage_.empty() && !device.doubleDestroy, "clean batch shutdown");
    return TestResult::Passed;
}

TestResult TestP1FailureAndRetry() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config{};
    config.page_pool_size_bytes = 512;
    config.page_size_bytes = 256;
    config.enable_meshlet_page_draw = true;
    for (u32 n = 1; n <= 6; ++n) {
        device.failAt = device.createCalls + n;
        TEST_ASSERT(!manager.Initialize(&device, config), "injected initialization failure");
        TEST_ASSERT(device.bufferStorage_.empty() && !device.doubleDestroy, "partial rollback");
    }
    TEST_ASSERT(manager.Initialize(&device, config) && manager.IsPagePoolAllocated(), "retry eager");
    TEST_ASSERT(manager.SetOnDemandPagePoolEnabled(true, 1) && !manager.IsPagePoolAllocated(), "switch idle to lazy");
    device.failAt = device.createCalls + 1;
    TEST_ASSERT(!manager.SetOnDemandPagePoolEnabled(false, 2) && manager.IsOnDemandPagePoolEnabled() &&
                !manager.WasOnDemandPagePoolRequested(), "failed fallback preserves effective policy");
    TEST_ASSERT(manager.SetOnDemandPagePoolEnabled(false, 3) && manager.IsPagePoolAllocated(), "retry old policy");
    TEST_ASSERT(manager.BeginSceneUnload(4, 1, 0) && manager.SetOnDemandPagePoolEnabled(false, 5) &&
                manager.IsPagePoolAllocated(), "reenable old policy at scene binding");
    TEST_ASSERT(manager.Shutdown() && device.bufferStorage_.empty(), "eager shutdown");
    config.on_demand_page_pool = true;
    TEST_ASSERT(manager.Initialize(&device, config) && !manager.IsPagePoolAllocated(), "retry lazy");
    StreamingCommands commands(device);
    TEST_ASSERT(commands.Begin(), "begin graphics recording");
    RHIMeshlet headers[9]{};
    headers[0].triangle_count = 10;
    TEST_ASSERT(manager.RecordMeshletPage(commands, 1, 1, headers, 0, 0).buffer == handles::INVALID_RESOURCE &&
                !manager.IsPagePoolAllocated(), "oversized payload should not allocate");
    std::span<const RHIMeshlet> source(headers, 1);
    device.failAt = device.createCalls + 1;
    TEST_ASSERT(manager.RecordMeshletPage(commands, 1, 1, source, 1, 0).buffer == handles::INVALID_RESOURCE &&
                !manager.IsPagePoolAllocated(), "pool failure must not publish");
    device.failUpload = true;
    TEST_ASSERT(manager.RecordMeshletPage(commands, 1, 1, source, 2, 0).buffer == handles::INVALID_RESOURCE &&
                !manager.IsClusterResident(1, 0), "staging failure must not publish");
    device.failUpload = false;
    auto page = manager.RecordMeshletPage(commands, 1, 1, source, 3, 0);
    TEST_ASSERT(page.buffer != handles::INVALID_RESOURCE && !manager.IsClusterResident(1, 0),
                "unsubmitted copy must not publish");
    TEST_ASSERT(!manager.BeginSceneUnload(3, 0, 0) && !manager.Shutdown(), "retain unsubmitted recording");
    manager.CancelDraw(0);
    TEST_ASSERT(!manager.IsClusterResident(1, 0), "cancellation must roll back page");
    page = manager.RecordMeshletPage(commands, 1, 1, source, 4, 0);
    TEST_ASSERT(page.buffer != handles::INVALID_RESOURCE && manager.OnDrawSubmitted(4, 0, 9), "retry page upload");
    manager.OnFenceCompleted(9, 5);
    TEST_ASSERT(!manager.VerifyMeshletTableForDraw(1, 9), "copy alone cannot prove a draw");
    TEST_ASSERT(manager.Shutdown() && device.bufferStorage_.empty() && !device.doubleDestroy, "drain retry");
    return TestResult::Passed;
}

TestResult TestContiguousMeshletTables() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config{};
    config.page_size_bytes = 256;
    config.page_pool_size_bytes = 5 * config.page_size_bytes;
    config.on_demand_page_pool = config.enable_meshlet_page_draw = true;
    TEST_ASSERT(manager.Initialize(&device, config), "initialize table test");
    SetupMockResourceManager(manager);
    manager.RequestCluster(9, 0, 10, {});
    TEST_ASSERT(ProcessAndComplete(manager, device, 1), "upload independent local cluster zero");
    ClusterPageInfo local{}, table{};
    TEST_ASSERT(manager.GetPageInfo(9, 0, local) && local.page_count == 1 && local.source_revision == 0 &&
                manager.IsClusterResident(9, 0) && !manager.GetMeshletTableInfo(9, table),
                "cluster zero is not a merged table");
    manager.RequestCluster(9, 1, 50, {});
    StreamingCommands commands(device);
    TEST_ASSERT(commands.Begin(), "begin merged table recording");
    RHIMeshlet headers[5]{};
    headers[4].triangle_count = 13;
    const auto first = manager.RecordMeshletPage(commands, 9, 7, headers, 2, 0);
    TEST_ASSERT(first.buffer != handles::INVALID_RESOURCE && first.offset == 512 && first.range == sizeof(headers) &&
                manager.GetMeshletTableInfo(9, table) && table.page_count == 2 && table.source_revision == 7 &&
                !manager.GetPageInfo(primal::id::invalid_id, 9, table) && commands.copies == 1 &&
                manager.GetStats().logical_page_alloc_count == 3, "one copy spans two consecutive pages");
    const auto& pool = device.bufferStorage_.at(first.buffer);
    TEST_ASSERT(!std::memcmp(pool.data() + first.offset, headers, sizeof(headers)), "tail header crosses page boundary");
    manager.RecordPageDraw(0);
    TEST_ASSERT(manager.OnDrawSubmitted(2, 0, 11), "submit first table draw");
    const auto repeat = manager.RecordMeshletPage(commands, 9, 7, headers, 3, 1);
    TEST_ASSERT(repeat.offset == first.offset && repeat.buffer == first.buffer && commands.copies == 1,
                "same packing reuses both pages");
    manager.RecordPageDraw(1);
    TEST_ASSERT(manager.OnDrawSubmitted(3, 1, 12), "repeat extends the span lifetime");
    const auto oldDigest = table.payload_checksum;
    headers[4].triangle_count = 15;
    const auto next = manager.RecordMeshletPage(commands, 9, 8, headers, 4, 2);
    TEST_ASSERT(next.buffer == first.buffer && next.offset == 0 && next.range == sizeof(headers) &&
                manager.GetMeshletTableInfo(9, table) && table.payload_checksum != oldDigest &&
                manager.GetStats().pending_requests_count == 1 && manager.IsClusterResident(9, 0) &&
                manager.GetStats().logical_page_alloc_count == 5 && commands.copies == 2,
                "a new packing retains in-flight pages and independent queue state");
    TEST_ASSERT(!std::memcmp(pool.data() + next.offset, headers, sizeof(headers)) &&
                std::memcmp(pool.data() + first.offset, headers, sizeof(headers)), "old span remains unchanged");
    manager.RecordPageDraw(2);
    TEST_ASSERT(manager.OnDrawSubmitted(4, 2, 13), "submit second table");
    manager.OnFenceCompleted(11, 5);
    TEST_ASSERT(!manager.VerifyMeshletTableForDraw(9, 11) && !manager.VerifyPagePayloadForDraw(9, 0, 11),
                "neither a stale draw nor cluster zero proves the new table");
    manager.OnFenceCompleted(12, 6);
    TEST_ASSERT(ProcessAndComplete(manager, device, 14) && manager.IsClusterResident(9, 1) &&
                manager.GetPageInfo(9, 0, table) && table.page_index == local.page_index &&
                manager.VerifyMeshletTableForDraw(9, 14) && !manager.VerifyPagePayloadForDraw(9, 0, 14),
                "cluster uploads can reuse a retired span without certifying an unrelated draw");
    TEST_ASSERT(manager.Shutdown() && device.bufferStorage_.empty() && !device.doubleDestroy, "drain shared pool");
    return TestResult::Passed;
}

TestResult TestMeshletSpanBoundaries() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config{};
    config.page_size_bytes = 256;
    config.page_pool_size_bytes = 2 * config.page_size_bytes + 64;
    config.on_demand_page_pool = config.enable_meshlet_page_draw = true;
    TEST_ASSERT(manager.Initialize(&device, config), "initialize two full pages and an unusable tail");
    StreamingCommands commands(device);
    TEST_ASSERT(commands.Begin(), "begin boundary recording");
    RHIMeshlet headers[9]{};
    const auto record = [&](u32 count, u64 revision) {
        return manager.RecordMeshletPage(commands, 5, revision, {headers, count}, 1, 0);
    };
    TEST_ASSERT(record(9, 1).buffer == handles::INVALID_RESOURCE && !manager.IsPagePoolAllocated(),
                "partial trailing bytes do not form a page");
    device.failUpload = true;
    TEST_ASSERT(record(8, 1).buffer == handles::INVALID_RESOURCE && !commands.copies,
                "failed upload releases every reserved page");
    device.failUpload = false;
    const auto exact = record(8, 1);
    TEST_ASSERT(exact.buffer != handles::INVALID_RESOURCE && exact.offset == 0 && exact.range == 512,
                "exact fit after failure");
    manager.CancelDraw(0);
    const auto retry = record(5, 1);
    TEST_ASSERT(retry.buffer == exact.buffer && retry.range == 320 && commands.copies == 2,
                "cancel releases the full span and binds only payload bytes on retry");
    manager.RecordPageDraw(0);
    TEST_ASSERT(manager.OnDrawSubmitted(1, 0, 5), "submit both pages");
    TEST_ASSERT(record(5, 2).buffer == handles::INVALID_RESOURCE && commands.copies == 2,
                "insufficient space falls back without overwriting an in-flight revision");
    manager.OnFenceCompleted(4, 2);
    TEST_ASSERT(record(5, 2).buffer == handles::INVALID_RESOURCE, "stale completion cannot free part of a span");
    manager.OnFenceCompleted(5, 3);
    TEST_ASSERT(record(5, 2).buffer == exact.buffer && commands.copies == 3,
                "the matching ticket releases both pages");
    manager.CancelDraw(0);
    TEST_ASSERT(manager.Shutdown() && device.bufferStorage_.empty() && !device.doubleDestroy, "no leaked spans");

    // Mirror the hardware smoke's small pages. Two free pages at offsets
    // 192 and 448 cannot satisfy even one aligned merged-table binding.
    config.page_size_bytes = sizeof(RHIMeshlet);
    config.page_pool_size_bytes = 512;
    TEST_ASSERT(manager.Initialize(&device, config), "initialize small pages");
    const auto upper = record(3, 1);
    TEST_ASSERT(upper.offset == 256 && upper.range == 192 && manager.OnDrawSubmitted(5, 0, 6),
                "reserve a nonzero aligned start");
    const auto lower = manager.RecordMeshletPage(commands, 6, 1, {headers, 3}, 6, 1);
    TEST_ASSERT(lower.offset == 0 && lower.range == 192 && manager.OnDrawSubmitted(6, 1, 7),
                "reserve a disjoint aligned run in a fragmented free list");
    TEST_ASSERT(manager.RecordMeshletPage(commands, 7, 1, {headers, 1}, 7, 2).buffer == handles::INVALID_RESOURCE,
                "never publish an unaligned storage descriptor");
    manager.OnFenceCompleted(7, 8);
    TEST_ASSERT(manager.Shutdown() && device.bufferStorage_.empty() && !device.doubleDestroy, "small page shutdown");
    return TestResult::Passed;
}

TestResult TestLargeMeshletTableReuse() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config{};
    config.page_pool_size_bytes = 2 * config.page_size_bytes;
    config.on_demand_page_pool = config.enable_meshlet_page_draw = true;
    TEST_ASSERT(manager.Initialize(&device, config), "initialize at production page size");
    StreamingCommands commands(device);
    TEST_ASSERT(commands.Begin(), "begin large table recording");
    primal::utl::vector<RHIMeshlet> headers;
    headers.resize(config.page_size_bytes / sizeof(RHIMeshlet) + 1);
    headers.back().triangle_count = 16;
    const std::span<const RHIMeshlet> source(headers.data(), headers.size());
    for (u64 frame = 1; frame <= 20; ++frame) {
        manager.UpdateLRU(frame, {});
        const auto table = manager.RecordMeshletPage(commands, 23, 1, source, frame, 0);
        TEST_ASSERT(table.buffer != handles::INVALID_RESOURCE && table.range == config.page_size_bytes + sizeof(RHIMeshlet) &&
                    !table.offset && commands.copies == 1 && manager.GetStats().logical_page_alloc_count == 2,
                    "a hot table remains cached above the LRU water mark");
        manager.RecordPageDraw(0);
        TEST_ASSERT(manager.OnDrawSubmitted(frame, 0, frame), "submit reused table");
        manager.OnFenceCompleted(frame, frame);
    }
    TEST_ASSERT(!manager.GetStats().page_fallback_count && manager.GetStats().submitted_page_draws == 20 &&
                manager.Shutdown() && !device.doubleDestroy && device.bufferStorage_.empty(), "large table lifetime");
    return TestResult::Passed;
}

TestResult TestInFlightSceneRebind() {
    for (const bool lazy : {false, true}) {
        MockRHIDeviceForStreaming device;
        RHIResourceLedger ledger;
        NaniteStreamingManager manager;
        manager.SetResourceLedger(&ledger);
        NaniteStreamingConfig config{};
        config.page_pool_size_bytes = config.page_size_bytes = 256;
        config.enable_meshlet_page_draw = true;
        config.on_demand_page_pool = lazy;
        TEST_ASSERT(manager.Initialize(&device, config), "initialize first scene");
        StreamingCommands first(device), second(device);
        RHIMeshlet headers[1]{};
        headers[0].triangle_count = 3;
        TEST_ASSERT(first.Begin(), "begin old scene");
        const auto old = manager.RecordMeshletPage(first, 17, 1, headers, 1, 0);
        TEST_ASSERT(old.buffer != handles::INVALID_RESOURCE && !manager.BeginSceneUnload(1, 0, 0),
                    "unsubmitted recording still blocks scene change");
        manager.RecordPageDraw(0);
        TEST_ASSERT(first.End() && first.Submit() && manager.OnDrawSubmitted(1, 0, 41), "submit old scene");
        const auto& owner = ledger.GetOwnerStats(ResourceOwner::Nanite);
        TEST_ASSERT(manager.BeginSceneUnload(2, 0, 0) && owner.retiringHandles == 1 && !owner.liveHandles,
                    "detach old pool while graphics work is pending");
        TEST_ASSERT(!manager.SetOnDemandPagePoolEnabled(!lazy, 2) && manager.IsOnDemandPagePoolEnabled() == lazy,
                    "an actual policy change still requires completion");
        if (!lazy) {
            device.failAt = device.createCalls + 1;
            TEST_ASSERT(!manager.SetOnDemandPagePoolEnabled(false, 2) && !manager.IsPagePoolAllocated() &&
                        owner.createFailureCount == 1 && device.bufferStorage_.count(old.buffer),
                        "failed eager rebind leaves the old generation protected");
        }
        TEST_ASSERT(manager.SetOnDemandPagePoolEnabled(lazy, 2) && manager.IsPagePoolAllocated() == !lazy &&
                    owner.liveHandles == (lazy ? 0u : 1u) && owner.retiringHandles == 1,
                    "rebind same policy before the previous scene completes");
        TEST_ASSERT(second.Begin(), "begin next scene");
        headers[0].triangle_count = 7;
        const auto next = manager.RecordMeshletPage(second, 17, 2, headers, 2, 1);
        TEST_ASSERT(next.buffer != handles::INVALID_RESOURCE && next.buffer != old.buffer &&
                    manager.GetPagePoolGeneration() == 2 && owner.peakInFlightBytes == 512,
                    "new scene owns a distinct pool");
        manager.RecordPageDraw(1);
        TEST_ASSERT(second.End() && second.Submit() && manager.OnDrawSubmitted(2, 1, 43), "submit next scene");
        manager.OnFenceCompleted(40, 3);
        TEST_ASSERT(device.bufferStorage_.count(old.buffer) && device.bufferStorage_.count(next.buffer) &&
                    first.WaitForCompletion(), "an earlier completion does not retire the old pool");
        manager.OnFenceCompleted(41, 4);
        TEST_ASSERT(!owner.retiringHandles && !device.bufferStorage_.count(old.buffer) &&
                    device.bufferStorage_.count(next.buffer) && !manager.Shutdown() && second.WaitForCompletion(),
                    "old ticket only retires the old generation");
        manager.OnFenceCompleted(43, 5);
        TEST_ASSERT(manager.Shutdown() && device.bufferStorage_.empty() && !device.doubleDestroy &&
                    !owner.liveHandles && !owner.retiringHandles, "both generations drained");
    }
    return TestResult::Passed;
}

TestResult TestP1PageLifetime() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    RHIResourceLedger ledger;
    manager.SetResourceLedger(&ledger);
    NaniteStreamingConfig config{};
    config.page_pool_size_bytes = config.page_size_bytes = 256;
    config.on_demand_page_pool = config.enable_meshlet_page_draw = true;
    TEST_ASSERT(manager.Initialize(&device, config), "initialize");
    StreamingCommands commands(device);
    TEST_ASSERT(commands.Begin(), "begin graphics recording");
    RHIMeshlet headers[2]{};
    headers[1].triangle_count = 49;
    const auto first = manager.RecordMeshletPage(commands, 19, 1, headers, 1, 1);
    TEST_ASSERT(first.buffer != handles::INVALID_RESOURCE && first.range == sizeof(headers) &&
                !std::memcmp(device.bufferStorage_.at(first.buffer).data() + first.offset, headers, sizeof(headers)) &&
                commands.hostBarrier && commands.vertexBarrier, "copy and visibility barriers");
    manager.RecordPageDraw(1);
    TEST_ASSERT(!manager.OnDrawSubmitted(1, 0, 10) && manager.OnDrawSubmitted(1, 1, 10), "match submitting slot");
    TEST_ASSERT(!manager.VerifyMeshletTableForDraw(19, 10), "unconfirmed completion");
    TEST_ASSERT(!manager.SetOnDemandPagePoolEnabled(false, 1) && manager.IsOnDemandPagePoolEnabled(),
                "cannot switch while submitted work is unconfirmed");
    manager.UpdateLRU(2, {});
    const auto same = manager.RecordMeshletPage(commands, 19, 1, headers, 2, 2);
    TEST_ASSERT(first.buffer == same.buffer && same.offset == first.offset && commands.copies == 1, "reuse protected page");
    manager.RecordPageDraw(2);
    TEST_ASSERT(!manager.OnDrawSubmitted(2, 2, 10) && manager.OnDrawSubmitted(2, 2, 20), "monotonic submission");
    TEST_ASSERT(manager.BeginSceneUnload(3, 0, 1), "first unload");
    headers[1].triangle_count = 75;
    const auto second = manager.RecordMeshletPage(commands, 19, 2, headers, 3, 0);
    TEST_ASSERT(second.buffer != handles::INVALID_RESOURCE && first.buffer != second.buffer &&
                manager.GetPagePoolGeneration() == 2 && commands.copies == 2, "new generation with all slots available");
    manager.RecordPageDraw(0);
    TEST_ASSERT(manager.OnDrawSubmitted(3, 0, 30) && manager.BeginSceneUnload(4, 1, 30), "second unload");
    const auto& owner = ledger.GetOwnerStats(ResourceOwner::Nanite);
    TEST_ASSERT(owner.retiringHandles == 2 && owner.liveHandles == 0 && owner.peakInFlightBytes == 512,
                "both generations retained");
    manager.OnFenceCompleted(10, 5);
    TEST_ASSERT(!manager.Shutdown() && device.bufferStorage_.count(first.buffer), "last use protects first generation");
    manager.OnFenceCompleted(20, 6);
    TEST_ASSERT(!device.bufferStorage_.count(first.buffer) && device.bufferStorage_.count(second.buffer) &&
                owner.retiringHandles == 1, "retire exactly one old generation");
    manager.OnFenceCompleted(30, 7);
    TEST_ASSERT(!owner.retiringHandles && !ledger.GetGlobalStats().physicalFreeBytes,
                "drained handles are not proof of a heap release");
    TEST_ASSERT(manager.Shutdown() && !device.doubleDestroy && device.bufferStorage_.empty(), "clean shutdown");
    return TestResult::Passed;
}
} // namespace

// Mixed scenes can contain a pending import with one placeholder cluster.
// No draw may alias the next asset or a meshlet past the end of the upload.
static bool TestMergedGeometryRanges() {
    const u8 triangles[] = {0, 1, 2, 0xff, 0, 1, 3, 0xff};
    if (!ValidLocalTriangleIndices(triangles, sizeof(triangles), 0, 1, 3) ||
         ValidLocalTriangleIndices(triangles, sizeof(triangles), 4, 1, 3) ||
         ValidLocalTriangleIndices(triangles, sizeof(triangles), 0, 1, 2) ||
         ValidLocalTriangleIndices(triangles, sizeof(triangles), 0xffffffffu, 1, 3) ||
         ValidLocalTriangleIndices(triangles, 2, 0, 1, 3)) return false;
    struct Instance { u32 geometry_id, cluster_map_base, cluster_count, material_id; };
    primal::utl::vector<Instance> scene;
    primal::utl::vector<ClusterMapEntry> map;
    primal::utl::vector<u32> meshlets;
    u32 pendingCount = 0;
    u32 reads = 0;
    auto append = [&](u32 geometry) {
        ++reads;
        return geometry == 1u ? 1u : pendingCount;
    };
    auto build = [&](u32 count) {
        reads = 0;
        return BuildMergedClusterMap(scene, count, append, map, meshlets);
    };

    for (u32 first : {1u, 2u}) {
        scene.clear();
        scene.push_back(Instance{first, 0, 1, 7});
        scene.push_back(Instance{3u - first, 1, 1, primal::id::invalid_id});
        pendingCount = 0;
        if (build(2)) return false;
        pendingCount = 1;
        if (!build(2) || reads != 2 || map.size() != 2 || meshlets.size() != 2 ||
            meshlets[0] != 0 || meshlets[1] != 1 || map[0].materialID != 7 ||
            map[1].materialID != 0 || map[1].instanceIndex != 1) return false;
    }
    // The first asset has one meshlet. Its second cluster must not alias
    // the neighbor, even if a global bounds check would accept that index.
    scene[0].cluster_count = 2;
    scene[1].cluster_map_base = 2;
    if (build(3)) return false;
    pendingCount = 2;
    scene.push_back(Instance{2, 3, 2, 9});
    if (!build(5) || reads != 2 || meshlets[2] != 2 || meshlets[3] != 0 ||
        meshlets[4] != 1 || map[4].instanceIndex != 2 || map[4].materialID != 9) return false;
    scene[2].cluster_count = 1;
    if (build(4)) return false;
    scene[2].cluster_count = 2;
    scene[2].cluster_map_base = 0xffffffffu;
    if (build(5)) return false;
    scene[2].cluster_map_base = 3;
    if (build(4) || build(6)) return false;
    scene.clear();
    scene.push_back(Instance{1, 0, 0, 0});
    return build(0) && reads == 0 && map.empty() && meshlets.empty();
}

// Non-pageable prefixes are not free intervals. Indices use words,
// triangles use bytes and the original skinned vertex span stays pinned.
static TestResult TestMixedDagPlacement() {
    DagResidentLayout next;
    next.pinned = {7, 12, 11};
    next.capacity = {23, 32, 21};
    next.live = {21, 28, 20};
    next.meshes = {{{11, 16, 15}, {10, 12, 5}}, {{}, {4, 4, 4}}};
    TEST_ASSERT(PlaceDagPatches(next, {{1, {}}}, {0, 1}), "fit a new owner in the free interval");
    const auto& offset = next.meshes[1].offset;
    TEST_ASSERT(offset.index == 7 && offset.triangle >= 12 && offset.vertex == 11,
                "never relocate an incoming range into a pinned span");
    next.meshes[1].count.index = 5;
    ++next.live.index;
    TEST_ASSERT(!PlaceDagPatches(next, {{1, {}}}, {0, 1}), "fragmented ranges need compaction");
    next.meshes[0].offset.index = 6;
    TEST_ASSERT(!PlaceDagPatches(next, {{1, {}}}, {0, 1}), "reject retained range in pinned prefix");
    return TestResult::Passed;
}

int main() {
    TestSuite suite("NaniteStreamingManager");
    suite.AddTestCase(TestCase("MixedDagPlacement", TestMixedDagPlacement));
    suite.AddTestCase(TestCase("MergedGeometryRanges", []() -> TestResult {
        return TestMergedGeometryRanges() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("PressureProtection", TestPressureProtection));
    suite.AddTestCase(TestCase("PressureRecovery", TestPressureRecovery));
    suite.AddTestCase(TestCase("P1QueuedRequests", TestP1QueuedRequests));
    suite.AddTestCase(TestCase("P1FailureAndRetry", TestP1FailureAndRetry));
    suite.AddTestCase(TestCase("P1InFlightSceneRebind", TestInFlightSceneRebind));
    suite.AddTestCase(TestCase("P1ContiguousMeshletTables", TestContiguousMeshletTables));
    suite.AddTestCase(TestCase("P1MeshletSpanBoundaries", TestMeshletSpanBoundaries));
    suite.AddTestCase(TestCase("P1LargeMeshletTableReuse", TestLargeMeshletTableReuse));
    suite.AddTestCase(TestCase("P1PageLifetime", TestP1PageLifetime));
    
    suite.AddTestCase(TestCase("Initialization", []() -> TestResult {
        return test_streaming_manager_initialization() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("ConfigurablePoolSize", []() -> TestResult {
        return test_configurable_pool_size() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("LRUEvictionCorrectness", []() -> TestResult {
        return test_lru_eviction_correctness() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("ClusterResidencyBitmap", []() -> TestResult {
        return test_cluster_residency_bitmap() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("MaxRequestsPerFrameLimit", []() -> TestResult {
        return test_max_requests_per_frame_limit() ? TestResult::Passed : TestResult::Failed;
    }));
    
    suite.AddTestCase(TestCase("NullDeviceInitialization", []() -> TestResult {
        return test_null_device_initialization() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("ZeroPoolSizeInitialization", []() -> TestResult {
        return test_zero_pool_size_initialization() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("ZeroPageSizeInitialization", []() -> TestResult {
        return test_zero_page_size_initialization() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("DoubleInitialization", []() -> TestResult {
        return test_double_initialization() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("DoubleShutdown", []() -> TestResult {
        return test_double_shutdown() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("UseAfterShutdown", []() -> TestResult {
        return test_use_after_shutdown() ? TestResult::Passed : TestResult::Failed;
    }));
    
    suite.AddTestCase(TestCase("EvictionAtThreshold", []() -> TestResult {
        return test_eviction_at_threshold() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("LRUOrderingCorrectness", []() -> TestResult {
        return test_lru_ordering_correctness() ? TestResult::Passed : TestResult::Failed;
    }));
    
    suite.AddTestCase(TestCase("MaxRequestsLimitEnforcement", []() -> TestResult {
        return test_max_requests_limit_enforcement() ? TestResult::Passed : TestResult::Failed;
    }));
    
    suite.AddTestCase(TestCase("StatisticsTracking", []() -> TestResult {
        return test_statistics_tracking() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("PoolUsageTracking", []() -> TestResult {
        return test_pool_usage_tracking() ? TestResult::Passed : TestResult::Failed;
    }));
    
    suite.AddTestCase(TestCase("BufferHandlesValid", []() -> TestResult {
        return test_buffer_handles_valid() ? TestResult::Passed : TestResult::Failed;
    }));
    
    suite.AddTestCase(TestCase("LargeClusterIndex", []() -> TestResult {
        return test_large_cluster_index() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("EmptyPoolHandling", []() -> TestResult {
        return test_empty_pool_handling() ? TestResult::Passed : TestResult::Failed;
    }));
    
    suite.AddTestCase(TestCase("ResidencyBitmapManipulation", []() -> TestResult {
        return test_residency_bitmap_manipulation() ? TestResult::Passed : TestResult::Failed;
    }));
    
    suite.AddTestCase(TestCase("ResourceManagerIntegration", []() -> TestResult {
        return test_resource_manager_dependency() ? TestResult::Passed : TestResult::Failed;
    }));
    
    Engine::Test::TestStats stats = suite.RunAllTests();
    std::cout << "\n=== Test Summary ===\n";
    std::cout << "Total: " << stats.totalTests << "\n";
    std::cout << "Passed: " << stats.passedTests << "\n";
    std::cout << "Failed: " << stats.failedTests << "\n";
    std::cout << "Skipped: " << stats.skippedTests << "\n";
    return stats.failedTests > 0 ? 1 : 0;
}

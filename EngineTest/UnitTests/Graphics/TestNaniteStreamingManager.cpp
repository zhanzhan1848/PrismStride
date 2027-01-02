#include "../TestFramework.h"
#include "Engine/Common/PrimitiveTypes.h"
#include "Engine/Common/Id.h"
#include "Engine/Graphics/Nanite/NaniteStreamingManager.h"
#include "Engine/Graphics/Nanite/NanitePoolPressure.h"
#include "MockStreamingDevice.h"
#include "Engine/Graphics/Nanite/GeometryUpload.h"
#include "Engine/Graphics/Nanite/ClusterDagStreaming.h"
#include <iostream>
#include <cstring>
#include <cstdio>
#include <cmath>

using namespace Engine::Test;
using namespace prism::graphics::nanite;
using namespace prism::graphics;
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
        manager.SetClusterSource([](void*, prism::id::id_type, u32 index, rhi::RHIMeshlet& header) {
            header.triangle_count = index + 1;
            header.vertex_count = 3;
            return true;
        }, nullptr);
    }

    bool ProcessAndComplete(NaniteStreamingManager& manager, MockRHIDeviceForStreaming& device, u64 frame);
}

bool test_dag_group_pin_and_budget_eviction() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    config.page_size_bytes = 128 * 1024;
    config.enable_dag_streaming = true;
    config.dag_payload_budget_bytes = 200;
    config.eviction_threshold = 0.8f;
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: DAG streaming manager init\n";
        return false;
    }
    const prism::id::id_type geom = 7;
    if (!manager.RegisterDagGroup(0, geom, 0, 0, 100, false) ||
        !manager.RegisterDagGroup(1, geom, 1, 1, 80, false) ||
        !manager.RegisterDagGroup(2, geom, 2, 2, 60, true)) {
        std::cout << "  FAILED: RegisterDagGroup\n";
        return false;
    }
    if (!manager.IsDagGroupResident(2) || manager.IsDagGroupResident(0) || manager.IsDagGroupResident(1)) {
        std::cout << "  FAILED: only the pinned coarse group should start resident\n";
        return false;
    }
    manager.ProcessDagResidency(1);
    if (manager.DagResidentPayloadBytes() != 60) {
        std::cout << "  FAILED: pinned payload should stay at 60 bytes before requests\n";
        return false;
    }
    manager.RequestDagGroup(0, 10);
    manager.RequestDagGroup(1, 5);
    manager.ProcessDagResidency(2);
    if (!manager.IsDagGroupResident(2)) {
        std::cout << "  FAILED: pinned coarse group was evicted\n";
        return false;
    }
    if (manager.DagResidentPayloadBytes() > config.dag_payload_budget_bytes) {
        std::cout << "  FAILED: resident DAG payload exceeded budget\n";
        return false;
    }
    if (manager.IsDagGroupResident(1) || !manager.IsDagGroupResident(0)) {
        std::cout << "  FAILED: lower priority displaced the winning group\n";
        return false;
    }
    u32 bits[3]{};
    manager.CopyDagResidencyBits(bits, 3);
    if (bits[2] != 1u) {
        std::cout << "  FAILED: residency bits lost the pinned group\n";
        return false;
    }
    manager.Shutdown();
    std::cout << "  PASSED: DAG group pin and budget eviction\n";
    return true;
}

bool test_dag_group_waterline_keeps_requested() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    config.page_size_bytes = 128 * 1024;
    config.enable_dag_streaming = true;
    config.dag_payload_budget_bytes = 200;
    config.eviction_threshold = 0.8f;
    if (!manager.Initialize(&device, config)) {
        std::cout << "  FAILED: DAG waterline manager init\n";
        return false;
    }
    const prism::id::id_type geom = 11;
    if (!manager.RegisterDagGroup(0, geom, 0, 4, 40, true) ||
        !manager.RegisterDagGroup(1, geom, 1, 0, 40, false) ||
        !manager.RegisterDagGroup(2, geom, 2, 1, 40, false) ||
        !manager.RegisterDagGroup(3, geom, 3, 2, 40, false) ||
        !manager.RegisterDagGroup(4, geom, 4, 3, 40, false) ||
        !manager.RegisterDagGroup(5, geom, 5, 0, 40, false)) {
        std::cout << "  FAILED: waterline RegisterDagGroup\n";
        return false;
    }
    manager.RequestDagGroup(1, 4);
    manager.RequestDagGroup(2, 3);
    manager.RequestDagGroup(3, 2);
    manager.RequestDagGroup(4, 1);
    manager.ProcessDagResidency(1);
    if (!manager.IsDagGroupResident(0) || !manager.IsDagGroupResident(1) ||
        !manager.IsDagGroupResident(2) || !manager.IsDagGroupResident(3) ||
        !manager.IsDagGroupResident(4) || manager.DagResidentPayloadBytes() != 200) {
        std::cout << "  FAILED: requested groups that fit the hard budget were waterline-evicted\n";
        return false;
    }
    manager.Shutdown();
    std::cout << "  PASSED: DAG waterline keeps requested groups\n";
    return true;
}

bool test_dag_dependency_closure_and_revisit() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.on_demand_page_pool = true;
    config.enable_dag_streaming = true;
    config.dag_payload_budget_bytes = 160;
    config.eviction_threshold = 0.5f;
    if (!manager.Initialize(&device, config)) return false;
    // Group 0 spans two coarser groups. Group 4 competes for the same bytes.
    if (!manager.RegisterDagGroup(3, 7, 3, 2, 40, true) ||
        !manager.RegisterDagGroup(2, 7, 2, 1, 40, false) ||
        !manager.RegisterDagGroup(1, 7, 1, 1, 40, false) ||
        !manager.RegisterDagGroup(0, 7, 0, 0, 40, false) ||
        !manager.RegisterDagGroup(4, 7, 4, 0, 120, false) ||
        !manager.RegisterDagDependency(0, 2) || !manager.RegisterDagDependency(0, 1) ||
        !manager.RegisterDagDependency(0, 1) || !manager.RegisterDagDependency(1, 3) ||
        !manager.RegisterDagDependency(2, 3) || !manager.RegisterDagDependency(4, 3) ||
        manager.RegisterDagDependency(2, 0) || manager.RegisterDagDependency(1, 2) ||
        manager.RegisterDagDependency(0, 5)) return false;
    const auto matches = [&](u32 mask) {
        u32 bits[5]{};
        if (manager.CopyDagResidencyBits(bits, 5) != 5) return false;
        for (u32 i = 0; i < 5; ++i) if (bits[i] != ((mask >> i) & 1u)) return false;
        return manager.DagResidentPayloadBytes() <= 160;
    };
    manager.RequestDagGroup(4, 9);
    manager.RequestDagGroup(0, 10);
    if (!manager.ProcessDagResidency(1) || !matches(0b01111)) return false;

    // Reverse request order and repeat the same view. No re-upload.
    const u64 generation = manager.DagResidencyGeneration();
    if (!manager.RequestDagGroup(0, 10)) return false;
    manager.RequestDagGroup(4, 9);
    if (manager.ProcessDagResidency(2) || generation != manager.DagResidencyGeneration()) return false;

    // Rejected demand from the old view expires. Idle cache drops to the
    // waterline, retaining the root and only the lower-ID parent on a tie.
    if (!manager.ProcessDagResidency(3) || !matches(0b01010)) return false;
    for (u64 frame = 4; frame < 1004; ++frame) {
        const bool revisit = (frame & 1u) != 0;
        manager.RequestDagGroup(0, revisit ? 100 : 1);
        manager.RequestDagGroup(4, revisit ? 1 : 100);
        if (!manager.ProcessDagResidency(frame) || !matches(revisit ? 0b01111 : 0b11000))
            return false;
    }
    manager.ClearDagGroups();
    if (!manager.RegisterDagGroup(0, 9, 0, 1, 180, true) ||
        !manager.RegisterDagGroup(1, 9, 1, 0, 20, false) ||
        !manager.RegisterDagDependency(1, 0)) return false;
    manager.RequestDagGroup(1, UINT32_MAX);
    manager.ProcessDagResidency(1004);
    return manager.IsDagGroupResident(0) && !manager.IsDagGroupResident(1) &&
           manager.DagResidentPayloadBytes() == 180 && manager.Shutdown();
}

bool test_dag_group_full_fit_promotes_all() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config;
    config.page_pool_size_bytes = 64 * 1024 * 1024;
    config.page_size_bytes = 128 * 1024;
    config.enable_dag_streaming = true;
    config.dag_payload_budget_bytes = 1024;
    if (!manager.Initialize(&device, config)) return false;
    if (!manager.RegisterDagGroup(0, 3, 0, 0, 100, false) ||
        !manager.RegisterDagGroup(1, 3, 1, 1, 50, true)) {
        return false;
    }
    manager.ProcessDagResidency(1);
    if (!manager.IsDagGroupResident(0) || !manager.IsDagGroupResident(1) ||
        manager.DagResidentGroupCount() != 2) {
        std::cout << "  FAILED: DAG smaller than budget should become fully resident\n";
        return false;
    }
    manager.Shutdown();
    std::cout << "  PASSED: DAG full-fit promotion\n";
    return true;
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
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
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
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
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
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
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
    
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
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
    
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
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
    
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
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
    
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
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
    
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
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
    
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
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
    
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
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
    
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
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
    
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
    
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
    
    prism::math::v3 camera_pos{0.0f, 0.0f, 0.0f};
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
using namespace prism::graphics::rhi;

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

TestResult TestDagMeshletPoolPolicy() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager manager;
    NaniteStreamingConfig config{};
    config.page_pool_size_bytes = 1024;
    config.page_size_bytes = 256;
    config.enable_dag_streaming = true;
    TEST_ASSERT(manager.Initialize(&device, config) && !manager.IsPagePoolAllocated() &&
                manager.SetOnDemandPagePoolEnabled(false, 1) && !manager.IsPagePoolAllocated(),
                "CDAG alone needs no meshlet pool even on scene rebind");
    SetupMockResourceManager(manager);
    manager.RequestCluster(7, 0, 1, {});
    TEST_ASSERT(!manager.IsPagePoolAllocated() && ProcessAndComplete(manager, device, 2) &&
                manager.IsPagePoolAllocated() && manager.IsClusterResident(7, 0),
                "a mixed scene allocates on its first legacy upload");
    TEST_ASSERT(manager.BeginSceneUnload(3, 0, 2) && manager.SetOnDemandPagePoolEnabled(false, 4) &&
                !manager.IsPagePoolAllocated() && manager.Shutdown(), "return to CDAG-only use");

    config.enable_meshlet_page_draw = true;
    TEST_ASSERT(manager.Initialize(&device, config) && manager.IsPagePoolAllocated(),
                "explicit meshlet page draws retain the eager pool");
    TEST_ASSERT(manager.SetOnDemandPagePoolEnabled(true, 5) && !manager.IsPagePoolAllocated() &&
                manager.SetOnDemandPagePoolEnabled(false, 6) && manager.IsPagePoolAllocated(),
                "meshlet page draws still obey explicit on-demand policy changes");
    TEST_ASSERT(manager.Shutdown() && device.bufferStorage_.empty() && !device.doubleDestroy,
                "release all generations exactly once");
    return TestResult::Passed;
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
                !manager.GetPageInfo(prism::id::invalid_id, 9, table) && commands.copies == 1 &&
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
    prism::utl::vector<RHIMeshlet> headers;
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
    prism::utl::vector<Instance> scene;
    prism::utl::vector<ClusterMapEntry> map;
    prism::utl::vector<u32> meshlets;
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
        scene.push_back(Instance{3u - first, 1, 1, prism::id::invalid_id});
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

static bool TestDagCompactCut() {
    DagGeometryStream stream;
    stream.pages.resize(2);
    stream.owner = {0, 1, UINT32_MAX}; // pinned, optional, non-DAG
    stream.roots = {0};
    prism::utl::vector<rhi::RHIMeshlet> headers;
    for (u32 i = 0; i < 3; ++i) {
        rhi::RHIMeshlet h{};
        h.vertex_offset = 3 * i;
        h.triangle_offset = 4 * i;
        h.vertex_count = 3;
        h.triangle_count = 1;
        headers.push_back(h);
        for (u8 t : {0, 1, 2, 255}) stream.eagerTriangles.push_back(t);
    }
    for (u32 index : {5, 1, 3, 1, 2, 4, 0, 3, 5}) stream.eagerIndices.push_back(index);
    for (u32 i = 0; i < 6; ++i) {
        stream.positions.push_back(DagPosition{float(i), 0, 0});
        DagVertexElement el{};
        el.normal = i;
        stream.elements.push_back(el);
    }
    auto coarse = stream.Build(headers, {1, 0}, 1);
    if (!coarse.valid || coarse.headers.size() != 4 || coarse.headers[1].vertex_count ||
        coarse.headers[2].triangle_offset != 3 || coarse.headers[3].vertex_count != 3 ||
        !std::ranges::equal(coarse.indices, std::array<u32, 6>{0, 1, 2, 3, 2, 0}) ||
        !std::ranges::equal(coarse.triangles, std::array<u8, 8>{0, 1, 2, 0, 1, 2, 0, 0}) ||
        coarse.positions.size() != 4 || coarse.elements.size() != 4) return false;
    auto full = stream.Build(headers, {1, 1}, 2);
    if (!full.valid || full.positions.size() != 6 || full.indices.size() != 9) return false;
    for (u32 i = 0; i < full.indices.size(); ++i) {
        if (full.positions[full.indices[i]].x != float(stream.eagerIndices[i]) ||
            full.elements[full.indices[i]].normal != stream.eagerIndices[i]) return false;
    }
    auto revisit = stream.Build(headers, {1, 0}, 3);
    if (!revisit.valid || !std::ranges::equal(revisit.indices, coarse.indices) || revisit.positions.size() != 4 ||
        stream.Build(headers, {0, 1}, 4).valid) return false;
    // A skinned span keeps original numbering, including an unused vertex.
    stream.pinEagerVertices = true;
    stream.positions.push_back(DagPosition{6.f, 0, 0});
    stream.elements.push_back(DagVertexElement{});
    for (u32 fine : {0u, 1u, 0u}) {
        auto cut = stream.Build(headers, {1, fine}, 4);
        if (!cut.valid || cut.positions.size() != 7 || cut.positions[6].x != 6.f ||
            cut.indices[0] != 5 || cut.indices[cut.indices.size() - 2] != 3 ||
            cut.elements[5].normal != 5) return false;
    }
    stream.positions.resize(6);
    stream.elements.resize(6);
    stream.pinEagerVertices = false;
    stream.compactPositions = false;
    auto original = stream.Build(headers, {1, 0}, 5);
    if (!original.valid || !original.positions.empty() || original.indices[0] != 5) return false;
    stream.owner[1] = 2;
    if (stream.Build(headers, {1, 1}, 6).valid) return false;
    stream.owner[1] = 1;
    stream.eagerIndices[1] = 6;
    return !stream.Build(headers, {1, 1}, 7).valid;
}

static TestResult TestDagLeasedGeometry() {
    DagGeometryStream stream;
    // No disk source here. Keep page-local vertex numbers in eagerIndices
    // to exercise the same leased attribute path without file I/O.
    auto addMesh = [&](u32 count, u32 stride, u32 base) {
        auto mesh = std::make_shared<rhi::RHIMeshAsset>();
        mesh->position_buffer.resize(count * sizeof(DagPosition));
        mesh->element_buffer.resize(count * stride, 0xcd);
        for (u32 i = 0; i < count; ++i) {
            const u32 tag = base + i;
            const DagPosition pos{float(tag), float(i), -float(tag)};
            std::memcpy(mesh->position_buffer.data() + i * sizeof(pos), &pos, sizeof(pos));
            const u32 words[] = {tag, 0x11223344u + tag, 0x55667788u + tag};
            const float uv[] = {float(tag) + 0.25f, -float(tag) - 0.5f};
            auto* dst = mesh->element_buffer.data() + i * stride;
            std::memcpy(dst, words, sizeof(words));
            std::memcpy(dst + stride - sizeof(uv), uv, sizeof(uv));
        }
        stream.leasedPositions += count;
        stream.meshes.push_back(std::move(mesh));
    };
    addMesh(4, 20, 10);
    addMesh(3, 24, 100);
    stream.pages.resize(3);
    stream.pages[0].sourceIndex = stream.pages[1].sourceIndex = 0;
    stream.pages[2].sourceIndex = 1;
    stream.owner = {0, 1, UINT32_MAX, 2};
    prism::utl::vector<rhi::RHIMeshlet> headers;
    for (u32 i = 0; i < stream.owner.size(); ++i) {
        rhi::RHIMeshlet h{};
        h.vertex_offset = h.triangle_offset = i * 3;
        h.vertex_count = 3;
        h.triangle_count = 1;
        headers.push_back(h);
        for (u8 t : {0, 1, 2}) stream.eagerTriangles.push_back(t);
    }
    for (u32 index : {2, 0, 1, 1, 2, 3, 0, 1, 2, 2, 0, 1}) stream.eagerIndices.push_back(index);
    for (u32 i = 0; i < 3; ++i) {
        stream.positions.push_back(DagPosition{float(500 + i), 0, 0});
        DagVertexElement el{};
        el.normal = 500 + i;
        stream.elements.push_back(el);
    }
    const auto full = stream.Build(headers, {1, 1, 1}, 1);
    TEST_ASSERT(full.valid && !full.cancelled && !full.reads && full.positions.size() == 10 &&
                full.elements.size() == 10 &&
                std::ranges::equal(full.indices, std::array<u32, 12>{0, 1, 2, 2, 0, 3, 4, 5, 6, 7, 8, 9}),
                "deduplicate across pages of one mesh, never across distinct meshes or legacy data");
    const u32 tags[] = {12, 10, 11, 13, 500, 501, 502, 102, 100, 101};
    for (u32 i = 0; i < full.positions.size(); ++i) {
        const auto tag = tags[i];
        const auto& el = full.elements[i];
        TEST_ASSERT(full.positions[i].x == float(tag), "position comes from the owning mesh");
        if (tag >= 500) {
            TEST_ASSERT(el.normal == tag, "legacy elements are already packed");
            continue;
        }
        TEST_ASSERT(el.colorTSign == tag && el.normal == 0x33441122u + (tag << 16) &&
                    el.tangent == 0x77885566u + (tag << 16) && !el.padding &&
                    el.uv.x == float(tag) + 0.25f && el.uv.y == -float(tag) - 0.5f,
                    "both source strides use swapped halfwords and trailing UVs");
    }

    stream.cancel = true;
    const auto cancelled = stream.Build(headers, {1, 0, 1}, 2);
    TEST_ASSERT(cancelled.cancelled && !cancelled.valid && cancelled.generation == 2,
                "cancelled work cannot publish a cut");
    stream.cancel = false;
    const auto coarse = stream.Build(headers, {1, 0, 1}, 3);
    TEST_ASSERT(coarse.valid && !coarse.headers[1].vertex_count && coarse.positions.size() == 9 &&
                coarse.positions[6].x == 102.f, "a new cut remaps both meshes after cancellation");
    stream.eagerIndices[9] = 3; // Valid in mesh 0, one past the end of mesh 1.
    TEST_ASSERT(!stream.Build(headers, {1, 1, 1}, 4).valid, "enforce mesh-local vertex bounds");
    stream.eagerIndices[9] = 2;
    stream.pages[2].sourceIndex = 2;
    TEST_ASSERT(!stream.Build(headers, {1, 1, 1}, 5).valid, "reject a missing mesh lease");
    return TestResult::Passed;
}

namespace {
// Each mesh has two genuine CDAG groups sharing one vertex. The leaf touches
// the last (one-vertex) attribute page, skipping the entire middle page.
struct PagedDagFixture {
    DagGeometryStream stream;
    prism::utl::vector<rhi::RHIMeshlet> headers;

    static constexpr u32 count = 513;
    static constexpr u32 prefix = 6 * sizeof(u32) + 8;
    bool Init(u32 n = 2, bool shortRead = false) {
        auto* f = std::tmpfile();
        if (!f) return false;
        const auto stride = [](u32 m) { return m % 2 ? 24u : 20u; };
        u64 size = 0;
        for (u32 m = 0; m < n; ++m) size += prefix + count * (12 + stride(m));
        auto file = std::make_shared<rhi::DagPageFile>(f, size);
        for (u32 m = 0; m < n; ++m)
            if (!AddMesh(stride(m), f, file, shortRead && m + 1 == n)) return false;
        return std::fflush(f) == 0;
    }

    bool AddMesh(u32 stride, std::FILE* f, const std::shared_ptr<rhi::DagPageFile>& file, bool shortRead) {
        const u32 m = static_cast<u32>(stream.meshes.size());
        const u32 indices[] = {1, 512, 3, 0, 1, 2};
        const u8 triangles[] = {2, 0, 1, 255, 0, 1, 2, 255};
        static_assert(prefix == sizeof(indices) + sizeof(triangles));
        const u32 pos = prefix;
        const u32 elem = pos + count * sizeof(DagPosition);
        std::vector<u8> bytes(elem + count * stride, 0xcd);
        std::memcpy(bytes.data(), indices, sizeof(indices));
        std::memcpy(bytes.data() + sizeof(indices), triangles, sizeof(triangles));
        for (u32 i = 0; i < count; ++i) {
            const u32 tag = (m + 1) * 1000 + i;
            const DagPosition xyz{float(tag), float(i), -float(tag)};
            const float uv[] = {float(tag) + 0.25f, -float(tag)};
            std::memcpy(bytes.data() + pos + i * sizeof(xyz), &xyz, sizeof(xyz));
            std::memcpy(bytes.data() + elem + i * stride, &tag, sizeof(tag));
            std::memcpy(bytes.data() + elem + (i + 1) * stride - sizeof(uv), uv, sizeof(uv));
        }
        const auto base = std::ftell(f);
        if (base < 0) return false;
        const size_t written = bytes.size() - (shortRead ? 1 : 0);
        if (std::fwrite(bytes.data(), 1, written, f) != written) return false;
        auto mesh = std::make_shared<rhi::RHIMeshAsset>();
        mesh->num_vertices = count;
        mesh->vertex_pages = rhi::DagVertexPages::Create(file, base + pos, base + elem, count, stride);
        auto& dag = mesh->cluster_dag;
        dag.nodes.resize(1);
        dag.groups.resize(2);
        dag.clusters.resize(2);
        for (u32 i = 0; i < 2; ++i) {
            auto& g = dag.groups[i];
            g.depth = g.first_cluster = i;
            g.cluster_count = 1;
            auto& c = dag.clusters[i];
            c.group_id = i;
            c.page_hint = i + 1;
            c.refined_group_id = i ? 0 : UINT32_MAX;
            rhi::RHIMeshlet h{};
            h.vertex_count = c.vertex_count = 3;
            h.triangle_count = c.triangle_count = 1;
            h.vertex_offset = c.vertex_offset = i * 3;
            h.triangle_offset = c.triangle_offset = i * 4;
            headers.push_back(h);
        }
        if (!mesh->vertex_pages || !rhi::DagPageSource::Initialize(dag, file, base, 6, 8, count)) return false;
        for (u32 i = 0; i < 2; ++i) {
            stream.owner.push_back(static_cast<u32>(stream.pages.size()));
            stream.pages.push_back({dag.page_source, i, i * 3, i * 4, 0, {}, m});
        }
        stream.roots.push_back(2 * m + 1);
        stream.leasedPositions += count;
        stream.meshes.push_back(std::move(mesh));
        return true;
    }
};

// Apply only staged bytes to a host copy of the destination bank, then
// compare shader-visible meshlet payloads, including the appended SDF roots.
// A dense rebuild may use different physical offsets for the same vertices.
struct DagTestBank {
    std::vector<prism::graphics::rhi::RHIMeshlet> headers;
    std::vector<u32> indices;
    std::vector<u8> triangles;
    std::vector<DagPosition> positions;
    std::vector<DagVertexElement> elements;

    bool Apply(const DagCompactCut& cut) {
        if (!cut.valid || !cut.layout) return false;
        if (cut.base) {
            if (headers.size() != cut.headers.size()) return false;
            size_t previous = 0;
            for (auto [begin, end] : cut.headerRanges) {
                if (begin < previous || begin >= end || end > headers.size()) return false;
                std::copy(cut.headers.begin() + begin, cut.headers.begin() + end, headers.begin() + begin);
                previous = end;
            }
            if (std::memcmp(headers.data(), cut.headers.data(), headers.size() * sizeof(headers[0]))) return false;
        } else {
            if (!cut.headerRanges.empty()) return false;
            headers = cut.headers;
        }
        if (!cut.base) {
            const auto cap = cut.layout->capacity;
            indices.assign(cap.index, UINT32_MAX);
            triangles.assign(cap.triangle, 0xff);
            positions.assign(cap.vertex, {});
            elements.assign(cap.vertex, {});
        }
        const auto copy = [](auto& dst, const auto& src, size_t start, size_t offset, size_t n) {
            if (start + n > src.size() || offset + n > dst.size()) return false;
            std::copy_n(src.data() + start, n, dst.data() + offset);
            return true;
        };
        for (const auto& p : cut.patches) {
            if (p.mesh >= cut.layout->meshes.size()) return false;
            const auto& [offset, count] = cut.layout->meshes[p.mesh];
            const auto& s = p.staging;
            if (!copy(indices, cut.indices, s.index, offset.index, count.index) ||
                !copy(triangles, cut.triangles, s.triangle, offset.triangle, count.triangle) ||
                !copy(positions, cut.positions, s.vertex, offset.vertex, count.vertex) ||
                !copy(elements, cut.elements, s.vertex, offset.vertex, count.vertex)) return false;
        }
        return true;
    }

    bool Matches(const DagCompactCut& cut, const DagCompactCut& dense) const {
        if (!dense.valid || dense.base || dense.headers.size() != 6 || cut.headers.size() != 6) return false;
        for (size_t i = 0; i < 6; ++i) {
            const auto& a = cut.headers[i];
            const auto& b = dense.headers[i];
            if (i >= 4 && std::memcmp(&a, &cut.headers[2 * (i - 4) + 1], sizeof(a))) return false;
            if (a.vertex_count != b.vertex_count || a.triangle_count != b.triangle_count ||
                u64(b.vertex_offset) + b.vertex_count > dense.indices.size() ||
                u64(b.triangle_offset) + 3 * b.triangle_count > dense.triangles.size() ||
                u64(a.vertex_offset) + a.vertex_count > indices.size() ||
                u64(a.triangle_offset) + 3 * a.triangle_count > triangles.size()) return false;
            for (u32 j = 0; j < 3 * a.triangle_count; ++j)
                if (triangles[a.triangle_offset + j] != dense.triangles[b.triangle_offset + j]) return false;
            for (u32 j = 0; j < a.vertex_count; ++j) {
                const auto x = indices[a.vertex_offset + j], y = dense.indices[b.vertex_offset + j];
                if (x >= positions.size() || y >= dense.positions.size() ||
                    std::memcmp(&positions[x], &dense.positions[y], sizeof(DagPosition)) ||
                    std::memcmp(&elements[x], &dense.elements[y], sizeof(DagVertexElement))) return false;
            }
        }
        return true;
    }
};
} // namespace

static TestResult TestDagMetadataUpload() {
    std::array<rhi::RHIDagInstanceMeta, 1> instances{};
    std::array<rhi::RHIDagHierarchyNode, 1> nodes{};
    std::array<rhi::RHIDagClusterGroup, 2> groups{};
    std::array<rhi::RHIDagClusterMeta, 1> clusters{};
    instances[0].cluster_count = 1;
    nodes[0].children[3].child_ref = 17;
    groups[1].depth = 3;
    clusters[0].material_slot = 9;
    const std::array<u32, 2> mask{0, 1};
    constexpr size_t tables = (sizeof(instances) + sizeof(nodes) + sizeof(groups) + sizeof(clusters)) / 4;
    std::array<u32, tables + 4> words;
    words.fill(UINT32_MAX);
    TEST_ASSERT(WriteDagMetadata(words, instances, nodes, groups, clusters, mask),
                "write streamed metadata into a fresh bank");
    size_t offset = 0;
    const auto matches = [&](const auto& table) {
        const bool equal = std::memcmp(words.data() + offset, table.data(), sizeof(table)) == 0;
        offset += sizeof(table) / sizeof(u32);
        return equal;
    };
    TEST_ASSERT(matches(instances) && matches(nodes) && matches(groups) && matches(clusters) &&
                matches(mask) && !words[tables + 2] && !words[tables + 3],
                "preserve all GPU table offsets, resident words and zero padding");
    TEST_ASSERT(WriteDagMetadata(words, instances, nodes, groups, clusters, {}) &&
                words[tables] == 1 && words[tables + 1] == 1, "full upload enables every group");
    TEST_ASSERT(!WriteDagMetadata(std::span(words).first(tables), instances, nodes, groups, clusters, mask) &&
                !WriteDagMetadata(words, instances, nodes, groups, clusters, std::span(mask).first(1)),
                "reject a truncated destination or partial mask before writing");
    return TestResult::Passed;
}

static TestResult TestDagPagedPatches() {
    PagedDagFixture f, reference;
    TEST_ASSERT(f.Init() && reference.Init(),
                "create file-backed groups for packed and padded source attributes");
    auto& s = f.stream;
    const std::vector<u32> all{1, 1, 1, 1};
    const auto full = s.Build(f.headers, all, 1);
    DagTestBank bank;
    TEST_ASSERT(bank.Apply(full) && full.reads == 4 && full.positions.size() == 10 &&
                full.vertexReadBytes == 257 * (32 + 36) && full.positions[1].x == 1512.f &&
                full.elements[6].uv.x == 2512.25f, "read sparse and partial pages for both meshes");
    for (u32 m : {0u, 1u}) {
        auto bits = all;
        bits[2 * m] = 0;
        const auto coarse = s.Build(f.headers, bits, 2, full.layout);
        TEST_ASSERT(coarse.valid && coarse.base == full.layout && !coarse.repack &&
                    coarse.evictions == 1 && !coarse.reads && coarse.reusedMeshes == 1 &&
                    coarse.patches.size() == 1 && coarse.patches[0].mesh == m &&
                    coarse.vertexReadBytes == 256 * (m ? 36 : 32) && coarse.positions.size() == 3 &&
                    !coarse.headers[2 * m].vertex_count, "eviction only rebuilds the changed mesh");
        TEST_ASSERT(bank.Apply(coarse) && bank.Matches(coarse, reference.stream.Build(reference.headers, bits, 2)),
                    "patches retain unchanged meshlet data and match the dense draw and SDF cut");
        const auto idle = s.Build(f.headers, bits, 3, coarse.layout);
        TEST_ASSERT(idle.valid && idle.reusedMeshes == 2 && !idle.vertexReadBytes && idle.patches.empty() &&
                    idle.indices.empty() && idle.triangles.empty() && idle.positions.empty(),
                    "unchanged destination needs no payload reads or writes");
        const auto back = s.Build(f.headers, all, 4, idle.layout);
        TEST_ASSERT(back.valid && back.base == idle.layout && back.reads == 1 && back.reusedMeshes == 1 &&
                    back.patches.size() == 1 && bank.Apply(back) && bank.Matches(back, full),
                    "read back the evicted group and restore its original meshlet attributes");
    }
    return TestResult::Passed;
}

static TestResult TestDagMixedCuts() {
    PagedDagFixture f;
    TEST_ASSERT(f.Init(), "mixed fixture");
    auto& s = f.stream;
    s.pinEagerVertices = true;
    s.positions.resize(4);
    s.elements.resize(4);
    for (u32 v : {2u, 0u, 1u}) s.eagerIndices.push_back(v);
    for (u8 t : {0, 1, 2, 0}) s.eagerTriangles.push_back(t);
    // A skinned mesh between two paged DAGs, with one unused bind vertex.
    f.headers.push_back(f.headers[3]);
    f.headers[3] = f.headers[2];
    f.headers[2] = f.headers[0];
    s.owner.insert(s.owner.begin() + 2, UINT32_MAX);
    ++s.roots[1];
    auto a = s.Build(f.headers, {1, 1, 1, 1}, 1);
    TEST_ASSERT(a.valid && a.layout && a.layout->pinned.vertex == 4 && a.layout->pinned.index == 3 &&
                a.layout->pinned.triangle == 4 && a.layout->live.vertex == a.positions.size() + 4 &&
                a.layout->live.index == a.indices.size() + 3 && a.headers[2].vertex_offset == 0 &&
                a.headers[2].triangle_offset == 0, "dense cut stages only the suffix");
    for (u32 v : a.indices) TEST_ASSERT(v >= 4, "paged references cannot address skin output");
    auto b = s.Build(f.headers, {0, 1, 1, 1}, 2, a.layout);
    TEST_ASSERT(b.valid && b.base && b.patches.size() == 1 && b.headers[0].vertex_count == 0 &&
                b.headers[2].vertex_count == 3 && b.headers[2].vertex_offset == 0 &&
                b.headers[4].vertex_offset == a.headers[4].vertex_offset, "cut keeps actor and unchanged mesh");
    auto back = s.Build(f.headers, {1, 1, 1, 1}, 3, b.layout);
    TEST_ASSERT(back.valid && back.layout && back.headers[0].vertex_count == 3, "return cut restores detail");
    for (const auto* c : {&b, &back}) {
        for (const auto& patch : c->patches) {
            const auto& r = c->layout->meshes[patch.mesh];
            TEST_ASSERT(r.offset.index >= 3 && r.offset.triangle >= 4 && r.offset.vertex >= 4,
                        "reclaimed gaps exclude pinned ranges");
        }
    }
    // Replay the same cut with no second host copy of the pinned prefix.
    s.positions.clear();
    s.elements.clear();
    for (u32 stride : {20u, 24u}) {
        auto source = std::make_shared<rhi::RHIMeshAsset>();
        source->position_buffer.resize(24);
        source->element_buffer.resize(2 * stride);
        std::memset(source->position_buffer.data(), int(stride), 24);
        std::memset(source->element_buffer.data(), 0, 2 * stride);
        source->element_buffer[4] = 17;
        source->element_buffer[stride - 1] = u8(stride);
        TEST_ASSERT(s.pinnedVertices.Add(source), "retain immutable source across bank changes");
    }
    std::array<DagPosition, 4> positions{};
    std::array<DagVertexElement, 4> elements{};
    s.pinnedVertices.Write(positions.data(), false);
    s.pinnedVertices.Write(elements.data(), true);
    for (u32 i : {0u, 2u}) {
        const u8 stride = i ? 24 : 20;
        TEST_ASSERT(reinterpret_cast<const u8*>(&positions[i])[0] == stride &&
                    elements[i].normal == (17u << 16) && elements[i].padding == 0 &&
                    reinterpret_cast<const u8*>(&elements[i])[23] == stride, "source order, normal packing and UV");
    }
    auto prefix = s.pinnedVertices;
    prism::utl::vector<DagPosition> eagerPositions;
    prism::utl::vector<DagVertexElement> eagerElements;
    TEST_ASSERT(!prefix.Add(std::make_shared<rhi::RHIMeshAsset>()) && prefix.count == 4,
                "an incompatible later mesh preserves earlier vertex offsets");
    prefix.Materialize(eagerPositions, eagerElements);
    TEST_ASSERT(!prefix.count && prefix.sources.empty() && eagerPositions.size() == 4 && eagerElements.size() == 4 &&
                !std::memcmp(eagerPositions.data(), positions.data(), sizeof(positions)) &&
                !std::memcmp(eagerElements.data(), elements.data(), sizeof(elements)),
                "mixed-stride fallback matches direct prefix uploads");
    eagerPositions.push_back({});
    prefix.Materialize(eagerPositions, eagerElements);
    TEST_ASSERT(eagerPositions.size() == 5, "consumed leases cannot truncate a subsequent eager append");
    auto leased = s.Build(f.headers, {1, 1, 1, 1}, 4);
    TEST_ASSERT(leased.valid && leased.layout->pinned.vertex == 4 && leased.indices.size() == a.indices.size() &&
                std::equal(leased.indices.begin(), leased.indices.end(), a.indices.begin()),
                "leased prefix preserves dense draw indices");
    // Simulate a fully evicted file on any test host. Mesh 0 loses its
    // first group, so the retained cluster starts after removed indices.
    // Mesh 1 can be copied intact, including its SIMD-padded UVs.
    DagTestBank live;
    TEST_ASSERT(live.Apply(leased), "seed published bank");
    DagCompactCut cold;
    cold.resident = {0, 1, 1, 1};
    cold.coldBatch = true;
    cold.layout = std::make_shared<DagResidentLayout>();
    TEST_ASSERT(s.ReadGroups(cold) && s.PlanReuse(cold, leased.layout) &&
                s.BuildPaged(cold, f.headers, {}) && !cold.vertexReadBytes &&
                cold.copies[0].size() == 3 && cold.copyMesh[1], "retain static rows without disk reads");
    const auto first = cold.copies[0][0].indexOffset;
    const auto good = live.indices[first];
    live.indices[first] = 0;
    TEST_ASSERT(!cold.RestoreStaticRows(live.indices, live.positions, live.elements),
                "never read a skinned prefix row from a stale reference");
    live.indices[first] = good;
    TEST_ASSERT(cold.RestoreStaticRows(live.indices, live.positions, live.elements),
                "restore from published static rows");
    auto same = [](const auto& a, const auto& b) {
        return a.size_bytes() == b.size_bytes() && !std::memcmp(a.data(), b.data(), a.size_bytes());
    };
    auto reduced = s.Build(f.headers, cold.resident, 5);
    TEST_ASSERT(reduced.valid && same(cold.positions, reduced.positions) && same(cold.elements, reduced.elements) &&
                same(cold.indices, reduced.indices), "old offsets agree with a dense rebuild");
    DagCompactCut direct;
    direct.resident = cold.resident;
    direct.layout = std::make_shared<DagResidentLayout>();
    direct.gatherDense = direct.coldBatch = true;
    TEST_ASSERT(s.PlanReuse(direct, leased.layout) && s.BuildPaged(direct, f.headers, {}) &&
                direct.RestoreStaticRows(live.indices, live.positions, live.elements) &&
                same(direct.indices, reduced.indices), "sparse slices still reference dense output offsets");
    const auto count = direct.layout->live.vertex, firstStatic = direct.layout->pinned.vertex;
    std::vector<DagPosition> dst(count);
    std::vector<DagVertexElement> attr(count);
    dst[0].x = -5.f;
    TEST_ASSERT(!direct.GatherDenseRows(dst.data(), direct.positions.data(), live.positions.data(),
                    sizeof(DagPosition), direct.positions.size(), count - 1) &&
                direct.GatherDenseRows(dst.data(), direct.positions.data(), live.positions.data(),
                    sizeof(DagPosition), direct.positions.size(), count) &&
                direct.GatherDenseRows(attr.data(), direct.elements.data(), live.elements.data(),
                    sizeof(DagVertexElement), direct.elements.size(), count) &&
                dst[0].x == -5.f && same(std::span(dst).subspan(firstStatic), reduced.positions) &&
                same(std::span(attr).subspan(firstStatic), reduced.elements),
                "gather changed slices and unchanged donor rows without touching the animated prefix");
    TEST_ASSERT(direct.patches.size() == 2, "two non-overlapping mesh slices");
    direct.patches[1].staging.vertex = direct.patches.front().staging.vertex;
    TEST_ASSERT(!direct.RestoreStaticRows(live.indices, live.positions, live.elements),
                "reject overlapping worker writes before dispatch");
    DagCompactCut patch;
    patch.resident = cold.resident;
    patch.layout = std::make_shared<DagResidentLayout>();
    patch.coldBatch = true;
    TEST_ASSERT(s.PlanReuse(patch, leased.layout) && s.BuildPaged(patch, f.headers, leased.layout) &&
                patch.base && !patch.vertexReadBytes &&
                patch.RestoreStaticRows(live.indices, live.positions, live.elements),
                "a delta can recover retained corners from the displayed bank");
    patch.valid = true;
    DagTestBank spare = live;
    DagTestBank expected = live;
    TEST_ASSERT(spare.Apply(patch) && expected.Apply(b) &&
                same(std::span(spare.headers), std::span(expected.headers)) &&
                spare.indices == expected.indices && spare.triangles == expected.triangles &&
                same(std::span(spare.positions), std::span(expected.positions)) &&
                same(std::span(spare.elements), std::span(expected.elements)),
                "retained delta matches a fresh read in every bank range");
    DagCompactCut expand;
    expand.resident = {1, 1, 1, 1};
    expand.layout = std::make_shared<DagResidentLayout>();
    TEST_ASSERT(live.Apply(reduced) && s.ReadGroups(expand) && s.PlanReuse(expand, reduced.layout) &&
                s.BuildPaged(expand, f.headers, {}) && expand.vertexReadBytes > 0 &&
                expand.vertexReadBytes < leased.vertexReadBytes &&
                expand.RestoreStaticRows(live.indices, live.positions, live.elements) &&
                same(expand.positions, leased.positions) && same(expand.elements, leased.elements) &&
                same(expand.indices, leased.indices), "new and retained vertices share the correct compact order");
    f.headers[2].vertex_offset = 1;
    TEST_ASSERT(!s.Build(f.headers, {1, 1, 1, 1}, 4).valid, "reject actor outside pinned prefix");
    return TestResult::Passed;
}

static TestResult TestDagPagedBatch() {
    // Both the cold group reads and the eviction/revisit mesh jobs exceed
    // the 96-job threshold. Only the initial batch exceeds 256 mesh jobs.
    constexpr u32 meshes = 260, changed = 100;
    PagedDagFixture f;
    TEST_ASSERT(f.Init(meshes), "create one shared model with alternating attribute strides");
    auto& s = f.stream;
    std::vector<u32> all(2 * meshes, 1), reduced = all;
    for (u32 m = 0; m < changed; ++m) reduced[2 * m] = 0;
    DagTestBank bank;
    // Validate against the source tags, independently of worker scheduling
    // and any offset differences between sparse and dense destinations.
    const auto verify = [&](const DagCompactCut& cut, const std::vector<u32>& expected) {
        if (!bank.Apply(cut) || cut.headers.size() != 3 * meshes) return false;
        for (u32 m = 0; m < meshes; ++m) {
            const auto& root = cut.headers[2 * m + 1];
            if (std::memcmp(&root, &cut.headers[2 * meshes + m], sizeof(root))) return false;
            for (u32 i = 2 * m; i < 2 * m + 2; ++i) {
                const auto& h = cut.headers[i];
                if (!expected[i]) {
                    if (h.vertex_count || h.triangle_count) return false;
                    continue;
                }
                if (h.vertex_count != 3 || h.triangle_count != 1 ||
                    u64(h.vertex_offset) + 3 > bank.indices.size() ||
                    u64(h.triangle_offset) + 3 > bank.triangles.size()) return false;
                constexpr u32 leaf[] = {1, 512, 3};
                for (u32 j = 0; j < 3; ++j) {
                    const u32 v = bank.indices[h.vertex_offset + j];
                    const u32 tag = (m + 1) * 1000 + (i % 2 ? j : leaf[j]);
                    if (v >= bank.positions.size() || bank.positions[v].x != float(tag) ||
                        bank.elements[v].colorTSign != tag || bank.elements[v].uv.x != float(tag) + 0.25f ||
                        bank.triangles[h.triangle_offset + j] != (i % 2 ? j : (j + 2) % 3)) return false;
                }
            }
        }
        return true;
    };
    const auto full = s.Build(f.headers, all, 1);
    TEST_ASSERT(verify(full, all) && full.reads == 2 * meshes && full.positions.size() == 5 * meshes &&
                full.vertexReadBytes == meshes / 2 * 257 * (32 + 36), "no cross-lane writes in the full bank");
    // A static scene has no animated prefix. Rebuilding a spare directly
    // or after a failed delta must still gather the live bank's rows.
    const auto dense = s.Build(f.headers, reduced, 2);
    TEST_ASSERT(dense.valid && !dense.layout->pinned.vertex, "static reference cut");
    for (bool repack : {false, true}) {
        auto spare = std::make_shared<DagResidentLayout>(*full.layout);
        spare->capacity.index = 1;
        const auto gathered = s.Build(f.headers, reduced, 3, repack ? spare : nullptr, full.layout);
        // An unchanged donor mesh consumes no worker staging. The final
        // rows still have dense GPU offsets, including on a repack.
        TEST_ASSERT(gathered.valid && gathered.patches.size() == meshes &&
                    gathered.patches[changed].staging.vertex == gathered.positions.size() &&
                    gathered.patches.back().staging.vertex == gathered.positions.size() &&
                    gathered.elements.size() == gathered.positions.size() &&
                    gathered.positions.size() < dense.positions.size(),
                    "whole donor meshes do not leave unused staging slices");
        std::vector<DagPosition> pos(dense.positions.size());
        std::vector<DagVertexElement> attr(dense.elements.size());
        TEST_ASSERT(gathered.valid && gathered.gatherDense && !gathered.base && gathered.repack == repack &&
                    !gathered.vertexReadBytes && gathered.copyMesh.back() && !gathered.copyMesh.front() &&
                    gathered.RestoreStaticRows(bank.indices, bank.positions, bank.elements) &&
                    gathered.GatherDenseRows(pos.data(), gathered.positions.data(), bank.positions.data(),
                                             sizeof(DagPosition), gathered.positions.size(), pos.size()) &&
                    gathered.GatherDenseRows(attr.data(), gathered.elements.data(), bank.elements.data(),
                                             sizeof(DagVertexElement), gathered.elements.size(), attr.size()) &&
                    !std::memcmp(pos.data(), dense.positions.data(), dense.positions.size_bytes()) &&
                    !std::memcmp(attr.data(), dense.elements.data(), dense.elements.size_bytes()),
                    "static gather matches all dense vertex bytes without rereading attributes");
    }
    // A late failure may leave dirty slices on both sides of a clean
    // mesh. The dense retry must fill holes, preserve already read rows
    // and still resolve retained corners against the original donor.
    {
        auto interleaved = reduced;
        for (u32 i = 1; i < changed; i += 2) interleaved[2 * i] = 1;
        const auto partialBank = s.Build(f.headers, interleaved, 4);
        TEST_ASSERT(partialBank.valid, "create a spare with alternating leaf membership");
        auto spare = std::make_shared<DagResidentLayout>(*partialBank.layout);
        // Leave only vertex placement constrained. Index and triangle
        // fragmentation would trigger the earlier retry before any reads.
        for (u32 m = 0; m < meshes; ++m) {
            spare->meshes[m].offset.index = full.layout->meshes[m].offset.index;
            spare->meshes[m].offset.triangle = full.layout->meshes[m].offset.triangle;
        }
        spare->capacity = full.layout->live;
        spare->capacity.vertex--;
        DagCompactCut retry;
        retry.coldBatch = true;
        retry.resident = all;
        retry.layout = std::make_shared<DagResidentLayout>();
        DagGeometryStream::GroupRuns empty;
        std::future<void> advice;
        TEST_ASSERT(s.ReadGroups(retry) && s.PlanReuse(retry, dense.layout) &&
                    !s.BuildPaged(retry, f.headers, spare) && retry.repack && retry.vertexReadBytes,
                    "force vertex overflow after all cold page reads");
        const auto bytes = retry.vertexReadBytes;
        DagCompactCut reference;
        reference.resident = all;
        reference.layout = std::make_shared<DagResidentLayout>();
        reference.gatherDense = true;
        TEST_ASSERT(s.PlanReuse(reference, dense.layout) && s.BuildPaged(reference, f.headers, {}) &&
                    reference.vertexReadBytes > bytes, "fresh dense build must also read the missing slices");
        const auto* storage = retry.positionStorage.get();
        std::vector<DagPosition> positions(full.positions.size());
        std::vector<DagVertexElement> elements(full.elements.size());
        TEST_ASSERT(s.RetryDense(retry, f.headers, dense.layout, empty, advice) &&
                    retry.vertexReadBytes == reference.vertexReadBytes && retry.positionStorage.get() == storage &&
                    retry.RestoreStaticRows(dense.indices, dense.positions, dense.elements) &&
                    retry.GatherDenseRows(positions.data(), retry.positions.data(), dense.positions.data(),
                                          sizeof(DagPosition), retry.positions.size(), positions.size()) &&
                    retry.GatherDenseRows(elements.data(), retry.elements.data(), dense.elements.data(),
                                          sizeof(DagVertexElement), retry.elements.size(), elements.size()) &&
                    !std::memcmp(positions.data(), full.positions.data(), full.positions.size_bytes()) &&
                    !std::memcmp(elements.data(), full.elements.data(), full.elements.size_bytes()) &&
                    std::equal(retry.indices.begin(), retry.indices.end(), full.indices.begin(), full.indices.end()),
                    "reuse cold slices in place and reconstruct exact full detail without duplicate reads");
    }
    // Force the cold path independently of the OS page cache. Both passes
    // must skip the middle attribute page and keep shader-visible data exact.
    DagCompactCut advised;
    advised.resident = all;
    advised.layout = std::make_shared<DagResidentLayout>();
    advised.coldBatch = true;
    DagGeometryStream::GroupRuns runs;
    for (u32 i = 0; i < 2 * meshes; i += 2) {
        s.pages[i].payload = {};
        s.pages[i + 1].payload = {};
        if constexpr (rhi::DagPageFile::MaxReadBlocks > 1) runs.push_back({i, 2});
        else { runs.push_back({i, 1}); runs.push_back({i + 1, 1}); }
    }
    // A deferred launch must be consumed before the first read and
    // before the borrowed run list is cleared, even on a warm test host.
    size_t advisedRuns = 0;
    auto hints = std::async(std::launch::deferred, [&] {
        advisedRuns = runs.size();
        s.AdviseMisses(runs, 2 * meshes);
    });
    const auto expectedRuns = runs.size();
    advised.valid = s.BuildPaged(advised, f.headers, {}, &runs, &hints);
    TEST_ASSERT(!hints.valid() && advisedRuns == expectedRuns && advisedRuns,
                "cold advice joined with all requested runs intact");
    TEST_ASSERT(verify(advised, all) && runs.empty() && advised.reads == full.reads &&
                advised.pageBytes == full.pageBytes && advised.vertexReadBytes == full.vertexReadBytes,
                "cold reads validate all groups before consuming the mesh's attribute pages");
    // Force the mixed-cache path. Cached and missing meshes alternate in
    // the file, so scheduling hits first must not reorder the output.
    DagCompactCut warm;
    warm.resident = all;
    warm.layout = std::make_shared<DagResidentLayout>();
    for (u32 i = 0; i < 2 * meshes; i += 4) {
        s.pages[i].payload = {};
        runs.push_back({i, 1});
    }
    advisedRuns = 0;
    auto partial = std::async(std::launch::deferred, [&] { advisedRuns = runs.size(); });
    warm.valid = s.BuildPaged(warm, f.headers, {}, &runs, &partial);
    TEST_ASSERT(verify(warm, all) && !partial.valid() && runs.empty() &&
                advisedRuns == meshes / 2 && warm.reads == meshes / 2 &&
                warm.vertexReadBytes == full.vertexReadBytes,
                "pack cached meshes first and join hints before releasing the run list");
    for (auto& page : s.pages) page.payload = {};
    const auto sameBank = s.Build(f.headers, all, 2, full.layout, {}, true);
    TEST_ASSERT(sameBank.valid && sameBank.base == full.layout && sameBank.reads == 2 * meshes &&
                sameBank.reusedMeshes == meshes && sameBank.layout->resident == all &&
                sameBank.headers.empty() && sameBank.patches.empty() && sameBank.vertexReadBytes == 0,
                "an exact static revisit refills all CPU groups without patching the bank");
    const auto animated = s.Build(f.headers, all, 2, full.layout);
    TEST_ASSERT(verify(animated, all), "ordinary consumers still receive all meshlet headers");
    const auto delta = s.Build(f.headers, reduced, 2, full.layout, {}, true);
    TEST_ASSERT(delta.base == full.layout && delta.evictions == changed && delta.reusedMeshes == meshes - changed &&
                delta.headerRanges.size() == 2 &&
                delta.headerRanges[0].begin == 0 && delta.headerRanges[0].end == 2*changed &&
                delta.headerRanges[1].begin == 2*meshes && delta.headerRanges[1].end == 2*meshes+changed &&
                delta.patches.size() == changed && delta.vertexReadBytes == changed / 2 * 256 * (32 + 36) &&
                verify(delta, reduced), "parallel delta preserves unchanged meshes and all root copies");
    const auto back = s.Build(f.headers, all, 3, delta.layout);
    TEST_ASSERT(back.base == delta.layout && back.reads == changed && back.patches.size() == changed &&
                verify(back, all), "parallel page reads and remap restore the original bank");

    // Deliberately mix early upload patches with a tail of cache-only
    // refills. The final queued patch on every lane still has to drain.
    DagCompactCut mixed;
    mixed.resident = all;
    mixed.base = delta.layout;
    mixed.layout = std::make_shared<DagResidentLayout>();
    mixed.coldBatch = true;
    for (u32 m = 0; m < meshes; ++m) {
        const u32 page = 2 * m + (m >= changed);
        s.pages[page].payload = {};
        runs.push_back({page, 1});
    }
    mixed.valid = s.BuildPaged(mixed, f.headers, delta.layout, &runs);
    TEST_ASSERT(mixed.valid && !mixed.repack && runs.empty() && mixed.reads == meshes &&
                mixed.patches.size() == changed && mixed.reusedMeshes == meshes - changed &&
                mixed.vertexReadBytes == back.vertexReadBytes && verify(delta, reduced) && verify(mixed, all),
                "cache-only blocks preserve the last pending patch and every page refill");

    // A reusable bank can still be missing a CPU page. A failed refill
    // must name the correct group even when the mesh has no upload patch.
    auto refill = [&] {
        DagCompactCut cut;
        cut.resident = all;
        cut.coldBatch = true;
        cut.layout = std::make_shared<DagResidentLayout>();
        DagGeometryStream::GroupRuns pending{{1, 1}};
        cut.valid = s.BuildPaged(cut, f.headers, full.layout, &pending);
        return cut;
    };
    s.pages[1].payload = {};
    s.pages[1].local = UINT32_MAX;
    const auto missing = refill();
    TEST_ASSERT(!missing.valid && missing.failedGroup == 1 && s.pages[1].payload.indices.empty(),
                "failed cold refill cannot publish a reused bank");
    s.pages[1].local = 1;
    const auto restored = refill();
    TEST_ASSERT(restored.valid && restored.reads == 1 && restored.patches.empty() &&
                restored.reusedMeshes == meshes && !restored.vertexReadBytes,
                "successful cache-only refill skips mesh repacking");

    PagedDagFixture truncated;
    TEST_ASSERT(truncated.Init(meshes, true), "truncate only the last mesh's last attribute page");
    const auto failed = truncated.stream.Build(truncated.headers, all, 4);
    TEST_ASSERT(!failed.valid && !failed.cancelled && failed.failedGroup == 2 * (meshes - 1),
                "one failed lane invalidates the whole batch");
    return TestResult::Passed;
}

static TestResult TestDagAttributeWindow() {
    // Skip the first page. One contiguous run then spans 8192 vertices
    // and a seven-vertex tail. Visit the tail first and repeat both sides
    // of the window boundary at the end of the cluster.
    constexpr u32 first = 256, count = first + 8192 + 7, unique = 34, n = unique + 2;
    u32 refs[n] = {count - 1, first + 8192, first + 8191};
    for (u32 i = 3; i < unique; ++i) refs[i] = first + (unique - 1 - i) * 256;
    refs[unique] = refs[1];
    refs[unique + 1] = refs[2];
    u8 triangles[n];
    for (u32 i = 0; i < n; ++i) triangles[i] = static_cast<u8>(i);
    constexpr u32 pos = sizeof(refs) + sizeof(triangles), elem = pos + count * sizeof(DagPosition);
    for (u32 stride : {20u, 24u}) {
        std::vector<u8> bytes(elem + count * stride, 0xcd);
        std::memcpy(bytes.data(), refs, sizeof(refs));
        std::memcpy(bytes.data() + sizeof(refs), triangles, sizeof(triangles));
        for (u32 i = 0; i < count; ++i) {
            const DagPosition xyz{float(i), -float(i), float(i) + 0.5f};
            const u32 words[] = {i, 0x12340000u | i, 0x56780000u | i};
            const float uv[] = {float(i) + 0.25f, -float(i)};
            std::memcpy(bytes.data() + pos + i * sizeof(xyz), &xyz, sizeof(xyz));
            std::memcpy(bytes.data() + elem + i * stride, words, sizeof(words));
            std::memcpy(bytes.data() + elem + (i + 1) * stride - sizeof(uv), uv, sizeof(uv));
        }
        auto* f = std::tmpfile();
        TEST_ASSERT(f, "create file for windowed vertex reads");
        auto file = std::make_shared<rhi::DagPageFile>(f, bytes.size());
        TEST_ASSERT(std::fwrite(bytes.data(), 1, bytes.size() - 1, f) == bytes.size() - 1 &&
                    std::fflush(f) == 0, "leave the last element one byte short");
        auto mesh = std::make_shared<rhi::RHIMeshAsset>();
        mesh->num_vertices = count;
        mesh->vertex_pages = rhi::DagVertexPages::Create(file, pos, elem, count, stride);
        auto& dag = mesh->cluster_dag;
        dag.nodes.resize(1);
        dag.groups.resize(1);
        dag.groups[0].cluster_count = 1;
        dag.clusters.resize(1);
        auto& c = dag.clusters[0];
        c.page_hint = 1;
        c.refined_group_id = UINT32_MAX;
        rhi::RHIMeshlet h{};
        h.vertex_count = c.vertex_count = n;
        h.triangle_count = c.triangle_count = n / 3;
        TEST_ASSERT(mesh->vertex_pages && rhi::DagPageSource::Initialize(dag, file, 0, n, n, count),
                    "initialize a single indexed group");
        DagGeometryStream s;
        s.meshes.push_back(mesh);
        s.pages.push_back({dag.page_source, 0, 0, 0, 0, {}, 0});
        s.leasedPositions = count;
        s.owner.push_back(0);
        s.roots.push_back(0);
        prism::utl::vector<rhi::RHIMeshlet> headers;
        headers.push_back(h);
        const auto failed = s.Build(headers, {1}, 1);
        TEST_ASSERT(!failed.valid && !failed.cancelled && failed.failedGroup == 0,
                    "a short final window invalidates the entire cut");
        TEST_ASSERT(std::fseek(f, 0, SEEK_END) == 0 && std::fputc(bytes.back(), f) != EOF &&
                    std::fflush(f) == 0, "restore the missing byte before retry");
        const auto cut = s.Build(headers, {1}, 2);
        TEST_ASSERT(cut.attributeScratchBytes == 8192u * 36u,
                    "one lane cannot allocate a second raw attribute window for the tail");
        TEST_ASSERT(cut.valid && cut.vertexReadBytes == (count - first) * (12 + stride) &&
                    cut.positions.size() == unique && cut.elements.size() == unique &&
                    cut.indices.size() == n && cut.triangles.size() == n &&
                    !std::memcmp(cut.triangles.data(), triangles, n), "retry reads only marked pages");
        for (u32 j = 0; j < n; ++j) {
            const u32 dst = j < unique ? j : j - unique + 1;
            const u32 src = refs[j];
            const auto& p = cut.positions[dst];
            const auto& e = cut.elements[dst];
            TEST_ASSERT(cut.indices[j] == dst && p.x == float(src) && p.y == -float(src) &&
                        p.z == float(src) + 0.5f && e.colorTSign == src && e.padding == 0 &&
                        e.normal == ((src << 16) | 0x1234u) && e.tangent == ((src << 16) | 0x5678u) &&
                        e.uv.x == float(src) + 0.25f && e.uv.y == -float(src),
                        "window order must preserve first-reference IDs and all vertex fields");
        }
    }
    return TestResult::Passed;
}

static TestResult TestDagStaticBankRefill() {
    // Two groups, with two independently padded clusters in the first.
    // The packed mesh begins after a gap and pads only after the last one.
    rhi::RHIClusterDagData dag;
    dag.nodes.resize(1);
    dag.groups.resize(2);
    dag.groups[0].cluster_count = 2;
    dag.groups[1].first_cluster = 2;
    dag.groups[1].cluster_count = 1;
    dag.clusters.resize(3);
    for (u32 i = 0; i < 3; ++i) {
        auto& c = dag.clusters[i];
        c.group_id = i / 2;
        c.refined_group_id = UINT32_MAX;
        c.page_hint = c.group_id + 1;
        c.vertex_offset = i * 2;
        c.vertex_count = 2;
        c.triangle_offset = i * 4;
        c.triangle_count = 1;
    }
    const u32 refs[]{0, 1, 1, 0, 0, 1};
    const u8 disk[]{0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0};
    u8 compact[]{9, 9, 9, 9, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0};
    auto* f = std::tmpfile();
    TEST_ASSERT(f, "open static bank fixture");
    auto file = std::make_shared<rhi::DagPageFile>(f, sizeof(refs) + sizeof(disk));
    TEST_ASSERT(std::fwrite(refs, sizeof(u32), 6, f) == 6 &&
                std::fwrite(disk, 1, sizeof(disk), f) == sizeof(disk) && !std::fflush(f) &&
                rhi::DagPageSource::Initialize(dag, file, 0, 6, sizeof(disk), 2), "page metadata");
    DagIndexPayload payload;
    DagIndexPayload* output = &payload;
    TEST_ASSERT(!dag.page_source->ReadAdjacent(0, 1, &output, compact + 4, 5) && payload.indices.empty(),
                "truncated packed data cannot become a cache hit");
    DagGeometryStream stream;
    stream.pages.push_back({dag.page_source, 0, 0, 0, 0, {}, 0});
    stream.pages.push_back({dag.page_source, 1, 4, 8, 0, {}, 0});
    DagResidentLayout bank;
    bank.meshes.resize(1);
    bank.capacity.triangle = sizeof(compact);
    bank.meshes[0].offset.triangle = 4;
    bank.meshes[0].count.triangle = 12;
    bank.resident = {1, 1};
    DagCompactCut cut;
    cut.resident = bank.resident;
    TEST_ASSERT(stream.RefillFromBank(cut, {{0, 1}, {1, 1}}, bank, compact) &&
                cut.bytesRead == sizeof(refs) && cut.pageBytes == sizeof(refs) + sizeof(disk) &&
                !std::memcmp(stream.pages[0].payload.triangles.data(), disk, 8) &&
                !std::memcmp(stream.pages[1].payload.triangles.data(), disk + 8, 4),
                "restore local padding and charge both arrays only to the page cache");
    stream.pages[1].payload = {};
    compact[10] = 2;
    DagCompactCut retry;
    retry.resident = bank.resident;
    TEST_ASSERT(stream.RefillFromBank(retry, {{1, 1}}, bank, compact) && retry.bytesRead == 12 &&
                stream.pages[1].payload.triangles[0] == 1, "skip the hit and retry invalid triangles from disk");
    bank.resident[0] = 0;
    TEST_ASSERT(!stream.RefillFromBank(retry, {}, bank, compact), "reject stale bank");
    return TestResult::Passed;
}

static TestResult TestDagAdjacentReads() {
    // More than two full runs. One malformed group and a final short read
    // can both be skipped, then independently faulted in on a later view.
    constexpr u32 n = 19, corrupt = 3;
    rhi::RHIClusterDagData dag;
    dag.nodes.resize(1);
    dag.groups.resize(n);
    dag.clusters.resize(n);
    u32 refs[n];
    u8 triangles[4 * n]{};
    for (u32 i = 0; i < n; ++i) {
        dag.groups[i].first_cluster = i;
        dag.groups[i].cluster_count = 1;
        auto& c = dag.clusters[i];
        c.group_id = c.vertex_offset = i;
        c.refined_group_id = UINT32_MAX;
        c.page_hint = i + 1;
        c.vertex_count = c.triangle_count = 1;
        c.triangle_offset = i * 4;
        refs[i] = i;
        triangles[i * 4 + 3] = 255;
    }
    triangles[corrupt * 4] = 1;
    auto* f = std::tmpfile();
    TEST_ASSERT(f, "open grouped page test file");
    auto file = std::make_shared<rhi::DagPageFile>(f, sizeof(refs) + sizeof(triangles));
    TEST_ASSERT(std::fwrite(refs, sizeof(u32), n, f) == n &&
                std::fwrite(triangles, 1, sizeof(triangles) - 1, f) == sizeof(triangles) - 1 &&
                !std::fflush(f) && rhi::DagPageSource::Initialize(dag, file, 0, n, sizeof(triangles), n),
                "valid metadata with one bad triangle and missing final padding");
    DagGeometryStream stream;
    for (u32 i = 0; i < n; ++i) stream.pages.push_back({dag.page_source, i, i, i * 4, 0, {}, 0});
    DagCompactCut sparse;
    sparse.resident.assign(n, 1);
    sparse.resident[corrupt] = sparse.resident.back() = 0;
    TEST_ASSERT(stream.ReadGroups(sparse) && !sparse.coldBatch && sparse.reads == n - 2 &&
                sparse.bytesRead == (n - 2) * 8 && sparse.pageBytes == sparse.bytesRead,
                "read only requested pages across gaps and run limits");
    const auto* kept = stream.pages[6].payload.indices.data();
    for (u32 i = 0; i < n; ++i) {
        auto& payload = stream.pages[i].payload;
        if (sparse.resident[i]) {
            TEST_ASSERT(payload.indices.size() == 1 && payload.indices[0] == i &&
                        payload.triangles.size() == 4 && payload.triangles[3] == 255,
                        "each scatter target owns its exact page");
            if (i != 6) payload = {};
        } else TEST_ASSERT(payload.indices.empty(), "do not bridge a missing page");
    }
    DagCompactCut all;
    all.resident.assign(n, 1);
    TEST_ASSERT(!stream.ReadGroups(all) && all.failedGroup == corrupt &&
                stream.pages[corrupt].payload.indices.empty() && stream.pages.back().payload.indices.empty() &&
                stream.pages[6].payload.indices.data() == kept, "isolate failed groups and preserve cache hits");
    DagCompactCut retry;
    retry.resident = sparse.resident;
    TEST_ASSERT(stream.ReadGroups(retry) && !retry.reads && retry.pageBytes == sparse.pageBytes,
                "valid siblings survive a failed run");
    return TestResult::Passed;
}

static TestResult TestDagUploadLifetime() {
    // Neither size is a page multiple. Exercise heap-to-mapping moves,
    // replacement, and the release path used to abandon a partial repack.
    constexpr size_t count = 100003;
    DagIndexPayload payload;
    for (const size_t n : {count * 12, count}) {
        payload.Allocate(n / 4, n);
        TEST_ASSERT(std::all_of(payload.triangles.begin(), payload.triangles.end(),
                    [](u8 v) { return v == 0; }), "triangle padding is clear at both allocation sizes");
        payload.indices.back() = 42;
        payload.triangles.back() = 7;
        DagIndexPayload moved = std::move(payload);
        TEST_ASSERT(moved.indices.back() == 42 && moved.triangles.back() == 7,
                    "index and triangle spans follow storage across moves");
        payload = std::move(moved);
    }
    DagCompactCut cut;
    cut.positionStorage = AllocateDagStaging<DagPosition>(count);
    cut.elementStorage = AllocateDagStaging<DagVertexElement>(count);
    cut.positionStorage[0].x = 1.5f;
    cut.positionStorage[count - 1].z = 2.5f;
    cut.elementStorage[count - 1].normal = 123;
    DagCompactCut next;
    next.positionStorage = AllocateDagStaging<DagPosition>(3);
    TEST_ASSERT(!next.positionStorage.get_deleter().mappedBytes, "small patch uses the heap");
    next = std::move(cut);
    TEST_ASSERT(!cut.positionStorage && !cut.elementStorage && next.positionStorage[0].x == 1.5f &&
                next.positionStorage[count - 1].z == 2.5f && next.elementStorage[count - 1].normal == 123,
                "moving a cut transfers the full upload allocation");
    next.elementStorage.reset();
    next.positionStorage = AllocateDagStaging<DagPosition>(7);
    TEST_ASSERT(!next.elementStorage && !next.positionStorage.get_deleter().mappedBytes,
                "releasing a dense cut leaves no mapping on the replacement");
    return TestResult::Passed;
}

static TestResult TestDagWidenVertexGaps() {
    // In offset order, two small meshes surround a 1000-row opening.
    // A second, 500-row gap can hold a relocated neighbour.
    DagResidentLayout base;
    base.capacity.vertex = 6400;
    base.meshes.resize(5);
    auto range = [&](u32 mesh, u32 offset, u32 count) {
        base.meshes[mesh].offset.vertex = offset;
        base.meshes[mesh].count.vertex = count;
    };
    range(0, 1000, 1000);
    range(1, 2000, 64);
    range(2, 936, 64);
    range(3, 0, 936);
    range(4, 2064, 3836);
    std::vector<u8> dirty{1,0,0,0,0};
    const std::vector<u8> donor{0,1,1,1,1};
    auto next = base;
    next.meshes[0].count.vertex = 1050;
    next.live.vertex = 5950;
    std::vector<u32> order{0};
    TEST_ASSERT(!PlaceDagPatches(next, dirty, order, {&DagRegion::vertex}), "largest gap is too small");
    base.live.index = 6400;
    DagGeometryStream::WidenVertexGaps(base, donor, dirty, 6500);
    TEST_ASSERT(!dirty[1] && !dirty[2], "small changes keep all unchanged neighbours in place");
    DagGeometryStream::WidenVertexGaps(base, donor, dirty, 6600);
    TEST_ASSERT(dirty[2] && !dirty[1] && !dirty[3] && !dirty[4],
                "only one neighbour fits the relocation budget");
    order.push_back(2);
    TEST_ASSERT(PlaceDagPatches(next, dirty, order, {&DagRegion::vertex}) &&
                next.meshes[0].offset.vertex == 936 && next.meshes[2].offset.vertex == 5900,
                "a donor copy frees space for an incremental update");
    dirty = {1,0,0,0,0};
    DagGeometryStream::WidenVertexGaps(base, {0,1,0,1,1}, dirty, 6600);
    TEST_ASSERT(!dirty[2] && dirty[1], "never relocate a neighbour requiring new attribute reads");
    return TestResult::Passed;
}

static TestResult TestDagFragmentedPatch() {
    PagedDagFixture f;
    TEST_ASSERT(f.Init(), "file-backed mesh pair");
    auto& s = f.stream;
    const std::vector<u32> partial{0, 1, 1, 1}, all(4, 1);
    const auto dense = s.Build(f.headers, all, 1);
    TEST_ASSERT(dense.valid && dense.layout, "full reference");
    // The second mesh splits the remaining space into two gaps. Total
    // free space fits the missing detail, but neither gap fits the mesh.
    for (auto field : {&DagRegion::index, &DagRegion::triangle, &DagRegion::vertex}) {
        const auto coarse = s.Build(f.headers, partial, 2);
        TEST_ASSERT(coarse.valid && coarse.layout && s.pages[0].payload.indices.empty(),
                    "evict the first mesh's leaf page");
        auto spare = std::make_shared<DagResidentLayout>(*coarse.layout);
        spare->capacity = dense.layout->live;
        for (auto f0 : {&DagRegion::index, &DagRegion::triangle, &DagRegion::vertex})
            if (f0 != field) spare->meshes[1].offset.*f0 = dense.layout->meshes[1].offset.*f0;
        const auto rebuilt = s.Build(f.headers, all, 3, spare);
        DagTestBank bank;
        TEST_ASSERT(rebuilt.valid && rebuilt.repack && !rebuilt.base && rebuilt.reads == 1 &&
                    spare->resident == partial && bank.Apply(rebuilt) && bank.Matches(rebuilt, dense),
                    "one page read survives a fragmented spare and dense retry");
        if (field != &DagRegion::vertex)
            TEST_ASSERT(rebuilt.vertexReadBytes == dense.vertexReadBytes,
                        "reject index or triangle fragmentation before fetching vertex rows");
    }
    return TestResult::Passed;
}

static TestResult TestDagPagedRecovery() {
    PagedDagFixture f;
    TEST_ASSERT(f.Init(), "create file-backed meshes");
    auto& s = f.stream;
    const std::vector<u32> roots{0, 1, 0, 1}, all{1, 1, 1, 1};
    const auto small = s.Build(f.headers, roots, 1);
    TEST_ASSERT(small.valid && small.layout, "build the initial root-only bank");
    s.cancel = true;
    const auto cancelled = s.Build(f.headers, all, 2, small.layout);
    s.cancel = false;
    TEST_ASSERT(cancelled.cancelled && !cancelled.valid && !cancelled.reads, "cancel before issuing page reads");
    s.pages[0].local = 2;
    const auto missing = s.Build(f.headers, all, 3, small.layout);
    TEST_ASSERT(!missing.valid && missing.failedGroup == 0 && s.pages[0].payload.indices.empty(),
                "a missing group cannot seed the cache with a partial read");
    // Batched reads may complete other groups even when one is missing.
    const u32 retryReads = s.pages[2].payload.indices.empty() ? 2u : 1u;
    s.pages[0].local = 0;
    const auto grown = s.Build(f.headers, all, 4, small.layout);
    DagTestBank bank;
    TEST_ASSERT(grown.valid && grown.repack && !grown.base && grown.reads == retryReads &&
                grown.patches.size() == 2 && !grown.reusedMeshes && small.layout->resident == roots &&
                bank.Apply(grown) && bank.Matches(grown, s.Build(f.headers, all, 5)),
                "a small bank repacks all meshes without modifying the published layout");
    auto dense = *grown.layout;
    const auto live = dense.live;
    // Small fixture streams round the normal growth reserve down to zero.
    dense.capacity = {live.index + 4, live.triangle + 4, live.vertex + 4};
    TEST_ASSERT(dense.FitsDense(live) &&
                !dense.FitsDense({live.index - 1, live.triangle, live.vertex}) &&
                !dense.FitsDense({live.index, live.triangle - 4, live.vertex}) &&
                !dense.FitsDense({live.index, live.triangle, live.vertex - 1}),
                "dense reuse needs each live stream, not the optional growth reserve");
    TEST_ASSERT(!s.Build(f.headers, {1, 0, 1, 1}, 6, grown.layout).valid,
                "a cut without a required SDF root is never published");

    PagedDagFixture broken;
    TEST_ASSERT(broken.Init(2, true), "truncate the last element of the second mesh");
    const auto base = broken.stream.Build(broken.headers, roots, 1);
    TEST_ASSERT(base.valid, "unused vertex pages need not be readable");
    const auto failed = broken.stream.Build(broken.headers, all, 2, base.layout);
    TEST_ASSERT(!failed.valid && !failed.cancelled && failed.failedGroup == 2 && base.layout->resident == roots,
                "a short attribute read after staging the first mesh invalidates the entire update");
    return TestResult::Passed;
}

static TestResult TestDagRetiredBankSelection() {
    DagGeometryStream s;
    // The policy only needs source ownership, layout sizes and residency.
    // Four groups share one remap. Each remaining mesh has two groups.
    s.meshes.resize(3);
    s.pages.resize(8);
    for (u32 i = 0; i < s.pages.size(); ++i)
        s.pages[i].sourceIndex = i < 4 ? 0u : (i < 6 ? 1u : 2u);
    const std::vector<u32> target(8, 1);
    auto layout = [&](std::vector<u32> bits) {
        auto p = std::make_shared<DagResidentLayout>();
        p->resident = std::move(bits);
        p->meshes.resize(3);
        p->meshes[0].count = {1024, 1024, 512};
        p->meshes[1].count = {96, 96, 48};
        p->meshes[2].count = {12, 12, 6};
        return p;
    };
    auto a = layout({1, 1, 0, 1, 0, 1, 1, 1});
    auto b = layout({0, 0, 0, 1, 1, 1, 0, 1});
    auto exact = layout(target);
    auto tied = layout(b->resident);
    const auto prefer = [&](const auto& first, const auto& second, bool urgent) {
        return s.PreferSecond(*first, *second, target, urgent);
    };
    // A matches more bits, including three of the four in the largest
    // mesh. Neither can reuse that mesh. Only B can reuse the middle one.
    TEST_ASSERT(prefer(a, b, true) && !prefer(b, a, true),
                "only fully matching meshes contribute reusable bytes");
    TEST_ASSERT(!prefer(b, tied, true) && !prefer(a, exact, false),
                "ties keep FIFO and motion does not chase an exact target");

    constexpr u64 stable = 2u * rhi::MAX_FRAMES_IN_FLIGHT;
    s.requestedFrame = 100;
    s.ObservePublication(b);
    TEST_ASSERT(!prefer(b, a, false), "first publication only establishes the clock");
    for (u32 i = 0; i < 2; ++i) {
        s.requestedFrame += stable - 1;
        s.ObservePublication(b);
        TEST_ASSERT(!prefer(b, a, false), "short publication intervals do not accumulate");
    }
    s.requestedFrame += stable;
    s.ObservePublication(b);
    TEST_ASSERT(prefer(b, a, false) && !prefer(a, b, false) && !prefer(a, exact, false),
                "motion skips only the protected first bank at the inclusive threshold");
    TEST_ASSERT(prefer(b, tied, true) && !prefer(tied, b, true),
                "equal urgent scores spare the protected bank by identity");
    TEST_ASSERT(prefer(a, b, true) && !prefer(b, a, true),
                "more reusable bytes outweigh protection on an actual cut");

    s.requestedFrame += stable;
    s.ObservePublication(exact);
    TEST_ASSERT(!prefer(b, a, false) && prefer(exact, a, false),
                "a later stable publication replaces the protected bank");
    TEST_ASSERT(prefer(a, exact, true) && !prefer(exact, a, true),
                "an exact cut wins in either slot even when protected");
    const std::weak_ptr<const DagResidentLayout> witness = exact;
    exact.reset();
    TEST_ASSERT(witness.expired() && !prefer(b, a, false),
                "the policy neither owns a retired layout nor revives older protection");
    // Distinguish a genuine stop from a long gap between requests on a pan.
    auto view = s.requestedView;
    for (u64 i = 0; i < stable; ++i) {
        s.ObserveView(view, s.requestedFrame + 1, i, false);
        ++s.requestedFrame;
    }
    s.ObservePublication(a);
    s.requestedFrame += 3 * stable;
    s.ObservePublication(b);
    TEST_ASSERT(prefer(a, b, false), "motion cannot displace a stopped view even on a long quiet interval");
    a.reset();
    s.requestedFrame += stable;
    s.ObservePublication(b);
    TEST_ASSERT(prefer(b, tied, false), "expired protection admits the next quiet view");
    return TestResult::Passed;
}

static TestResult TestDagGuardShift() {
    using prism::math::set_elem;
    constexpr float margin = 1.1f, guard = margin - 1.f;
    prism::math::m4x4 previous{};
    for (u32 i = 0; i < 4; ++i) set_elem(previous, i, i, 1.f);
    set_elem(previous, 3, 0, 7.f);
    set_elem(previous, 3, 1, -3.f);
    auto current = previous;
    set_elem(current, 3, 2, 9.f);
    const auto shift = [&](const auto& from, const auto& to, u32 axis, float forward) {
        return DagGeometryStream::GuardShift(from, to, axis, 2.f, forward, guard, 0.f);
    };
    for (u32 axis : {0u, 1u}) for (float forward : {-1.f, 1.f}) {
        TEST_ASSERT(shift(previous, previous, axis, forward) == 0.f &&
                    shift(previous, current, axis, forward) == 0.f, "translation cannot steer the guard");
        for (float sign : {-1.f, 1.f}) {
            const auto rotated = [&](float sine) {
                auto view = current;
                const float cosine = std::sqrt(1.f - sine * sine);
                set_elem(view, axis, axis, cosine);
                set_elem(view, 2, 2, cosine);
                set_elem(view, axis, 2, sine);
                set_elem(view, 2, axis, -sine);
                return view;
            };
            const auto small = rotated(sign * 0.01f);
            const float expected = forward * sign * 0.025f;
            TEST_ASSERT(std::abs(shift(previous, small, axis, forward) - expected) < 1e-6f &&
                        std::abs(shift(small, previous, axis, forward) + expected) < 1e-6f &&
                        shift(previous, small, 1 - axis, forward) == 0.f,
                        "yaw and pitch steer only the incoming edge in either handedness");
            const float dx = shift(previous, rotated(sign * 0.8f), axis, forward);
            TEST_ASSERT(dx == forward * sign * guard && margin - dx >= 1.f && margin + dx >= 1.f,
                        "saturation preserves both edges of the current frustum");
            const auto offset = [&](float center) {
                return DagGeometryStream::GuardShift(previous, rotated(sign * 0.8f), axis, 2.f, forward, guard, center);
            };
            TEST_ASSERT(std::abs(offset(0.009f)) <= guard - 0.009f && offset(-0.009f) == offset(0.009f) &&
                        offset(0.2f) == 0.f, "a shifted lens keeps its share of the guard");
        }
    }
    return TestResult::Passed;
}

static TestResult TestDagInitialPublication() {
    PagedDagFixture f, truncated;
    TEST_ASSERT(f.Init(1) && truncated.Init(1, true), "create intact and truncated initial views");
    constexpr u64 root = 7, view = 8;
    const std::vector<u32> pinned{0, 1}, selected{1, 1};
    const auto check = [&](PagedDagFixture& fixture, const std::vector<u32>& bits, u64 generation,
                           u64 accepted, const std::vector<u64>& expected) {
        std::vector<u64> attempts;
        bool complete = true;
        const auto publish = [&](DagCompactCut&& cut) {
            if (!cut.valid) return false;
            attempts.push_back(cut.generation);
            const bool detailed = cut.generation == view;
            complete &= cut.resident == (detailed ? selected : pinned) &&
                        cut.positions.size() == (detailed ? 5u : 3u);
            return cut.generation == accepted;
        };
        const bool ok = fixture.stream.PublishInitial(fixture.headers, pinned, root, bits, generation, publish);
        return complete && attempts == expected && ok == (accepted != 0);
    };
    TEST_ASSERT(f.stream.PublishInitial(f.headers, pinned, root, selected, view,
        [&](DagCompactCut&& cut) { return cut.generation == root && cut.resident == pinned; }, true),
        "roots-first bypasses valid detail on the calling thread");
    TEST_ASSERT(check(f, selected, view, view, {view}), "publish a valid initial view without a root upload");
    TEST_ASSERT(check(f, selected, view, root, {view, root}), "failed detail upload retries the pinned cut");
    TEST_ASSERT(check(truncated, selected, view, root, {root}), "a short leaf read still allows valid roots");
    TEST_ASSERT(check(f, {}, view, root, {root}) && check(f, {1}, view, root, {root}) &&
                check(f, selected, root, root, {root}), "absent, incomplete or stale selection uses only roots");
    TEST_ASSERT(check(f, selected, view, 0, {view, root}) && check(f, {}, root, 0, {root}),
                "a rejected root upload fails initialization");
    return TestResult::Passed;
}

static TestResult TestDagMotionDeferral() {
    DagGeometryStream s;
    constexpr u64 start = 100, limit = rhi::MAX_FRAMES_IN_FLIGHT - 1;
    const auto defer = [&](u64 frame) { return s.DeferMotion(frame, true); };
    s.turning = true;
    TEST_ASSERT(!defer(0), "an unset publication clock cannot delay motion");
    s.lastPublication = start;
    TEST_ASSERT(!defer(start - 1) && defer(start) && defer(start + limit - 1) && !defer(start + limit),
                "motion deferral has an inclusive start and an exclusive in-flight limit");
    TEST_ASSERT(!s.DeferMotion(start, false),
                "early slot completion bypasses deferral");
    s.turning = false;
    TEST_ASSERT(!defer(start), "a stationary view is never deferred");
    s.turning = true;
    s.hint.holding = true;
    TEST_ASSERT(!defer(start), "a held camera hint is never deferred");
    s.hint.holding = false;
    s.cutFrame = start;
    TEST_ASSERT(!defer(start), "an unannounced cut bypasses motion deferral");
    s.turning = false;
    s.lastChange = start;
    std::vector<u32> bits(1024, 0);
    prism::utl::vector<u32> active(1024, 0);
    bits.front() = 1;
    auto coalesce = [&](u64 frame) { return s.CoalesceSmallChange(frame, bits, active); };
    TEST_ASSERT(!coalesce(start) && coalesce(start + 1) && !coalesce(start + s.QuietFrames),
                "only moving non-cut views may coalesce until demand settles");
    s.heldFrames = 1;
    TEST_ASSERT(!coalesce(start + 1), "a stop flushes even the smallest update");
    s.heldFrames = 0;
    bits[1] = bits[2] = 1;
    TEST_ASSERT(!coalesce(start + 1), "larger changes go directly to the worker");
    bits[2] = 0;
    s.lastChange = start + 2 * s.QuietFrames;
    TEST_ASSERT(coalesce(s.lastChange) && !coalesce(s.lastChange + 1),
                "changing demand cannot defer a small patch indefinitely");
    return TestResult::Passed;
}

static TestResult TestDagFirstCutPublication() {
    DagGeometryStream s;
    DagCompactCut cut;
    auto job = [&](u64 generation, std::promise<DagCompactCut>& jobPromise) {
        s.pendingGeneration = generation;
        s.pending = jobPromise.get_future();
    };
    auto finish = [](std::promise<DagCompactCut>& p, u64 generation) {
        DagCompactCut result;
        result.generation = generation;
        result.valid = true;
        p.set_value(std::move(result));
    };
    int queued = 0;
    const auto writable = [] { return true; };
    const auto queue = [&] { ++queued; };
    s.MarkView(1, 11, true);
    TEST_ASSERT(!s.IsCut(1, 11), "initial root publication has no camera-cut wait");
    s.MarkView(2, 12, false);
    TEST_ASSERT(!s.IsCut(2, 12), "ordinary movement stays nonblocking");
    std::promise<DagCompactCut> old, current;
    job(12, old);
    s.mappedTriangles = std::make_shared<u8>(1);
    finish(old, 12);
    s.discardPending = true;
    s.MarkView(3, 13, true);
    TEST_ASSERT(s.IsCut(3, 13) && !s.IsCut(4, 13) && !s.IsCut(3, 12),
                "a deadline belongs to a single cull and requested generation");
    const auto deadline = s.cutDeadline;
    const auto replace = [&] {
        ++queued;
        job(13, current);
        finish(current, 13);
    };
    TEST_ASSERT(s.TakePrepared(3, 13, cut, writable, replace) && queued == 1 &&
                cut.valid && cut.generation == 13 && !s.pending.valid() && !s.discardPending &&
                !s.mappedTriangles && s.cutDeadline == deadline, "cancelled work and its replacement finish in one cull");
    std::promise<DagCompactCut> slow;
    job(14, slow);
    s.mappedTriangles = std::make_shared<u8>(2);
    s.MarkView(4, 14, true);
    s.cutDeadline = DagGeometryStream::Clock::now() - std::chrono::seconds(1);
    TEST_ASSERT(!s.TakePrepared(4, 14, cut, writable, queue) && s.pending.valid() &&
                cut.generation == 13 && queued == 1, "deadline keeps the previous cut and pending I/O");
    finish(slow, 14);
    TEST_ASSERT(!s.TakePrepared(4, 14, cut, writable, queue) && s.pending.valid(),
                "an already expired deadline cannot accept a late notification");
    s.MarkView(5, 14, false);
    TEST_ASSERT(!s.TakePrepared(5, 14, cut, [] { return false; }, queue) && s.pending.valid() &&
                s.mappedTriangles && cut.generation == 13, "a ready worker cannot publish into a busy bank");
    TEST_ASSERT(s.TakePrepared(5, 14, cut, writable, queue) && cut.generation == 14 && !s.mappedTriangles,
                "the same result can be collected after the bank retires");
    s.hint.holding = true;
    s.MarkView(6, 15, true);
    std::promise<DagCompactCut> hint;
    job(15, hint);
    finish(hint, 15);
    TEST_ASSERT(!s.IsCut(6, 15) && !s.TakePrepared(6, 15, cut, writable, queue) &&
                s.pending.valid(), "do not publish or wait for a future view");
    s.hint.holding = false;
    s.MarkView(7, 16, true);
    TEST_ASSERT(!s.TakePrepared(7, 16, cut, writable, queue) && queued == 2 &&
                !s.pending.valid() && cut.generation == 14,
                "even an already finished, obsolete hint cannot reach a different destination");
    std::promise<DagCompactCut> stale;
    s.MarkView(8, 17, true);
    job(16, stale);
    s.discardPending = true;
    s.cutDeadline = DagGeometryStream::Clock::now();
    TEST_ASSERT(!s.TakePrepared(8, 17, cut, writable, queue) && s.pending.valid() &&
                s.discardPending && queued == 2, "a slow cancellation cannot extend the cut deadline");
    finish(stale, 16);
    s.MarkView(9, 18, true);
    TEST_ASSERT(!s.TakePrepared(9, 18, cut, writable, queue) && queued == 3 &&
                cut.generation == 14 && !s.discardPending, "consecutive cuts discard the superseded request");
    return TestResult::Passed;
}

static TestResult TestDagPatchPacking() {
    // Every tail length, including a non-vector-aligned start. Neighbor
    // patches must stay intact even when a shared bank has a nonzero base.
    alignas(16) u32 refs[67];
    for (u32 count = 0; count <= 65; ++count) {
        for (u32 i = 0; i < 67; ++i) refs[i] = i;
        DagGeometryStream::RebaseIndices(refs + 1, count, 0);
        DagGeometryStream::RebaseIndices(refs + 1, count, 0x80000000u);
        for (u32 i = 0; i < 67; ++i)
            TEST_ASSERT(refs[i] == i + (i && i <= count ? 0x80000000u : 0u),
                        "rebase exactly the requested indices");
    }
    for (u32 stride : {20u, 24u}) {
        u8 src[25];
        const u32 words[] = {0xa1b2c3d4u, 0x12345678u, 0x9abcdef0u, 0xffffffffu};
        const float uv[] = {0.75f, -2.5f};
        std::memcpy(src + 1, words, sizeof(words));
        std::memcpy(src + 1 + stride - sizeof(uv), uv, sizeof(uv));
        DagVertexElement dst{};
        dst.padding = UINT32_MAX;
        PackDagElement(dst, src + 1, stride);
        TEST_ASSERT(dst.colorTSign == words[0] && dst.normal == 0x56781234u &&
                    dst.tangent == 0xdef09abcu && dst.padding == 0 &&
                    !std::memcmp(&dst.uv, uv, sizeof(uv)), "pack all fields and clear padding");
    }
    return TestResult::Passed;
}

static TestResult TestDagBatchRequests() {
    MockRHIDeviceForStreaming device;
    NaniteStreamingManager single, batch, combined;
    NaniteStreamingConfig cfg;
    cfg.enable_dag_streaming = true;
    cfg.dag_payload_budget_bytes = 20;
    for (auto* manager : {&single, &batch, &combined}) {
        if (!manager->Initialize(&device, cfg)) return TestResult::Failed;
        for (u32 i = 0; i < 3; ++i)
            if (!manager->RegisterDagGroup(i, 7, i, i == 2, 10, i == 2)) return TestResult::Failed;
    }
    DagGroupRequest requests[] = {{0, 1}, {1, 4}, {0, 8}, {0, 2}, {99, 99}};
    for (u64 frame = 1; frame <= 3; ++frame) {
        if (frame == 2) requests[1].priority = 9;
        for (auto r : requests) single.RequestDagGroup(r.global_group, r.priority);
        if (batch.RequestDagGroupsBatch(requests) != 2) return TestResult::Failed;
        bool changed = false;
        u32 bits[3]{};
        const u64 generation = combined.SubmitDagRequestsAndProcess(frame, requests, &changed, bits);
        if (!bits[2] || bits[0] != (frame == 1) || bits[1] != (frame != 1)) return TestResult::Failed;
        if (single.ProcessDagResidency(frame) != changed || batch.ProcessDagResidency(frame) != changed ||
            changed != (frame != 3) || generation != single.DagResidencyGeneration() ||
            generation != batch.DagResidencyGeneration()) return TestResult::Failed;
        for (u32 i = 0; i < 3; ++i)
            if (single.IsDagGroupResident(i) != batch.IsDagGroupResident(i) ||
                single.IsDagGroupResident(i) != combined.IsDagGroupResident(i) ||
                combined.IsDagGroupResident(i) != (i == 2 || i == (frame == 1 ? 0 : 1)))
                return TestResult::Failed;
    }
    return TestResult::Passed;
}

int main() {
    TestSuite suite("NaniteStreamingManager");
    suite.AddTestCase(TestCase("DagBatchRequests", TestDagBatchRequests));
    suite.AddTestCase(TestCase("DagPatchPacking", TestDagPatchPacking));
    suite.AddTestCase(TestCase("DagRetiredBankSelection", TestDagRetiredBankSelection));
    suite.AddTestCase(TestCase("DagGuardShift", TestDagGuardShift));
    suite.AddTestCase(TestCase("DagInitialPublication", TestDagInitialPublication));
    suite.AddTestCase(TestCase("DagMotionDeferral", TestDagMotionDeferral));
    suite.AddTestCase(TestCase("DagFirstCutPublication", TestDagFirstCutPublication));
    suite.AddTestCase(TestCase("DagCutHint", []() -> TestResult {
        DagViewHint hint{};
        auto other = hint.target;
        prism::math::set_elem(other, 3, 0, 9.f);
        auto select = [&](const auto& view, bool cut, bool hold, bool discontinuity) {
            return hint.Select(view, cut) == hold && cut == discontinuity;
        };
        hint.remaining = 2;
        if (!select(other, false, true, true) || !select(hint.target, false, false, true) ||
            !select(other, false, false, false)) return TestResult::Failed;
        hint.remaining = 1;
        if (!select(other, false, true, true) || !select(other, false, false, true) ||
            !select(other, false, false, false)) return TestResult::Failed;
        hint.remaining = 4;
        if (!select(other, false, true, true) || !select(other, true, false, true) ||
            hint.remaining) return TestResult::Failed;
        hint.remaining = 3;
        if (!select(other, false, true, true)) return TestResult::Failed;
        hint.remaining = 0;
        return select(other, false, false, true) ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("DagLeasedGeometry", TestDagLeasedGeometry));
    suite.AddTestCase(TestCase("DagMetadataUpload", TestDagMetadataUpload));
    suite.AddTestCase(TestCase("DagPagedPatches", TestDagPagedPatches));
    suite.AddTestCase(TestCase("DagMixedCuts", TestDagMixedCuts));
    suite.AddTestCase(TestCase("DagPagedBatch", TestDagPagedBatch));
    suite.AddTestCase(TestCase("DagAttributeWindow", TestDagAttributeWindow));
    suite.AddTestCase(TestCase("DagStaticBankRefill", TestDagStaticBankRefill));
    suite.AddTestCase(TestCase("DagAdjacentReads", TestDagAdjacentReads));
    suite.AddTestCase(TestCase("DagUploadLifetime", TestDagUploadLifetime));
    suite.AddTestCase(TestCase("DagWidenVertexGaps", TestDagWidenVertexGaps));
    suite.AddTestCase(TestCase("DagFragmentedPatch", TestDagFragmentedPatch));
    suite.AddTestCase(TestCase("DagPagedRecovery", TestDagPagedRecovery));
    suite.AddTestCase(TestCase("DagMeshletPoolPolicy", TestDagMeshletPoolPolicy));
    suite.AddTestCase(TestCase("DagCompactCut", []() -> TestResult {
        return TestDagCompactCut() ? TestResult::Passed : TestResult::Failed;
    }));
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
    suite.AddTestCase(TestCase("DagGroupPinAndBudgetEviction", []() -> TestResult {
        return test_dag_group_pin_and_budget_eviction() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("DagGroupWaterlineKeepsRequested", []() -> TestResult {
        return test_dag_group_waterline_keeps_requested() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("DagDependencyClosureAndRevisit", []() -> TestResult {
        return test_dag_dependency_closure_and_revisit() ? TestResult::Passed : TestResult::Failed;
    }));
    suite.AddTestCase(TestCase("DagGroupFullFitPromotesAll", []() -> TestResult {
        return test_dag_group_full_fit_promotes_all() ? TestResult::Passed : TestResult::Failed;
    }));
    
    Engine::Test::TestStats stats = suite.RunAllTests();
    std::cout << "\n=== Test Summary ===\n";
    std::cout << "Total: " << stats.totalTests << "\n";
    std::cout << "Passed: " << stats.passedTests << "\n";
    std::cout << "Failed: " << stats.failedTests << "\n";
    std::cout << "Skipped: " << stats.skippedTests << "\n";
    return stats.failedTests > 0 ? 1 : 0;
}

/**
 * @file TestRHIDeviceFactory.cpp
 * @brief RHI 设备被动分发器端到端验证
 * @details 验证 CreateRHIDevice/DestroyRHIDevice 能正常工作。
 *          覆盖：Metal 平台创建+销毁、未实现平台返回 nullptr、未知平台返回 nullptr。
 * @author GameEngine VulkanCPP Team
 * @date 2026-06-16
 */

#include "../../TestFramework.h"
#include "../../Graphics/MockStreamingDevice.h"
#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHIGpuMesh.h"
#include "Content/ContentToEngine.h"
#include <cstdio>
#if defined(__APPLE__)
#include "Graphics/RHI/Platforms/Metal/MetalDevice.h"
#endif

using namespace prism::graphics::rhi;
using namespace Engine::Test;

namespace {
struct RegistrySnapshot {
    const size_t count = g_deviceManager.GetDeviceCount();
    RHIDeviceBase* const active = g_deviceManager.GetActiveDevice();

    bool Restored() const {
        return g_deviceManager.GetDeviceCount() == count && g_deviceManager.GetActiveDevice() == active;
    }

    bool CheckAndDestroy(RHIDeviceBase* device) const {
        const bool registered = g_deviceManager.GetDeviceCount() == count + 1 &&
                                g_deviceManager.GetActiveDevice() == device;
        DestroyRHIDevice(device);
        return registered && Restored();
    }
};

// No adapter needed. Give the retiring device two separate registrations,
// leave a hole in the ID sequence and keep two other devices alive.
TestResult TestDestroyRegisteredDevice() {
    using MockDevice = primal::graphics::MockRHIDeviceForStreaming;
    auto& manager = g_deviceManager;
    const RegistrySnapshot before;
    for (const bool retireActive : {false, true}) {
        MockDevice older, newer;
        auto* retiring = new MockDevice;
        const auto first = manager.RegisterDevice(retiring);
        const auto oldId = manager.RegisterDevice(&older);
        const auto hole = manager.RegisterDevice(retiring);
        manager.UnregisterDevice(hole);
        const auto penultimate = manager.RegisterDevice(retireActive ? &newer : retiring);
        const auto last = manager.RegisterDevice(retireActive ? retiring : &newer);
        const auto alias = retireActive ? last : penultimate;
        const auto newId = retireActive ? penultimate : last;
        const bool ready = manager.GetRegistrationId(retiring) == alias &&
                           manager.GetRegistrationId(&older) == oldId &&
                           manager.GetDeviceCount() == before.count + 4 &&
                           manager.GetDevice(hole) == nullptr && manager.GetDevice(first) == retiring &&
                           manager.GetDevice(alias) == retiring && manager.GetDevice(oldId) == &older &&
                           manager.GetDevice(newId) == &newer &&
                           manager.GetActiveDevice() == (retireActive ? retiring : &newer);

        DestroyRHIDevice(retiring);
        const bool removed = !manager.GetDevice(first) && !manager.GetDevice(alias);
        const bool preserved = manager.GetDeviceCount() == before.count + 2 &&
                               manager.GetDevice(oldId) == &older && manager.GetDevice(newId) == &newer &&
                               manager.GetActiveDevice() == &newer && older.IsValid() && newer.IsValid();
        // Remove any leftover test IDs before reporting a failure on old builds.
        manager.UnregisterDevice(alias);
        manager.UnregisterDevice(first);
        manager.UnregisterDevice(newId);
        const bool ordered = manager.GetActiveDevice() == &older &&
                             manager.GetRegistrationId(&newer) == 0 &&
                             manager.GetRegistrationId(&older) == oldId;
        manager.UnregisterDevice(oldId);

        TEST_ASSERT(ready, "Expected two registrations and a retired ID");
        TEST_ASSERT(removed, "Destroyed device is still registered");
        TEST_ASSERT(preserved && ordered, "Destroy modified the surviving devices or their order");
        TEST_ASSERT(before.Restored(), "Device registry did not return to its original state");
    }
    return TestResult::Passed;
}
TestResult TestIdleMeshRelease() {
    struct UploadDevice : primal::graphics::MockRHIDeviceForStreaming {
        RHIPlatform GetPlatform() const override { return RHIPlatform::Dawn; }
        bool WaitIdleConfirmed() const override { return true; }
    } device;
    RHIMeshAsset asset{};
    asset.position_buffer.resize(36);
    asset.element_buffer.resize(12);
    asset.index_buffer.resize(6);
    asset.index_size = 2;
    asset.num_vertices = asset.num_indices = 3;
    auto id = g_deviceManager.RegisterDevice(&device);
    RHIGpuMesh source;
    const bool loaded = source.Initialize(device, asset) && device.bufferStorage_.size() == 3;
    RHIGpuMesh owner(std::move(source));
    const bool moved = owner.IsValid() && !source.IsValid();
    owner.ReleaseAfterIdle(device);
    const bool released = device.bufferStorage_.empty() && !owner.IsValid();

    // Even an identical pointer must not release handles in a different registration.
    const bool reloaded = owner.Initialize(device, asset);
    g_deviceManager.UnregisterDevice(id);
    id = g_deviceManager.RegisterDevice(&device);
    owner.ReleaseAfterIdle(device);
    const bool untouched = device.bufferStorage_.size() == 3;
    // The second buffer fails before the mesh enters the cache.
    device.failAt = device.createCalls + 2;
    const bool rejected = !source.Initialize(device, asset) && !source.IsValid();
    source.ReleaseAfterIdle(device);
    device.failAt = device.createCalls + 2;
    const auto geometry = prism::content::register_mesh_asset(asset);
    const auto part = prism::content::get_rhi_mesh_id(geometry);
    const bool rolledBack = !prism::content::get_rhi_gpu_mesh(part) && device.bufferStorage_.size() == 3;
    prism::content::destroy_mesh_after_idle(geometry, device);
    g_deviceManager.UnregisterDevice(id);
    TEST_ASSERT(loaded && released && reloaded && !device.doubleDestroy, "Idle mesh buffers not released exactly once");
    TEST_ASSERT(untouched, "Retired mesh touched the replacement device");
    TEST_ASSERT(moved && rejected, "Mesh validity must follow completed uploads and ownership");
    TEST_ASSERT(rolledBack, "Failed mesh upload retained its first buffer");
    return TestResult::Passed;
}
} // namespace

// 验证 Metal 平台能创建非空 device，且原生 MTL::Device* 可访问。
// 2026-11-03 修正非 APPLE 语义：Metal 后端只在 __APPLE__ 编译，Windows/
// Linux 上 CreateRHIDevice(Metal) 必然返回 nullptr——旧版在此直接断言非空
// → 非 Apple 平台必 FAIL。平台门内运行，非平台 = SKIP 计数（不是失败）。
TestResult TestCreateMetalDevice() {
#if defined(__APPLE__)
    DeviceDesc desc;
    desc.platform = RHIPlatform::Metal;
    desc.enableDebug = false;

    const RegistrySnapshot before;
    RHIDeviceBase* device = CreateRHIDevice(desc);
    TEST_ASSERT(device != nullptr, "CreateRHIDevice(Metal) should return non-null");

    // 验证是真正的 MetalDevice 实例
    auto* metalDevice = dynamic_cast<MetalDevice*>(device);
    const bool initialized = metalDevice && metalDevice->GetNativeDevice();
    TEST_ASSERT(before.CheckAndDestroy(device), "Metal factory registration leaked or displaced a device");
    TEST_ASSERT(initialized, "Expected an initialized native Metal device");
    return TestResult::Passed;
#else
    return TestResult::Skipped;  // Metal 后端仅 __APPLE__ 编译（工厂 nullptr 路径由下例覆盖）
#endif
}

// 验证未实现的后端返回 nullptr
TestResult TestUnimplementedBackendsReturnNull() {
    DeviceDesc desc;
    desc.enableDebug = false;

    // R9：D3D12 段提前到 Vulkan 段之前。八测实证 Windows 上"没到达任何
    // 输出"（挂点在 main 之前的 DLL 装载期，F4a/F4b 修复对象）；交换后
    // 即便 Vulkan loader 静态初始化挂死，D3D12 段（Windows 被测目标）的
    // 结果也先落日志。两段 desc 各自独立重设，顺序无语义耦合。
    desc.platform = RHIPlatform::D3D12;
#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12
    // F0-9（D3D12 M0）：Windows + ENABLE_D3D12 时工厂应实例化 D3D12Device
    // 最小闭环（此分支在 macOS 不编译；本文件由 UnitTests CMake 在
    // WIN32+ENABLE_D3D12 时传 ENABLE_D3D12=1 宏）。
    // R8 埋点（超时定位）：每步一行带 flush 的 stdout，ctest 超时时日志
    // 尾部即挂起步骤。
    std::cout << "[FactoryTest] step 1: CreateRHIDevice(D3D12) enter" << std::endl;
    const RegistrySnapshot beforeD3D12;
    RHIDeviceBase* d3d = CreateRHIDevice(desc);
    std::cout << "[FactoryTest] step 2: CreateRHIDevice(D3D12) returned "
              << (d3d ? "non-null" : "null") << std::endl;
    TEST_ASSERT(d3d != nullptr, "D3D12 backend should return non-null when ENABLE_D3D12 is defined on Windows");
    TEST_ASSERT(beforeD3D12.CheckAndDestroy(d3d), "D3D12 factory registration leaked or displaced a device");
    std::cout << "[FactoryTest] step 3: D3D12 device destroyed" << std::endl;
#else
    TEST_ASSERT(CreateRHIDevice(desc) == nullptr, "D3D12 backend should return nullptr (not implemented)");
#endif

    desc.platform = RHIPlatform::Vulkan;
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    std::cout << "[FactoryTest] step 4: CreateRHIDevice(Vulkan) enter" << std::endl;
    const RegistrySnapshot beforeVulkan;
    RHIDeviceBase* vk = CreateRHIDevice(desc);
    std::cout << "[FactoryTest] step 5: CreateRHIDevice(Vulkan) returned "
              << (vk ? "non-null" : "null") << std::endl;
    TEST_ASSERT(vk != nullptr, "Vulkan backend should return non-null when ENABLE_VULKAN is defined");
    TEST_ASSERT(beforeVulkan.CheckAndDestroy(vk), "Vulkan factory registration leaked or displaced a device");
    std::cout << "[FactoryTest] step 6: Vulkan device destroyed" << std::endl;
#else
    TEST_ASSERT(CreateRHIDevice(desc) == nullptr, "Vulkan backend should return nullptr when ENABLE_VULKAN is undefined");
#endif

    desc.platform = RHIPlatform::Dawn;
    TEST_ASSERT(CreateRHIDevice(desc) == nullptr, "Dawn backend should return nullptr (not implemented)");

    return TestResult::Passed;
}

// 验证 Unknown 平台返回 nullptr
TestResult TestUnknownPlatformReturnsNull() {
    DeviceDesc desc;
    desc.platform = RHIPlatform::Unknown;
    TEST_ASSERT(CreateRHIDevice(desc) == nullptr, "Unknown platform should return nullptr");
    return TestResult::Passed;
}

// 验证 DestroyRHIDevice(nullptr) 安全（不崩溃）
TestResult TestDestroyNullIsSafe() {
    DestroyRHIDevice(nullptr);
    return TestResult::Passed;
}

// 注册测试套件
void RegisterRHIDeviceFactoryTests() {
    auto suite = std::make_shared<TestSuite>("RHIDeviceFactoryTests");
    suite->AddTestCase(TestCase("DestroyRegisteredDevice", TestDestroyRegisteredDevice));
    suite->AddTestCase(TestCase("IdleMeshRelease", TestIdleMeshRelease));
    suite->AddTestCase(TestCase("CreateMetalDevice", TestCreateMetalDevice));
    suite->AddTestCase(TestCase("UnimplementedBackendsReturnNull", TestUnimplementedBackendsReturnNull));
    suite->AddTestCase(TestCase("UnknownPlatformReturnsNull", TestUnknownPlatformReturnsNull));
    suite->AddTestCase(TestCase("DestroyNullIsSafe", TestDestroyNullIsSafe));

    TestRunner::RegisterTestSuite(suite);
}

#ifndef UNIT_TEST_LIB
int main() {
    // R9：main 第一行 stderr 打点（stderr 无缓冲、不依赖 stdio 缓冲刷新；
    // PRIMAL 日志的 ConsoleSink 同样直写 stderr——CoreLogStream.h 头注释）。
    // 八测实证 Windows 上 stdout 全丢（强杀时缓冲丢失）且"没到达任何输出"：
    // 若本行都不出现，挂点在 CRT/静态初始化/DLL 装载期（F4a/F4b 修复对象），
    // 而非任何测试代码。
    std::fprintf(stderr, "[FactoryTest] main enter\n");
    RegisterRHIDeviceFactoryTests();
    // 2026-11-03 修正：失败码传播（对齐 TestD3D12StateTracker M6 修法——
    // RunAllSuites 返回 TestStats，failedTests>0 → exit 1；不再恒 0）。
    Engine::Test::TestStats stats = TestRunner::RunAllSuites();
    return stats.failedTests == 0 ? 0 : 1;
}
#endif

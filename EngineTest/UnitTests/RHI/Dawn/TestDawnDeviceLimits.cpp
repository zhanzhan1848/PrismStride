#include "Engine/Graphics/RHI/Platforms/Dawn/DawnDeviceLimits.h"

#include <cassert>
#include <iostream>
#include <string>

using namespace primal::graphics::rhi;

static void TestSwiftShader4SlotClampsAndFlagsUnsupported() {
    DawnLimitValues swiftShader{};
    swiftShader.maxBufferSize = 256ull * 1024ull * 1024ull;
    swiftShader.maxStorageBufferBindingSize = 128ull * 1024ull * 1024ull;
    swiftShader.maxUniformBufferBindingSize = 64u * 1024u;
    swiftShader.maxStorageBuffersPerShaderStage = 8u;
    swiftShader.maxStorageTexturesPerShaderStage = 4u; // SwiftShader software cap
    swiftShader.maxTextureDimension3D = 2048u;

    const auto res = NegotiateDawnDeviceLimits(swiftShader, DefaultDesiredDawnLimits());
    assert(res.negotiated.maxStorageTexturesPerShaderStage == 4u);
    assert(res.capabilityUnsupported == true);
    assert(res.storageTextures8SlotSupported == false);
    assert(res.lowStorageTextureFallbackActive == true);
    assert(res.unsupportedLimits.size() == 1u);
    assert(std::string(res.unsupportedLimits[0].name) == "maxStorageTexturesPerShaderStage");
    assert(res.unsupportedLimits[0].requested == 8u);
    assert(res.unsupportedLimits[0].supported == 4u);

    const std::string log = res.FormatCapabilityUnsupportedLog("Google SwiftShader");
    assert(log.find("capability unsupported") != std::string::npos);
    assert(log.find("Google SwiftShader") != std::string::npos);
    assert(log.find("requested=8") != std::string::npos);
    assert(log.find("supported=4") != std::string::npos);
    assert(log.find("low-storage-texture fallback") != std::string::npos);
}

static void TestHardware8SlotPreservedWithoutDowngrade() {
    DawnLimitValues hardware{};
    hardware.maxBufferSize = 1024ull * 1024ull * 1024ull;
    hardware.maxStorageBufferBindingSize = 256ull * 1024ull * 1024ull;
    hardware.maxUniformBufferBindingSize = 64u * 1024u;
    hardware.maxStorageBuffersPerShaderStage = 16u;
    hardware.maxStorageTexturesPerShaderStage = 8u;
    hardware.maxTextureDimension3D = 2048u;

    const auto res = NegotiateDawnDeviceLimits(hardware, DefaultDesiredDawnLimits());
    assert(res.negotiated.maxStorageTexturesPerShaderStage == 8u);
    assert(res.negotiated.maxStorageBuffersPerShaderStage == 16u);
    assert(res.negotiated.maxBufferSize == 1024ull * 1024ull * 1024ull);
    assert(res.capabilityUnsupported == false);
    assert(res.storageTextures8SlotSupported == true);
    assert(res.lowStorageTextureFallbackActive == false);
    assert(res.unsupportedLimits.empty());
    assert(res.FormatCapabilityUnsupportedLog("Apple M4 Pro").empty());
}

static void TestMultipleLimitsClampedNeverExceedAdapter() {
    DawnLimitValues constrained{};
    constrained.maxBufferSize = 128ull * 1024ull * 1024ull;
    constrained.maxStorageBufferBindingSize = 64ull * 1024ull * 1024ull;
    constrained.maxUniformBufferBindingSize = 16u * 1024u;
    constrained.maxStorageBuffersPerShaderStage = 4u;
    constrained.maxStorageTexturesPerShaderStage = 4u;
    constrained.maxTextureDimension3D = 128u;

    const auto res = NegotiateDawnDeviceLimits(constrained, DefaultDesiredDawnLimits());
    assert(res.capabilityUnsupported == true);
    assert(res.unsupportedLimits.size() == 6u);
    assert(res.negotiated.maxBufferSize <= constrained.maxBufferSize);
    assert(res.negotiated.maxStorageBufferBindingSize <= constrained.maxStorageBufferBindingSize);
    assert(res.negotiated.maxUniformBufferBindingSize <= constrained.maxUniformBufferBindingSize);
    assert(res.negotiated.maxStorageBuffersPerShaderStage <= constrained.maxStorageBuffersPerShaderStage);
    assert(res.negotiated.maxStorageTexturesPerShaderStage <= constrained.maxStorageTexturesPerShaderStage);
    assert(res.negotiated.maxTextureDimension3D <= constrained.maxTextureDimension3D);
    assert(res.storageTextures8SlotSupported == false);
    assert(res.lowStorageTextureFallbackActive == true);
}

static void TestSoftwareAdapterNameDetection() {
    assert(IsDawnSoftwareAdapterName("google swiftshader") == true);
    assert(IsDawnSoftwareAdapterName("Google SwiftShader") == true);
    assert(IsDawnSoftwareAdapterName("Mesa llvmpipe (LLVM 17.0.6)") == true);
    assert(IsDawnSoftwareAdapterName("Lavapipe CPU") == true);
    assert(IsDawnSoftwareAdapterName("Microsoft Basic Render Driver") == true);
    assert(IsDawnSoftwareAdapterName("Apple M4 Pro") == false);
    assert(IsDawnSoftwareAdapterName("NVIDIA GeForce RTX 4090") == false);
    assert(IsDawnSoftwareAdapterName("") == false);
}

static void TestQueueWaitPolicyPreservesHardwareAndProtectsEmscriptenSoftware() {
    // Native hardware path must remain unchanged (5s timeout, 1ms poll)
    const auto nativeHw = SelectDawnQueueWaitPolicy(/*isEmscripten=*/false, /*isSoftwareAdapter=*/false);
    assert(nativeHw.timeoutMs == 5000u);
    assert(nativeHw.initialSleepMs == 1u);
    assert(nativeHw.maxSleepMs == 1u);
    assert(nativeHw.SleepMsForElapsed(0u) == 1u);
    assert(nativeHw.SleepMsForElapsed(2000u) == 1u);

    // Emscripten hardware path keeps 5s timeout but avoids tight emscripten_sleep(0)
    const auto wasmHw = SelectDawnQueueWaitPolicy(/*isEmscripten=*/true, /*isSoftwareAdapter=*/false);
    assert(wasmHw.timeoutMs == 5000u);
    assert(wasmHw.initialSleepMs >= 1u);
    assert(wasmHw.SleepMsForElapsed(0u) >= 1u);
    assert(wasmHw.SleepMsForElapsed(1000u) <= wasmHw.maxSleepMs);

    // Emscripten software (SwiftShader) gets extended timeout and gentle backoff
    const auto wasmSw = SelectDawnQueueWaitPolicy(/*isEmscripten=*/true, /*isSoftwareAdapter=*/true);
    assert(wasmSw.timeoutMs >= 30000u);
    assert(wasmSw.initialSleepMs >= 2u);
    assert(wasmSw.maxSleepMs >= 10u);
    assert(wasmSw.SleepMsForElapsed(0u) == wasmSw.initialSleepMs);
    assert(wasmSw.SleepMsForElapsed(1000u) >= wasmSw.initialSleepMs);
    assert(wasmSw.SleepMsForElapsed(5000u) == wasmSw.maxSleepMs);
}

static void TestWarmupQueueWaitPolicyExtendsOnlyWarmupBudget() {
    assert(kDawnWarmupQueueWaitTimeoutMs == 15000u);

    // Steady-state hardware policies must remain strictly 5000ms.
    assert(SelectDawnQueueWaitPolicy(/*isEmscripten=*/false, /*isSoftwareAdapter=*/false).timeoutMs == 5000u);
    assert(SelectDawnQueueWaitPolicy(/*isEmscripten=*/true, /*isSoftwareAdapter=*/false).timeoutMs == 5000u);

    // Warmup policies extend hardware cold-compile submissions to 15000ms.
    const auto nativeWarmup = SelectDawnWarmupQueueWaitPolicy(/*isEmscripten=*/false, /*isSoftwareAdapter=*/false);
    assert(nativeWarmup.timeoutMs == 15000u);
    assert(nativeWarmup.initialSleepMs == 1u);

    const auto wasmWarmup = SelectDawnWarmupQueueWaitPolicy(/*isEmscripten=*/true, /*isSoftwareAdapter=*/false);
    assert(wasmWarmup.timeoutMs == 15000u);
    assert(wasmWarmup.initialSleepMs == 1u);
    assert(wasmWarmup.maxSleepMs == 4u);

    // Software adapters keep their 30000ms budget without shrinking.
    const auto wasmSwWarmup = SelectDawnWarmupQueueWaitPolicy(/*isEmscripten=*/true, /*isSoftwareAdapter=*/true);
    assert(wasmSwWarmup.timeoutMs >= 30000u);
}

int main() {
    TestSwiftShader4SlotClampsAndFlagsUnsupported();
    TestHardware8SlotPreservedWithoutDowngrade();
    TestMultipleLimitsClampedNeverExceedAdapter();
    TestSoftwareAdapterNameDetection();
    TestQueueWaitPolicyPreservesHardwareAndProtectsEmscriptenSoftware();
    TestWarmupQueueWaitPolicyExtendsOnlyWarmupBudget();
    std::cout << "[PASS] TestDawnDeviceLimits (6/6)" << std::endl;
    return 0;
}

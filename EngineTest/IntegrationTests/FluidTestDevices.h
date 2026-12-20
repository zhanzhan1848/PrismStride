#pragma once

#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU
#include "Graphics/RHI/Platforms/Dawn/DawnDevice.h"
#endif
#include <cstdio>
#include <string_view>

// Each compiled backend must actually create a device and execute the fixture.
template<class Fixture>
int RunFluidDevices(Fixture fixture, std::string_view requestedBackend = {}) {
    using namespace prism::graphics::rhi;
    bool ran = false, passed = true;
    auto run = [&](RHIPlatform platform, const char* name) {
        if (!requestedBackend.empty() && requestedBackend != name) return;
        ran = true;
        DeviceDesc desc{};
        desc.platform = platform;
        desc.enableValidation = desc.enableDebug = true;
        std::printf("[FluidTest] %s\n", name);
        auto* device = CreateRHIDevice(desc);
        if (!device) { passed = false; return; }
        passed = device->IsValid() && fixture(*device) && passed;
        device->WaitIdle();
        DestroyRHIDevice(device);
    };
#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU
    if (requestedBackend.empty() || requestedBackend == "Dawn") {
        DeviceDesc desc{};
        desc.platform = RHIPlatform::Dawn;
        desc.enableValidation = true;
        DawnDevice dawn(desc);
        if (!dawn.Initialize()) return 1;
        ran = true;
        std::puts("[FluidTest] Dawn/WebGPU");
        passed = fixture(dawn);
        dawn.WaitIdle();
    }
#endif
#ifdef __APPLE__
    run(RHIPlatform::Metal, "Metal");
#endif
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    run(RHIPlatform::Vulkan, "Vulkan");
#endif
#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12
    run(RHIPlatform::D3D12, "D3D12");
#endif
    return !ran || !passed;
}

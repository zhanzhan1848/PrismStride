#include "Common.h"
#include "CommonHeaders.h"

#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12
#include "EngineAPIInternal.h"
#include "PlayerSurfaceTiming.h"
#include <cstdlib>
#include <cstring>
#include <vector>
#include "Engine/Common/CoreLogStream.h"
#include "Engine/Graphics/Renderer.h"
#include "Engine/Graphics/RenderTexture.h"
#include "Engine/Graphics/RenderPipeline/Modules/FinalBlitModule.h"
#include "Engine/Graphics/RHI/Core/RHICommand.h"
#include "Engine/Graphics/RHI/Core/RHIDevice.h"
#include "Engine/Graphics/RHI/Platforms/D3D12/D3D12SwapChain.h"

using namespace prism;
namespace rhi = prism::graphics::rhi;

namespace {
// The Player and the HWND share one owner thread. The DIRECT queue orders
// rendering, the format conversion and DXGI Present. The command's allocator ring waits
// for its own previous submission before it is reset.
struct WindowSurface {
    rhi::RHIDeviceBase* device = nullptr;
    rhi::d3d12::D3D12SwapChain* chain = nullptr;
    rhi::CommandBufferHandle command = rhi::handles::INVALID_COMMAND_BUFFER;
    u64 presented = 0;
    u64 captureFrame = 0;
    bool tracePresentation = false;
    std::vector<engine_dll::PlayerSurfaceTiming> timings;
} window;
}

EDITOR_INTERFACE void PlayerD3D12SurfaceClose() {
    if (!window.device) return;
    auto* device = window.device;
    if (!device->WaitIdleConfirmed()) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[PlayerD3D12Surface] queue drain failed";
        return;
    }
    for (auto& timing : window.timings) timing.Shutdown(*device);
    if (window.command != rhi::handles::INVALID_COMMAND_BUFFER)
        device->DestroyCommandBuffer(window.command);
    if (window.chain) {
        PRIMAL_LOG_STREAM(Info, "Engine") << "[PlayerD3D12Surface] DXGI Present successful="
                                          << window.presented << std::endl;
        device->DestroySwapChain(window.chain);
    }
    window = {};
}

EDITOR_INTERFACE u32 PlayerD3D12SurfaceOpen(void* nativeWindow, u32 width, u32 height) {
    auto* device = graphics::get_rhi_device();
    if (window.device || !nativeWindow || !width || !height || !device ||
        device->GetPlatform() != rhi::RHIPlatform::D3D12) return 0;
    rhi::SwapChainDesc desc{};
    desc.window = static_cast<HWND>(nativeWindow);
    desc.width = width;
    desc.height = height;
    // DXGI generally exposes FP16 as linear scRGB. The source is already display
    // encoded, so convert to SDR UNORM without applying a second transfer function.
    desc.format = rhi::DataFormat::BGRA8_UNorm;
    window.device = device;
    if (const char* timing = std::getenv("PRIMAL_PLAYER_PRESENT_TIMING"))
        window.tracePresentation = std::strcmp(timing, "1") == 0;
    if (const char* frame = std::getenv("PRIMAL_PRESENT_CAPTURE_FRAME"))
        window.captureFrame = std::strtoull(frame, nullptr, 10);
    window.chain = static_cast<rhi::d3d12::D3D12SwapChain*>(device->CreateSwapChain(desc));
    if (!window.chain || !window.chain->UseSdrDisplayEncoding()) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[PlayerD3D12Surface] BGRA8 SDR presentation unavailable";
        PlayerD3D12SurfaceClose();
        return 0;
    }
    window.command = device->CreateCommandBuffer(rhi::CommandQueueType::Graphics);
    if (window.command == rhi::handles::INVALID_COMMAND_BUFFER) {
        PlayerD3D12SurfaceClose();
        return 0;
    }
    PRIMAL_LOG_STREAM(Info, "Engine") << "[PlayerD3D12Surface] RGBA16F to BGRA8 G22 P709 " << width << "x" << height;
    return 1;
}

EDITOR_INTERFACE u32 PlayerD3D12SurfacePresent(u64 target) {
    const auto* entry = engine_dll::GetRenderTarget(target);
    if (!window.chain || !entry || !entry->texture) return 0;
    auto* device = window.device;
    const auto source = entry->texture->GetHandle();
    const auto& desc = window.chain->GetDesc();
    u32 width = 0, height = 0;
    auto* blit = engine_dll::GetWindowBlit();
    if (!blit || !device->GetTextureSize(source, width, height) ||
        device->GetTextureFormat(source) != rhi::DataFormat::RGBA16_Float)
        return 0;
    if (width != desc.width || height != desc.height) {
        if (!device->WaitIdleConfirmed()) return 0;
        window.chain->Resize(width, height);
        if (width != desc.width || height != desc.height || !window.chain->UseSdrDisplayEncoding()) return 0;
    }

    u32 index = 0;
    if (!window.chain->AcquireNextImage(&index)) return 0;
    const auto destination = window.chain->GetBackBuffer(index);
    if (device->GetTextureFormat(destination) != desc.format) return 0;
    auto* command = rhi::GetCommandBuffer(window.command);
    if (!command || !command->Reset() || !command->Begin()) return 0;
    engine_dll::PlayerSurfaceTiming* timing = nullptr;
    if (graphics::CommandGpuTiming::Requested()) {
        if (index >= window.timings.size()) window.timings.resize(index + 1);
        timing = &window.timings[index];
        // D3D12 query readback checks the submitted DIRECT queue fence.
        timing->Resolve(*device);
        timing->query.Begin(*device, *command);
    }
    rhi::ResourceBarrier read{};
    read.resource = source;
    read.beforeState = rhi::ResourceState::Unknown;
    read.afterState = rhi::ResourceState::ShaderResource;
    read.subresource = read.queueFamily = 0xffffffffu;
    command->InsertBarrier(&read, 1);
    rhi::RenderPassDesc pass{};
    pass.colorAttachments.resize(1);
    auto& color = pass.colorAttachments[0];
    color.texture = destination;
    color.format = desc.format;
    color.loadOp = rhi::LoadAction::DontCare;
    color.storeOp = rhi::StoreAction::Store;
    command->BeginRenderPass(pass);
    const bool drawn = blit->DrawWindow(command, source, width, height);
    command->EndRenderPass();
    rhi::ResourceBarrier present{};
    present.resource = destination;
    present.beforeState = rhi::ResourceState::RenderTarget;
    present.afterState = rhi::ResourceState::Present;
    present.subresource = 0xffffffffu;
    present.queueFamily = 0xffffffffu;
    command->InsertBarrier(&present, 1);
    if (timing) timing->query.End(*command);
    if (!command->End() || !drawn || command->GetStats().drawCallCount != 1) return 0;
    rhi::QueueSubmitInfo submit{};
    submit.cmdBuffer = window.command;
    if (!device->Submit(submit)) return 0;
    // The diagnostic includes the format conversion. Normal timing runs never wait here.
    if (window.captureFrame == window.presented + 1) {
        const char* path = std::getenv("PRIMAL_PRESENT_CAPTURE_PNG");
        std::vector<u8> bgra(size_t(width) * height * 4);
        if (!path || !graphics::RenderTexture::ReadBack2D(device, destination, desc.format,
                                                         width, height, bgra.data(), bgra.size()) ||
            !engine_dll::SaveBgra8AsPng(bgra.data(), width, height, path)) return 0;
    }
    if (!engine_dll::PresentPlayerFrame(window.presented + 1, [&] {
        return window.chain->PresentChecked(rhi::handles::INVALID_SYNC);
    })) return 0;
    ++window.presented;
    if (timing) timing->presentId = window.presented;
    if (window.tracePresentation) window.chain->TracePresentation(window.presented);
    return 1;
}
#else
EDITOR_INTERFACE u32 PlayerD3D12SurfaceOpen(void*, u32, u32) { return 0; }
EDITOR_INTERFACE u32 PlayerD3D12SurfacePresent(u64) { return 0; }
EDITOR_INTERFACE void PlayerD3D12SurfaceClose() {}
#endif

#include "Common.h"
#include "CommonHeaders.h"

#if (defined(__APPLE__) || defined(_WIN32)) && defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "EngineAPIInternal.h"
#include "PlayerSurfaceTiming.h"
#include "Engine/Common/CoreLogStream.h"
#include "Engine/Graphics/Renderer.h"
#include "Engine/Graphics/RenderTexture.h"
#include "Engine/Graphics/RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#include "Engine/Graphics/RHI/Platforms/Vulkan/VulkanDevice.h"
#include "Engine/Graphics/RHI/Platforms/Vulkan/VulkanSwapChain.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(__APPLE__)
#include <objc/runtime.h>
#endif

using namespace prism;
namespace rhi = prism::graphics::rhi;

namespace {
struct ImageSubmission {
    engine_dll::PlayerSurfaceTiming timing;
    rhi::CommandBufferHandle command = rhi::handles::INVALID_COMMAND_BUFFER;
    rhi::SyncHandle renderDone = rhi::handles::INVALID_SYNC;
};

// Single window, used on the Player thread. Each image keeps its own render
// semaphore until reacquisition confirms that its previous present consumed it.
struct WindowSurface {
    rhi::VulkanDevice* device = nullptr;
    rhi::VulkanSwapChain* chain = nullptr;
    rhi::SyncHandle acquire = rhi::handles::INVALID_SYNC;
    std::vector<ImageSubmission> images;
    u64 presented = 0;
    bool presentOutOfDate = false;
} window;

#if defined(__APPLE__)
u32 player_queue_policy(void* nativeWindow) {
    const auto* pacing = std::getenv("PRIMAL_PRESENT_PACING");
    // 0 = legacy lazy allocation; 1 = preallocate with the normal image
    // count; 2 = low-latency two-image experiment (can increase jitter).
    const bool twoImages = pacing && std::strcmp(pacing, "2") == 0;
    if (pacing && !twoImages && std::strcmp(pacing, "1") != 0) return 0;
    // The editor passes an embedded NSView through this same API. Leave its
    // swap chain alone. The standalone Player can also use an NSPanel subclass.
    const auto nsWindow = objc_lookUpClass("NSWindow");
    for (auto cls = object_getClass(reinterpret_cast<::id>(nativeWindow)); cls; cls = class_getSuperclass(cls))
        if (cls == nsWindow) return twoImages ? 2u : 1u;
    return 0;
}
#endif

bool prepare_image(ImageSubmission& image) {
    auto* device = window.device;
    const auto handle = device->CreateCommandBuffer(rhi::CommandQueueType::Graphics);
    if (handle == rhi::handles::INVALID_COMMAND_BUFFER) return false;
    const auto done = device->CreateSync();
    auto* command = device->GetCommandBuffer(handle);
    auto* sync = device->GetSync(done);
    if (!command || !command->Initialize() || !sync || !sync->GetSemaphore()) {
        if (done != rhi::handles::INVALID_SYNC) device->DestroySync(done);
        device->DestroyCommandBuffer(handle);
        return false;
    }
    image.command = handle;
    image.renderDone = done;
    return true;
}

const char* present_mode_name(VkPresentModeKHR mode) {
    switch (mode) {
    case VK_PRESENT_MODE_IMMEDIATE_KHR: return "Immediate";
    case VK_PRESENT_MODE_MAILBOX_KHR: return "Mailbox";
    case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "FIFO_Relaxed";
    default: return "FIFO";
    }
}
} // namespace

EDITOR_INTERFACE void PlayerVulkanSurfaceClose() {
    if (!window.device) return;
    window.device->WaitIdle();
    const bool drained = window.device->GetLastWaitIdleResult() == VK_SUCCESS;
    for (auto& image : window.images) {
        if (!drained) image.timing.presentId = 0;
        image.timing.Shutdown(*window.device);
        if (image.command != rhi::handles::INVALID_COMMAND_BUFFER)
            window.device->DestroyCommandBuffer(image.command);
        if (image.renderDone != rhi::handles::INVALID_SYNC)
            window.device->DestroySync(image.renderDone);
    }
    if (window.acquire != rhi::handles::INVALID_SYNC)
        window.device->DestroySync(window.acquire);
    if (window.chain) {
        PRIMAL_LOG_STREAM(Info, "Engine") << "[PlayerVulkanSurface] vkQueuePresentKHR successful="
                                          << window.presented << std::endl;
        window.device->DestroySwapChain(window.chain);
    }
    window = {};
}

EDITOR_INTERFACE u32 PlayerVulkanSurfaceOpen(void* nativeWindow, u32 width, u32 height) {
    auto* device = graphics::get_rhi_device();
    if (window.device || !nativeWindow || !width || !height || !device ||
        device->GetPlatform() != rhi::RHIPlatform::Vulkan) return 0;
    window.device = static_cast<rhi::VulkanDevice*>(device);
    rhi::SwapChainDesc desc{};
    desc.window = static_cast<platform::window_handle>(nativeWindow);
    desc.width = width;
    desc.height = height;
    desc.format = rhi::DataFormat::BGRA8_UNorm;
    desc.presentMode = rhi::PresentMode::Immediate;
    desc.enableVsync = false;
    u32 pacing = 0;
#if defined(__APPLE__)
    // Compare display receipts under FIFO without changing the default
    // presentation contract or imposing a CPU frame-rate limit.
    if (const auto* fifo = std::getenv("PRIMAL_VK_PLAYER_FIFO"); fifo && std::strcmp(fifo, "1") == 0) {
        desc.presentMode = rhi::PresentMode::FIFO;
        desc.enableVsync = true;
    } else {
        pacing = player_queue_policy(nativeWindow);
        if (pacing == 2) desc.bufferCount = 2;
    }
#endif
    window.chain = static_cast<rhi::VulkanSwapChain*>(device->CreateSwapChain(desc));
    window.acquire = device->CreateSync();
    if (!window.chain || window.acquire == rhi::handles::INVALID_SYNC) {
        PlayerVulkanSurfaceClose();
        return 0;
    }
    const auto count = window.chain->GetBackBufferCount();
    if (pacing) {
        const auto* deadline = std::getenv("PRIMAL_VK_PRESENT_DEADLINE");
        if (pacing == 1 && deadline && std::strcmp(deadline, "1") == 0)
            window.chain->EnablePresentDeadline();
        // The implementation may expose more images than requested. Only
        // prepare submission resources here, never acquire or wait for an image.
        window.images.resize(count);
        for (auto& image : window.images) {
            if (!prepare_image(image)) {
                PlayerVulkanSurfaceClose();
                return 0;
            }
        }
    }
    PRIMAL_LOG_STREAM(Info, "Engine") << "[PlayerVulkanSurface] vkCreateSwapchainKHR device="
                                      << device->GetDeviceInfo().deviceName << " mode="
                                      << present_mode_name(window.chain->GetPresentMode())
                                      << " pacing=" << pacing << " requested=" << desc.bufferCount
                                      << " images=" << count << std::endl;
    return 1;
}

// AppKit reports a change in logical size. The swap chain selects the actual
// drawable extent, which may differ from the window size on a Retina display.
EDITOR_INTERFACE void PlayerVulkanSurfaceResize(u32 width, u32 height) {
    if (window.chain && width && height) window.chain->Resize(width, height);
}

EDITOR_INTERFACE u32 PlayerVulkanSurfacePresent(u64 target) {
    window.presentOutOfDate = false;
    auto* entry = engine_dll::GetRenderTarget(target);
    if (!window.chain || !entry || !entry->texture) return 0;
    const auto source = entry->texture->GetHandle();
    auto* device = window.device;
    if (!device->GetTexture(source)) return 0;
#if defined(_WIN32)
    // Win32 owns the WSI extent. Rebuild before acquire instead of presenting
    // the retired size when WM_SIZE arrived between frames.
    const auto& desc = window.chain->GetDesc();
    RECT client{};
    if (!GetClientRect(static_cast<HWND>(desc.window), &client) ||
        client.right <= 0 || client.bottom <= 0) return 0;
    window.chain->Resize(static_cast<u32>(client.right), static_cast<u32>(client.bottom));
#endif

    // This copy begins at TRANSFER, earlier than the default RHI submit wait
    // stage (COLOR_ATTACHMENT_OUTPUT). Acquire by fence and wait before blitting.
    auto* acquireFence = device->GetSync(window.acquire);
    if (!acquireFence || !acquireFence->GetFence()) return 0;
    if (!acquireFence->ResetFence()) return 0;
    u32 index = 0;
    using Clock = std::chrono::steady_clock;
    const bool audit = graphics::CommandGpuTiming::WholeFrameRequested();
    const auto start = audit ? Clock::now() : Clock::time_point{};
    if (!window.chain->AcquireNextImage(&index, rhi::handles::INVALID_SYNC, window.acquire)) return 0;
    const auto acquired = audit ? Clock::now() : Clock::time_point{};
    if (!device->WaitForSync(window.acquire, 10000)) return 0;
    const auto ready = audit ? Clock::now() : Clock::time_point{};
    const auto destination = window.chain->GetBackBuffer(index);
    if (!device->GetTexture(destination)) return 0;
    // Recreate can expose additional images. Only the reacquired image's
    // resources are reused; the render frame number never selects this slot.
    if (index >= window.images.size()) window.images.resize(index + 1);
    auto& image = window.images[index];
    if (image.command == rhi::handles::INVALID_COMMAND_BUFFER && !prepare_image(image)) return 0;
    auto* command = device->GetCommandBuffer(image.command);
    if (!command || !command->Reset()) return 0;
    image.timing.Resolve(*device);
    if (!image.timing.query.BeginCommand(*device, *command)) return 0;
    const auto& sourceDesc = entry->texture->GetDesc();
    const auto& destinationDesc = window.chain->GetDesc();
    rhi::TextureBlitRegion region{};
    region.srcOffsets[1] = {static_cast<s32>(sourceDesc.size.x), static_cast<s32>(sourceDesc.size.y), 1};
    region.dstOffsets[1] = {static_cast<s32>(destinationDesc.width), static_cast<s32>(destinationDesc.height), 1};
    command->BlitTexture(source, destination, &region, 1, rhi::FilterMode::Nearest);
    rhi::ResourceBarrier present{};
    present.resource = destination;
    present.beforeState = rhi::ResourceState::Unknown;
    present.afterState = rhi::ResourceState::Present;
    present.subresource = 0xffffffffu;
    present.queueFamily = 0xffffffffu;
    command->InsertBarrier(&present, 1);
    image.timing.query.End(*command);
    if (!command->End() || command->GetStats().copyCommandCount != 1) return 0;
    rhi::QueueSubmitInfo submit{};
    submit.cmdBuffer = image.command;
    submit.signalSemaphore = image.renderDone;
    if (!device->Submit(submit)) return 0;
    device->SetDisplayAuditFrame(static_cast<u32>(window.presented));
    const auto submitted = audit ? Clock::now() : Clock::time_point{};
    if (!engine_dll::PresentPlayerFrame(window.presented + 1, [&] {
        return window.chain->PresentChecked(image.renderDone, &window.presentOutOfDate);
    })) return 0;
    ++window.presented;
    if (audit) {
        const auto end = Clock::now();
        using std::chrono::duration_cast;
        using std::chrono::nanoseconds;
        PRIMAL_LOG_STREAM(Info, "Player") << "[Player.PresentQueue] id=" << window.presented
            << " image=" << index << " images=" << window.chain->GetBackBufferCount()
            << " acquire_ns=" << duration_cast<nanoseconds>(acquired - start).count()
            << " fence_ns=" << duration_cast<nanoseconds>(ready - acquired).count()
            << " encode_submit_ns=" << duration_cast<nanoseconds>(submitted - ready).count()
            << " present_call_ns=" << duration_cast<nanoseconds>(end - submitted).count();
    }
    if (graphics::CommandGpuTiming::Requested()) {
        image.timing.presentId = window.presented;
        image.timing.ticket = command->GetStats().gpuSubmissionTicket;
    }
    return 1;
}
EDITOR_INTERFACE u32 PlayerVulkanSurfacePresentOutOfDate() { return window.presentOutOfDate ? 1u : 0u; }
#else
EDITOR_INTERFACE u32 PlayerVulkanSurfaceOpen(void*, u32, u32) { return 0; }
EDITOR_INTERFACE void PlayerVulkanSurfaceResize(u32, u32) {}
EDITOR_INTERFACE u32 PlayerVulkanSurfacePresent(u64) { return 0; }
EDITOR_INTERFACE u32 PlayerVulkanSurfacePresentOutOfDate() { return 0; }
EDITOR_INTERFACE void PlayerVulkanSurfaceClose() {}
#endif

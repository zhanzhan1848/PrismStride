/**
 * @file TestVulkanStandardPipelineSmoke.cpp
 * @brief Tier 4.5.1 — StandardRenderPipeline plumbing smoke test on Vulkan.
 * @details First-ever exercise of StandardRenderPipeline on a Vulkan device.
 *          Validates the minimal Initialize() path (device + renderGraph +
 *          gpuOptimizer + black_texture) and confirms RenderWithCommandBuffer
 *          degrades gracefully when subsystems are not initialized.
 *
 * Scope:
 *   - StandardRenderPipeline::Initialize() returns true on Vulkan
 *   - SetEditorMode(true) is callable
 *   - RenderWithCommandBuffer() with no subsystems init returns cleanly
 *     (null forward_renderer_ + null gpuDraw → both code paths early-return)
 *   - Zero validation errors
 *
 * NOT in scope (BLOCKED — T4.6 work):
 *   The production Editor render path. Editor mode invokes
 *   ForwardSceneRenderer::Render() (StandardRenderPipeline.cpp:1287).
 *   ForwardSceneRenderer::CreateShaders (cpp:184) hardcodes the `.metal`
 *   extension and ~14 shaders (GBuffer, DepthOnly, DeferredLighting, Skybox,
 *   GBufferAlphaClip, GBufferUnlit, GBufferFoliage, GBufferWater,
 *   GBufferTransparent, ForwardTransparency, StreamingGBuffer). Running the
 *   real path requires:
 *     (a) platform-aware shader loader in ForwardSceneRenderer
 *     (b) SPIR-V ports of all listed shaders
 *   That is multi-session scope mirroring the T4.4 Nanite port.
 *
 *   Calling SetLumenConfig() to trigger InitializeSubsystems() would attempt
 *   ForwardSceneRenderer::Initialize → CreateShaders → fail on missing .metal
 *   files for Vulkan. Test deliberately skips that path.
 */

#include "../../TestFramework.h"
#include "EngineTest/Utils/SponzaTextureUpload.h"
#include "EngineTest/Utils/DeferredCameraProbe.h"
#include "Common/CoreDiag.h"
#include "Common/CoreLogStream.h"
#include "Common/CommonHeaders.h"
#include "Graphics/Lumen/DDGISlotMap.h"
#include <atomic>
#include <filesystem>
#include <limits>
#include <cstdlib>
#include "Graphics/PCG/PCGSDFReadbackManager.h"  // HalfToFloat

#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/RenderPipeline/StandardRenderPipeline.h"
#include "Graphics/Scene/RenderSceneSnapshot.h"  // complete type for unique_ptr<RenderSceneSnapshot> destructor
#include "Graphics/RenderScene.h"
#include "Graphics/RenderView.h"
#include "Graphics/Lumen/LumenTypes.h"

// T4.6.5 part 26: Sponza integration headers.
#include "Graphics/SceneDataAdapter.h"
#include "Graphics/Material.h"
#include "Graphics/MaterialInstance.h"
#include "Graphics/Nanite/GPUMaterialRegistry.h"
#include "Graphics/Nanite/GPUDrivenDrawPipeline.h"
#include "Graphics/RenderProxy.h"
#include "Graphics/RenderMesh.h"
#include "Components/Entity.h"
#include "Components/Cluster.h"
#include "Components/Transform.h"
#include "JobSystem/JobSystem.h"
#include "Content/ContentToEngine.h"

#define STBI_NO_THREAD_LOCALS
#include "stb_image.h"

#include "Utils/ImageCompare.h"  // SavePNG
#include "EngineTest/Utils/TestEnv.h"
#include "Graphics/RenderGraph/LumenCompareCapture.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "Graphics/RHI/Platforms/Vulkan/VulkanDevice.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanUploadAudit.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanTexture.h"
#endif

#include <iostream>
#include <cstring>
#include <fstream>
#include <vector>
#include <memory>
#include <string>

using namespace prism::graphics;
using namespace prism::graphics::rhi;
using namespace prism::math;
using namespace Engine::Test;

namespace rhimath = prism::graphics::rhi::math;

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN

namespace {

// This standalone host has no EngineDLL emitter. Preserve CoreDiag's stderr
// fallback and latch validation errors, including those reported on shutdown.
// The backend forwards each error through both Emit and PRIMAL_LOG_STREAM.
std::atomic<bool> validationFailed{false};
void SmokeEmitter(void*, std::uint32_t level, const char* category, const char* message) {
    if (!message) return;
    constexpr char prefix[] = "[Vulkan validation] ERROR:";
    if (level == primal::diag::kLevelError && category && std::strcmp(category, "RHI") == 0 &&
        std::strncmp(message, prefix, sizeof(prefix) - 1) == 0)
        validationFailed.store(true);
    std::fprintf(stderr, "%s\n", message);
}

struct DeviceFixture {
    RHIDeviceBase* base{nullptr};
    VulkanDevice* vk{nullptr};
    DeviceDesc desc{};
    bool Init() {
        desc.platform = RHIPlatform::Vulkan;
        desc.enableValidation = true;
        desc.enableDebug = true;
        base = CreateRHIDevice(desc);
        if (!base) return false;
        vk = static_cast<VulkanDevice*>(base);
        if (!vk->HasActiveValidation()) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[SmokeReadback] missing active Vulkan validation";
            return false;
        }
        return true;
    }
    ~DeviceFixture() { DestroyRHIDevice(base); }
};

m4x4 make_identity_m4x4() {
    m4x4 r{};
    std::memset(&r, 0, sizeof(r));
    set_elem(r, 0, 0, 1.0f);
    set_elem(r, 1, 1, 1.0f);
    set_elem(r, 2, 2, 1.0f);
    set_elem(r, 3, 3, 1.0f);
    return r;
}

// T4.6.5 part 26: texture helpers (RHIDeviceBase version of Dawn test helpers).
// Pattern adapted from TestVulkanCommandBuffer.cpp:122-162 — Vulkan has no
// UpdateTextureData on RHIDeviceBase, so we use staging buffer +
// CopyBufferToTexture + GenerateMipmaps. Software mip box filter is generated
// inline so the staging buffer carries only mip 0; GPU GenerateMipmaps fills
// the rest of the chain.

ResourceHandle CreateTextureFromData(RHIDeviceBase* device, int w, int h,
    const unsigned char* data, DataFormat format = DataFormat::RGBA8_UNorm) {
    const auto upload = prism::test::sponza::UploadRgba8(*device, rhi::GetCommandBuffer,
        static_cast<upload_audit::Session*>(nullptr), w, h, data, format);
    if (upload.unconfirmed)
        prism::diag::FatalPipelineExit("[SmokeReadback] Texture upload completion unconfirmed");
    if (upload.failure)
        PRIMAL_LOG_STREAM(Error, "RHI") << "[SmokeReadback] texture upload failed at " << upload.failure;
    return upload.texture;
}

ResourceHandle LoadTextureFromFile(RHIDeviceBase* device, const std::string& path,
    DataFormat format = DataFormat::RGBA8_UNorm) {
    int width, height, channels;
    unsigned char* data = stbi_load(path.c_str(), &width, &height, &channels, 4);
    if (!data) return handles::INVALID_RESOURCE;
    ResourceHandle tex = CreateTextureFromData(device, width, height, data, format);
    stbi_image_free(data);
    return tex;
}

std::string ResolveTexturePath(const std::string& base, const std::string& filename) {
    if (filename.empty()) return "";
    std::string path = base + filename;
    { std::ifstream f(path); if (f.is_open()) return path; }
    path = base + "models/Sponza/" + filename;
    { std::ifstream f(path); if (f.is_open()) return path; }
    path = base + "textures/" + filename;
    { std::ifstream f(path); if (f.is_open()) return path; }
    return "";
}

} // anonymous namespace

TestResult TestPlayDiffuseBindings() {
    using Required = FusionInputs::RequiredDiffuse;
    FusionInputs inputs;
    constexpr ResourceHandle black = 10, screen = 11, irradiance = 12;
    inputs.black_texture = black;
    TEST_ASSERT(inputs.MatchesDiffuseBindings(black, black), "ordinary non-GI passes keep fallback bindings");
    inputs.required_diffuse = Required::ScreenAndProbes;
    inputs.ddgi_tex = irradiance;
    inputs.ddgi_rg = {1, 0};
    inputs.ssgi_rg = {2, 0};
    TEST_ASSERT(inputs.MatchesDiffuseBindings(screen, black), "SSGI and DDGI both available");
    TEST_ASSERT(!inputs.MatchesDiffuseBindings(black, black), "missing SSGI must not look like a valid comparison");
    TEST_ASSERT(!inputs.MatchesDiffuseBindings(screen, screen), "unexpected SPGI");
    inputs.required_diffuse = Required::ScreenProbeAndDDGI;
    inputs.ssgi_rg = {};
    inputs.pixel_gi_spgi_only = true;
    TEST_ASSERT(!inputs.MatchesDiffuseBindings(black, screen), "SPGI requires a graph producer");
    inputs.spgi_rg = {3, 0};
    TEST_ASSERT(inputs.MatchesDiffuseBindings(black, screen), "SPGI and DDGI both available");
    TEST_ASSERT(!inputs.MatchesDiffuseBindings(black, black), "missing SPGI");
    TEST_ASSERT(!inputs.MatchesDiffuseBindings(black, irradiance), "SPGI cannot alias DDGI");
    TEST_ASSERT(!inputs.MatchesDiffuseBindings(screen, screen), "unexpected SSGI in SPGI comparison");
    inputs.world_bounce_bound = true;
    TEST_ASSERT(!inputs.MatchesDiffuseBindings(black, screen), "world bounce cannot substitute for DDGI");
    inputs.world_bounce_bound = false;
    inputs.ddgi_tex = black;
    TEST_ASSERT(!inputs.MatchesDiffuseBindings(black, screen), "missing DDGI in SPGI comparison");
    inputs.ddgi_tex = irradiance;
    inputs.pixel_gi_spgi_only = false;
    TEST_ASSERT(!inputs.MatchesDiffuseBindings(black, screen), "DDGI-only fusion ignores SPGI");
    inputs.spgi_rg = {};
    inputs.required_diffuse = Required::WorldBounce;
    TEST_ASSERT(!inputs.MatchesDiffuseBindings(black, black), "probe texture cannot substitute for a world bounce");
    inputs.world_bounce_bound = true;
    inputs.ssgi_rg = {};
    TEST_ASSERT(inputs.MatchesDiffuseBindings(black, black), "world bounce uses only the irradiance slot");
    TEST_ASSERT(!inputs.MatchesDiffuseBindings(screen, black), "world bounce cannot double-count SSGI");
    inputs.ddgi_tex = black;
    TEST_ASSERT(!inputs.MatchesDiffuseBindings(black, black), "black fallback cannot substitute for irradiance");
    return TestResult::Passed;
}

TestResult TestVulkanStandardPipeline_Initialize_Smoke() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");

    StandardRenderPipeline pipeline;
    bool ok = pipeline.Initialize(fx.base);
    TEST_ASSERT(ok, "StandardRenderPipeline::Initialize on Vulkan");

    pipeline.Shutdown();
    return TestResult::Passed;
}

TestResult TestVulkanStandardPipeline_EditorMode_NoOpRender() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");

    StandardRenderPipeline pipeline;
    TEST_ASSERT(pipeline.Initialize(fx.base), "Initialize");

    pipeline.SetEditorMode(true);

    constexpr u32 W = 64, H = 64;
    TextureDesc rtDesc{
        {W, H, 1}, 1, 1,
        DataFormat::RGBA16_Float,
        TextureType::Texture2D,
        TextureUsage::RenderTarget | TextureUsage::CopySource | TextureUsage::ShaderResource,
        GPUMemoryUsage::Static,
        "PipelineSmokeRT"
    };
    ResourceHandle renderTarget = fx.base->CreateTexture(rtDesc);
    TEST_ASSERT(renderTarget != handles::INVALID_RESOURCE, "CreateTexture renderTarget");

    RenderScene scene;
    RenderLight light;
    light.type = LightType::Directional;
    light.direction = v3{0.0f, -1.0f, 0.0f};
    light.color = v3{1.0f, 1.0f, 1.0f};
    light.intensity = 1.0f;
    scene.AddLight(light);

    RenderView view;
    m4x4 viewMat = make_identity_m4x4();
    set_elem(viewMat, 3, 2, 5.0f);
    view.SetViewMatrix(viewMat);

    m4x4 proj{};
    std::memset(&proj, 0, sizeof(proj));
    constexpr float pi = 3.14159265358979323846f;
    float fov = 60.0f * (pi / 180.0f);
    float aspect = float(W) / float(H);
    float f = 1.0f / std::tan(fov * 0.5f);
    set_elem(proj, 0, 0, f / aspect);
    set_elem(proj, 1, 1, f);
    set_elem(proj, 2, 2, 50.0f / (0.1f - 100.0f));
    set_elem(proj, 2, 3, 1.0f);
    set_elem(proj, 3, 2, -(0.1f * 100.0f) / (0.1f - 100.0f));
    view.SetProjectionMatrix(proj);
    view.Cull(scene);

    CommandBufferHandle cmdHandle = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    VulkanCommandBuffer* vcmd = fx.vk->GetCommandBuffer(cmdHandle);
    TEST_ASSERT(vcmd->Reset() && vcmd->Begin(), "Begin");

    // Editor mode without subsystems init: forward_renderer_ is null, gpuDraw
    // not initialized → both branches early-return. Should complete cleanly.
    pipeline.RenderWithCommandBuffer(scene, view, renderTarget, rtDesc,
                                      vcmd, 0, cmdHandle,
                                      handles::INVALID_SYNC);

    TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(),
                "Submit (no-op render)");

    fx.base->DestroyCommandBuffer(cmdHandle);
    fx.base->DestroyTexture(renderTarget);
    pipeline.Shutdown();
    return TestResult::Passed;
}

// Tier 4.6 probe — exercises InitializeSubsystems path on Vulkan.
//
// SetLumenConfig triggers InitializeSubsystems which creates ALL heavy
// subsystems: GPUDrivenDrawPipeline, GPUCullingPipeline, HZBSystem,
// NaniteResourceManager, GlobalSDF, scene_snapshot_, ShadowMapModule,
// DeferredLightingModule, FinalBlitModule, and ForwardSceneRenderer.
//
// STATUS: PASSING with zero validation errors (T4.6.1 + T4.6.2 + T4.6.3).
//
// Fixes shipped:
//   - T4.6.1: GPUCullingPipeline `std::array<DescriptorSetHandle, 3>{ INVALID }`
//     under-init (only element 0 set; elements 1-2 zero-init to valid handle 0).
//   - T4.6.2: GPUDrivenDrawPipeline final_depth_texture_ had RenderTarget bit
//     on a D32_SFLOAT image (illegal in Vulkan).
//   - T4.6.3: 5 Lumen passes + ForwardSceneRenderer early-skip on Vulkan
//     (Metal overlapping binding namespace + .metal hardcode + push-constant
//     offset=2 not 4-aligned).
//
// Deferred (T4.6.4+ scope, NOT blocking this probe):
//   1. ParticlePass + LineBatchRenderer hardcoded `.metal` shader load
//      (T4.6.4 — platform-aware shader loader).
//   2. ForwardSceneRenderer platform-aware shader loader + 11 SPIR-V ports
//      (T4.6.5 — full Editor render path).
//   3. Lumen suite ~25 SPIR-V shader ports + sequential-binding layouts
//      (multi-session).
TestResult TestVulkanStandardPipeline_SubsystemsProbe() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");

    StandardRenderPipeline pipeline;
    TEST_ASSERT(pipeline.Initialize(fx.base), "Initialize");

    lumen::LumenConfig lumenConfig{};
    pipeline.SetLumenConfig(lumenConfig);

    pipeline.Shutdown();
    return TestResult::Passed;
}

// T4.6.5 part 15.6 — end-to-end Editor render smoke on Vulkan.
//
// First-ever exercise of the FULL Editor mode render path:
//   1. StandardRenderPipeline::Initialize + SetLumenConfig triggers
//      InitializeSubsystems → ForwardSceneRenderer::Initialize on Vulkan.
//      This loads all 11 ForwardSceneRenderer SPIR-V shaders and creates all
//      11 pipelines (T4.6.5 parts 1-14).
//   2. SetEditorMode(true) routes RenderWithCommandBuffer through
//      forward_renderer_->Render() instead of GPUDrivenDrawPipeline.
//   3. Render() runs the full bind-site wiring from T4.6.5 parts 15.2-15.4
//      (instance buffer / shadow VP / SoA streaming via Vulkan descriptors).
//
// Scene is intentionally mesh-less — RegisterMeshResource requires a real
// content::get_rhi_mesh_asset id, which is out of scope for a smoke test.
// ForwardSceneRenderer::Render early-returns when !scene_loaded_, so this
// test exercises init + render path ENTRY without producing pixels. The bar
// is "no crash, zero validation errors from init" — that alone proves the
// skip lift is safe and all 11 pipelines create cleanly under real load.
TestResult TestVulkanEditorRender_ForwardSceneRenderer() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");

    StandardRenderPipeline pipeline;
    TEST_ASSERT(pipeline.Initialize(fx.base), "Initialize");

    lumen::LumenConfig lumenConfig{};
    pipeline.SetLumenConfig(lumenConfig);
    pipeline.SetEditorMode(true);

    constexpr u32 W = 64, H = 64;
    TextureDesc rtDesc{
        {W, H, 1}, 1, 1,
        DataFormat::RGBA16_Float,
        TextureType::Texture2D,
        TextureUsage::RenderTarget | TextureUsage::CopySource | TextureUsage::ShaderResource,
        GPUMemoryUsage::Static,
        "EditorRenderRT"
    };
    ResourceHandle renderTarget = fx.base->CreateTexture(rtDesc);
    TEST_ASSERT(renderTarget != handles::INVALID_RESOURCE, "CreateTexture renderTarget");

    RenderScene scene;
    RenderLight light;
    light.type = LightType::Directional;
    light.direction = v3{0.0f, -1.0f, 0.0f};
    light.color = v3{1.0f, 1.0f, 1.0f};
    light.intensity = 1.0f;
    scene.AddLight(light);

    RenderView view;
    m4x4 viewMat = make_identity_m4x4();
    set_elem(viewMat, 3, 2, 5.0f);
    view.SetViewMatrix(viewMat);

    m4x4 proj{};
    std::memset(&proj, 0, sizeof(proj));
    constexpr float pi = 3.14159265358979323846f;
    float fov = 60.0f * (pi / 180.0f);
    float aspect = float(W) / float(H);
    float f = 1.0f / std::tan(fov * 0.5f);
    set_elem(proj, 0, 0, f / aspect);
    set_elem(proj, 1, 1, f);
    set_elem(proj, 2, 2, 50.0f / (0.1f - 100.0f));
    set_elem(proj, 2, 3, 1.0f);
    set_elem(proj, 3, 2, -(0.1f * 100.0f) / (0.1f - 100.0f));
    view.SetProjectionMatrix(proj);
    view.Cull(scene);

    CommandBufferHandle cmdHandle = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    VulkanCommandBuffer* vcmd = fx.vk->GetCommandBuffer(cmdHandle);
    TEST_ASSERT(vcmd->Reset() && vcmd->Begin(), "Begin");

    pipeline.RenderWithCommandBuffer(scene, view, renderTarget, rtDesc,
                                      vcmd, 0, cmdHandle,
                                      handles::INVALID_SYNC);

    TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(),
                "Submit (Editor render path)");

    fx.base->DestroyCommandBuffer(cmdHandle);
    fx.base->DestroyTexture(renderTarget);
    pipeline.Shutdown();
    return TestResult::Passed;
}

namespace prism::graphics {
struct OffscreenWaitRecoveryProbe {
    static TestResult CheckNanitePrefixReuse() {
        DeviceFixture fx;
        TEST_ASSERT(fx.Init(), "Vulkan device init");
        StandardRenderPipeline pipeline;
        TEST_ASSERT(pipeline.Initialize(fx.base), "Initialize");
        auto& spare = pipeline.spare_nanite_;
        BufferDesc buffer{};
        buffer.size = 16 * 16 * sizeof(float);
        buffer.type = BufferType::Raw;
        buffer.memoryUsage = GPUMemoryUsage::Readback;
        const auto readback = fx.base->CreateBuffer(buffer);
        TEST_ASSERT(readback != handles::INVALID_RESOURCE, "Depth readback");
        // Recreate the target at a different size, retaining the command only.
        for (u32 side : {16u, 8u}) {
            TextureDesc depth{};
            depth.type = TextureType::Texture2D;
            depth.size = {side, side, 1};
            depth.format = DataFormat::D32_Float;
            depth.usage = TextureUsage::DepthStencil | TextureUsage::ShaderResource | TextureUsage::CopySource;
            const auto texture = fx.base->CreateTexture(depth);
            TEST_ASSERT(texture != handles::INVALID_RESOURCE, "Depth target");
            for (u32 i = 0; i < 3; ++i) {
                const auto previous = spare;
                StandardRenderPipeline::FrameCommand command;
                TEST_ASSERT(pipeline.BeginMainCommand(command, pipeline.main_command_timing_, &spare),
                            "Begin recycled prefix");
                TEST_ASSERT(spare == handles::INVALID_COMMAND_BUFFER &&
                            (previous == handles::INVALID_COMMAND_BUFFER || previous == command.owned),
                            "Prefix ownership transfer");
                auto* cmd = fx.vk->GetCommandBuffer(command.owned);
                RenderPassDesc pass{};
                pass.depthAttachment.texture = texture;
                pass.depthAttachment.format = depth.format;
                pass.depthAttachment.loadOp = i == 2 ? LoadAction::Load : LoadAction::Clear;
                pass.depthAttachment.storeOp = StoreAction::Store;
                pass.depthAttachment.clearValue.depth = (i + 1) * 0.25f;
                TEST_ASSERT(cmd && cmd->BeginReusableDepthPass(pass), "Begin depth pass");
                cmd->EndRenderPass();
                BufferTextureCopyRegion region{};
                region.imageSubresource = {0, 0, 1};
                region.imageExtent = {side, side, 1};
                cmd->CopyTextureToBuffer(texture, readback, &region, 1);
                cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                                   AccessFlag::TransferWrite, AccessFlag::HostRead);
                pipeline.main_command_timing_.End(*cmd);
                TEST_ASSERT(cmd->End(), "End prefix");
                QueueSubmitInfo info{};
                info.cmdBuffer = command.owned;
                // Both submission APIs see a recycled internal fence. Also
                // switch to an external fence on the following fallback.
                const bool direct = side == 8 && i == 1;
                const bool external = side == 8 && i == 2;
                if (external) {
                    info.signalFence = fx.base->CreateSync();
                    TEST_ASSERT(info.signalFence != handles::INVALID_SYNC, "External prefix fence");
                }
                TEST_ASSERT(direct ? cmd->Submit(0) : fx.base->Submit(info), "Submit prefix");
                // Cover both already-finished and submitted command states.
                if (i == 1) {
                    TEST_ASSERT(cmd->WaitForCompletion() && cmd->IsSubmitFinished(), "Wait for prefix");
                }
                pipeline.RecycleVulkanCommand(command.owned, spare);
                TEST_ASSERT(spare == command.owned && cmd->GetState() == CommandBufferState::Reset &&
                            !cmd->IsSubmitFinished(), "Recycled prefix must have an unsignaled internal fence");
                if (external) {
                    TEST_ASSERT(fx.base->WaitForSync(info.signalFence, 0), "Recycling must not reset the external fence");
                    fx.base->DestroySync(info.signalFence);
                }
                const auto* values = static_cast<const float*>(fx.base->MapBuffer(readback, 0, buffer.size));
                TEST_ASSERT(values, "Map depth readback");
                // Clear value is dynamic. Load must bypass the Clear/Store pair.
                bool match = true;
                for (u32 pixel = 0; pixel < side * side; ++pixel)
                    match &= values[pixel] == (i == 0 ? 0.25f : 0.5f);
                fx.base->UnmapBuffer(readback);
                TEST_ASSERT(match, "Depth clear or Load fallback changed");
            }
            fx.base->DestroyTexture(texture);
        }
        fx.base->DestroyBuffer(readback);
        TEST_ASSERT(pipeline.TryShutdown() && spare == handles::INVALID_COMMAND_BUFFER,
                    "Shutdown releases recycled prefix");
        TEST_ASSERT(!validationFailed.load(), "Vulkan validation reported an error");
        return TestResult::Passed;
    }

    static TestResult CheckNanitePrefixAbort() {
        DeviceFixture fx;
        TEST_ASSERT(fx.Init(), "Vulkan device init");
        StandardRenderPipeline pipeline;
        TEST_ASSERT(pipeline.Initialize(fx.base), "Initialize");
        StandardRenderPipeline::FrameCommand first;
        TEST_ASSERT(pipeline.BeginMainCommand(first), "Begin prefix");
        pipeline.main_command_timing_.End(*first.cmd);
        TEST_ASSERT(first.cmd->End(), "End prefix");
        rhi::QueueSubmitInfo info{};
        info.cmdBuffer = first.owned;
        TEST_ASSERT(fx.base->Submit(info), "Submit prefix with its own fence");
        pipeline.nanite_prefix_ = first.owned;
        // A failure to start the continuation must keep the submitted
        // command alive until idle. Never publish this partial frame.
        pipeline.AbortAfterNaniteSubmit(0);
        TEST_ASSERT(pipeline.nanite_prefix_ == rhi::handles::INVALID_COMMAND_BUFFER &&
                    !pipeline.uncertain_submission_ && !pipeline.CanRecordFrame() &&
                    pipeline.GetFrameCount() == 0, "Prefix retired after idle, graph needs recreation");
        TEST_ASSERT(pipeline.TryShutdown(), "Clean shutdown after abort");
        return TestResult::Passed;
    }


    // Reproduce the first and fourth recording using the same handles.
    // No queue submission is made. The test owns the synthetic publication.
    static TestResult CheckDiscardIdentity() {
        StandardRenderPipeline probe;
        probe.EnableResourceSubmissions();
        TEST_ASSERT(probe.EnableBorrowedLightSlots(), "Borrowed light slots");
        rhi::FrameSlotCompletion published;
        constexpr rhi::CommandBufferHandle cmd = 0;
        constexpr rhi::SyncHandle fence = 1;
        for (u32 frame = 0; frame < 4; ++frame) {
            const u32 slot = frame % 3;
            published.Invalidate();
            TEST_ASSERT(published.Publish(slot), "Publish slot");
            const u64 serial = probe.light_slots_.Begin(published, frame, slot, cmd + slot, fence + slot);
            TEST_ASSERT(serial == 1 + frame / 3, "Reserve same command/fence pair per slot");
            probe.borrowed_slot_ = slot;
            probe.light_recording_ = {cmd + slot, fence + slot, serial};
            if (frame == 3) {
                probe.DiscardResourceRecording(0);
                TEST_ASSERT(!probe.DiscardResourceRecording(0, fence, cmd, 1) &&
                            !probe.DiscardResourceRecording(1, fence, cmd, serial) &&
                            !probe.DiscardResourceRecording(0, fence + 1, cmd, serial) &&
                            !probe.DiscardResourceRecording(0, fence, cmd + 1, serial) &&
                            !probe.DrainResourceSubmissions() && probe.light_slots_.Pending(0, 2),
                            "No old, partial or foreign receipt can cancel a borrowed command");
            }
            TEST_ASSERT(probe.DiscardResourceRecording(slot, fence + slot, cmd + slot, serial) &&
                        !probe.DiscardResourceRecording(slot, fence + slot, cmd + slot, serial) &&
                        !probe.light_slots_.Pending(), "Only the matching discard succeeds once");
        }
        return TestResult::Passed;
    }

    static TestResult Run(StandardRenderPipeline& pipeline, rhi::VulkanDevice& device,
                          RenderScene& scene, RenderView& view, rhi::ResourceHandle target,
                          const rhi::TextureDesc& desc, bool inject) {
        using namespace rhi;
        const auto& timeline = pipeline.ResourceSubmissions();
        if (inject) {
            prism::test::SetEnv("LUMEN_COMPARE_DIR", "wait-recovery");
            prism::test::SetEnv("LUMEN_COMPARE_FRAMES", "1,2");
            prism::test::SetEnv("LUMEN_COMPARE_PASSES", "DeferredLighting");
            prism::test::SetEnv("LUMEN_COMPARE_TEXTURE_ROIS", "DeferredLighting/DeferredOutput@600,112,32,16");
        }
        for (u32 slot = 0; slot < 2; ++slot) {
            const auto fence = device.CreateSync();
            const auto handle = device.CreateCommandBuffer(CommandQueueType::Graphics);
            auto* cmd = rhi::GetCommandBuffer(handle);
            TEST_ASSERT(fence != handles::INVALID_SYNC && cmd && cmd->Reset() && cmd->Begin(), "Begin offscreen");
            if (inject && slot == 0) {
                cmd->CopyBuffer(handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, 0, 0, 4);
                TEST_ASSERT(!cmd->End() && !cmd->Submit() && cmd->Reset() && cmd->Begin(),
                            "Missing copy must reject recording and allow retry");
            }
            if (inject) lumencompare::Begin(slot + 1);
            pipeline.RenderWithCommandBuffer(scene, view, target, desc, cmd, slot, handle, fence);
            if (inject) {
                TEST_ASSERT(lumencompare::items.size() == 1 && lumencompare::items.front().name == "DeferredOutput" &&
                            lumencompare::items.front().staging != handles::INVALID_RESOURCE,
                            "Each recording must stage only its own deferred output");
            }
            const auto draws = cmd->GetStats().drawCallCount;
            TEST_ASSERT(pipeline.GetFrameCount() == slot + 1 && draws && pipeline.recorded_surface_cache_,
                        "Expected a rendered frame with Surface Cache");
            QueueSubmitInfo info{};
            info.cmdBuffer = handle;
            info.signalFence = fence;
            TEST_ASSERT(cmd->End() && device.Submit(info), "Real graphics submit");
            if (inject && slot == 0) {
                bool injected = false;
                auto* liveDevice = pipeline.device_;
                const bool accepted = pipeline.FinishOffscreenSubmissionWithWait(slot, fence, handle, true,
                    [&](RHICommandBuffer& submitted) {
                        injected = &submitted == cmd && submitted.GetState() == CommandBufferState::Submitted &&
                                   timeline.Submitted() == 1 && timeline.Completed() == 0;
                        // Withhold idle confirmation from the eager drain as well.
                        // The native device, command and fence remain live.
                        pipeline.device_ = nullptr;
                        return false;
                    });
                const bool held = !pipeline.RecoverPendingSubmission() && pipeline.uncertain_submission_ &&
                    pipeline.retained_command_ == handle && rhi::GetCommandBuffer(handle) == cmd &&
                    lumencompare::items.size() == 1 && lumencompare::items.front().staging != handles::INVALID_RESOURCE &&
                    timeline.Submitted() == 1 && timeline.Completed() == 0;
                pipeline.device_ = liveDevice;
                const bool recovered = pipeline.RecoverPendingSubmission();
                TEST_ASSERT(injected && !accepted && held && recovered && device.GetLastWaitIdleResult() == VK_SUCCESS &&
                            !pipeline.uncertain_submission_ && pipeline.retained_command_ == handles::INVALID_COMMAND_BUFFER &&
                            !rhi::GetCommandBuffer(handle), "Only confirmed idle may retire the timed-out command");
                TEST_ASSERT(lumencompare::items.empty() && !lumencompare::enabled,
                            "Confirmed idle must discard the failed frame's diagnostic copy");
            } else {
                TEST_ASSERT(pipeline.FinishOffscreenSubmission(slot, fence, handle, true) &&
                            rhi::GetCommandBuffer(handle) == cmd, "Next command must complete and remain caller-owned");
                device.DestroyCommandBuffer(handle);
                if (inject) {
                    if (std::getenv("PRIMAL_P1_RECOVERY_CAPTURE")) {
                        TEST_ASSERT(lumencompare::Drain(&device, slot, pipeline.GetGIFrameIndex()), "Recovered output");
                    } else {
                        lumencompare::DiscardPending(&device);
                    }
                    prism::test::UnsetEnv("LUMEN_COMPARE_DIR");
                    prism::test::UnsetEnv("LUMEN_COMPARE_FRAMES");
                    prism::test::UnsetEnv("LUMEN_COMPARE_PASSES");
                    prism::test::UnsetEnv("LUMEN_COMPARE_TEXTURE_ROIS");
                }
            }
            TEST_ASSERT(timeline.Submitted() == slot + 1 && timeline.Completed() == slot + 1 &&
                        pipeline.CanRecordFrame() && pipeline.RecoverPendingSubmission() &&
                        !rhi::GetCommandBuffer(handle) && device.WaitForSync(fence, 0),
                        "Submission, release, or real fence not confirmed");
            device.DestroySync(fence);
            if (inject && slot == 0) {
                // The real queue is now drained. Insert a synthetic pending
                // ticket without a fence so no GPU wait can confirm it. Even
                // an empty replacement must leave the prior staging intact.
                const auto savedTimeline = timeline;
                const auto epoch = pipeline.surface_scene_epoch_;
                auto* snapshot = pipeline.scene_snapshot_.get();
                TEST_ASSERT(snapshot && snapshot->GetInstanceCount() && snapshot->GetClusterRefCount(),
                            "Expected live culling inputs");
                const auto instances = snapshot->GetInstanceCount();
                const auto clusters = snapshot->GetClusterRefCount();
                TEST_ASSERT(snapshot->NeedsFullRebuild(),
                            "A failed wait cannot certify the previous pose or cluster copy");
                pipeline.resource_submissions_.Commit(device.FrameSlotCompletions(), slot);
                RenderScene empty;
                const bool deferred = DeferredCameraProbe::Run(pipeline, empty);
                pipeline.resource_submissions_ = savedTimeline;
                TEST_ASSERT(deferred && snapshot->NeedsFullRebuild() &&
                            snapshot->GetInstanceCount() == instances && snapshot->GetClusterRefCount() == clusters &&
                            pipeline.surface_scene_epoch_ == epoch,
                            "Unconfirmed completion must defer the snapshot before Rebind");
                PRIMAL_LOG_STREAM(Info, "Render") << "[P1SnapshotRetry] deferred=1 instances=" << instances
                    << " clusters=" << clusters << " epoch=" << epoch;
            } else if (slot == 0) {
                // Replay frame two with the same inputs as recovery. An
                // unconfirmed wait invalidates both the copy and SSGI history.
                pipeline.scene_snapshot_->MarkFullRebuild();
                pipeline.ResolveScreenSpaceRecording(false);
            } else {
                TEST_ASSERT(!pipeline.WasCameraCutThisFrame(),
                            "Deferred camera must not reset the recovered view's temporal history");
            }
            PRIMAL_LOG_STREAM(Info, "Render") << "[P1WaitRecovery] submitted=" << timeline.Submitted()
                << " completed=" << timeline.Completed() << " wait_injected=" << int(inject && slot == 0)
                << " draws=" << draws << " can_record=1 released=1";
        }
        return TestResult::Passed;
    }
};
} // namespace prism::graphics

// T4.6.5 part 26 — Sponza end-to-end on Vulkan production Render() path.
// Replaces Part 24's empty scene with the full Sponza scene: loads Sponza.model
// via SceneDataAdapter, creates per-mesh MaterialInstance + game_entity +
// cluster + RenderProxy, wires GPUMaterialRegistry to GPUDrivenDrawPipeline,
// then fires Render() at 1280×720 with camera+light matching TestDawnForwardRenderer.
//
// Pattern lifted from TestDawnForwardRenderer.cpp:430-460 (Sponza load),
// 640-753 (per-mesh setup), 2530-2615 (material registry wiring). Camera
// defaults from TestDawnForwardRenderer.h:111-113.
TestResult TestVulkanStandardPipelineRender_NonEditor(bool waitRecovery) {
    const char* assets = std::getenv("PRIMAL_TEST_ASSET_DIR");
    const auto testRoot = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path();
    const auto assetDir = assets && *assets ? std::filesystem::path(assets) : testRoot / "assets";
    const std::string baseDir = assetDir.generic_string() + "/";
    // Signed-v3 asset: the legacy Sponza.model encodes t_sign low bits as zero
    // for every vertex (normal/tangent Z signs lost) — surfaces decode facing
    // away from the light, direct lighting dies, and gamma-lifting the flat
    // dark result reads as a washed-out pale image. Same repaired asset the
    // Metal integration test uses; same SceneDataAdapter loader.
    const std::string modelPath = baseDir + "Sponza_pipeline_signed_v3.model";
    std::ifstream file(modelPath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[Part26] Cannot open " << modelPath
            << ". Set PRIMAL_TEST_ASSET_DIR to the signed Sponza fixture directory.";
        return TestResult::Failed;
    }
    std::streamsize modelSize = file.tellg();
    TEST_ASSERT(modelSize > 0 && static_cast<u64>(modelSize) <= (std::numeric_limits<u32>::max)(),
                "Invalid signed Sponza asset size");
    file.seekg(0, std::ios::beg);
    primal::utl::vector<char> modelBuffer(static_cast<u64>(modelSize));
    TEST_ASSERT(file.read(modelBuffer.data(), modelSize), "Read Sponza_pipeline_signed_v3.model");

    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");

    // JobSystem is required by GPUMaterialRegistry::BuildAsync.
    if (!prism::jobsystem::JobSystem::Initialize(
            prism::jobsystem::JobSchedulerConfig::Default())) {
        std::cerr << "[Part26] JobSystem init failed" << std::endl;
        return TestResult::Failed;
    }

    struct JobSystemScope {
        ~JobSystemScope() { primal::jobsystem::JobSystem::Shutdown(); }
    } jobs;

    StandardRenderPipeline pipeline;
    if (waitRecovery) pipeline.EnableResourceSubmissions();
    TEST_ASSERT(pipeline.Initialize(fx.base), "Initialize");

    // Load shaders (real DeferredLighting port from Part 25 + Blit for FinalBlit).
    auto loadSpv = [](const char* relpath) -> std::vector<u8> {
        std::ifstream f(relpath, std::ios::binary | std::ios::ate);
        if (!f) return {};
        std::streamsize sz = f.tellg();
        f.seekg(0);
        std::vector<u8> bytes(static_cast<size_t>(sz));
        f.read(reinterpret_cast<char*>(bytes.data()), sz);
        return bytes;
    };
    auto deferredVsBytes = loadSpv("Engine/Graphics/Vulkan/shaders/Forward/DeferredLighting.vert.spv");
    auto deferredFsBytes = loadSpv("Engine/Graphics/Vulkan/shaders/Forward/DeferredLighting.frag.spv");
    TEST_ASSERT(!deferredVsBytes.empty() && !deferredFsBytes.empty(),
                "Load DeferredLighting.vert.spv + .frag.spv");
    auto blitVsBytes = loadSpv("Engine/Graphics/Vulkan/shaders/Forward/Blit.vert.spv");
    auto blitFsBytes = loadSpv("Engine/Graphics/Vulkan/shaders/Forward/Blit.frag.spv");
    TEST_ASSERT(!blitVsBytes.empty() && !blitFsBytes.empty(),
                "Load Blit.vert.spv + Blit.frag.spv");

    ShaderHandle deferredVs = fx.base->CreateShader(
        deferredVsBytes.data(), deferredVsBytes.size(), ShaderStage::Vertex, "main");
    ShaderHandle deferredFs = fx.base->CreateShader(
        deferredFsBytes.data(), deferredFsBytes.size(), ShaderStage::Pixel, "main");
    TEST_ASSERT(deferredVs != handles::INVALID_SHADER, "CreateShader DeferredLighting.vert");
    TEST_ASSERT(deferredFs != handles::INVALID_SHADER, "CreateShader DeferredLighting.frag");
    ShaderHandle blitVs = fx.base->CreateShader(
        blitVsBytes.data(), blitVsBytes.size(), ShaderStage::Vertex, "main");
    ShaderHandle blitFs = fx.base->CreateShader(
        blitFsBytes.data(), blitFsBytes.size(), ShaderStage::Pixel, "main");

    StandardRenderPipeline::ShaderHandles shaderHandles;
    shaderHandles.deferred_vs = deferredVs;
    shaderHandles.deferred_ps = deferredFs;
    shaderHandles.blit_vs = blitVs;
    shaderHandles.blit_ps = blitFs;

    // Phase 2: load Fusion + GIGather SPIR-V shaders so SSAO/DDGI output can be
    // composited into the final image. Without these, fusion_module_ stays null
    // and SSAO's output is never consumed → all-black render.
    auto fusionIndirectBytes = loadSpv("Engine/Graphics/Vulkan/shaders/Lumen/FusionIndirect.frag.spv");
    auto fusionCompositeBytes = loadSpv("Engine/Graphics/Vulkan/shaders/Lumen/FusionComposite.frag.spv");
    auto giGatherBytes = loadSpv("Engine/Graphics/Vulkan/shaders/Lumen/DDGIGIGather.comp.spv");
    if (!fusionIndirectBytes.empty()) {
        shaderHandles.fusion_indirect_ps = fx.base->CreateShader(
            fusionIndirectBytes.data(), fusionIndirectBytes.size(), ShaderStage::Pixel, "fusion_indirect");
    }
    if (!fusionCompositeBytes.empty()) {
        shaderHandles.fusion_composite_ps = fx.base->CreateShader(
            fusionCompositeBytes.data(), fusionCompositeBytes.size(), ShaderStage::Pixel, "fusion_composite");
    }
    if (!giGatherBytes.empty()) {
        shaderHandles.gi_gather = fx.base->CreateShader(
            giGatherBytes.data(), giGatherBytes.size(), ShaderStage::Compute, "ddgi_gi_gather");
    }
    pipeline.SetShaderHandles(shaderHandles);

    // Phase 2 test: Medium preset enables SSAO + SSGI + DDGI + Fusion.
    // SSGI (Phase 3) and DDGI (MoltenVK spvUnsafeArray issue) Initialize fails
    // gracefully — their passes stay null but Fusion still composites SSAO.
    lumen::LumenConfig lumenConfig{};
    lumenConfig.quality = lumen::LumenQualityPreset::Medium;
    pipeline.SetLumenConfig(lumenConfig);
    // Repro knobs: PRIMAL_TEST_SSR=1 / PRIMAL_TEST_FOG=1 force-enable the two
    // composite features the editor/High preset turns on, to verify their
    // effect on the final image (washout attribution).
    if (getenv("PRIMAL_TEST_SSR") || getenv("PRIMAL_TEST_FOG")) {
        auto settings = pipeline.GetSettings();
        if (getenv("PRIMAL_TEST_SSR")) settings.quality.enable_ssr = true;
        if (getenv("PRIMAL_TEST_FOG")) settings.quality.enable_froxel_fog = true;
        pipeline.UpdateSettings(settings);
        std::cout << "[Part26] Forced settings: ssr="
                  << (getenv("PRIMAL_TEST_SSR") ? 1 : 0)
                  << " fog=" << (getenv("PRIMAL_TEST_FOG") ? 1 : 0) << std::endl;
    }

    // -------------------------------------------------------------
    // Step 1: Load Sponza.model via SceneDataAdapter.
    // -------------------------------------------------------------
    SceneDataAdapter adapter;
    auto sceneMeshes = adapter.LoadRenderItemData(
        fx.base, modelBuffer.data(), (u32)modelBuffer.size());
    TEST_ASSERT(!sceneMeshes.empty(), "LoadRenderItemData");
    std::cout << "[Part26] Loaded " << sceneMeshes.size() << " meshes from Sponza.model" << std::endl;

    // -------------------------------------------------------------
    // Step 2: Create shared Material + fallback textures + sampler.
    // -------------------------------------------------------------
    auto material = std::make_shared<Material>();

    constexpr u32 FALLBACK_SIZE = 1024;
    std::vector<unsigned char> whiteBuf(FALLBACK_SIZE * FALLBACK_SIZE * 4, 255);
    std::vector<unsigned char> flatNormalBuf(FALLBACK_SIZE * FALLBACK_SIZE * 4, 0);
    for (u32 i = 0; i < FALLBACK_SIZE * FALLBACK_SIZE; ++i) {
        flatNormalBuf[i * 4 + 0] = 128;
        flatNormalBuf[i * 4 + 1] = 128;
        flatNormalBuf[i * 4 + 2] = 255;
        flatNormalBuf[i * 4 + 3] = 255;
    }
    std::vector<unsigned char> defaultORMBuf(FALLBACK_SIZE * FALLBACK_SIZE * 4, 0);
    for (u32 i = 0; i < FALLBACK_SIZE * FALLBACK_SIZE; ++i) {
        defaultORMBuf[i * 4 + 0] = 255;  // AO=1
        defaultORMBuf[i * 4 + 1] = 128;  // roughness=0.5
        defaultORMBuf[i * 4 + 2] = 0;    // metallic=0
        defaultORMBuf[i * 4 + 3] = 255;
    }
    ResourceHandle fallbackDiffuse = CreateTextureFromData(
        fx.base, FALLBACK_SIZE, FALLBACK_SIZE, whiteBuf.data(), DataFormat::RGBA8_sRGB);
    ResourceHandle fallbackNormal = CreateTextureFromData(
        fx.base, FALLBACK_SIZE, FALLBACK_SIZE, flatNormalBuf.data());
    ResourceHandle fallbackORM = CreateTextureFromData(
        fx.base, FALLBACK_SIZE, FALLBACK_SIZE, defaultORMBuf.data());
    TEST_ASSERT(fallbackDiffuse != handles::INVALID_RESOURCE, "fallbackDiffuse");
    TEST_ASSERT(fallbackNormal != handles::INVALID_RESOURCE, "fallbackNormal");
    TEST_ASSERT(fallbackORM != handles::INVALID_RESOURCE, "fallbackORM");

    SamplerDesc samplerDesc{};
    samplerDesc.minFilter = FilterMode::Linear;
    samplerDesc.magFilter = FilterMode::Linear;
    samplerDesc.addressU = TextureAddressMode::Wrap;
    samplerDesc.addressV = TextureAddressMode::Wrap;
    samplerDesc.addressW = TextureAddressMode::Wrap;
    samplerDesc.comparisonFunc = ComparisonFunc::Never;
    SamplerHandle materialSampler = fx.base->CreateSampler(samplerDesc);
    TEST_ASSERT(materialSampler != handles::INVALID_SAMPLER, "materialSampler");

    // -------------------------------------------------------------
    // Step 3: Per-mesh MaterialInstance + game_entity + cluster + RenderProxy.
    // -------------------------------------------------------------
    RenderScene scene;
    u32 texLoaded = 0, texFailed = 0;
    std::vector<std::shared_ptr<MaterialInstance>> materialInstances;
    std::vector<prism::game_entity::entity> entities;
    std::vector<prism::cluster::component> clusterComps;

    for (u32 i = 0; i < sceneMeshes.size(); ++i) {
        auto& meshInfo = sceneMeshes[i];
        meshInfo.material = material;

        auto matInst = std::make_shared<MaterialInstance>(material.get());
        if (!matInst->Initialize(fx.base)) {
            std::cerr << "[Part26] MaterialInstance init failed for mesh " << i << std::endl;
            matInst = std::make_shared<MaterialInstance>(material.get());
        }

        // Load textures (fallback when missing).
        ResourceHandle diffuseTex = handles::INVALID_RESOURCE;
        std::string diffusePath = ResolveTexturePath(baseDir, meshInfo.diffuseTexturePath);
        if (!diffusePath.empty()) diffuseTex = LoadTextureFromFile(fx.base, diffusePath);
        if (diffuseTex == handles::INVALID_RESOURCE) { diffuseTex = fallbackDiffuse; texFailed++; }
        else texLoaded++;

        ResourceHandle normalTex = handles::INVALID_RESOURCE;
        std::string normalPath = ResolveTexturePath(baseDir, meshInfo.normalTexturePath);
        if (!normalPath.empty()) normalTex = LoadTextureFromFile(fx.base, normalPath);
        if (normalTex == handles::INVALID_RESOURCE) normalTex = fallbackNormal;

        ResourceHandle ormTex = handles::INVALID_RESOURCE;
        std::string ormPath = ResolveTexturePath(baseDir, meshInfo.ormTexturePath);
        if (!ormPath.empty()) ormTex = LoadTextureFromFile(fx.base, ormPath);
        if (ormTex == handles::INVALID_RESOURCE) ormTex = fallbackORM;

        matInst->SetTexture(0, diffuseTex);
        matInst->SetTexture(1, normalTex);
        matInst->SetTexture(2, ormTex);
        matInst->SetSampler(3, materialSampler);
        matInst->Update(fx.base);

        meshInfo.materialInstance = matInst;
        materialInstances.push_back(matInst);

        // Create game_entity + cluster component for meshlet pipeline.
        prism::game_entity::entity_info entInfo{};
        prism::transform::init_info tfInfo{};
        tfInfo.position[0] = 0.0f;
        tfInfo.position[1] = 0.0f;
        tfInfo.position[2] = 0.0f;
        tfInfo.rotation[0] = 0.0f;
        tfInfo.rotation[1] = 0.0f;
        tfInfo.rotation[2] = 0.0f;
        tfInfo.rotation[3] = 1.0f;  // identity quaternion
        entInfo.transform = &tfInfo;
        prism::game_entity::entity entity = prism::game_entity::create(entInfo);
        TEST_ASSERT(entity.is_valid(), "game_entity::create");
        entities.push_back(entity);

        prism::cluster::init_info clusterInit{};
        clusterInit.geometry_content_id = meshInfo.meshEntityId;
        prism::cluster::component clusterComp = prism::cluster::create(clusterInit, entity);
        clusterComps.push_back(clusterComp);

        RenderProxy proxy;
        proxy.materialId = meshInfo.meshEntityId;
        proxy.entityId = meshInfo.meshEntityId;
        proxy.meshId = clusterComp;
        proxy.transform = rhimath::MatrixIdentity();
        if (meshInfo.mesh && meshInfo.mesh->IsValid()) {
            proxy.worldAABB = meshInfo.mesh->GetLocalAABB();
        }
        scene.AddProxy(proxy);
    }
    std::cout << "[Part26] Textures: " << texLoaded << " loaded, " << texFailed << " fallback" << std::endl;
    std::cout << "[Part26] Scene proxies: " << scene.GetProxies().size() << std::endl;

    // -------------------------------------------------------------
    // Step 4: GPUMaterialRegistry wiring.
    // -------------------------------------------------------------
    auto* registry = new prism::graphics::nanite::GPUMaterialRegistry();
    u32 registeredCount = 0;
    for (auto& meshInfo : sceneMeshes) {
        if (meshInfo.materialInstance) {
            auto matID = registry->RegisterMaterial(meshInfo.materialInstance.get());
            if (matID != prism::graphics::nanite::GPUMaterialRegistry::INVALID_MATERIAL_ID) {
                meshInfo.gpuMaterialId = matID;
                registeredCount++;
            }
        }
    }
    std::cout << "[Part26] Registered " << registeredCount << " materials" << std::endl;

    // Patch proxy.materialId from entity_id → gpuMaterialId.
    for (auto& meshInfo : sceneMeshes) {
        if (meshInfo.materialInstance && meshInfo.gpuMaterialId != prism::id::invalid_id) {
            for (const auto& proxy : scene.GetProxies()) {
                if (proxy.entityId == meshInfo.meshEntityId) {
                    RenderProxy patched = proxy;
                    patched.materialId = meshInfo.gpuMaterialId;
                    scene.UpdateProxy(meshInfo.meshEntityId, patched);
                    break;
                }
            }
        }
    }

    auto buildJob = registry->BuildAsync(fx.base);
    buildJob.Wait();
    TEST_ASSERT(registry->UploadToGPU(fx.base), "Material upload");
    std::cout << "[Part26] Materials uploaded to GPU" << std::endl;

    // Wire to GPUDrivenDrawPipeline singleton (created by InitializeSubsystems).
    auto& gpuDraw = prism::graphics::nanite::GPUDrivenDrawPipeline::Get();
    gpuDraw.SetMaterialDataBuffer(registry->GetMaterialDataBuffer());
    SamplerDesc texSamplerDesc{};
    texSamplerDesc.minFilter = FilterMode::Linear;
    texSamplerDesc.magFilter = FilterMode::Linear;
    texSamplerDesc.mipFilter = FilterMode::Linear;
    texSamplerDesc.addressU = TextureAddressMode::Wrap;
    texSamplerDesc.addressV = TextureAddressMode::Wrap;
    texSamplerDesc.addressW = TextureAddressMode::Wrap;
    texSamplerDesc.maxAnisotropy = 1;
    texSamplerDesc.minLod = 0.0f;
    texSamplerDesc.maxLod = 100.0f;
    texSamplerDesc.comparisonFunc = ComparisonFunc::Never;
    SamplerHandle texSampler = fx.base->CreateSampler(texSamplerDesc);
    TEST_ASSERT(texSampler != handles::INVALID_SAMPLER, "Create material array sampler");
    // The draw pipeline owns its defaults. This fixture only lends it the
    // material registry's arrays and our sampler while recording the scene.
    const auto defaultAlbedo = gpuDraw.GetAlbedoTextureArray();
    const auto defaultNormal = gpuDraw.GetNormalTextureArray();
    const auto defaultORM = gpuDraw.GetORMTextureArray();
    const auto defaultSampler = gpuDraw.GetTextureSampler();
    gpuDraw.SetTextureArrays(
        registry->GetAlbedoTextureArray(),
        registry->GetNormalTextureArray(),
        registry->GetORMTextureArray(),
        texSampler);

    // -------------------------------------------------------------
    // Step 5: Directional light + camera (TestDawnForwardRenderer defaults).
    // -------------------------------------------------------------
    RenderLight sunLight;
    sunLight.type = LightType::Directional;
    sunLight.direction = v3{0.5f, -0.7f, 0.3f};
    sunLight.color = v3{1.0f, 0.95f, 0.9f};
    sunLight.intensity = 3.0f;
    scene.AddLight(sunLight);

    constexpr u32 W = 1280, H = 720;
    v3 cameraPos{0.0f, 5.0f, -10.0f};
    float cameraYaw = 3.14159265f;
    float cameraPitch = -0.291f;
    float cosPitch = cosf(cameraPitch);
    v3 forward{
        -sinf(cameraYaw) * cosPitch,
        sinf(cameraPitch),
        -cosf(cameraYaw) * cosPitch
    };
    v3 target = cameraPos + forward;
    v3 up{0.0f, 1.0f, 0.0f};

    RenderView view;
    // The original probe looks at the exterior wall. Exercise temporal
    // recovery on the same interior columns as the Sponza window tests.
    if (waitRecovery) {
        cameraPos = v3{0.f, 5.f, 0.f};
        target = v3{1.f, 5.f, 0.f};
    }
    m4x4 viewMat = rhimath::CreateLookAtMatrix(cameraPos, target, up);
    view.SetViewMatrix(viewMat);
    m4x4 projMat = rhimath::CreatePerspectiveMatrix(
        60.0f * rhimath::constants::DEG_TO_RAD,
        static_cast<float>(W) / static_cast<float>(H), 0.1f, 1000.0f);
    view.SetProjectionMatrix(projMat);
    view.Cull(scene);

    // -------------------------------------------------------------
    // Step 6: Render target + Render() + readback + SavePNG.
    // -------------------------------------------------------------
    TextureDesc rtDesc{
        {W, H, 1}, 1, 1,
        DataFormat::BGRA8_UNorm,
        TextureType::Texture2D,
        TextureUsage::RenderTarget | TextureUsage::CopySource | TextureUsage::ShaderResource,
        GPUMemoryUsage::Static,
        "SponzaRT"
    };
    ResourceHandle renderTarget = fx.base->CreateTexture(rtDesc);
    TEST_ASSERT(renderTarget != handles::INVALID_RESOURCE, "CreateTexture renderTarget");

    // CPU reference reconstruction for convention diagnosis.
    {
        prism::graphics::rhi::math::m4x4 vp = projMat * viewMat;
        auto inv = prism::graphics::rhi::math::Inverse(vp);
        float depthMid = 0.955f;
        auto wh = inv * prism::graphics::rhi::math::v4{0.f, 0.f, depthMid, 1.f};
        auto wp = wh / wh.w;
        std::cout << "[CPUScreenRecon] center@0.955: world=(" << wp.x << "," << wp.y << "," << wp.z << ")" << std::endl;
    }

    if (waitRecovery) {
        TEST_ASSERT(OffscreenWaitRecoveryProbe::Run(pipeline, *fx.vk, scene, view, renderTarget, rtDesc, true)
                    == TestResult::Passed, "Offscreen wait recovery");
    } else {
        std::cout << "[Part26] Invoking StandardRenderPipeline::Render()..." << std::endl;
        // GI warmup: DDGI probes EMA-accumulate and GlobalSDF voxelization retries
        // once the streaming upload populates gpuDraw's global buffers (skipped on
        // frame 0). A single frame leaves probes at the dim sky-estimate init and
        // the SDF empty, so GI collapses to the floor constant. Render a warmup
        // sequence and measure the settled state.
        for (int warm = 0; warm < 30; ++warm) {
            const auto before = pipeline.GetFrameCount();
            pipeline.Render(scene, view, renderTarget, rtDesc);
            TEST_ASSERT(pipeline.GetFrameCount() == before + 1, "Vulkan warmup frame was not completed");
        }
        std::cout << "[Part26] Render() completed 30 GI warmup frames." << std::endl;
    }

    // Use the same mip-0 extent for staging, copying and indexing every dump.
    // Gather, fusion and SSGI can run at independent resolutions.
    bool readbacksOK = true;
    auto readTexture = [&](const char* tag, ResourceHandle tex, DataFormat expected, auto inspect) {
        auto fail = [&](const char* reason) {
            readbacksOK = false;
            PRIMAL_LOG_STREAM(Error, "RHI") << "[SmokeReadback] " << tag << " failed: " << reason;
        };
        u32 tw = 0, th = 0;
        if (tex == handles::INVALID_RESOURCE || !fx.base->GetTextureSize(tex, tw, th) || !tw || !th)
            return fail("invalid texture extent");
        const auto format = fx.base->GetTextureFormat(tex);
        if (format != expected) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[SmokeReadback] " << tag
                << " expected=" << expected << " actual=" << format;
            return fail("unexpected texture format");
        }
        u32 stride = 0;
        switch (format) {
        case DataFormat::RGBA16_Float: stride = 8; break;
        case DataFormat::BGRA8_UNorm:
        case DataFormat::D32_Float:    stride = 4; break;
        case DataFormat::R8_UNorm:     stride = 1; break;
        default: return fail("unsupported texture format");
        }
        const u64 pixels = static_cast<u64>(tw) * th;
        if (pixels > (std::numeric_limits<std::size_t>::max)() / stride)
            return fail("readback size overflow");
        BufferDesc desc{};
        desc.size = pixels * stride;
        desc.type = BufferType::Raw;
        desc.memoryUsage = GPUMemoryUsage::Readback;
        desc.name = tag;
        const auto buffer = fx.base->CreateBuffer(desc);
        if (buffer == handles::INVALID_RESOURCE) return fail("CreateBuffer");
        const auto handle = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
        auto* cmd = fx.vk->GetCommandBuffer(handle);
        u64 capacity = 0;
        bool complete = false;
        if (fx.base->GetBufferByteSize(buffer, capacity) && capacity >= desc.size &&
            cmd && cmd->Reset() && cmd->Begin()) {
            BufferTextureCopyRegion region{};
            region.imageSubresource = {0, 0, 1};
            region.imageExtent = {tw, th, 1};
            // VulkanCommandBuffer transitions to transfer source and restores the resting layout.
            cmd->CopyTextureToBuffer(tex, buffer, &region, 1);
            cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                               AccessFlag::TransferWrite, AccessFlag::HostRead);
            if (cmd->End() && cmd->Submit(0)) {
                complete = cmd->WaitForCompletion();
                if (!complete && !fx.base->WaitIdleConfirmed()) {
                    fail("pending copy cannot be safely released");
                    std::fflush(stderr);
                    std::_Exit(7);
                }
            }
        }
        if (handle != handles::INVALID_COMMAND_BUFFER) fx.base->DestroyCommandBuffer(handle);
        const auto* data = complete ? static_cast<const u8*>(fx.base->MapBuffer(buffer, 0, desc.size)) : nullptr;
        if (data) {
            inspect(data, tw, th);
            fx.base->UnmapBuffer(buffer);
        } else {
            fail(complete ? "MapBuffer" : "record, submit or wait");
        }
        fx.base->DestroyBuffer(buffer);
    };

    // === Quantitative attribution dumps: deferred(direct) / gather(GI) / final ===
    if (!waitRecovery) {
        const u32 nextFrame = static_cast<u32>(pipeline.GetFrameCount());
        const u32 lastFrame = nextFrame - 1;
        const u32 completedSlot = lumen::DDGISlotsForFrame(lastFrame).currentIndex;
        auto dumpStats = [&](const char* tag, ResourceHandle tex, DataFormat format) {
            readTexture(tag, tex, format, [&](const u8* m, u32 tw, u32 th) {
                const bool halfFloat = format == DataFormat::RGBA16_Float;
                const u32 strideBytes = halfFloat ? 8 : 4;
                double sum = 0.0, mx = 0.0; u64 n = 0, over1 = 0;
                auto h2f = prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat;
                for (u32 y = 0; y < th; y += 4) {
                    for (u32 x = 0; x < tw; x += 4) {
                        float r, g, b;
                        if (halfFloat) {
                            const u16* px = reinterpret_cast<const u16*>(&m[((u64)y * tw + x) * strideBytes]);
                            r = h2f(px[0]); g = h2f(px[1]); b = h2f(px[2]);
                        } else {
                            const u8* px = &m[((u64)y * tw + x) * strideBytes];
                            r = px[2] / 255.0f; g = px[1] / 255.0f; b = px[0] / 255.0f; // BGRA
                        }
                        double lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        sum += lum; if (lum > mx) mx = lum; if (lum > 1.0) ++over1; ++n;
                    }
                }
                std::cout << "[ChainDump] " << tag << " avgLum=" << (sum / n)
                          << " maxLum=" << mx << " over1=" << over1 << "/" << n
                          << " extent=" << tw << "x" << th << std::endl;
            });
        };
        if (auto* dmod = pipeline.GetDeferredLightingModule())
            dumpStats("deferred(direct)", dmod->GetOutputTexture(completedSlot), DataFormat::RGBA16_Float);
        auto* gather = pipeline.GetGIGatherModule();
        const auto gt = gather ? gather->GetOutputTexture() : handles::INVALID_RESOURCE;
        readTexture("GatherPixels", gt, DataFormat::RGBA16_Float, [&](const u8* gm, u32 tw, u32 th) {
            auto h2f = prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat;
            std::cout << "[GatherPixels]";
            for (u32 i = 0; i < 5; ++i) {
                // Preserve the five original positions on a 640 x 360 reference grid.
                const u32 x = static_cast<u32>((40ull + i * 100ull) * tw / 640);
                const u32 y = static_cast<u32>((100ull + i * 60ull) * th / 360);
                const u16* px = reinterpret_cast<const u16*>(&gm[((u64)y * tw + x) * 8]);
                std::cout << " (" << x << "," << y << ": "
                          << h2f(px[0]) << "," << h2f(px[1]) << "," << h2f(px[2]) << ")";
            }
            std::cout << std::endl;
        });
        // Raw depth content stats (D32, 4 bytes/texel) after the full render.
        {
            auto& gpuDrawD = prism::graphics::nanite::GPUDrivenDrawPipeline::Get();
            rhi::ResourceHandle dt = gpuDrawD.GetGBufferDepthSampleable();
            readTexture("depthRaw", dt, DataFormat::D32_Float, [&](const u8* dm, u32 tw, u32 th) {
                double mn = 1e9, mx = -1e9, sum = 0; u64 n = 0;
                for (u32 y = 0; y < th; y += 4) {
                    for (u32 x = 0; x < tw; x += 4) {
                        float d;
                        std::memcpy(&d, &dm[((u64)y * tw + x) * 4], 4);
                        mn = std::min(mn, (double)d); mx = std::max(mx, (double)d);
                        sum += d; ++n;
                    }
                }
                std::cout << "[ChainDump] depthRaw min=" << mn << " max=" << mx
                          << " avg=" << (sum / n) << std::endl;
            });
        }
        dumpStats("gather(GI)", gt, DataFormat::RGBA16_Float);
        // Visibility is optional when the shadow module does not produce a texture.
        if (auto* smod = pipeline.GetShadowMapModule()) {
            rhi::ResourceHandle vt = smod->GetShadowVisibilityTexture(completedSlot);
            if (vt != rhi::handles::INVALID_RESOURCE) {
                readTexture("shadowVis", vt, DataFormat::R8_UNorm, [&](const u8* vm, u32 tw, u32 th) {
                    double sum = 0; u64 lit = 0, occ = 0, mid = 0, n = 0;
                    for (u64 i = 0; i < static_cast<u64>(tw) * th; i += 4) {
                        double v = vm[i] / 255.0;
                        sum += v; ++n;
                        if (v > 0.9) ++lit; else if (v < 0.1) ++occ; else ++mid;
                    }
                    std::cout << "[ChainDump] shadowVis avg=" << (sum / n)
                              << " lit(>0.9)=" << lit << " mid=" << mid
                              << " occ(<0.1)=" << occ << "/" << n << std::endl;
                });
            }
        }
        // GBuffer normal samples: decode a grid of world normals (BGRA8, *2-1).
        {
            auto& gpuDrawNS = prism::graphics::nanite::GPUDrivenDrawPipeline::Get();
            rhi::ResourceHandle nt = gpuDrawNS.GetGBufferNormal();
            readTexture("gbufferNormal", nt, DataFormat::BGRA8_UNorm, [&](const u8* nm, u32 tw, u32 th) {
                std::cout << "[ChainDump] gbufferNormal decoded grid (row x: nrm):" << std::endl;
                for (u32 ry : {100u, 360u, 620u, 700u}) {
                    const auto row = static_cast<u32>(static_cast<u64>(ry) * th / H);
                    std::cout << "  y=" << row << ":";
                    for (u32 rx = 80; rx < W; rx += 320) {
                        const auto x = static_cast<u32>(static_cast<u64>(rx) * tw / W);
                        const u8* p = &nm[((u64)row * tw + x) * 4];
                        float nx = (p[2] / 255.0f) * 2 - 1;  // BGRA
                        float ny = (p[1] / 255.0f) * 2 - 1;
                        float nz = (p[0] / 255.0f) * 2 - 1;
                        std::cout << " (" << x << ":" << nx << "," << ny << "," << nz << ")";
                    }
                    std::cout << std::endl;
                }
            });
        }
        dumpStats("final(BGRA8)", renderTarget, DataFormat::BGRA8_UNorm);
        // DDGI probe irradiance sanity: probe 0's SH9 coefficients from the
        // slot GIGather read on the last completed frame.
        if (auto* ddgiP = pipeline.GetDDGIPass()) {
            rhi::ResourceHandle irr = ddgiP->GetIrradianceBuffer(lastFrame);
            if (irr != rhi::handles::INVALID_RESOURCE) {
                float* m = static_cast<float*>(fx.base->MapBuffer(irr, 0, 36 * sizeof(float)));
                if (m) {
                    std::cout << "[ProbeDump] p0.sh0=(" << m[0] << "," << m[1] << "," << m[2] << ")"
                              << " sh1=(" << m[3] << "," << m[4] << "," << m[5] << ")"
                              << " sh4=(" << m[12] << "," << m[13] << "," << m[14] << ")" << std::endl;
                    fx.base->UnmapBuffer(irr);
                }
            }
        }
        if (auto* fmod = pipeline.GetFusionCompositeModule()) {
            // Indirect takes the next frame's previous slot, composite takes the current slot.
            dumpStats("fusionIndirect", fmod->GetIndirectOutput(nextFrame), DataFormat::RGBA16_Float);
            dumpStats("fusionOutput(HDR)", fmod->GetFusionOutput(lastFrame), DataFormat::RGBA16_Float);
        } else {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[SmokeReadback] missing fusion module";
            readbacksOK = false;
        }
        // Volume fog scatter (RGBA16F): RGB=scatter lift, A=transmittance.
        if (auto* fmod2 = pipeline.GetFroxelFogPass())
            dumpStats("volScatter(fog)", fmod2->GetScatterTexture(completedSlot), DataFormat::RGBA16_Float);
    }

    // === SurfaceCache lighting-atlas dump (SC visual verification) ===
    // Reads back the card atlas LightEval produced (RGBA16F) and writes an
    // 8-bit BMP. Non-zero + spatially-varied content = Capture gathered real
    // Sponza material and LightEval lit it.
    if (!waitRecovery) {
        auto* scPass = pipeline.GetSurfaceCachePass();
        if (scPass) {
            // Diagnostic A: emissive atlas (RGBA16F).
            if (auto atlas = scPass->GetEmissiveAtlas(); atlas != handles::INVALID_RESOURCE) {
                readTexture("SC emissive", atlas, DataFormat::RGBA16_Float, [&](const u8* amapped, u32 AW, u32 AH) {
                    u64 nonZero = 0;
                    for (u64 i = 0; i < (u64)AW * AH * 8; ++i) if (amapped[i]) ++nonZero;
                    std::ofstream bmp("sc_emissive_atlas.raw", std::ios::binary);
                    if (bmp.is_open()) bmp.write(reinterpret_cast<const char*>(amapped), (u64)AW*AH*8);
                    if (bmp.is_open()) bmp.close();
                    std::cout << "[SCDump] EMISSIVE atlas (binding3 target) nonZeroBytes=" << nonZero
                              << "/" << (u64)AW * AH * 8 << std::endl;
                });
            }
            // Diagnostic B: lighting atlas (RGBA16F) — all 3 triple-buffer slots.
            for (u32 slot = 0; slot < 3; ++slot) {
                const auto atlas = scPass->GetLightingAtlas(slot);
                if (atlas == handles::INVALID_RESOURCE) continue;
                readTexture("SC lighting", atlas, DataFormat::RGBA16_Float, [&](const u8* amapped, u32 AW, u32 AH) {
                    auto* vtex = fx.vk->GetTexture(atlas);
                    std::cout << "[SCDump] slot " << slot << " handle=" << (u64)atlas
                              << " mapped=" << (amapped ? "yes" : "NO")
                              << " layout=" << (vtex ? (int)vtex->GetCurrentLayout() : -1)
                              << " view=" << (vtex && vtex->GetNativeView() ? "ok" : "NULL")
                              << " image=" << (vtex && vtex->GetNativeImage() ? "ok" : "NULL")
                              << std::endl;
                    // f16 → 8-bit, tonemap via simple clamp, write BMP
                    primal::utl::vector<u8> rgb(static_cast<u64>(AW) * AH * 4);
                    u64 nonZero = 0; double lumSum = 0.0;
                    for (u32 y = 0; y < AH; ++y) {
                        for (u32 x = 0; x < AW; ++x) {
                            const u16* px = reinterpret_cast<const u16*>(&amapped[((u64)y * AW + x) * 8]);
                            float r = prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[0]), g = prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[1]), b = prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[2]);
                            // Count texels LightEval actually wrote: alpha=1.0
                            // marks written texels even when rgb == 0 (NdotL=0).
                            if (r > 0.0f || g > 0.0f || b > 0.0f || prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[3]) > 0.5f) ++nonZero;
                            lumSum += (r + g + b) / 3.0f;
                            u8* dst = &rgb[((u64)y * AW + x) * 4];
                            dst[0] = (u8)std::min(255.0f, r * 255.0f);
                            dst[1] = (u8)std::min(255.0f, g * 255.0f);
                            dst[2] = (u8)std::min(255.0f, b * 255.0f);
                            dst[3] = 255;
                        }
                    }
                    std::ofstream bmp(("sc_lighting_atlas_s" + std::to_string(slot) + ".bmp").c_str(), std::ios::binary);
                    if (bmp.is_open()) {
                        u32 fs = 54 + AW * AH * 4;
                        u8 hdr[54] = {};
                        hdr[0]='B'; hdr[1]='M';
                        hdr[2]=fs&0xFF; hdr[3]=(fs>>8)&0xFF; hdr[4]=(fs>>16)&0xFF; hdr[5]=(fs>>24)&0xFF;
                        hdr[10]=54; hdr[14]=40;
                        hdr[18]=AW&0xFF; hdr[19]=(AW>>8)&0xFF;
                        hdr[22]=AH&0xFF; hdr[23]=(AH>>8)&0xFF;
                        hdr[26]=1; hdr[28]=32;
                        bmp.write(reinterpret_cast<const char*>(hdr), 54);
                        for (u32 y = AH; y-- > 0;)
                            bmp.write(reinterpret_cast<const char*>(&rgb[(u64)y * AW * 4]), AW * 4);
                        bmp.close();
                    }
                    std::cout << "[SCDump] slot " << slot << " nonZeroTexels="
                              << nonZero << "/" << (u64)AW * AH
                              << " avgLum=" << (lumSum / ((double)AW * AH))
                              << std::endl;
                });
            }
        }
    }

    // === DeferredLighting output dump (composition-chain diagnosis) ===
    if (!waitRecovery) {
        auto* dlMod = pipeline.GetDeferredLightingModule();
        if (dlMod) {
            for (u32 slot = 0; slot < 3; ++slot) {
                rhi::ResourceHandle dtex = dlMod->GetOutputTexture(slot);
                if (dtex == rhi::handles::INVALID_RESOURCE) continue;
                readTexture("deferred slot", dtex, DataFormat::RGBA16_Float, [&](const u8* dm, u32 tw, u32 th) {
                    double rSum = 0.0, gSum = 0.0, bSum = 0.0; u64 n = 0;
                    for (u32 y = 0; y < th; y += 4) {
                        for (u32 x = 0; x < tw; x += 4) {
                            const u16* px = reinterpret_cast<const u16*>(&dm[((u64)y * tw + x) * 8]);
                            rSum += prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[0]); gSum += prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[1]); bSum += prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[2]); ++n;
                        }
                    }
                    std::cout << "[DLDump] slot " << slot
                              << " R(shadowVis)=" << (rSum / n)
                              << " G(NdotL)=" << (gSum / n)
                              << " B=" << (bSum / n)
                              << " (" << n << " samples)" << std::endl;
                });
            }
        }
    }

    // === SSGI output dump (diagnosis: is SSGI producing black?) ===
    if (!waitRecovery) {
        auto* ssgiPass = pipeline.GetSSGIPass();
        // Dump trace and filter to narrow down zero sources.
        if (ssgiPass && ssgiPass->IsInitialized()) {
            struct TexInfo { ResourceHandle tex; const char* name; };
            TexInfo infos[] = {
                {ssgiPass->GetTraceTexture(), "trace"},
                {ssgiPass->GetFilterTexture(), "filter"},
            };
            for (const auto& ti : infos) {
                readTexture(ti.name, ti.tex, DataFormat::RGBA16_Float, [&](const u8* tm, u32 tw, u32 th) {
                    double rSum=0, gSum=0; u64 nz=0;
                    const u64 total = ((th + 7ull) / 8) * ((tw + 7ull) / 8);
                    for (u32 y = 0; y < th; y += 8) {
                        for (u32 x = 0; x < tw; x += 8) {
                            const u16* px = reinterpret_cast<const u16*>(&tm[((u64)y * tw + x) * 8]);
                            rSum += prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[0]); gSum += prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[1]);
                            if (prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[0]) > 0.001f) ++nz;
                        }
                    }
                    std::cout << "[SSGIDump] " << ti.name
                              << " R=" << (rSum/total) << " G=" << (gSum/total)
                              << " nonZero=" << nz << "/" << total << std::endl;
                });
            }
        }
        // Temporal dump
        if (ssgiPass && ssgiPass->IsInitialized()) {
            for (u32 slot = 0; slot < 3; ++slot) {
                rhi::ResourceHandle stex = ssgiPass->GetTemporalTexture(slot);
                readTexture("SSGI temporal", stex, DataFormat::RGBA16_Float, [&](const u8* sm, u32 tw, u32 th) {
                    double rSum=0, gSum=0, bSum=0, aSum=0; u64 nz=0;
                    for (u32 y = 0; y < th; y += 8) {
                        for (u32 x = 0; x < tw; x += 8) {
                            const u16* px = reinterpret_cast<const u16*>(&sm[((u64)y * tw + x) * 8]);
                            rSum += prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[0]); gSum += prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[1]);
                            bSum += prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[2]); aSum += prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[3]);
                            if (prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[0]) > 0.001f || prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[1]) > 0.001f || prism::graphics::pcg::PCGSDFReadbackManager::HalfToFloat(px[2]) > 0.001f) ++nz;
                        }
                    }
                    const u64 total = ((th + 7ull) / 8) * ((tw + 7ull) / 8);
                    std::cout << "[SSGIDump] slot " << slot
                              << " R=" << (rSum/total) << " G=" << (gSum/total)
                              << " B=" << (bSum/total) << " A(hitDist)=" << (aSum/total)
                              << " nonZero=" << nz << "/" << total << std::endl;
                });
            }
        }
    }

    // === GBuffer diagnostic dump (Phase 2 debugging) ===
    // Dump Nanite GBuffer albedo + depth to BMP to isolate whether the all-black
    // output comes from GBuffer (Nanite raster) or DeferredLighting.
    if (!waitRecovery) {
        auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
        rhi::ResourceHandle gbAlbedo = gpuDraw.GetGBufferAlbedo();
        rhi::ResourceHandle gbDepth = gpuDraw.GetGBufferDepthSampleable();

        auto dumpTexture = [&](rhi::ResourceHandle tex, const char* name, bool isDepth) {
            readTexture(name, tex, isDepth ? DataFormat::D32_Float : DataFormat::BGRA8_UNorm,
                        [&](const u8* dmapped, u32 tw, u32 th) {
                std::string fn = std::string("gbuffer_") + name + ".bmp";
                std::ofstream bmp(fn, std::ios::binary);
                if (bmp.is_open()) {
                    u32 fs = 54 + tw * th * 4;
                    u8 hdr[54] = {};
                    hdr[0]='B'; hdr[1]='M';
                    hdr[2]=fs&0xFF; hdr[3]=(fs>>8)&0xFF; hdr[4]=(fs>>16)&0xFF; hdr[5]=(fs>>24)&0xFF;
                    hdr[10]=54; hdr[14]=40;
                    hdr[18]=tw&0xFF; hdr[19]=(tw>>8)&0xFF;
                    hdr[22]=th&0xFF; hdr[23]=(th>>8)&0xFF;
                    hdr[26]=1; hdr[28]=32;
                    bmp.write(reinterpret_cast<const char*>(hdr), 54);
                    for (u32 y = th; y-- > 0;) bmp.write(reinterpret_cast<const char*>(&dmapped[static_cast<u64>(y)*tw*4]), tw*4);
                    bmp.close();
                    // Count non-zero pixels
                    u64 nz = 0;
                    for (u64 i = 0; i < static_cast<u64>(tw)*th*4; ++i) if (dmapped[i]) ++nz;
                    std::cout << "[GBufferDump] " << name << " saved (" << fn << "), nonZeroBytes=" << nz << "/" << (static_cast<u64>(tw)*th*4) << std::endl;
                }
            });
        };
        dumpTexture(gbAlbedo, "albedo", false);
        dumpTexture(gbDepth, "depth", true);
        dumpTexture(gpuDraw.GetGBufferNormal(), "normal", false);
    }

    // A black image with opaque alpha must not pass either readback check.
    std::vector<u8> reference;
    readTexture("SponzaReadback", renderTarget, DataFormat::BGRA8_UNorm,
                [&](const u8* bgra, u32 tw, u32 th) {
        if (tw != W || th != H) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[SmokeReadback] unexpected output extent=" << tw << "x" << th;
            readbacksOK = false;
            return;
        }
        constexpr u64 bytes = static_cast<u64>(W) * H * 4;
        u64 lit = 0;
        for (u64 i = 0; i < bytes; i += 4)
            lit += (bgra[i] | bgra[i + 1] | bgra[i + 2]) != 0;
        if (!lit) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[SmokeReadback] empty RGB output";
            readbacksOK = false;
        }
        if (waitRecovery) {
            reference.assign(bgra, bgra + bytes);
            // The interior reference has both shadow and lit masonry. A
            // uniform clear or a few nonzero pixels cannot prove recovery.
            u64 dark = 0, bright = 0;
            for (u64 i = 0; i < bytes; i += 4) {
                const unsigned rgb = bgra[i] + bgra[i + 1] + bgra[i + 2];
                dark += rgb < 3 * 64;
                bright += rgb > 3 * 128;
            }
            if (dark < W * H / 100 || bright < W * H / 100) readbacksOK = false;
            PRIMAL_LOG_STREAM(Info, "Render") << "[P1WaitRecovery] frame=2 lit_rgb_pixels=" << lit
                << " dark=" << dark << " bright=" << bright;
            if (!std::getenv("PRIMAL_P1_RECOVERY_CAPTURE")) return;
        }
        primal::utl::vector<u8> rgba(bytes);
        for (u64 i = 0; i < bytes; i += 4) {
            rgba[i] = bgra[i + 2];
            rgba[i + 1] = bgra[i + 1];
            rgba[i + 2] = bgra[i];
            rgba[i + 3] = bgra[i + 3];
        }
        constexpr char pngPath[] = "sponza_vulkan.png";
        if (!EngineTest::SavePNG(pngPath, rgba.data(), W, H)) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[SmokeReadback] SavePNG failed: " << pngPath;
            readbacksOK = false;
        } else {
            PRIMAL_LOG_STREAM(Info, "Render") << "[Part26] Saved " << pngPath
                << " (" << W << "x" << H << ") lit_rgb_pixels=" << lit;
        }
    });

    if (waitRecovery) {
        // Discard a fully encoded camera cut. The third frame must have
        // no submission ticket, and no consumer may sample its history.
        const auto handle = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
        auto* cmd = fx.vk->GetCommandBuffer(handle);
        TEST_ASSERT(cmd && cmd->Reset() && cmd->Begin(), "Begin late discard");
        RenderView cut;
        cut.SetIsEditorCamera(true);
        // The new camera shares the pose. Matrix deltas alone miss this cut.
        cut.SetPlatformCamera(0, 1);
        cut.SetViewMatrix(viewMat);
        cut.SetProjectionMatrix(projMat);
        pipeline.RenderWithCommandBuffer(scene, cut, renderTarget, rtDesc, cmd, 2, handle,
                                         handles::INVALID_SYNC);
        TEST_ASSERT(cmd->End() && pipeline.GetFrameCount() == 3 && pipeline.WasCameraCutThisFrame(),
                    "Record third frame with different camera");
        pipeline.DiscardResourceRecording(2);
        TEST_ASSERT(!pipeline.CanRecordFrame() && pipeline.ResourceSubmissions().Submitted() == 2 &&
                    pipeline.ResourceSubmissions().Completed() == 2, "Quarantine discarded history");
        fx.base->DestroyCommandBuffer(handle);
    }
    TEST_ASSERT(pipeline.TryShutdown(), "Pipeline drain before releasing borrowed materials");
    TEST_ASSERT(!fx.vk->GetTexture(defaultAlbedo) && !fx.vk->GetTexture(defaultNormal) &&
                !fx.vk->GetTexture(defaultORM) && !fx.vk->GetSampler(defaultSampler),
                "Pipeline retained its default material bindings after shutdown");
    TEST_ASSERT(!gpuDraw.IsCardCaptureReady() &&
                gpuDraw.GetAlbedoTextureArray() == handles::INVALID_RESOURCE &&
                gpuDraw.GetNormalTextureArray() == handles::INVALID_RESOURCE &&
                gpuDraw.GetORMTextureArray() == handles::INVALID_RESOURCE &&
                gpuDraw.GetTextureSampler() == handles::INVALID_SAMPLER, "Stale draw bindings after shutdown");
    TEST_ASSERT(fx.vk->GetTexture(registry->GetAlbedoTextureArray()) &&
                fx.vk->GetTexture(registry->GetNormalTextureArray()) &&
                fx.vk->GetTexture(registry->GetORMTextureArray()) &&
                fx.vk->GetSampler(texSampler), "Pipeline destroyed borrowed resources");
    if (waitRecovery) {
        // Keep the same device, material registry and ECS world, but give
        // the new pipeline an untouched target to rule out a stale readback.
        const auto freshTarget = fx.base->CreateTexture(rtDesc);
        auto fresh = std::make_unique<StandardRenderPipeline>();
        fresh->EnableResourceSubmissions();
        TEST_ASSERT(freshTarget != handles::INVALID_RESOURCE && fresh->Initialize(fx.base), "Recreate pipeline");
        fresh->SetShaderHandles(shaderHandles);
        fresh->SetLumenConfig(lumenConfig);
        gpuDraw.SetMaterialDataBuffer(registry->GetMaterialDataBuffer());
        gpuDraw.SetTextureArrays(registry->GetAlbedoTextureArray(), registry->GetNormalTextureArray(),
                                 registry->GetORMTextureArray(), texSampler);
        TEST_ASSERT(OffscreenWaitRecoveryProbe::Run(*fresh, *fx.vk, scene, view, freshTarget, rtDesc, false)
                    == TestResult::Passed, "Clean two-frame replay on the same device");
        readTexture("RecreatedReadback", freshTarget, DataFormat::BGRA8_UNorm,
                    [&](const u8* bgra, u32 tw, u32 th) {
            if (tw != W || th != H || reference.size() != W * H * 4) { readbacksOK = false; return; }
            unsigned peak = 0;
            for (u64 i = 0; i < reference.size(); ++i)
                if (i % 4 != 3) peak = std::max(peak, unsigned(std::abs(int(bgra[i]) - reference[i])));
            PRIMAL_LOG_STREAM(Info, "Render") << "[P1Recreate] discarded=3 submitted=2 replay=2 peak_rgb=" << peak;
            if (peak > 1) readbacksOK = false;
            if (std::getenv("PRIMAL_P1_RECOVERY_CAPTURE")) {
                std::vector<u8> rgba(bgra, bgra + reference.size());
                for (size_t i = 0; i < rgba.size(); i += 4) std::swap(rgba[i], rgba[i + 2]);
                if (!EngineTest::SavePNG("recreated.png", rgba.data(), W, H)) readbacksOK = false;
            }
        });
        TEST_ASSERT(fresh->TryShutdown(), "Drain recreated pipeline");
        fx.base->DestroyTexture(freshTarget);
    }
    registry->Shutdown(fx.base);
    TEST_ASSERT(registry->GetAlbedoTextureArray() == handles::INVALID_RESOURCE &&
                registry->GetNormalTextureArray() == handles::INVALID_RESOURCE &&
                registry->GetORMTextureArray() == handles::INVALID_RESOURCE, "Registry arrays still bound");
    delete registry;

    // Remove cluster components + entities (reverse order).
    for (auto& c : clusterComps) prism::cluster::remove(c);
    for (auto& e : entities) { if (e.is_valid()) prism::game_entity::remove(e.get_id()); }

    fx.base->DestroyTexture(renderTarget);
    fx.base->DestroySampler(texSampler);
    fx.base->DestroySampler(materialSampler);
    fx.base->DestroyTexture(fallbackDiffuse);
    fx.base->DestroyTexture(fallbackNormal);
    fx.base->DestroyTexture(fallbackORM);

    prism::jobsystem::JobSystem::Shutdown();
    TEST_ASSERT(readbacksOK, "Vulkan diagnostic texture readback failed");
    TEST_ASSERT(!validationFailed.load(), "Vulkan validation reported an error");
    return TestResult::Passed;
}


void RegisterVulkanStandardPipelineSmoke_Tests() {
    auto suite = std::make_shared<TestSuite>("VulkanStandardPipelineSmoke_Tests");
    suite->AddTestCase(TestCase("PlayDiffuseBindings",        TestPlayDiffuseBindings));
    suite->AddTestCase(TestCase("Initialize_Smoke",          TestVulkanStandardPipeline_Initialize_Smoke));
    suite->AddTestCase(TestCase("NanitePrefixReuse",          OffscreenWaitRecoveryProbe::CheckNanitePrefixReuse));
    suite->AddTestCase(TestCase("EditorMode_NoOpRender",     TestVulkanStandardPipeline_EditorMode_NoOpRender));
    suite->AddTestCase(TestCase("SubsystemsProbe",           TestVulkanStandardPipeline_SubsystemsProbe));
    suite->AddTestCase(TestCase("EditorRender_ForwardSceneRenderer",
                                TestVulkanEditorRender_ForwardSceneRenderer));
    suite->AddTestCase(TestCase("Render_NonEditor",
                                [] { return TestVulkanStandardPipelineRender_NonEditor(false); }));
    TestRunner::RegisterTestSuite(suite);
}

int main(int argc, char** argv) {
    primal::diag::SetEmitter(SmokeEmitter, nullptr);
    if (argc == 2 && std::strcmp(argv[1], "--play-diffuse-bindings") == 0)
        return TestPlayDiffuseBindings() == TestResult::Passed ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "--nanite-prefix-reuse") == 0)
        return OffscreenWaitRecoveryProbe::CheckNanitePrefixReuse() == TestResult::Passed &&
               !validationFailed.load() ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "--nanite-prefix-abort") == 0)
        return OffscreenWaitRecoveryProbe::CheckNanitePrefixAbort() == TestResult::Passed &&
               !validationFailed.load() ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "--p1-wait-recovery") == 0) {
        if (OffscreenWaitRecoveryProbe::CheckDiscardIdentity() != TestResult::Passed) return 1;
        const auto result = TestVulkanStandardPipelineRender_NonEditor(true);
        primal::content::shutdown();
        return result == TestResult::Passed && !validationFailed.load() ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--p1-discard-identity") == 0)
        return OffscreenWaitRecoveryProbe::CheckDiscardIdentity() == TestResult::Passed ? 0 : 1;
    RegisterVulkanStandardPipelineSmoke_Tests();
    const auto runStats = TestRunner::RunAllSuites();
    // Test cases register procedural mesh assets in the Content-layer static
    // free_list<RHIMeshAsset> registry but don't destroy them individually.
    // Without this explicit drain the static free_list destructs non-empty at
    // process exit and asserts !_size (FreeList.h:27). RHIGpuMesh cleanup is
    // device-independent-safe per ContentToEngine.cpp shutdown().
    prism::content::shutdown();
    return runStats.failedTests == 0 && !validationFailed.load() ? 0 : 1;
}

#else

int main() {
    std::cout << "Vulkan backend disabled; TestVulkanStandardPipelineSmoke is a no-op." << std::endl;
    return 0;
}

#endif

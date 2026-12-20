#pragma once

#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU

#include "Test.h"

#ifdef __APPLE__
#include <AppKit/AppKit.hpp>
#include <CoreFoundation/CoreFoundation.h>
#endif

#include "Engine/Graphics/RHI/Platforms/Dawn/DawnDevice.h"
#include "Engine/Graphics/RHI/Core/RHIDevice.h"
#include "Engine/Graphics/RHI/Core/RHISwapChain.h"
#include "Engine/Graphics/RHI/Core/RHITypes.h"
#include "Engine/Graphics/ForwardRenderer.h"
#include "Engine/Graphics/MaterialInstance.h"
#include "Engine/Graphics/SceneDataAdapter.h"
#include "Engine/Graphics/RenderScene.h"
#include "Engine/Graphics/RenderView.h"
#include "Engine/Graphics/RenderGraph/RenderGraph.h"
#include "Engine/Graphics/RenderPipeline/RenderPasses/PostProcess/BloomPass.h"
#include "Engine/Graphics/RenderPipeline/RenderPasses/PostProcess/SSAOPass.h"
#include "Engine/Graphics/RenderPipeline/RenderPasses/PostProcess/ToneMappingPass.h"
#include "Engine/Graphics/Nanite/GPUDrivenDrawPipeline.h"
#include "Engine/Graphics/Nanite/GPUCullingPipeline.h"
#include "Engine/Graphics/Nanite/HZBSystem.h"
#include "Engine/Graphics/Nanite/GPUMaterialRegistry.h"
#include "Engine/Graphics/Scene/RenderSceneSnapshot.h"
#include "Engine/Graphics/Utils/ShaderRegistry.h"
#include "Engine/Graphics/Lumen/DDGI/LumenDDGIPass.h"
#include "Engine/Graphics/Lumen/StaticProbe/StaticProbeVolume.h"

// Forward-declare ProbeBakingScene instead of including StaticProbeBaker.h,
// which transitively pulls in BVH.hpp and its prism::graphics::utl namespace
// (conflicts with prism::utl used elsewhere in this file).
namespace prism::graphics::lumen { struct ProbeBakingScene; }
#include "Engine/Platform/Platform.h"
#include <unordered_map>

class Engine_Test : public Test
#ifdef __APPLE__
    , public NS::ApplicationDelegate
#endif
{
public:
    Engine_Test() = default;
    ~Engine_Test() override;
    bool initialize() override;
    void run() override;
    void shutdown() override;

#ifdef __APPLE__
    void applicationDidFinishLaunching(NS::Notification* notification) override;
    void applicationWillFinishLaunching(NS::Notification* notification) override;
    bool applicationShouldTerminateAfterLastWindowClosed(NS::Application* pSender) override;
#endif

    void RenderFrame();

    // Public accessors for WASM↔JS bridge (extern "C" exports at the bottom
    // of TestDawnForwardRenderer.cpp access these via g_engineTest). Native
    // builds don't use them.
    prism::graphics::ForwardRenderer& GetForwardRenderer() { return forwardRenderer_; }
    prism::graphics::lumen::LumenDDGIPass* GetDDGIPass() { return ddgiPass_.get(); }
    void SetSunDirection(float yaw, float pitch);
    void SetSunAutoRotate(bool enabled) { autoRotateSun_ = enabled; }

private:
#ifdef __APPLE__
    static void DisplayLinkCallback(CFRunLoopTimerRef timer, void* info);
#endif
    bool LoadSponzaScene();
    void UpdateCamera(float dt);
    void UpdateCameraView();
    void CreateDepthTexture();
    void DestroyDepthTexture();
    void CreatePrepassDepthTexture();
    void DestroyPrepassDepthTexture();
    void CreateShadowResources();
    void RenderShadowPass(prism::graphics::rhi::RHICommandBuffer* cmd);
    prism::math::m4x4 ComputeLightViewProjection() const;
    void ComputeCSMViewProjections();
    void CreateIBLResources();
    void RunIBLCompute(ResourceHandle envCubeTex, u32 cubeSize);
    void UpdatePunctualLights();

    // Meshlet pipeline (mode 7) — init, per-frame dispatch, shutdown.
    bool InitializeMeshletPipeline();
    void ShutdownMeshletPipeline();
    void RenderMeshletFrame(prism::graphics::rhi::RHICommandBuffer* cmd);
    // Mode 10 = Mode 9 meshlet path + DDGI indirect. Implemented in Task 11.
    void RenderMeshletDDGIFrame(prism::graphics::rhi::RHICommandBuffer* cmd);
    void InitializeDDGIForMode10();   // called once on first Mode 10 entry
    void ShutdownDDGIForMode10();     // releases DDGI resources
    void BuildProbeBakingScene(prism::graphics::lumen::ProbeBakingScene& scene);
    // WASM only: bakes DDGI cache at startup so first Mode 10/11 entry is
    // instant. Native loads the existing on-disk cache lazily on entry.
    void PrebakeDDGICache();

    prism::graphics::rhi::DawnDevice* device_{nullptr};
    prism::graphics::rhi::RHISwapChain* swapchain_{nullptr};
    prism::platform::window window_;
    bool shuttingDown_{false};

    prism::graphics::ForwardRenderer forwardRenderer_;
    prism::graphics::RenderScene scene_;
    prism::graphics::RenderView view_;

    // Camera — outside Sponza, looking toward origin (same as macOS verified view)
#ifdef __EMSCRIPTEN__
    // Start in the Sponza atrium looking along its long axis, so the web
    // demo opens on the scene instead of immediately facing a side wall.
    prism::math::v3 cameraPos_{0.0f, 5.0f, 0.0f};
    float cameraYaw_{1.57079633f};
#else
    prism::math::v3 cameraPos_{0.0f, 5.0f, -10.0f};
    float cameraYaw_{3.14159265f};
#endif
    float cameraPitch_{-0.291f};
    float cameraSpeed_{5.0f};

    // Sponza scene data
    prism::utl::vector<prism::graphics::SceneDataMeshInfo> sceneMeshInfos_;
    std::unordered_map<prism::id::id_type, std::shared_ptr<prism::graphics::MaterialInstance>> materials_;

    // Shared resources
    prism::graphics::rhi::PipelineLayoutHandle pipelineLayout_{prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT};
    prism::graphics::rhi::DescriptorSetLayoutHandle materialSetLayout_{prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    prism::graphics::rhi::SamplerHandle materialSampler_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    prism::graphics::rhi::ResourceHandle depthTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    // Non-jittered depth from ForwardRenderer::RenderDawnDepthPrepass — feeds HZB/SSR/SSAO
    // so downstream passes don't see the per-frame TAA jitter that the forward pass writes.
    prism::graphics::rhi::ResourceHandle prepassDepthTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    prism::graphics::rhi::ResourceHandle hdrTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    prism::graphics::rhi::ResourceHandle velocityTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    prism::graphics::rhi::TextureDesc hdrDesc_{};

    // G-Buffer textures for Deferred mode (Phase 3b)
    // RT0: WorldPos  RGBA16F, RT1: Normal+linearDepth RGBA16F,
    // RT2: Albedo+Metallic RGBA8_sRGB, RT3: ORM RGBA8, RT4: Velocity RG16F
    static constexpr u32 kGBufferRTCount = 5;
    prism::graphics::rhi::ResourceHandle gbufferTextures_[kGBufferRTCount] = {
        prism::graphics::rhi::handles::INVALID_RESOURCE,
        prism::graphics::rhi::handles::INVALID_RESOURCE,
        prism::graphics::rhi::handles::INVALID_RESOURCE,
        prism::graphics::rhi::handles::INVALID_RESOURCE,
        prism::graphics::rhi::handles::INVALID_RESOURCE
    };

    // Shadow map resources (depth-only pass)
    prism::graphics::rhi::ResourceHandle shadowDepthTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    prism::graphics::rhi::PipelineHandle shadowPipeline_{prism::graphics::rhi::handles::INVALID_PIPELINE};
    prism::graphics::rhi::PipelineLayoutHandle shadowPipelineLayout_{prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT};
    prism::graphics::rhi::DescriptorSetLayoutHandle shadowDSL_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    prism::graphics::rhi::SamplerHandle shadowSampler_{prism::graphics::rhi::handles::INVALID_SAMPLER};
    prism::graphics::rhi::ResourceHandle shadowPerObjectBuf_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    void* shadowPerObjectMapped_{nullptr};
    prism::graphics::rhi::DescriptorSetHandle shadowPerObjectSet_{prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET};
    prism::math::m4x4 lightVP_{};
    prism::math::m4x4 cascadeVPs_[4]{};
    float cascadeSplits_[5]{}; // 5 split distances for 4 cascades
    static constexpr u32 kCascadeCount = 4;

    // IBL resources
    prism::graphics::rhi::ResourceHandle iblIrradianceTex_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    prism::graphics::rhi::ResourceHandle iblPrefilterTex_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    prism::graphics::rhi::ResourceHandle iblBRDFLUTTex_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    prism::graphics::rhi::SamplerHandle iblSampler_{prism::graphics::rhi::handles::INVALID_SAMPLER};
    std::unique_ptr<prism::graphics::rendergraph::RenderGraph> renderGraph_;
    // Separate RenderGraph for DDGI passes — built per frame inside RenderMeshletFrame
    // between the meshlet GBuffer draw and the deferred lighting pass. Cannot share
    // renderGraph_ because that one executes at line 1103 AFTER deferred lighting.
    std::unique_ptr<prism::graphics::rendergraph::RenderGraph> ddgiGraph_;
    prism::graphics::rhi::CommandBufferHandle cmdBuffer_{prism::graphics::rhi::handles::INVALID_COMMAND_BUFFER};

    // Render mode switching (Tab key)
    enum class DawnRenderMode : u8 { NoEffects = 0, ShadowOnly = 1, ShadowAndIBL = 2, Full = 3, FullPlusSSR = 4, Deferred = 5, LumenDDGI = 6, MeshletNoIBL = 7, Meshlet = 8, MeshletSSGISSR = 9, MeshletSSGISSRDDGI = 10, MeshletDynamicDDGI = 11, Count };
    DawnRenderMode renderMode_{DawnRenderMode::ShadowAndIBL};
    bool prevTabState_{false};
    bool prevVState_{false};
    // Edge-detect state for diagnostic key hooks (P, Ctrl+P, B) used to
    // investigate the long-standing gray-white bug in meshlet modes.
    bool prevPState_{false};
    bool prevCtrlPState_{false};
    bool prevBState_{false};
    // Demo: sun rotation toggle (L key) — shows dynamic DDGI (Mode 11)
    // tracking a moving sun vs static cache (Mode 10) frozen at bake time.
    bool autoRotateSun_{false};
    bool prevLState_{false};
    prism::math::v3 currentSunDir_{0.5f, -0.7f, 0.3f};  // matches initial scene light + static cache bake direction
    bool initialModeBroadcast_{false};  // EM_ASM setRenderMode emitted once after first frame
    prism::graphics::RenderLight sunLight_{};  // mirrors scene_.lights[0] so we can UpdateLight per-frame
    u32 meshletDebugMode_{0};   // 0=off, 1=meshlet_id, 2=triangle_id, 3=mesh_id
    // Mode 9 sub-mode: which screen-space effect(s) to apply.
    // V key cycles Off → SSGIOnly → SSROnly → Both → Off ...
    enum class SSGISSRSubmode : u8 { Off = 0, SSGIOnly = 1, SSROnly = 2, Both = 3 };
    SSGISSRSubmode ssgissrSubmode_ = SSGISSRSubmode::Both;
    bool punctualLightsAdded_{false};

    // ---- Meshlet pipeline (mode 7) ----
    // Owned pointers; released in ShutdownMeshletPipeline(). Singletons
    // (GPUDrivenDrawPipeline::Get() / GPUCullingPipeline::Get()) are accessed
    // via ::Get() and have their lifetime managed by the singleton itself —
    // we only call Initialize/Shutdown on them.
    prism::graphics::nanite::GPUMaterialRegistry* meshletMaterialRegistry_{nullptr};
    prism::graphics::nanite::HZBSystem* meshletHZBSystem_{nullptr};
    prism::graphics::RenderSceneSnapshot meshletSceneSnapshot_;
    bool meshletInitialized_{false};

    // ---- Mode 10: DDGI (Phase A) ----
    // RenderPipeline passes owned by the test harness. LumenDDGIPass is
    // backend-agnostic C++; StaticProbeVolume holds the CPU bake.
    std::unique_ptr<prism::graphics::lumen::LumenDDGIPass> ddgiPass_;
    std::unique_ptr<prism::graphics::lumen::StaticProbeVolume> staticProbeVolume_;

    // Half-res RGBA16F indirect-lighting texture, written by DDGIGIGather.wgsl
    // and read by DeferredLighting_Meshlet.wgsl at binding 13.
    prism::graphics::rhi::ResourceHandle giIndirectTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};

    // Previous frame's lit HDR color, fed back into DDGI trace as radiance cache.
    prism::graphics::rhi::ResourceHandle prevHdrTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};

    // Inline GIGather compute pipeline (mirrors TestNaniteStreamingPipeline pattern).
    prism::graphics::rhi::PipelineHandle giGatherPipeline_{prism::graphics::rhi::handles::INVALID_PIPELINE};
    prism::graphics::rhi::PipelineLayoutHandle giGatherPipelineLayout_{prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT};
    prism::graphics::rhi::DescriptorSetLayoutHandle giGatherDsl_{prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    prism::graphics::rhi::DescriptorSetHandle giGatherDescriptorSet_{prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET};

    // 3-frame rotating constant buffer for GatherCB (camera + dims).
    prism::graphics::rhi::ResourceHandle giGatherCbBuffers_[3] = {
        prism::graphics::rhi::handles::INVALID_RESOURCE,
        prism::graphics::rhi::handles::INVALID_RESOURCE,
        prism::graphics::rhi::handles::INVALID_RESOURCE
    };

    bool ddgiEnabled_{false};

    u32 frameIndex_{0};
    u32 width_{1280};
    u32 height_{720};
    u32 totalFrames_{0};
    // Advances only while the dynamic GI scene inputs are available.
    u32 dynamicGiFrame_{0};
    static constexpr u32 kFrameCount = 3;

#ifdef __APPLE__
    CFRunLoopTimerRef displayLink_{nullptr};
    CFRunLoopRef runLoop_{nullptr};
#endif
    time_it timer_;
    std::chrono::steady_clock::time_point lastFrameTime_;
};

#endif // ENABLE_WEBGPU

#pragma once

#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU

#include "Test.h"
#include "DawnSponzaPostProcess.h"
#include "DawnSponzaPresent.h"
#include "DawnSponzaTAA.h"
#include "DawnSponzaEnvironment.h"
#include "DawnSponzaEnvironmentColor.h"
#include "DawnSponzaDeferredLighting.h"
#include "DawnSponzaFusion.h"
#include "DawnSponzaShadows.h"
#include "DawnSponzaGeometry.h"
#include "DawnSponzaWorldLights.h"

#ifdef __APPLE__
#include <AppKit/AppKit.hpp>
#include <CoreFoundation/CoreFoundation.h>
#endif

#include "Engine/Graphics/RHI/Platforms/Dawn/DawnDevice.h"
#include "Engine/Graphics/RHI/Core/RHIDevice.h"
#include "Engine/Graphics/RHI/Core/RHISwapChain.h"
#include "Engine/Graphics/RHI/Core/RHITypes.h"
#include "Engine/Graphics/SceneDataAdapter.h"
#include "DawnSponzaSurfaceCache.h"
#include "DawnSponzaSurfaceLighting.h"
#include "DawnSponzaMeasuredRadiance.h"
#include "DawnSponzaProbeUpdate.h"
#include "DawnSponzaDepthHistory.h"
#include "Engine/Graphics/RenderPipeline/Modules/GIAdaptiveGovernor.h"
#include "Engine/Graphics/Lumen/GIWarmup.h"
#include "DawnSponzaRadiosity.h"
#include "DawnSponzaGather.h"
#include "DawnSponzaScreenProbeSDF.h"
#include "DawnSponzaScreenProbeGather.h"
#include "Engine/Graphics/RenderMesh.h"
#include "Engine/Graphics/RenderScene.h"
#include "Engine/Graphics/RenderView.h"
#include "Engine/Platform/Platform.h"
#include <unordered_map>
#ifdef __EMSCRIPTEN__
namespace prism::tests::dawn_sponza { class DawnPlayScene; }
#endif

class DawnSponzaRenderer : public Test
#ifdef __APPLE__
    , public NS::ApplicationDelegate
#endif
{
public:
    DawnSponzaRenderer();
    ~DawnSponzaRenderer() override;
    bool initialize() override;
    void run() override;
    void shutdown() override;
#ifdef __EMSCRIPTEN__
    void SetSunDirection(float yaw, float pitch);
    void EnablePlay() { playEnabled_ = true; }
#endif

#ifdef __APPLE__
    void applicationDidFinishLaunching(NS::Notification* notification) override;
    void applicationWillFinishLaunching(NS::Notification* notification) override;
    bool applicationShouldTerminateAfterLastWindowClosed(NS::Application* pSender) override;
#endif

private:
#ifdef __APPLE__
    void SetupRenderLoop();
    static void DisplayLinkCallback(CFRunLoopTimerRef timer, void* info);
#endif

    bool LoadScene();
    bool CreatePipelines();
    bool CreateResources();
    prism::graphics::rhi::ResourceHandle LoadTextureFromFile(const std::string& path,
        prism::graphics::rhi::DataFormat format = prism::graphics::rhi::DataFormat::RGBA8_UNorm);
    prism::graphics::rhi::ResourceHandle CreateTextureFromData(int w, int h, const unsigned char* data,
        prism::graphics::rhi::DataFormat format = prism::graphics::rhi::DataFormat::RGBA8_UNorm);
    void UpdateCamera(float dt);

    prism::tests::dawn_sponza::DeferredLighting deferredLighting_;
    prism::tests::dawn_sponza::WorldLightsPipeline worldLightsPipeline_;
    std::vector<prism::graphics::RenderLight> worldLights_;
    bool worldGIEnabled_{false};
    bool playEnabled_{false};
#ifdef __EMSCRIPTEN__
    std::unique_ptr<prism::tests::dawn_sponza::DawnPlayScene> play_;
    std::unordered_map<prism::graphics::rhi::ResourceHandle, u32> clothAlbedos_;
#endif

    // Device & Window
    prism::graphics::rhi::DawnDevice* device_{nullptr};
    prism::graphics::rhi::RHISwapChain* swapchain_{nullptr};
    prism::platform::window window_;
    bool shuttingDown_{false};
    prism::math::v3 sunDirection_{.5f, -.7f, .3f};
#ifdef __EMSCRIPTEN__
    void PublishWebGPUReport(double avgFrameMs);
    bool rotateSun_{false}, lastLightKey_{false};
    u32 webgpuLiveFrame_{0};
    double webgpuLiveMsSum_{0.0};
    u32 webgpuLiveMsCount_{0};
    bool webgpuReportPublished_{false};
    bool p1FramePending_{false};
    bool p1BounceWarmed_{false};
    u32 p1QueueCompletedFrame_{0};
    u32 p1BounceWorkgroups_{}, p1BounceTileRows_{}, p1BounceBatches_{}, p1BounceFrames_{};
#else
    u32 p1ObservedFrames_{0}, p1DisplayFallbackFrames_{0};
#endif

    // Shaders & Pipeline
    prism::graphics::rhi::ShaderHandle vs_{prism::graphics::rhi::handles::INVALID_SHADER};
    prism::graphics::rhi::ShaderHandle fs_{prism::graphics::rhi::handles::INVALID_SHADER};
    prism::graphics::rhi::PipelineHandle pipeline_{prism::graphics::rhi::handles::INVALID_PIPELINE};
    prism::graphics::rhi::PipelineLayoutHandle pipelineLayout_{prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT};
    prism::graphics::rhi::DescriptorSetLayoutHandle globalLayout_{prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    prism::graphics::rhi::DescriptorSetLayoutHandle materialLayout_{prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    prism::graphics::rhi::SamplerHandle defaultSampler_{prism::graphics::rhi::handles::INVALID_SAMPLER};

    prism::tests::dawn_sponza::Shadows shadows_;
    prism::tests::dawn_sponza::MeasuredGeometry measuredGeometry_;
    prism::tests::dawn_sponza::ProbeRelocation probeRelocation_;
    bool measuredGeometryEnabled_=false;
    prism::tests::dawn_sponza::SurfaceCacheCapture surfaceCache_;
    bool surfaceCacheEnabled_=false;
    prism::tests::dawn_sponza::SurfaceCacheLighting surfaceLighting_;
    bool surfaceLightingEnabled_=false;
    prism::tests::dawn_sponza::TileRadiosity tileRadiosity_;
    bool tileRadiosityEnabled_=false;
    prism::tests::dawn_sponza::MeasuredRadiance measuredRadiance_;
    bool measuredRadianceEnabled_=false;
    prism::tests::dawn_sponza::ProbeUpdate probeUpdate_;
    bool probeUpdateEnabled_=false;
    prism::tests::dawn_sponza::ProbeSchedule probeSchedule_;
    prism::tests::dawn_sponza::DepthHistory probeDepthHistory_;
    prism::graphics::GIAdaptiveGovernor probeGovernor_;
    u32 probeCapacity_=0;
    u64 probeUpdatesTotal_=0;
    prism::tests::dawn_sponza::ScreenGather screenGather_;
    bool screenGatherEnabled_=false;
    prism::tests::dawn_sponza::ScreenProbePlacement screenProbes_;
    prism::tests::dawn_sponza::ScreenProbeHZB screenProbeHZB_;
    prism::tests::dawn_sponza::ScreenProbeSDF screenProbeSDF_;
    prism::tests::dawn_sponza::ScreenProbeFinalize screenProbeFinalize_;
    prism::tests::dawn_sponza::ScreenProbeAverage screenProbeAverage_;
    prism::tests::dawn_sponza::ScreenProbeHistory screenProbeHistory_;
    prism::tests::dawn_sponza::ScreenProbeGather screenProbeGather_;
    prism::graphics::rhi::ResourceHandle directTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    bool screenProbePlacementEnabled_=false;
    prism::graphics::rhi::ResourceHandle ormTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    std::vector<prism::tests::dawn_sponza::ShadowBounds> shadowBounds_;
    prism::graphics::rhi::ShaderHandle normalShader_{prism::graphics::rhi::handles::INVALID_SHADER};
    prism::graphics::rhi::PipelineHandle normalPipeline_{prism::graphics::rhi::handles::INVALID_PIPELINE};
    prism::graphics::rhi::ResourceHandle normalTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    prism::tests::dawn_sponza::PostProcess postProcess_;
    prism::tests::dawn_sponza::Fusion fusion_;
    prism::tests::dawn_sponza::Fusion::Params fusionParameters_;
    prism::tests::dawn_sponza::TemporalAA temporalAA_;
    bool taaEnabled_=false;
    prism::tests::dawn_sponza::EnvironmentVisibility environmentVisibility_;
    prism::tests::dawn_sponza::EnvironmentIBL environmentIBL_;
    prism::tests::dawn_sponza::EnvironmentColor environmentColor_;
    prism::graphics::rhi::ResourceHandle environmentPolicy_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    prism::graphics::rhi::ResourceHandle albedoTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    prism::tests::dawn_sponza::ToneParameters toneParameters_;
    prism::graphics::rhi::ResourceHandle hdrTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};

    // Depth texture
    prism::graphics::rhi::ResourceHandle depthTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};

    // Scene
    prism::utl::vector<prism::graphics::SceneDataMeshInfo> sceneMeshes_;
    prism::graphics::RenderScene scene_;
    prism::graphics::RenderView view_;

    // Per-frame uniform buffers (triple buffered)
    static constexpr u32 kFrameCount = 3;
    prism::graphics::rhi::ResourceHandle viewBuffers_[kFrameCount]{};
    prism::graphics::rhi::ResourceHandle lightBuffers_[kFrameCount]{};
    prism::graphics::rhi::DescriptorSetHandle globalSets_[kFrameCount]{};

    // Per-mesh material resources
    struct MeshMaterial {
        prism::graphics::rhi::ResourceHandle diffuseTex{prism::graphics::rhi::handles::INVALID_RESOURCE};
        prism::graphics::rhi::ResourceHandle normalTex{prism::graphics::rhi::handles::INVALID_RESOURCE};
        prism::graphics::rhi::ResourceHandle ormTex{prism::graphics::rhi::handles::INVALID_RESOURCE};
        prism::graphics::rhi::DescriptorSetHandle materialSet{prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET};
    };
    std::vector<MeshMaterial> meshMaterials_;

    // Texture cache: path -> ResourceHandle (avoid loading same texture hundreds of times)
    std::unordered_map<std::string, prism::graphics::rhi::ResourceHandle> textureCache_;

    // Camera
    prism::math::v3 cameraPos_{0.0f, 5.0f, 0.0f};
    float cameraYaw_{1.57079632679f}; // This host uses sin/cos yaw; +X matches the reference.
    float cameraPitch_{0.0f};
    float cameraSpeed_{10.0f};
    float mouseSensitivity_{0.003f};
    bool mouseDown_{false};
    float lastMouseX_{0.0f};
    float lastMouseY_{0.0f};

    u32 frameIndex_{0};
    prism::tests::dawn_sponza::Present present_;
    prism::graphics::rhi::ResourceHandle ldrTexture_{prism::graphics::rhi::handles::INVALID_RESOURCE};
    u32 outputWidth_{1280},outputHeight_{720};
    u32 probeSpacing_{8};
    u32 width_{1280};
    u32 height_{720};

#ifdef __APPLE__
    CFRunLoopTimerRef displayLink_{nullptr};
    CFRunLoopRef runLoop_{nullptr};
#endif
    time_it timer_;
};

#ifndef __EMSCRIPTEN__
using Engine_Test = DawnSponzaRenderer;
#endif

#endif // ENABLE_WEBGPU

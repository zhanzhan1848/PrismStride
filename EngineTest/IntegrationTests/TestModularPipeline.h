#pragma once

#include "RenderTestFramework.h"
#include "Engine/Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Engine/Graphics/RHI/Systems/RenderSystem.h"
#include "Engine/Graphics/RHI/Components/RHICamera.h"
#include "Engine/Graphics/RenderPipeline/StandardRenderPipeline.h"
#include "Engine/Graphics/Nanite/OfflineSDFMerger.h"
#include "Engine/Graphics/RHI/Utils/IBLPrecomputer.h"
#include "Engine/Graphics/RenderScene.h"
#include "Engine/Graphics/RenderView.h"
#include "Engine/Graphics/Nanite/GPUMaterialRegistry.h"
#include "Engine/Graphics/SceneDataAdapter.h"
#include "Engine/Components/Entity.h"
#include "Engine/Components/Cluster.h"
#include "Engine/Content/ContentToEngine.h"
#include "Engine/Content/AsyncResourceLoader.h"
#include "Engine/JobSystem/JobSystem.h"
#include "Engine/Platform/Platform.h"
#include "ShaderCompilation.h"
#include <memory>
#include <string>
#include <unordered_map>

class TestModularPipeline : public prism::test::RenderTestCase {
public:
    bool Initialize() override;
    void Resize(uint32_t width, uint32_t height) override;
    void Run() override;
    void Shutdown() override;

private:
    // Core RHI
    std::unique_ptr<prism::graphics::rhi::RHIDeviceBase,
                    decltype(&prism::graphics::rhi::DestroyRHIDevice)>
        device_{nullptr, &prism::graphics::rhi::DestroyRHIDevice};
    prism::graphics::rhi::SamplerHandle arraySampler_{prism::graphics::rhi::handles::INVALID_SAMPLER};
    prism::platform::window window_;
    prism::graphics::RenderSystem renderSystem_;

    // Modular pipeline
    std::unique_ptr<prism::graphics::StandardRenderPipeline> pipeline_;
    // T8.13 Vulkan↔Metal sync: the Vulkan reference app traces DDGI/SPGI probes
    // against the precomputed 384³ offline merged SDF — the runtime cascades
    // (1m/2m/4m) misplace hits and skew the GI distribution. Same source here.
    prism::graphics::nanite::OfflineSDFMerger* offline_sdf_merger_ = nullptr;

    // Scene
    prism::graphics::RenderScene scene_;
    prism::graphics::RenderView view_;

    // Camera
    prism::graphics::rhi::RHICamera camera_;
    prism::math::m4x4 cameraView_;
    prism::math::m4x4 cameraProj_;

    // Material system
    std::unique_ptr<prism::graphics::nanite::GPUMaterialRegistry> gpuMaterialRegistry_;
    prism::utl::vector<prism::graphics::SceneDataMeshInfo> sceneMeshes_;

    // Shader handles (stashed between CompileShaders and InitializePipeline)
    prism::graphics::StandardRenderPipeline::ShaderHandles shaderHandles_;

    // Shader cache
    struct StringHash {
        size_t operator()(const std::string& key) const {
            uint32_t hash;
            prism::utl::MurmurHash3_x86_32(key.c_str(), (int)key.length(), 0, &hash);
            return hash;
        }
    };
    std::unordered_map<std::string, prism::graphics::rhi::ShaderHandle, StringHash> shaderMap_;

    // State
    uint32_t frameCount_ = 0;
    uint32_t renderWidth_ = 1280;
    uint32_t renderHeight_ = 720;
    bool isShutdown_ = false;

    // Helpers
    bool InitializeDevice();
    bool CompileShaders();
    bool InitializePipeline();
    bool InitializeIBL();
    void SetupCamera();
    bool LoadSponzaScene();
    [[nodiscard]] bool RegisterSceneCardsWithSurfaceCache();
    bool LoadMaterialTextures();
    bool CaptureGBuffer(const std::string& prefix);
    bool CaptureLighting(const std::string& prefix, uint32_t pipelineFrame, uint32_t bufferIndex);
    bool CaptureDDGI(const std::string& prefix, uint32_t pipelineFrame);
    bool CaptureScreenProbeRays(const std::string& prefix, uint32_t pipelineFrame);
    bool CaptureScreenProbeSlices(const std::string& prefix, uint32_t pipelineFrame);
    bool CaptureScreenProbeHZB(const std::string& prefix, uint32_t pipelineFrame);
    bool CaptureTAAInputs(const std::string& prefix, uint32_t pipelineFrame);

    // Vulkan-reference IBL resources (sunset.hdr -> cubemap -> irradiance /
    // prefilter / BRDF LUT). The generated maps remain alive while the pipeline
    // samples them and are released before the Metal device is destroyed.
    std::unique_ptr<prism::graphics::rhi::IBLPrecomputer> iblPrecomputer_;
    prism::graphics::rhi::ResourceHandle envCube_ = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle iblIrradiance_ = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle iblPrefilter_ = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle iblBrdfLUT_ = prism::graphics::rhi::handles::INVALID_RESOURCE;

#ifdef TEST_METAL_GI_FUSION
    // GI composite alignment verification (frame GI_VERIFY_FRAME).
    void RunGIFusionVerification(prism::graphics::rhi::ResourceHandle backBuffer);
#endif
};

#if defined(TEST_MODULAR_PIPELINE) || defined(TEST_METAL_GI_FUSION)
class Engine_Test : public prism::test::RenderTestRunner {
public:
    Engine_Test();
};
#endif

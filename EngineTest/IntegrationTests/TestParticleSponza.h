#pragma once

#include "RenderTestFramework.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Components/RHICamera.h"
#include "Graphics/RHI/Systems/RenderSystem.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderScene.h"
#include "Graphics/RenderView.h"
#include "Graphics/Material.h"
#include "Graphics/MaterialInstance.h"
#include "Graphics/RHI/Utils/IBLPrecomputer.h"
#include "Graphics/SceneDataAdapter.h"
#include "Engine/Platform/Platform.h"
#include "ShaderCompilation.h"
#include "Engine/Graphics/RHI/Components/RHICamera.h"
#include "Engine/Graphics/RenderPipeline/RenderPasses/Debug/GeometryDebugPass.h"
#include "Engine/Utilities/Hash.h"
#include "Engine/JobSystem/JobSystem.h"
#include "Engine/Content/AsyncResourceLoader.h"

// Particle System includes
#include "Engine/Particles/ParticleSystem.h"
#include "Engine/Particles/ParticleEmitter.h"
#include "Engine/Particles/ParticleCPU.h"
#include "Engine/Graphics/Passes/ParticlePass.h"
#include "Engine/Graphics/Passes/ParticleFXMeshPass.h"
#include "Engine/Graphics/Passes/ParticleFXRibbonPass.h"
#include "Engine/Graphics/Passes/ParticleFXLightPass.h"
#include "Engine/Graphics/Passes/ParticleFXDecalPass.h"
#include "Engine/ParticleFX/render/RibbonTrail.h"
#include "Graphics/Fluid/FluidRenderPass.h"
#include "Engine/ParticleFX/core/PfxSystem.h"
#include "Engine/ParticleFX/render/Bridges.h"


class TestParticleSponza;

class Engine_Test : public prism::test::RenderTestRunner {
public:
    Engine_Test();
};

struct StringHash {
    size_t operator()(const std::string& key) const {
        uint32_t hash;
        prism::utl::MurmurHash3_x86_32(key.c_str(), (int)key.length(), 0, &hash);
        return hash;
    }
};

class TestParticleSponza : public prism::test::RenderTestCase {
public:
    virtual ~TestParticleSponza();
    bool Initialize() override;
    void Resize(uint32_t width, uint32_t height) override;
    void Run() override;
    void Shutdown() override;

private:
    bool isShutdown = false;
    
    // Core RHI & System
    prism::graphics::rhi::RHIDeviceBase* device = nullptr;
    std::unique_ptr<prism::graphics::rhi::RHIDeviceBase> device_ownership;
    prism::platform::window window;
    prism::graphics::RenderSystem renderSystem;
    std::unique_ptr<prism::graphics::rendergraph::RenderGraph> renderGraph;
    
    // Camera
    RHICamera m_camera;
    
    // Scene Assets
    prism::graphics::RenderScene scene;
    prism::graphics::RenderView view;
    prism::utl::vector<prism::graphics::SceneDataMeshInfo> sceneMeshes;
    
    // Shader Management
    std::unordered_map<std::string, prism::graphics::rhi::ShaderHandle, StringHash> shaderVariantMap;
    
    // Pass Resources
    prism::graphics::rhi::ResourceHandle skyboxTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    std::unique_ptr<prism::graphics::rhi::IBLPrecomputer> iblPrecomputer;
    prism::graphics::rhi::ResourceHandle irradianceMap = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle prefilteredMap = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle brdfLUT = prism::graphics::rhi::handles::INVALID_RESOURCE;
    
    // Persistent Resources
    prism::graphics::rhi::ResourceHandle depthTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle whiteTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle normalTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle shadowMap0 = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle shadowMap1 = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle envCubemap = prism::graphics::rhi::handles::INVALID_RESOURCE;

    // Samplers
    prism::graphics::rhi::SamplerHandle defaultSampler = prism::graphics::rhi::handles::INVALID_SAMPLER;
    prism::graphics::rhi::SamplerHandle brdfSampler = prism::graphics::rhi::handles::INVALID_SAMPLER;
    prism::graphics::rhi::SamplerHandle debugSampler = prism::graphics::rhi::handles::INVALID_SAMPLER;

    // Test State
    uint32_t frameCount = 0;
    uint32_t renderWidth = 0;
    uint32_t renderHeight = 0;
    
    // Geometry Debug Settings
    prism::graphics::GeometryDebugSettings debugSettings;
    
    // Particle System
    prism::particles::emitter_id particleEmitter{ prism::particles::invalid_id };
    prism::graphics::ParticlePass particlePass_;
    prism::graphics::ParticleFXMeshPass particleFXMeshPass_;
    prism::graphics::ParticleFXRibbonPass particleFXRibbonPass_;
    prism::graphics::ParticleFXLightPass particleFXLightPass_;
    prism::graphics::ParticleFXDecalPass particleFXDecalPass_;
    prism::pfx::emitter_id pfxDecalEmitter_{ 0 };
    prism::pfx::render::ribbon_trail pfxTrail_;
    prism::pfx::emitter_id pfxEmitter_{ 0 };
    prism::pfx::emitter_id pfxTrailEmitter_{ 0 };
    prism::pfx::particle_handle pfxTrailHandle_{};
    prism::pfx::emitter_id pfxWaterEmitter_{ 0 };
    prism::graphics::fluid::FluidRenderPass fluidPass_;
    bool fluidWired_{ false };
    float particleSpawnRate = 15.0f;
    float particleLifetime = 1.5f;
    prism::math::v3 emitterPosition{ 0.0f, 5.0f, 0.0f };
    bool particlesEnabled = true;
    
    // Key State Tracking (for reliable edge detection)
    struct KeyStateTracker {
        bool f1_prev = false;
        bool f2_prev = false;
        bool f3_prev = false;
        bool f4_prev = false;
        bool f5_prev = false;
        bool f6_prev = false;
        bool f7_prev = false;
        bool f8_prev = false;
    } keyState;
    
    

    // Helper Functions
    bool CompileAllShaders();
    bool SetupPipelines();
    bool LoadScene();
    bool SetupIBL();
    void BuildRenderGraph(prism::graphics::rendergraph::RenderGraph& graph, prism::graphics::rhi::ResourceHandle backBuffer);
    void UpdateScene();
    bool CreateUniformBuffers();
    bool CreateDescriptorSets();
    bool CreatePersistentResources();
    
    prism::graphics::rhi::ResourceHandle defaultMaterialSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    
    // Pipelines (reused from Sponza test for basic rendering)
    prism::graphics::rhi::PipelineHandle gbufferPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineHandle lightingPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineHandle skyboxPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineHandle shadowPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineHandle blitPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    
    // Pipeline Layouts
    prism::graphics::rhi::PipelineLayoutHandle gbufferLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::PipelineLayoutHandle lightingLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::PipelineLayoutHandle skyboxLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::PipelineLayoutHandle shadowLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::PipelineLayoutHandle blitLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;

    // Descriptor Set Layouts
    prism::graphics::rhi::DescriptorSetLayoutHandle globalSetLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::DescriptorSetLayoutHandle materialSetLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::DescriptorSetLayoutHandle lightingSetLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::DescriptorSetLayoutHandle skyboxSetLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::DescriptorSetLayoutHandle blitSetLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;

    // Descriptor Sets
    prism::graphics::rhi::DescriptorSetHandle globalDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle lightingDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle skyboxDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle blitDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;

    // Buffers
    prism::graphics::rhi::ResourceHandle viewDataBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle sceneDataBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;

    // Shadow Matrices
    prism::math::m4x4 lightVP0;
    prism::math::m4x4 lightVP1;

    // Static singleton for main entry
    static TestParticleSponza* instance;
    
    // Resource Management
    std::vector<prism::graphics::rhi::ResourceHandle> createdResources;
    
    // ============================================
    // Async Texture Loading Support
    // ============================================
    void StartAsyncTextureLoading();
    void UpdateAsyncTextures();
    
    // Async loading state
    std::unordered_map<std::string, prism::graphics::rhi::ResourceHandle> _asyncTextureMap;
    prism::utl::vector<std::string> _pendingTexturePaths;
    std::atomic<bool> _asyncTexturesLoaded{false};
    std::atomic<u32> _asyncTexturesLoadedCount{0};
    std::atomic<u32> _asyncTexturesTotalCount{0};
    prism::jobsystem::JobHandle _asyncLoadHandle;
    bool _asyncLoadStarted{false};
};

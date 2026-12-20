#pragma once
#include "RenderTestFramework.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Systems/RenderSystem.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderScene.h"
#include "Graphics/RenderView.h"
#include "Graphics/RenderMesh.h"
#include "Graphics/Material.h"
#include "Graphics/MaterialInstance.h"
#include "Graphics/RHI/Utils/IBLPrecomputer.h"
#include "Graphics/SceneDataAdapter.h"
#include "Engine/Platform/Platform.h"
#include "ShaderCompilation.h"
#include "Engine/Graphics/RHI/Components/RHICamera.h"

#include <unordered_map>
#include <string>
#include <memory>

class TestSponzaRenderGraph : public prism::test::RenderTestCase {
public:
    bool Initialize() override;
    void Resize(uint32_t width, uint32_t height) override;
    void Run() override;
    void Shutdown() override;

private:
    // Core RHI & System
    prism::graphics::rhi::RHIDeviceBase* device = nullptr;
    std::unique_ptr<prism::graphics::rhi::RHIDeviceBase> device_ownership;
    prism::platform::window window;
    prism::graphics::RenderSystem renderSystem;
    std::unique_ptr<prism::graphics::rendergraph::RenderGraph> renderGraph;
    
    // Scene Assets
    prism::graphics::RenderScene scene;
    prism::graphics::RenderView view;
    prism::utl::vector<prism::graphics::SceneDataMeshInfo> sceneMeshes; // stale-test port: LoadRenderItemData returns utl::vector
    
    // Shader Management
    std::unordered_map<std::string, prism::graphics::rhi::ShaderHandle> shaderVariantMap;
    
    // Pass Resources
    prism::graphics::rhi::ResourceHandle skyboxTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    std::unique_ptr<prism::graphics::rhi::IBLPrecomputer> iblPrecomputer;
    prism::graphics::rhi::ResourceHandle irradianceMap = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle prefilteredMap = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle brdfLUT = prism::graphics::rhi::handles::INVALID_RESOURCE;
    
    // Persistent Resources for Static Descriptor Sets
    prism::graphics::rhi::ResourceHandle depthTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle whiteTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle normalTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle shadowMap0 = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle shadowMap1 = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle envCubemap = prism::graphics::rhi::handles::INVALID_RESOURCE;

    // TAA Resources
    prism::graphics::rhi::ResourceHandle historyTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle motionVectorTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    
    // Test State
    uint32_t frameCount = 0;
    bool debugPassEnabled = false;
    uint32_t renderWidth = 0;
    uint32_t renderHeight = 0;

    // Helper Functions
    bool CompileAllShaders();
    bool SetupPipelines();
    bool LoadScene();
    bool SetupIBL();
    void BuildRenderGraph(prism::graphics::rendergraph::RenderGraph& graph, prism::graphics::rhi::ResourceHandle backBuffer);
    void UpdateScene();
    void ValidateFrame();
    void WriteTexture(prism::graphics::rhi::ResourceHandle texture, const void* data, uint64_t size, uint32_t width, uint32_t height, uint32_t layer = 0);
    
    prism::graphics::rhi::ResourceHandle defaultMaterialSet = prism::graphics::rhi::handles::INVALID_RESOURCE;
    bool CreatePersistentResources();
    
    // Pipelines
    prism::graphics::rhi::PipelineHandle gbufferPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineHandle lightingPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineHandle skyboxPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineHandle shadowPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    
    // Pipeline Layouts
    prism::graphics::rhi::PipelineLayoutHandle gbufferLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::PipelineLayoutHandle lightingLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::PipelineLayoutHandle skyboxLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::PipelineLayoutHandle shadowLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;

    // Descriptor Set Layouts
    prism::graphics::rhi::DescriptorSetLayoutHandle globalSetLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::DescriptorSetLayoutHandle materialSetLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::DescriptorSetLayoutHandle lightingSetLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::DescriptorSetLayoutHandle skyboxSetLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;

    // Descriptor Sets
    prism::graphics::rhi::DescriptorSetHandle globalDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle lightingDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle skyboxDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    std::unordered_map<prism::graphics::MaterialInstance*, prism::graphics::rhi::DescriptorSetHandle> materialDescriptorSets;

    bool ownsMaterialSetLayout = false;

    // Sampler
    prism::graphics::rhi::SamplerHandle defaultSampler = prism::graphics::rhi::handles::INVALID_SAMPLER;
    prism::graphics::rhi::SamplerHandle brdfSampler = prism::graphics::rhi::handles::INVALID_SAMPLER;

    // Uniform Buffers
    prism::graphics::rhi::ResourceHandle sceneDataBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle viewDataBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle readbackBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;

    // Shadow Matrices
    prism::math::m4x4 lightVP0;
    prism::math::m4x4 lightVP1;

    // TAA State
    prism::math::v2 previousJitter = {0.0f, 0.0f};
    prism::math::m4x4 previousViewProjection = prism::graphics::rhi::math::MatrixIdentity();

    // Debug/Blit Resources
    prism::graphics::rhi::PipelineHandle debugPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineLayoutHandle debugLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::DescriptorSetLayoutHandle debugSetLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::DescriptorSetHandle debugDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::SamplerHandle debugSampler = prism::graphics::rhi::handles::INVALID_SAMPLER;

    // PostProcess Pipeline Resources
    prism::graphics::rhi::PipelineHandle postProcessPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineLayoutHandle postProcessLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::DescriptorSetLayoutHandle postProcessSetLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::DescriptorSetHandle postProcessDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;

    // TAA Pipeline Resources
    prism::graphics::rhi::PipelineHandle taaPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineLayoutHandle taaLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::DescriptorSetLayoutHandle taaSetLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::DescriptorSetHandle taaDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::ResourceHandle taaUniformBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;

    // Camera
    prism::graphics::rhi::RHICamera m_camera;
    std::chrono::steady_clock::time_point lastFrameTime;

    // Helper Functions
    bool CreateUniformBuffers();
    bool CreateDescriptorSets();
    
    // Texture Loading
    std::unordered_map<std::string, prism::graphics::rhi::ResourceHandle> textureCache;
    prism::graphics::rhi::ResourceHandle LoadTextureFromFile(const std::string& path, bool isNormalMap, bool allowFallback = true);
    prism::graphics::rhi::ResourceHandle LoadORMTexture(const std::string& assetBaseDir, const std::string& ormPath, const std::string& roughnessPath, const std::string& metallicPath);
    prism::graphics::rhi::ResourceHandle CreateTextureFromData(uint32_t width, uint32_t height, const unsigned char* data, bool isSRGB);
    
    // Helper to normalize paths
    std::string NormalizePath(const std::string& path);
    // Helper to resolve texture path with multiple search directories
    std::string ResolveTexturePath(const std::string& assetBaseDir, const std::string& filename);

public:
    static void OnF1Pressed();
private:
    static TestSponzaRenderGraph* instance;
};

#ifdef TEST_SPONZA_RENDERGRAPH
class Engine_Test : public prism::test::RenderTestRunner {
public:
    Engine_Test();
};
#endif

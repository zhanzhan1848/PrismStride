#pragma once
#include "RenderTestFramework.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Systems/RenderSystem.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderScene.h"
#include "Graphics/RenderView.h"
#include "Graphics/RenderMesh.h"
#include "Graphics/Material.h"
#include "Graphics/Passes/SSRPass.h"
#include "Graphics/Passes/TAAPass.h"
#include "Platform/Window.h"
#include <map>
#include <string>

#include "Graphics/RHI/Utils/IBLPrecomputer.h"
#include "Graphics/MaterialInstance.h"

class MultiViewTestCase : public prism::test::RenderTestCase {
public:
    bool Initialize() override;
    void Run() override;
    void Shutdown() override;

protected:
    prism::graphics::rhi::RHIDeviceBase* device = nullptr;
    std::unique_ptr<prism::graphics::rhi::RHIDeviceBase> device_ownership;
    prism::platform::window window;
    prism::graphics::RenderSystem renderSystem;
    std::unique_ptr<prism::graphics::rendergraph::RenderGraph> renderGraph;
    
    // Scene Assets
    prism::graphics::RenderScene scene;
    prism::graphics::RenderView view;
    prism::graphics::RenderMesh* cubeMesh = nullptr;
    
    // Pipeline Resources
    prism::graphics::rhi::PipelineLayoutHandle pipelineLayout = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::PipelineHandle pipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::ShaderHandle vertexShader = prism::graphics::rhi::handles::INVALID_SHADER;
    prism::graphics::rhi::ShaderHandle pixelShader = prism::graphics::rhi::handles::INVALID_SHADER;
    prism::graphics::rhi::DescriptorSetLayoutHandle dsLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::DescriptorSetHandle descriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    
    // Mesh Resources
    prism::graphics::rhi::ResourceHandle vertexBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle indexBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    uint32_t indexCount = 0;
    
    // Uniform Buffers
    prism::graphics::rhi::ResourceHandle viewUniformBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle instanceUniformBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle multiViewDepthTexture = prism::graphics::rhi::handles::INVALID_RESOURCE; // Depth for CubeMap

    // Main View Resources
    prism::graphics::rhi::ResourceHandle mainViewUniformBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE; // Main Camera
    prism::graphics::rhi::ResourceHandle mainColorTexture = prism::graphics::rhi::handles::INVALID_RESOURCE; // Main Scene Color
    prism::graphics::rhi::ResourceHandle mainDepthTexture = prism::graphics::rhi::handles::INVALID_RESOURCE; // Depth for Main Window
    prism::graphics::rhi::DescriptorSetHandle mainDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET; // Set for Main View
    
    // Reflection Resources
    prism::graphics::rhi::ResourceHandle reflectionTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle reflectionDepthTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle reflectionUniformBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE; // Reflection Camera
    prism::graphics::rhi::ResourceHandle reflectionPlaneBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE; // Plane Eq
    prism::graphics::rhi::ResourceHandle mirrorUniformBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE; // Mirror Instance Data (Dynamic)
    prism::graphics::rhi::DescriptorSetHandle reflectionDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle mirrorDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    
    // Second Reflection Plane Resources
    prism::graphics::rhi::ResourceHandle reflectionTexture2 = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle reflectionDepthTexture2 = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle reflectionUniformBuffer2 = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle reflectionPlaneBuffer2 = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::DescriptorSetHandle reflectionDescriptorSet2 = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    
    // Third Reflection Plane Resources (Top Face)
    prism::graphics::rhi::ResourceHandle reflectionTexture3 = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle reflectionDepthTexture3 = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle reflectionUniformBuffer3 = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle reflectionPlaneBuffer3 = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::DescriptorSetHandle reflectionDescriptorSet3 = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    
    prism::graphics::rhi::PipelineHandle reflectionPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineLayoutHandle reflectionPipelineLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::PipelineHandle mirrorPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineLayoutHandle mirrorPipelineLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    
    prism::graphics::rhi::ShaderHandle reflectionVertexShader = prism::graphics::rhi::handles::INVALID_SHADER;
    prism::graphics::rhi::ShaderHandle mirrorVertexShader = prism::graphics::rhi::handles::INVALID_SHADER;
    prism::graphics::rhi::ShaderHandle mirrorPixelShader = prism::graphics::rhi::handles::INVALID_SHADER;


    // Skybox Resources
    prism::graphics::rhi::ResourceHandle skyboxTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::PipelineHandle skyboxPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineLayoutHandle skyboxPipelineLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::DescriptorSetLayoutHandle skyboxDSLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::DescriptorSetHandle skyboxDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle skyboxReflDescriptorSet1 = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle skyboxReflDescriptorSet2 = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle skyboxReflDescriptorSet3 = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;

    // ShortBox Descriptor Sets
    prism::graphics::rhi::DescriptorSetHandle shortBoxMainDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle shortBoxReflDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle shortBoxReflDescriptorSet2 = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle shortBoxReflDescriptorSet3 = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::ResourceHandle skyboxUniformBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ShaderHandle skyboxVertexShader = prism::graphics::rhi::handles::INVALID_SHADER;
    prism::graphics::rhi::ShaderHandle skyboxPixelShader = prism::graphics::rhi::handles::INVALID_SHADER;

    // ShortBox Resources
    prism::graphics::rhi::ResourceHandle shortBoxUniformBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::DescriptorSetHandle shortBoxDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    
    // TAA Resources
    prism::graphics::TAAPass taaPass;
    prism::graphics::rhi::ResourceHandle taaHistoryTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle taaResultTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle mainVelocityTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    
    // TAA State
    uint64_t frameCount = 0;
    prism::math::m4x4 previousViewProjection;
    std::vector<prism::graphics::rhi::math::v2> jitterSamples;

    // Draw Ranges
    struct DrawRange {
        uint32_t start;
        uint32_t count;
    };
    std::map<std::string, DrawRange> drawRanges;

    // Simple Pipeline Resources (Direct Render)
    prism::graphics::rhi::PipelineHandle simplePipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineHandle mainPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE; // New Pipeline for BackBuffer
    prism::graphics::rhi::ShaderHandle simpleVertexShader = prism::graphics::rhi::handles::INVALID_SHADER;
    prism::graphics::rhi::ShaderHandle simplePixelShader = prism::graphics::rhi::handles::INVALID_SHADER;

    // Blit / Debug Pass Resources
    prism::graphics::rhi::PipelineHandle blitPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineLayoutHandle blitPipelineLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::ShaderHandle blitVertexShader = prism::graphics::rhi::handles::INVALID_SHADER;
    prism::graphics::rhi::ShaderHandle blitPixelShader = prism::graphics::rhi::handles::INVALID_SHADER;
    prism::graphics::rhi::DescriptorSetLayoutHandle blitDSLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    std::vector<prism::graphics::rhi::DescriptorSetHandle> blitDescriptorSets;
    prism::graphics::rhi::ResourceHandle blitUniformBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;

    // SH Coefficients
    prism::math::v4 computedSH[9];
    void ProjectCubemapToSH(unsigned char* pixels[6], int width, int height);

    // Debug Overlay Pipeline Resources
    prism::graphics::rhi::PipelineHandle debugPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::ShaderHandle debugVertexShader = prism::graphics::rhi::handles::INVALID_SHADER;
    prism::graphics::rhi::ShaderHandle debugPixelShader = prism::graphics::rhi::handles::INVALID_SHADER;

    // Debug Overlay State
    bool showDebugOverlay = true;

    // SSR Resources
    prism::graphics::SSRPass ssrPass;
    prism::graphics::RenderScene::RenderReflectionPlane reflectionPlane;
    prism::graphics::rhi::ResourceHandle sceneColorTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle ssrOutputTexture = prism::graphics::rhi::handles::INVALID_RESOURCE;

    prism::graphics::rhi::PipelineHandle ssrCompositePipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::DescriptorSetHandle mainCompositeDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
    prism::graphics::rhi::DescriptorSetHandle ssrCompositeDescriptorSet = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;

    // Command Buffer
    std::vector<prism::graphics::rhi::CommandBufferHandle> commandBuffers;

    // IBL Resources
    std::unique_ptr<prism::graphics::rhi::IBLPrecomputer> iblPrecomputer;
    prism::graphics::rhi::ResourceHandle envMap = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle irradianceMap = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle prefilteredMap = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle brdfLUT = prism::graphics::rhi::handles::INVALID_RESOURCE;
    
    // PBR Material
    std::unique_ptr<prism::graphics::Material> pbrMaterial;
    std::unique_ptr<prism::graphics::MaterialInstance> pbrMaterialInstance;
    
    // PBR Resources (Buffers)
    prism::graphics::rhi::PipelineHandle pbrPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE;
    prism::graphics::rhi::PipelineLayoutHandle pbrPipelineLayout = prism::graphics::rhi::handles::INVALID_PIPELINE_LAYOUT;
    prism::graphics::rhi::DescriptorSetLayoutHandle pbrDSLayout = prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    prism::graphics::rhi::ResourceHandle pbrSpherePerObjectBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle pbrLightBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::SamplerHandle pbrDefaultSampler = prism::graphics::rhi::handles::INVALID_SAMPLER;
    prism::graphics::rhi::SamplerHandle pbrBRDFSampler = prism::graphics::rhi::handles::INVALID_SAMPLER;
    
    // Sphere Mesh for PBR
    prism::graphics::rhi::ResourceHandle sphereVertexBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle sphereIndexBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    uint32_t sphereIndexCount = 0;

private:
    bool CreateReflectionResources();

    // Helper to load Cubemap
    prism::graphics::rhi::ResourceHandle LoadCubemap(const std::vector<std::string>& filenames);

    void CreateCubeMesh();
    void CreateSphereMesh();
    bool SetupIBL();
    bool CreatePBRResources();
    std::string ReadShaderFile(const std::string& filepath);
};

class Engine_Test : public prism::test::RenderTestRunner {
public:
    Engine_Test();
};

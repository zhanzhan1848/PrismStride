#pragma once
#include "RenderTestFramework.h"
#include "Engine/Graphics/RHI/Core/RHIDevice.h"
#include "Engine/Graphics/RenderView.h"
#include "Engine/Graphics/RenderScene.h"
#include "Engine/Platform/Platform.h"
#include "Engine/Graphics/RHI/Systems/RenderSystem.h"
#include "Engine/Graphics/RenderGraph/RenderGraph.h"
#include "Engine/Graphics/Material.h"
#include "Engine/Graphics/RenderMesh.h"

/**
 * @brief CSM Integration Test using RenderGraph
 * @details Re-implementation of TestCSMIntegration using RenderGraph for pass management
 */
class CSMIntegrationRenderGraphTestCase : public prism::test::RenderTestCase {
public:
    bool Initialize() override;
    void Run() override;
    void Shutdown() override;

protected:
    // Helper to read shader file
    std::string ReadShaderFile(const std::string& filepath);
    
    // Helper to draw scene
    void DrawScene(prism::graphics::rhi::RHICommandBuffer* cmdBuffer,
                   prism::graphics::rhi::RenderPassHandle renderPass,
                   uint32_t permutationId,
                   prism::graphics::PipelineFlags flags = prism::graphics::PipelineFlags::None,
                   uint32_t instanceCount = 1);

    // Rendering Resources
    std::unique_ptr<prism::graphics::rhi::RHIDeviceBase> device = nullptr;
    prism::platform::window window;
    prism::graphics::RenderSystem renderSystem; // Still needed for some basics like SwapChain/Window interaction
    
    // Render Graph
    std::unique_ptr<prism::graphics::rendergraph::RenderGraph> renderGraph;

    // Scene Objects
    prism::graphics::RenderScene scene;
    prism::graphics::RenderView view;
    
    // Assets
    prism::graphics::RenderMesh* cubeMesh = nullptr;
    prism::graphics::Material* material = nullptr;
    prism::graphics::MaterialInstance* materialInstance = nullptr; // Cube
    prism::graphics::MaterialInstance* floorMaterialInstance = nullptr; // Floor
    
    prism::graphics::rhi::DescriptorSetLayoutHandle materialSetLayout = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::PipelineLayoutHandle pipelineLayout = prism::graphics::rhi::handles::INVALID_RESOURCE; // Global (Main)
    prism::graphics::rhi::PipelineLayoutHandle shadowPipelineLayout = prism::graphics::rhi::handles::INVALID_RESOURCE; // Shadow Only
    prism::graphics::rhi::PipelineHandle shadowPipeline = prism::graphics::rhi::handles::INVALID_PIPELINE; // Shadow Pipeline Handle
    prism::graphics::rhi::ShaderHandle shadowVS = prism::graphics::rhi::handles::INVALID_SHADER;
    prism::graphics::rhi::ShaderHandle shadowPS = prism::graphics::rhi::handles::INVALID_SHADER;
    
    // Custom Descriptor Sets
    prism::graphics::rhi::DescriptorSetLayoutHandle globalSetLayout = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::DescriptorSetLayoutHandle perObjectSetLayout = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::DescriptorSetHandle globalSet = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::DescriptorSetHandle shadowGlobalSet = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::DescriptorSetHandle perObjectSet = prism::graphics::rhi::handles::INVALID_RESOURCE;
    
    prism::graphics::rhi::ResourceHandle globalBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle shadowGlobalBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle lightBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::ResourceHandle perObjectBuffer = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::SamplerHandle shadowSampler = prism::graphics::rhi::handles::INVALID_SAMPLER;
    void* perObjectBufferMapped = nullptr;
    void* globalBufferMapped = nullptr;
    void* shadowGlobalBufferMapped = nullptr;
    void* lightBufferMapped = nullptr;
    uint32_t perObjectSize = 0;
    
    // CSM Data

    // Animation
    float rotationAngle = 0.0f;
};

/**
 * @brief Test Entry Point
 */
class Engine_Test : public prism::test::RenderTestRunner {
public:
    Engine_Test();
};

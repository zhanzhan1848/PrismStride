#pragma once
#include "RenderTestFramework.h"
#include "Engine/Graphics/RHI/Core/RHIDevice.h"
#include "Engine/Graphics/RHI/Systems/RenderSystem.h"
#include "Engine/Graphics/RenderScene.h"
#include "Engine/Graphics/RenderView.h"
#include "Engine/Graphics/RenderMesh.h"
#include "Engine/Graphics/Material.h"
#include "Engine/Graphics/MaterialInstance.h"
#include "Engine/Platform/Platform.h"

/**
 * @brief CSM (Cascaded Shadow Maps) 集成测试用例
 * @details 验证 CSM 阴影渲染流程，包括 Shadow Pass 和新的 CSM Shader
 */
class CSMIntegrationTestCase : public prism::test::RenderTestCase {
public:
    bool Initialize() override;
    void Run() override;
    void Shutdown() override;

protected:
    // 基础资源
    std::unique_ptr<prism::graphics::rhi::RHIDeviceBase> device = nullptr;
    prism::platform::window window;
    prism::graphics::RenderSystem renderSystem;
    
    // 场景对象
    prism::graphics::RenderScene scene;
    prism::graphics::RenderView view;
    
    // 渲染资源
    prism::graphics::RenderMesh* cubeMesh = nullptr;
    prism::graphics::Material* material = nullptr;
    prism::graphics::MaterialInstance* materialInstance = nullptr;
    prism::graphics::MaterialInstance* floorMaterialInstance = nullptr;
    
    // RHI 资源
    prism::graphics::rhi::DescriptorSetLayoutHandle dsLayout = prism::graphics::rhi::handles::INVALID_RESOURCE;
    prism::graphics::rhi::PipelineLayoutHandle pipelineLayout = prism::graphics::rhi::handles::INVALID_RESOURCE;
    
    // 测试状态
    float rotationAngle = 0.0f;
    
    // 辅助方法
    std::string ReadShaderFile(const std::string& filepath);
};

/**
 * @brief 测试入口类
 */
class Engine_Test : public prism::test::RenderTestRunner {
public:
    Engine_Test();
};

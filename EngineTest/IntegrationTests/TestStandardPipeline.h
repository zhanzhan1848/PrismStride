#pragma once
#include "RenderTestFramework.h"
#include "Engine/Graphics/RenderPipeline/StandardRenderPipeline.h"
#include "Engine/Graphics/RHI/Core/RHIDevice.h"
#include "Engine/Graphics/RenderView.h"
#include "Engine/Graphics/RenderScene.h"
#include "Engine/Platform/Platform.h"
#include "Engine/Graphics/RHI/Systems/RenderSystem.h"

/**
 * @brief 标准渲染管线测试用例
 * @details 实现了具体的 StandardRenderPipeline 测试逻辑
 */
class StandardPipelineTestCase : public prism::test::RenderTestCase {
public:
    bool Initialize() override;
    void Run() override;
    void Shutdown() override;

protected:
    // 渲染资源
    std::unique_ptr<prism::graphics::rhi::RHIDeviceBase> device = nullptr;
    prism::platform::window window;
    prism::graphics::RenderSystem renderSystem;
    
    // 场景对象
    prism::graphics::StandardRenderPipeline* pipeline = nullptr;
    prism::graphics::RenderScene* scene = nullptr;
    prism::graphics::RenderView* view = nullptr;
};

/**
 * @brief 测试入口类
 * @details 继承自 RenderTestRunner，用于 Main.cpp 实例化
 */
class Engine_Test : public prism::test::RenderTestRunner {
public:
    Engine_Test();
};

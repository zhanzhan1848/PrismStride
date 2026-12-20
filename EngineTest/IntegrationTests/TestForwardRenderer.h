#pragma once

#include "RenderTestFramework.h"
#include "Engine/Graphics/RenderPipeline/StandardRenderPipeline.h"
#include "Engine/Graphics/RHI/Core/RHIDevice.h"
#include "Engine/Graphics/RenderView.h"
#include "Engine/Graphics/RenderScene.h"
#include "Engine/Graphics/RenderProxy.h"
#include "Engine/Platform/Platform.h"
#include "Engine/Graphics/RHI/Systems/RenderSystem.h"

class ForwardRendererTestCase : public prism::test::RenderTestCase {
public:
    bool Initialize() override;
    void Run() override;
    void Shutdown() override;

private:
    void HandleInput(float dt);
    void UpdateCamera();

    std::unique_ptr<prism::graphics::rhi::RHIDeviceBase> device;
    prism::platform::window window;
    prism::graphics::RenderSystem renderSystem;
    prism::graphics::StandardRenderPipeline* pipeline = nullptr;
    prism::graphics::RenderScene* scene = nullptr;
    prism::graphics::RenderView* view = nullptr;

    // Camera — matches TestModularPipeline initial position
    prism::math::v3 camera_pos_{0, 5, 0};
    float camera_yaw_{1.57f};  // ~90° — look into Sponza gallery
    float camera_pitch_{0.f};
    float move_speed_{10.f};
    float rotate_speed_{2.f};
    time_it timer_;
    u64 frame_count_{0};
};

class Engine_Test : public prism::test::RenderTestRunner {
public:
    Engine_Test();
};

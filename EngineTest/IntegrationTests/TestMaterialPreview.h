#pragma once

#include "RenderTestFramework.h"
#include "Engine/Graphics/RHI/Core/RHIDevice.h"
#include "Engine/Graphics/MaterialPreview/MaterialPreviewRenderer.h"
#include "Engine/Platform/Platform.h"
#include "Engine/Graphics/RHI/Systems/RenderSystem.h"

class MaterialPreviewTestCase : public prism::test::RenderTestCase {
public:
    bool Initialize() override;
    void Run() override;
    void Shutdown() override;

private:
    std::unique_ptr<prism::graphics::rhi::RHIDeviceBase> device;
    prism::platform::window window;
    prism::graphics::RenderSystem renderSystem;
    prism::graphics::MaterialPreviewRenderer preview;

    u64 frame_count_{0};
    f32 total_time_{0.0f};
};

class Engine_Test : public prism::test::RenderTestRunner {
public:
    Engine_Test();
};

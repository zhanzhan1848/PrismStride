#include "../../TestFramework.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include "Graphics/RHI/Platforms/Metal/MetalDevice.h"
#include "Graphics/RHI/Platforms/Metal/MetalCommandBuffer.h"
#include "Graphics/RHI/Platforms/Metal/MetalBuffer.h"
#include "Graphics/RHI/Platforms/Metal/MetalPipeline.h"

using namespace prism::graphics::rhi;
using namespace Engine::Test;

class TestMetalCommandEncodingSuite : public TestSuite {
public:
    TestMetalCommandEncodingSuite() : TestSuite("MetalCommandEncoding") {
        AddTestCase(TestCase("TestRenderPassEncoding", [this]() { return RunTest([this]() { return TestRenderPassEncoding(); }); }, "测试RenderPass编码"));
        AddTestCase(TestCase("TestBlitEncoding", [this]() { return RunTest([this]() { return TestBlitEncoding(); }); }, "测试Blit编码"));
        AddTestCase(TestCase("TestEncoderSwitching", [this]() { return RunTest([this]() { return TestEncoderSwitching(); }); }, "测试Encoder自动切换"));
    }

private:
    MetalDevice* device_ = nullptr;

    void SetUp() {
        DeviceDesc desc;
        desc.platform = RHIPlatform::Metal;
        device_ = new MetalDevice(desc);
        device_->Initialize();
    }

    void TearDown() {
        if (device_) {
            device_->Shutdown();
            delete device_;
            device_ = nullptr;
        }
    }

    TestResult RunTest(std::function<TestResult()> testFunc) {
        SetUp();
        TestResult result = testFunc();
        TearDown();
        return result;
    }

    TestResult TestRenderPassEncoding() {
        std::cout << "[Test] Starting TestRenderPassEncoding" << std::endl;
        // 1. 创建 CommandBuffer
        CommandBufferHandle cmdBufferHandle = device_->CreateCommandBuffer(CommandQueueType::Graphics);
        MetalCommandBuffer* cmdBuffer = device_->GetCommandBuffer(cmdBufferHandle);
        TEST_ASSERT_NOT_NULL(cmdBuffer, "Failed to create command buffer");

        // 2. 准备 RenderPassDesc
        RenderPassDesc passDesc;
        RenderPassDesc::Attachment colorAtt;
        
        TextureDesc texDesc;
        texDesc.type = TextureType::Texture2D;
        texDesc.format = DataFormat::RGBA8_UNorm;
        texDesc.size = {256, 256, 1};
        texDesc.mipLevels = 1;
        texDesc.arraySize = 1;
        texDesc.usage = static_cast<TextureUsage>(
            static_cast<uint32_t>(TextureUsage::RenderTarget) | 
            static_cast<uint32_t>(TextureUsage::CopySource) | 
            static_cast<uint32_t>(TextureUsage::CopyDest)
        );
        ResourceHandle texHandle = device_->CreateTexture(texDesc);
        TEST_ASSERT_NE(texHandle, handles::INVALID_RESOURCE, "Failed to create texture");
        std::cout << "[Test] Texture created" << std::endl;

        colorAtt.texture = texHandle;
        colorAtt.loadOp = LoadAction::Clear;
        colorAtt.storeOp = StoreAction::Store;
        colorAtt.clearValue = ClearValue{prism::math::v4{0.0f, 0.0f, 0.0f, 1.0f}};
        passDesc.colorAttachments.push_back(colorAtt);

        passDesc.viewport.topLeft = { 0, 0 };
        passDesc.viewport.size = { 256, 256 };
        passDesc.viewport.minDepth = 0.0f;
        passDesc.viewport.maxDepth = 1.0f;

        passDesc.scissor.offset = { 0, 0 };
        passDesc.scissor.extent = { 256, 256 };

        constexpr size_t pixels = 256 * 256;
        BufferDesc rb{};
        constexpr size_t bytes = pixels * 4;
        rb.size = bytes * 3;
        rb.type = BufferType::Raw;
        rb.memoryUsage = GPUMemoryUsage::Readback;
        const auto readback = device_->CreateBuffer(rb);
        TEST_ASSERT_NE(readback, handles::INVALID_RESOURCE, "Create pass readback");
        auto clear = [&](float r, float g, float b) {
            passDesc.colorAttachments[0].clearValue = ClearValue{prism::math::v4{r, g, b, 1.f}};
            cmdBuffer->BeginRenderPass(passDesc);
            cmdBuffer->SetViewport(passDesc.viewport);
            cmdBuffer->SetScissor(passDesc.scissor);
            cmdBuffer->EndRenderPass();
        };
        size_t frame = 0;
        auto finish = [&](const char* name, uint32_t expected) {
            BufferTextureCopyRegion copy{};
            copy.bufferOffset = frame * bytes;
            copy.imageSubresource = {0, 0, 1};
            copy.imageExtent = {256, 256, 1};
            cmdBuffer->CopyTextureToBuffer(texHandle, readback, &copy, 1);
            QueueSubmitInfo info{};
            info.cmdBuffer = cmdBufferHandle;
            if (!cmdBuffer->End() || !device_->Submit(info) || !cmdBuffer->WaitForCompletion()) return false;
            const auto* mapped = static_cast<const uint32_t*>(device_->MapBuffer(readback));
            if (!mapped) return false;
            const auto* data = mapped + frame++ * pixels;
            bool ok = std::all_of(data, data + pixels, [expected](uint32_t v) { return v == expected; });
            if (const auto* root = std::getenv("PRIMAL_METAL_PASS_DIR"); root && *root) {
                std::ofstream file(std::filesystem::path(root) / name, std::ios::binary);
                file.write(reinterpret_cast<const char*>(data), bytes);
                file.close();
                ok &= file.good();
            }
            device_->UnmapBuffer(readback);
            return ok;
        };

        TEST_ASSERT(cmdBuffer->Begin(), "Begin reference");
        clear(1, 0, 0);
        TEST_ASSERT(finish("before.rgba", 0xff0000ffu), "Reference red");

        // A missing middle pass rejects the entire recording. Neither green
        // clear may reach the previous frame, even though the last pass is valid.
        TEST_ASSERT(cmdBuffer->Reset() && cmdBuffer->Begin(), "Begin negative recording");
        clear(0, 1, 0);
        cmdBuffer->BeginRenderPass(handles::INVALID_RENDER_PASS);
        cmdBuffer->EndRenderPass();
        clear(0, 1, 0);
        TEST_ASSERT(!cmdBuffer->End(), "Missing pass accepted as a complete recording");
        TEST_ASSERT(!cmdBuffer->Submit(), "Incomplete recording submitted");
        TEST_ASSERT(cmdBuffer->Reset() && cmdBuffer->Begin(), "Begin missing copy");
        cmdBuffer->CopyBuffer(handles::INVALID_RESOURCE, readback, 0, 0, 4);
        TEST_ASSERT(!cmdBuffer->End() && !cmdBuffer->Submit(), "Missing copy must reject recording");
        TEST_ASSERT(cmdBuffer->Reset() && cmdBuffer->Begin(), "Read after rejection");
        TEST_ASSERT(finish("held.rgba", 0xff0000ffu), "Rejected recording must preserve red");

        TEST_ASSERT(cmdBuffer->Reset() && cmdBuffer->Begin(), "Begin retry");
        clear(0, 0, 1);
        TEST_ASSERT(finish("retry.rgba", 0xffff0000u), "Retry must replace red with blue");
        device_->DestroyBuffer(readback);
        
        // 清理
        device_->DestroyTexture(texHandle);
        device_->DestroyCommandBuffer(cmdBufferHandle);

        return TestResult::Passed;
    }

    TestResult TestBlitEncoding() {
        std::cout << "[Test] Starting TestBlitEncoding" << std::endl;
        // 1. 创建 CommandBuffer
        CommandBufferHandle cmdBufferHandle = device_->CreateCommandBuffer(CommandQueueType::Graphics);
        MetalCommandBuffer* cmdBuffer = device_->GetCommandBuffer(cmdBufferHandle);
        TEST_ASSERT_NOT_NULL(cmdBuffer, "Failed to create command buffer");

        ResourceHandle buf1 = device_->CreateBuffer(BufferDesc{ 256, BufferType::Vertex, GPUMemoryUsage::Dynamic });
        ResourceHandle buf2 = device_->CreateBuffer(BufferDesc{ 256, BufferType::Vertex, GPUMemoryUsage::Dynamic });
        TEST_ASSERT_NE(buf1, handles::INVALID_RESOURCE, "Failed to create buffer 1");
        TEST_ASSERT_NE(buf2, handles::INVALID_RESOURCE, "Failed to create buffer 2");

        cmdBuffer->Begin();
        
        // 2. 编码 Blit 命令 (CopyBuffer)
        // 这应该自动开始一个 BlitCommandEncoder
        cmdBuffer->CopyBuffer(buf1, buf2, 0, 0, 256);
        std::cout << "[Test] CopyBuffer called" << std::endl;

        cmdBuffer->End();
        std::cout << "[Test] CommandBuffer End called" << std::endl;
        
        QueueSubmitInfo submitInfo;
        submitInfo.cmdBuffer = cmdBufferHandle;
        device_->Submit(submitInfo);
        std::cout << "[Test] Submit called" << std::endl;
        
        device_->DestroyBuffer(buf1);
        device_->DestroyBuffer(buf2);
        device_->DestroyCommandBuffer(cmdBufferHandle);

        return TestResult::Passed;
    }

    TestResult TestEncoderSwitching() {
        std::cout << "[Test] Starting TestEncoderSwitching" << std::endl;
        // 1. 创建 CommandBuffer
        CommandBufferHandle cmdBufferHandle = device_->CreateCommandBuffer(CommandQueueType::Graphics);
        MetalCommandBuffer* cmdBuffer = device_->GetCommandBuffer(cmdBufferHandle);
        
        TextureDesc texDesc;
        texDesc.type = TextureType::Texture2D;
        texDesc.format = DataFormat::RGBA8_UNorm;
        texDesc.size = {256, 256, 1};
        texDesc.mipLevels = 1;
        texDesc.arraySize = 1;
        texDesc.usage = static_cast<TextureUsage>(
            static_cast<uint32_t>(TextureUsage::RenderTarget) | 
            static_cast<uint32_t>(TextureUsage::CopySource) | 
            static_cast<uint32_t>(TextureUsage::CopyDest)
        );
        ResourceHandle texHandle = device_->CreateTexture(texDesc);

        RenderPassDesc passDesc;
        RenderPassDesc::Attachment colorAtt;
        colorAtt.texture = texHandle;
        colorAtt.loadOp = LoadAction::Clear;
        colorAtt.storeOp = StoreAction::Store;
        colorAtt.clearValue = ClearValue{prism::math::v4{0.0f, 0.0f, 0.0f, 1.0f}};
        passDesc.colorAttachments.push_back(colorAtt);
        
        passDesc.viewport.topLeft = { 0, 0 };
        passDesc.viewport.size = { 256, 256 };
        passDesc.viewport.minDepth = 0.0f;
        passDesc.viewport.maxDepth = 1.0f;

        passDesc.scissor.offset = { 0, 0 };
        passDesc.scissor.extent = { 256, 256 };

        ResourceHandle buf1 = device_->CreateBuffer(BufferDesc{ 256, BufferType::Vertex, GPUMemoryUsage::Dynamic });
        ResourceHandle buf2 = device_->CreateBuffer(BufferDesc{ 256, BufferType::Vertex, GPUMemoryUsage::Dynamic });

        cmdBuffer->Begin();

        // 1. Render Encoder
        std::cout << "[Test] Switching to Render Encoder" << std::endl;
        cmdBuffer->BeginRenderPass(passDesc);
        // cmdBuffer->Draw(3, 0, 1, 0); // Skip Draw
        cmdBuffer->EndRenderPass();

        // 2. Blit Encoder (Switch from Render)
        // CopyBuffer 内部会调用 getBlitEncoder，这会结束之前的 Render Encoder (如果还没结束) 并开始 Blit Encoder
        // 注意：EndRenderPass 只是标记 RenderPass 逻辑结束，真正的 Encoder 结束可能延迟到需要切换时
        // 但 MetalCommandBuffer::EndRenderPass 实际上调用了 endCurrentEncoder()，所以这里应该已经是 None 状态
        std::cout << "[Test] Switching to Blit Encoder" << std::endl;
        cmdBuffer->CopyBuffer(buf1, buf2, 0, 0, 256);

        // 3. Compute Encoder (Switch from Blit)
        std::cout << "[Test] Switching to Compute Encoder" << std::endl;
        ResourceHandle buffers[] = { buf1 };
        uint64_t offsets[] = { 0 };
        cmdBuffer->BindComputeBuffers(0, 1, buffers, offsets);

        // 4. Render Encoder (Switch from Compute)
        std::cout << "[Test] Switching back to Render Encoder" << std::endl;
        cmdBuffer->BeginRenderPass(passDesc);
        // cmdBuffer->Draw(3, 0, 1, 0); // Skip Draw
        cmdBuffer->EndRenderPass();

        cmdBuffer->End();
        
        QueueSubmitInfo submitInfo;
        submitInfo.cmdBuffer = cmdBufferHandle;
        device_->Submit(submitInfo);
        std::cout << "[Test] Submit called" << std::endl;

        device_->DestroyBuffer(buf1);
        device_->DestroyBuffer(buf2);
        device_->DestroyTexture(texHandle);
        device_->DestroyCommandBuffer(cmdBufferHandle);

        return TestResult::Passed;
    }
};

int main() {
    TestMetalCommandEncodingSuite suite;
    const auto runStats = suite.RunAllTests();
    return runStats.failedTests == 0 ? 0 : 1;
}

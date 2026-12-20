// Runs the production two-pass VSM blur on an RG32F shadow map. Read both
// the temporary horizontal image and the final in-place result from Vulkan.
#include "../../TestFramework.h"
#include "Graphics/Passes/BlurPass.h"
#include "Graphics/RHI/Core/RHIDeviceFactory.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>

namespace {
using namespace Engine::Test;
using namespace prism::graphics;
using namespace prism::graphics::rhi;

// Exercise partial 8x8 dispatch groups as well as both image boundaries.
constexpr int kWidth = 31;
constexpr int kHeight = 29;
using Moments = std::array<float, 2>;
using Image = std::array<Moments, kWidth * kHeight>;
static_assert(sizeof(Image) == kWidth * kHeight * 2 * sizeof(float));

Image MakeShadowMap() {
    Image image{};
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const float depth = (x >= 8 && x < 20 && y >= 10 && y < 25) ? 0.25f : 0.75f;
            image[y * kWidth + x] = {depth, depth * depth};
        }
    }
    return image;
}

Image ReferenceBlur(const Image& source, int dx, int dy) {
    // The VSM 2D kernel fetches at integer offsets 0, ±1 and ±2. The
    // radius and sigma passed by ShadowMapModule do not rescale these taps.
    constexpr float weights[] = {0.2270270270f, 0.3162162162f, 0.070270270f};
    Image result{};
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            auto& pixel = result[y * kWidth + x];
            for (int tap = -2; tap <= 2; ++tap) {
                const int sx = x + tap * dx;
                const int sy = y + tap * dy;
                if (sx < 0 || sx >= kWidth || sy < 0 || sy >= kHeight) continue;
                const auto& sample = source[sy * kWidth + sx];
                const float weight = weights[std::abs(tap)];
                pixel[0] += weight * sample[0];
                pixel[1] += weight * sample[1];
            }
        }
    }
    return result;
}

bool CheckMoments(const char* pass, const Image& gpu, const Image& expected) {
    float maxError = 0.0f;
    for (size_t i = 0; i < gpu.size(); ++i) {
        for (size_t c = 0; c < gpu[i].size(); ++c) {
            const float error = std::abs(gpu[i][c] - expected[i][c]);
            if (!std::isfinite(error) || error > 1e-6f) {
                std::cerr << pass << " at (" << i % kWidth << ',' << i / kWidth
                          << ") moment " << c + 1 << ": GPU " << gpu[i][c]
                          << ", expected " << expected[i][c] << '\n';
                return false;
            }
            maxError = std::max(maxError, error);
        }
    }
    std::cout << pass << " max absolute moment error = " << maxError << '\n';
    return true;
}

// DeferredLighting.frag::chebyshevVisibility, evaluated on GPU-read moments.
float Visibility(const Moments& m, float receiverDepth) {
    if (receiverDepth <= m[0]) return 1.0f;
    const float variance = std::max(2e-5f, m[1] - m[0] * m[0]);
    const float d = receiverDepth - m[0];
    const float pMax = variance / (variance + d * d);
    const float t = std::clamp((pMax - 0.05f) / 0.95f, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

TestResult TestVSMMoments() {
    DeviceDesc deviceDesc{};
    deviceDesc.platform = RHIPlatform::Vulkan;
    deviceDesc.enableValidation = true;
    deviceDesc.enableDebug = true;
    std::unique_ptr<RHIDeviceBase, decltype(&DestroyRHIDevice)> device(
        CreateRHIDevice(deviceDesc), DestroyRHIDevice);
    TEST_ASSERT(device, "Create Vulkan device");

    BlurPass blur;
    TEST_ASSERT(blur.Initialize(device.get(), DataFormat::RG32_Float), "Initialize production VSM blur");
    TextureDesc desc{};
    desc.size = {kWidth, kHeight, 1};
    desc.format = DataFormat::RG32_Float;
    desc.type = TextureType::Texture2D;
    desc.memoryUsage = GPUMemoryUsage::Static;
    desc.usage = TextureUsage::ShaderResource | TextureUsage::UnorderedAccess | TextureUsage::CopySource;
    desc.name = "VSM blur horizontal";
    const auto horizontal = device->CreateTexture(desc);
    desc.usage = desc.usage | TextureUsage::RenderTarget | TextureUsage::CopyDest;
    desc.name = "VSM blur moments";
    const auto moments = device->CreateTexture(desc);
    TEST_ASSERT(horizontal != handles::INVALID_RESOURCE && moments != handles::INVALID_RESOURCE,
                "Create RG32F images");

    const Image input = MakeShadowMap();
    TextureRegionUpdate upload{};
    upload.width = kWidth;
    upload.height = kHeight;
    TEST_ASSERT(device->UpdateTextureRegion(moments, input.data(), sizeof(input), upload),
                "Upload first and second depth moments");

    BufferDesc buffer{};
    buffer.size = 2 * sizeof(Image);
    buffer.type = BufferType::Raw;
    buffer.memoryUsage = GPUMemoryUsage::Readback;
    buffer.name = "VSM blur readback";
    const auto readback = device->CreateBuffer(buffer);
    TEST_ASSERT(readback != handles::INVALID_RESOURCE, "Create readback buffer");
    const auto command = device->CreateCommandBuffer(CommandQueueType::Graphics);
    auto* cmd = GetCommandBuffer(command);
    TEST_ASSERT(cmd && cmd->Reset() && cmd->Begin(), "Begin Vulkan command buffer");
    cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::ComputeShader,
                       AccessFlag::TransferWrite, AccessFlag::ShaderRead);
    blur.Execute(cmd, moments, moments, horizontal, kWidth, kHeight, 1, 0, 8, 1.0f);
    cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                       AccessFlag::ShaderWrite, AccessFlag::TransferRead);
    BufferTextureCopyRegion copy{};
    copy.imageExtent = {kWidth, kHeight, 1};
    cmd->CopyTextureToBuffer(horizontal, readback, &copy, 1);
    copy.bufferOffset = sizeof(Image);
    cmd->CopyTextureToBuffer(moments, readback, &copy, 1);
    cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                       AccessFlag::TransferWrite, AccessFlag::HostRead);
    TEST_ASSERT(cmd->End() && cmd->Submit() && cmd->WaitForCompletion(), "Submit both blur passes and copies");

    const auto* data = static_cast<const std::byte*>(device->MapBuffer(readback, 0, buffer.size));
    TEST_ASSERT(data, "Map GPU results after fence");
    Image gpuHorizontal, gpuFinal;
    std::memcpy(gpuHorizontal.data(), data, sizeof(Image));
    std::memcpy(gpuFinal.data(), data + sizeof(Image), sizeof(Image));
    device->UnmapBuffer(readback);
    device->DestroyCommandBuffer(command);
    device->DestroyBuffer(readback);
    device->DestroyTexture(moments);
    device->DestroyTexture(horizontal);

    const Image expectedH = ReferenceBlur(input, 1, 0);
    const Image expectedHV = ReferenceBlur(expectedH, 0, 1);
    TEST_ASSERT(CheckMoments("horizontal", gpuHorizontal, expectedH), "Horizontal RG32F moments");
    TEST_ASSERT(CheckMoments("horizontal + vertical", gpuFinal, expectedHV), "Final RG32F moments");
    constexpr int row = 17 * kWidth;
    const float frontVisibility = Visibility(gpuFinal[row + 14], 0.15f);
    const float shadow = Visibility(gpuFinal[row + 14], 0.65f);
    const float edge = Visibility(gpuFinal[row + 8], 0.65f);
    const float lit = Visibility(gpuFinal[row + 25], 0.65f);
    std::cout << "VSM visibility: front=" << frontVisibility << " shadow=" << shadow
              << " edge=" << edge << " lit=" << lit << '\n';
    TEST_ASSERT(frontVisibility == 1.0f && shadow == 0.0f && lit == 1.0f, "Light before and shadow behind the caster");
    TEST_ASSERT(edge > 0.1f && edge < 0.9f, "Filtered shadow edge has partial visibility");
    return TestResult::Passed;
}
} // namespace

int main() {
    return TestVSMMoments() == Engine::Test::TestResult::Passed ? 0 : 1;
}

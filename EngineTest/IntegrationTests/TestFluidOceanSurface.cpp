// Production RHI fixture for OceanMesh's normal Player draw path. It reads
// back RGBA16F pixels for empty, visible, occluded and time-varying frames.
#include "Graphics/Fluid/OceanMesh.h"
#include "Graphics/Fluid/LiquidMesh.h"
#include "Fluid/LiquidSurfaceMesh.h"
#include "Graphics/RenderPipeline/Modules/ForwardSceneRenderer.h"
#include "Graphics/RenderScene.h"
#include "FluidTestDevices.h"
#include "Graphics/RHI/Core/RHICommand.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace prism;
using namespace prism::graphics;
using namespace prism::graphics::fluid;
using namespace prism::graphics::rhi;

namespace {
constexpr u32 kWidth = 96;
constexpr u32 kHeight = 96;

void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "[FluidOceanGPU] FAIL: %s\n", what); std::exit(1); }
}

float half_to_float(u16 bits) {
    const u32 sign = u32(bits & 0x8000u) << 16;
    u32 exponent = (bits >> 10) & 0x1fu;
    u32 mantissa = bits & 0x3ffu;
    u32 value;
    if (exponent == 0) {
        if (mantissa == 0) value = sign;
        else {
            exponent = 1;
            while ((mantissa & 0x400u) == 0) { mantissa <<= 1; --exponent; }
            mantissa &= 0x3ffu;
            value = sign | ((exponent + 112u) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) value = sign | 0x7f800000u | (mantissa << 13);
    else value = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    float out;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

ResourceHandle create_target(RHIDeviceBase& device, DataFormat format,
                             TextureUsage usage, const char* name) {
    TextureDesc desc{};
    desc.size = {kWidth, kHeight, 1};
    desc.type = TextureType::Texture2D;
    desc.format = format;
    desc.usage = usage;
    desc.memoryUsage = GPUMemoryUsage::Static;
    desc.name = name;
    return device.CreateTexture(desc);
}

void clear_targets(RHICommandBuffer& cmd, ResourceHandle color, ResourceHandle depth,
                   float depthValue) {
    RenderPassDesc rp{};
    rp.colorAttachments.resize(1);
    rp.colorAttachments[0].texture = color;
    rp.colorAttachments[0].loadOp = LoadAction::Clear;
    rp.colorAttachments[0].storeOp = StoreAction::Store;
    rp.colorAttachments[0].clearValue.color = {0.17f, 0.19f, 0.21f, 1.0f};
    rp.depthAttachment.texture = depth;
    rp.depthAttachment.loadOp = LoadAction::Clear;
    rp.depthAttachment.storeOp = StoreAction::Store;
    rp.depthAttachment.clearValue.depth = depthValue;
    cmd.BeginRenderPass(rp);
    cmd.EndRenderPass();
}

std::vector<u16> read_color(RHIDeviceBase& device, RHICommandBuffer& cmd,
                            ResourceHandle color) {
    BufferDesc bd{};
    bd.size = u64(kWidth) * kHeight * 8;
    bd.type = BufferType::Unknown;
    bd.usage = GPUMemoryUsage::Readback;
    bd.memoryUsage = GPUMemoryUsage::Readback;
    const ResourceHandle buffer = device.CreateBuffer(bd);
    require(buffer != handles::INVALID_RESOURCE, "readback buffer allocation");
    ResourceBarrier toCopy{};
    toCopy.resource = color;
    toCopy.beforeState = ResourceState::RenderTarget;
    toCopy.afterState = ResourceState::CopySource;
    toCopy.subresource = 0xffffffffu;
    cmd.InsertBarrier(&toCopy, 1);
    BufferTextureCopyRegion region{};
    region.bufferRowLength = kWidth;
    region.bufferImageHeight = kHeight;
    region.imageExtent = {kWidth, kHeight, 1};
    cmd.CopyTextureToBuffer(color, buffer, &region, 1);
    require(cmd.End() && cmd.Submit() && cmd.WaitForCompletion(), "frame submission/readback");
    const auto* raw = static_cast<const u16*>(device.MapBuffer(buffer, 0, bd.size));
    require(raw != nullptr, "readback map");
    std::vector<u16> pixels(raw, raw + (kWidth * kHeight * 4));
    device.UnmapBuffer(buffer);
    device.DestroyBuffer(buffer);
    return pixels;
}

void save_ppm(const char* path, const std::vector<u16>& pixels) {
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << kWidth << " " << kHeight << "\n255\n";
    for (u32 i = 0; i < kWidth * kHeight; ++i) {
        u8 rgb[3];
        for (u32 c = 0; c < 3; ++c) {
            const float v = std::clamp(half_to_float(pixels[i * 4 + c]), 0.0f, 1.0f);
            rgb[c] = static_cast<u8>(std::lround(v * 255.0f));
        }
        out.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
    }
    require(out.good(), "capture image write");
}

u32 changed_pixels(const std::vector<u16>& a, const std::vector<u16>& b, float tolerance) {
    u32 changed = 0;
    for (u32 i = 0; i < kWidth * kHeight; ++i) {
        bool pixelChanged = false;
        for (u32 c = 0; c < 3; ++c)
            pixelChanged |= std::abs(half_to_float(a[i * 4 + c]) -
                                     half_to_float(b[i * 4 + c])) > tolerance;
        changed += pixelChanged;
    }
    return changed;
}

float maximum_rgb_component(const std::vector<u16>& pixels) {
    float maximum = 0.0f;
    for (u32 i = 0; i < kWidth * kHeight; ++i)
        for (u32 c = 0; c < 3; ++c)
            maximum = std::max(maximum, half_to_float(pixels[i * 4 + c]));
    return maximum;
}

bool run_backend(RHIDeviceBase& activeDevice) {
    auto* device = &activeDevice;
    const ResourceHandle color = create_target(*device, DataFormat::RGBA16_Float,
        TextureUsage::RenderTarget | TextureUsage::CopySource, "OceanSurfaceFixtureColor");
    const ResourceHandle depth = create_target(*device, DataFormat::D32_Float,
        TextureUsage::DepthStencil, "OceanSurfaceFixtureDepth");
    require(color != handles::INVALID_RESOURCE && depth != handles::INVALID_RESOURCE,
            "render target allocation");

    RenderScene scene;
    OceanMesh ocean;
    OceanGridDesc desc;
    desc.minX = -0.82f; desc.maxX = 0.82f;
    desc.minZ = 0.08f; desc.maxZ = 0.92f;
    desc.baseY = 0.12f;
    desc.resolution = 32;
    desc.waves = {{1.1f, 0.16f, 1.0f, 0.3f, 0.0f, 0.0f},
                  {0.6f, 0.08f, -0.4f, 0.8f, 0.0f, 1.0f}};
    require(ocean.Initialize(device, &scene, desc), "mesh initialize");

    ForwardSceneRenderer renderer;
    require(renderer.Initialize(device, kWidth, kHeight, DataFormat::RGBA16_Float),
            "forward renderer initialize");
    renderer.SetOceanMesh(&ocean);
    const auto identity = rhi::math::MatrixIdentity();
    const prism::math::v3 camera{0.0f, 0.4f, -0.5f};
    bool colorInitialized = false;

    auto renderFrame = [&](bool publish, float depthValue, double seconds,
                           const rhi::math::m4x4& view,
                           const rhi::math::m4x4& projection,
                           const prism::math::v3& viewPosition) {
        const CommandBufferHandle handle = device->CreateCommandBuffer(CommandQueueType::Graphics);
        require(handle != handles::INVALID_COMMAND_BUFFER, "command allocation");
        RHICommandBuffer* cmd = GetCommandBuffer(handle);
        require(cmd && cmd->Initialize() && cmd->Begin(), "command begin");
        if (publish) require(ocean.PublishFrame(device, &scene, cmd, 0, seconds), "frame publish");
        ResourceBarrier toAttachments[2]{};
        toAttachments[0].resource = color;
        toAttachments[0].beforeState = colorInitialized ? ResourceState::CopySource : ResourceState::Unknown;
        toAttachments[0].afterState = ResourceState::RenderTarget;
        toAttachments[0].subresource = 0xffffffffu;
        toAttachments[1].resource = depth;
        toAttachments[1].beforeState = colorInitialized ? ResourceState::DepthStencil : ResourceState::Unknown;
        toAttachments[1].afterState = ResourceState::DepthStencil;
        toAttachments[1].subresource = 0xffffffffu;
        cmd->InsertBarrier(toAttachments, 2);
        clear_targets(*cmd, color, depth, depthValue);
        renderer.RenderOceanToTarget(cmd, color, depth, 0, view, projection,
                                     viewPosition, seconds, kWidth, kHeight);
        const auto pixels = read_color(*device, *cmd, color);
        colorInitialized = true;
        device->DestroyCommandBuffer(handle);
        return pixels;
    };

    const auto empty = renderFrame(false, 1.0f, 0.0, identity, identity, camera);
    const u32 center = (kHeight / 2 * kWidth + kWidth / 2) * 4;
    require(std::abs(half_to_float(empty[center]) - 0.17f) < 0.02f,
            "unpublished mesh leaves background pixel unchanged");
    const auto visible0 = renderFrame(true, 1.0f, 0.0, identity, identity, camera);
    require(changed_pixels(empty, visible0, 0.02f) > 24, "published water changes visible pixels");
    const auto occluded = renderFrame(true, 0.0f, 0.0, identity, identity, camera);
    require(changed_pixels(empty, occluded, 0.005f) == 0, "foreground depth occludes water");
    const auto visibleLater = renderFrame(true, 1.0f, 1.7, identity, identity, camera);
    require(changed_pixels(visible0, visibleLater, 0.01f) > 2,
            "different published times change water pixels");

    // Exercise the native liquid draw path with a generated, indexed closed
    // surface. It shares the forward water shader family but has opaque depth
    // writes, so neither the front nor the back shell alpha-blends twice.
    const prism::math::v3 liquidEye{0.0f, 1.55f, -1.8f};
    const auto liquidView = rhi::math::CreateLookAtMatrix(
        liquidEye, prism::math::v3{0.0f, 0.74f, 0.0f}, prism::math::v3{0, 1, 0});
    const auto liquidProjection = rhi::math::CreatePerspectiveMatrix(
        48.0f * rhi::math::constants::DEG_TO_RAD, 1.0f, 0.1f, 10.0f);
    const auto oceanAtLiquidCamera = renderFrame(
        true, 1.0f, 0.0, liquidView, liquidProjection, liquidEye);
    const float oceanPeak = maximum_rgb_component(oceanAtLiquidCamera);

    renderer.SetOceanMesh(nullptr);
    LiquidMesh liquid;
    require(liquid.Initialize(device), "liquid mesh initialize");
    std::vector<prism::fluid::Particle> liquidParticles;
    liquidParticles.reserve(343);
    for (u32 z = 0; z < 7; ++z) {
        for (u32 y = 0; y < 7; ++y) {
            for (u32 x = 0; x < 7; ++x) {
                liquidParticles.push_back({
                    {-0.24f + float(x) * 0.08f,
                      0.50f + float(y) * 0.08f,
                     -0.24f + float(z) * 0.08f},
                    {0.0f, 0.0f, 0.0f}, 0.512f});
            }
        }
    }
    prism::fluid::LiquidSurfaceMeshData liquidSurface;
    std::string liquidError;
    require(prism::fluid::BuildLiquidSurfaceMesh(
                liquidParticles, {}, liquidSurface, &liquidError),
            "liquid surface generation");
    require(prism::fluid::ValidateClosedLiquidSurface(liquidSurface, &liquidError),
            "liquid surface is closed");
    renderer.SetLiquidMesh(&liquid);
    auto renderLiquid = [&](float depthValue, double seconds) {
        const CommandBufferHandle handle = device->CreateCommandBuffer(CommandQueueType::Graphics);
        require(handle != handles::INVALID_COMMAND_BUFFER, "liquid command allocation");
        RHICommandBuffer* cmd = GetCommandBuffer(handle);
        require(cmd && cmd->Initialize() && cmd->Begin(), "liquid command begin");
        require(liquid.PublishFrame(device, cmd, 0, liquidSurface, seconds),
                "liquid frame publish");
        ResourceBarrier toAttachments[2]{};
        toAttachments[0].resource = color;
        toAttachments[0].beforeState = ResourceState::CopySource;
        toAttachments[0].afterState = ResourceState::RenderTarget;
        toAttachments[0].subresource = 0xffffffffu;
        toAttachments[1].resource = depth;
        toAttachments[1].beforeState = ResourceState::DepthStencil;
        toAttachments[1].afterState = ResourceState::DepthStencil;
        toAttachments[1].subresource = 0xffffffffu;
        cmd->InsertBarrier(toAttachments, 2);
        clear_targets(*cmd, color, depth, depthValue);
        renderer.RenderOceanToTarget(cmd, color, depth, 0,
                                     liquidView, liquidProjection,
                                     liquidEye, seconds, kWidth, kHeight);
        const auto pixels = read_color(*device, *cmd, color);
        device->DestroyCommandBuffer(handle);
        return pixels;
    };
    const auto liquidVisible = renderLiquid(1.0f, 0.0);
    require(changed_pixels(empty, liquidVisible, 0.02f) > 24,
            "closed liquid mesh changes visible pixels");
    const float liquidPeak = maximum_rgb_component(liquidVisible);
    require(liquidPeak > 1.05f && liquidPeak > oceanPeak + 0.05f,
            "closed liquid draw selects its HDR reflection material, not ocean shading");
    const auto liquidOccluded = renderLiquid(0.0f, 0.0);
    require(changed_pixels(empty, liquidOccluded, 0.005f) == 0,
            "foreground depth occludes closed liquid mesh");
    const char* liquidCapture = std::getenv("PRIMAL_FLUID_LIQUID_CAPTURE");
    if (liquidCapture && *liquidCapture) save_ppm(liquidCapture, liquidVisible);
    renderer.SetLiquidMesh(nullptr);
    liquid.Shutdown(device);

    const char* capture = std::getenv("PRIMAL_FLUID_OCEAN_CAPTURE");
    if (capture && *capture) save_ppm(capture, visible0);
    renderer.SetOceanMesh(nullptr);
    renderer.Shutdown();
    device->WaitIdle();
    ocean.Shutdown(device, &scene);
    device->DestroyTexture(color);
    device->DestroyTexture(depth);
    std::printf("[FluidOceanGPU] PASS empty/visible/occluded/time on %s\n",device->GetDeviceInfo().deviceName);
    return true;
}
} // namespace

int main() { return RunFluidDevices(run_backend); }

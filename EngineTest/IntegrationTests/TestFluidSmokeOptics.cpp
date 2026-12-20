// Headless analytic readback for the tiled smoke Beer-Lambert composite.
#include "Graphics/Fluid/FluidRenderPass.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "FluidTestDevices.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace prism;
using namespace prism::graphics;
using namespace prism::graphics::fluid;
using namespace prism::graphics::rhi;

namespace {
constexpr u32 kWidth = 64;
constexpr u32 kHeight = 64;
constexpr u32 kProbeX = 32;
constexpr u32 kProbeY = 32;
constexpr std::array<float, 4> kSource = {0.2f, 0.35f, 0.5f, 1.0f};
constexpr float kExtinctionPerMeter = 2.0f;
constexpr float kRadius = 0.4f;

void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "[FluidSmokeOpticsGPU] FAIL: %s\n", what); std::exit(1); }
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
    float result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

ResourceHandle make_texture(RHIDeviceBase& device, DataFormat format, TextureUsage usage,
                            const char* name) {
    TextureDesc desc{};
    desc.size = {kWidth, kHeight, 1};
    desc.format = format;
    desc.type = TextureType::Texture2D;
    desc.usage = usage;
    desc.memoryUsage = GPUMemoryUsage::Static;
    desc.name = name;
    return device.CreateTexture(desc);
}

void upload_texture(RHIDeviceBase& device, ResourceHandle texture, const void* data,
                    u64 bytes, u32 rowLength, u32 rowCount) {
    BufferDesc stagingDesc{};
    stagingDesc.size = bytes;
    stagingDesc.type = BufferType::Unknown;
    stagingDesc.usage = GPUMemoryUsage::Staging;
    stagingDesc.memoryUsage = GPUMemoryUsage::Staging;
    const ResourceHandle staging = device.CreateBuffer(stagingDesc);
    require(staging != handles::INVALID_RESOURCE, "staging allocation");
    void* mapped = device.MapBuffer(staging);
    require(mapped != nullptr, "staging map");
    std::memcpy(mapped, data, static_cast<size_t>(bytes));
    device.UnmapBuffer(staging);

    const CommandBufferHandle handle = device.CreateCommandBuffer(CommandQueueType::Graphics);
    auto* cmd = GetCommandBuffer(handle);
    require(cmd && cmd->Begin(), "upload command begin");
    ResourceBarrier toCopy{};
    toCopy.resource = texture;
    toCopy.beforeState = ResourceState::Unknown;
    toCopy.afterState = ResourceState::CopyDest;
    toCopy.subresource = 0xffffffffu;
    cmd->InsertBarrier(&toCopy, 1);
    BufferTextureCopyRegion region{};
    region.bufferRowLength = rowLength;
    region.bufferImageHeight = rowCount;
    region.imageExtent = {kWidth, kHeight, 1};
    cmd->CopyBufferToTexture(staging, texture, &region, 1);
    ResourceBarrier toSample{};
    toSample.resource = texture;
    toSample.beforeState = ResourceState::CopyDest;
    toSample.afterState = ResourceState::ShaderResource;
    toSample.subresource = 0xffffffffu;
    cmd->InsertBarrier(&toSample, 1);
    require(cmd->End() && cmd->Submit() && cmd->WaitForCompletion(), "upload completion");
    device.DestroyCommandBuffer(handle);
    device.DestroyBuffer(staging);
}

void clear_depth(RHIDeviceBase& device, ResourceHandle depth, float value,
                 ResourceState oldState) {
    const CommandBufferHandle handle = device.CreateCommandBuffer(CommandQueueType::Graphics);
    auto* cmd = GetCommandBuffer(handle);
    require(cmd && cmd->Begin(), "depth clear begin");
    ResourceBarrier barrier{};
    barrier.resource = depth;
    barrier.beforeState = oldState;
    barrier.afterState = ResourceState::DepthStencil;
    barrier.subresource = 0xffffffffu;
    cmd->InsertBarrier(&barrier, 1);
    RenderPassDesc pass{};
    pass.depthAttachment.texture = depth;
    pass.depthAttachment.loadOp = LoadAction::Clear;
    pass.depthAttachment.storeOp = StoreAction::Store;
    pass.depthAttachment.clearValue.depth = value;
    cmd->BeginRenderPass(pass);
    cmd->EndRenderPass();
    barrier.beforeState = ResourceState::DepthStencil;
    barrier.afterState = ResourceState::ShaderResource;
    cmd->InsertBarrier(&barrier, 1);
    require(cmd->End() && cmd->Submit() && cmd->WaitForCompletion(), "depth clear completion");
    device.DestroyCommandBuffer(handle);
}

std::array<float, 4> render_and_read(RHIDeviceBase& device, FluidRenderPass& pass,
        ResourceHandle colorTexture, ResourceHandle depthTexture, u32 frame,
        const std::vector<FluidParticle>& particles, float sceneDepth, ResourceState previousDepthState) {
    clear_depth(device, depthTexture, sceneDepth, previousDepthState);
    require(pass.SetParticles(particles), "set smoke particles");
    const std::array<float, 16> identity = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    FluidInputs inputs{};
    std::memcpy(&inputs.view_matrix, identity.data(), sizeof(identity));
    std::memcpy(&inputs.proj_matrix, identity.data(), sizeof(identity));
    inputs.camera_position = {0.0f, 0.0f, 0.0f};
    inputs.width = kWidth;
    inputs.height = kHeight;
    inputs.frame_index = frame;

    std::array<float, 4> result{};
    {
        rendergraph::RenderGraph graph(device);
        inputs.scene_color = graph.ImportResource("SmokeAnalyticColor", colorTexture, ResourceState::ShaderResource);
        inputs.gbuffer_depth = graph.ImportResource("SmokeAnalyticDepth", depthTexture, ResourceState::ShaderResource);
        const FluidOutput output = pass.AddPass(graph, inputs);
        require(output.valid, "smoke frame recorded");
        graph.MarkAsOutput(output.fluid_color);
        graph.Compile();
        const CommandBufferHandle commandHandle = device.CreateCommandBuffer(CommandQueueType::Graphics);
        auto* command = GetCommandBuffer(commandHandle);
        require(command && command->Begin(), "smoke command begin");
        graph.Execute(command);
        require(command->End() && command->Submit() && command->WaitForCompletion(), "smoke submit completion");

        const ResourceHandle outputTexture = graph.GetResource(output.fluid_color)->GetPhysicalHandle();
        ResourceBarrier toCopy{};
        toCopy.resource = outputTexture;
        toCopy.beforeState = ResourceState::UnorderedAccess;
        toCopy.afterState = ResourceState::CopySource;
        toCopy.subresource = 0xffffffffu;
        const CommandBufferHandle readbackCommandHandle = device.CreateCommandBuffer(CommandQueueType::Graphics);
        auto* readbackCommand = GetCommandBuffer(readbackCommandHandle);
        require(readbackCommand && readbackCommand->Begin(), "readback begin");
        readbackCommand->InsertBarrier(&toCopy, 1);
        BufferDesc readbackDesc{};
        readbackDesc.size = u64(kWidth) * kHeight * 8;
        readbackDesc.type = BufferType::Unknown;
        readbackDesc.usage = GPUMemoryUsage::Readback;
        readbackDesc.memoryUsage = GPUMemoryUsage::Readback;
        const ResourceHandle readback = device.CreateBuffer(readbackDesc);
        require(readback != handles::INVALID_RESOURCE, "readback allocation");
        BufferTextureCopyRegion region{};
        region.bufferRowLength = kWidth;
        region.bufferImageHeight = kHeight;
        region.imageExtent = {kWidth, kHeight, 1};
        readbackCommand->CopyTextureToBuffer(outputTexture, readback, &region, 1);
        require(readbackCommand->End() && readbackCommand->Submit() && readbackCommand->WaitForCompletion(),
                "readback completion");
        const auto* pixels = static_cast<const u16*>(device.MapBuffer(readback));
        require(pixels != nullptr, "readback map");
        const size_t offset = (kProbeY * kWidth + kProbeX) * 4;
        for (size_t channel = 0; channel < 4; ++channel)
            result[channel] = half_to_float(pixels[offset + channel]);
        device.UnmapBuffer(readback);
        device.DestroyBuffer(readback);
        device.DestroyCommandBuffer(commandHandle);
        device.DestroyCommandBuffer(readbackCommandHandle);
    }
    return result;
}

bool close(float actual, float expected, float tolerance = 0.02f) {
    return std::isfinite(actual) && std::abs(actual - expected) <= tolerance;
}

bool run_smoke_optics(RHIDeviceBase& device) {
    std::printf("[FluidSmokeOpticsGPU] device=%s\n", device.GetDeviceInfo().deviceName);
    const ResourceHandle color = make_texture(device, DataFormat::RGBA32_Float,
        TextureUsage::ShaderResource | TextureUsage::CopyDest, "FluidSmokeSourceColor");
    const ResourceHandle depth = make_texture(device, DataFormat::D32_Float,
        TextureUsage::ShaderResource | TextureUsage::DepthStencil, "FluidSmokeSceneDepth");
    require(color != handles::INVALID_RESOURCE && depth != handles::INVALID_RESOURCE, "input texture allocation");
    std::vector<float> colors(kWidth * kHeight * 4);
    for (size_t i = 0; i < colors.size(); i += 4) {
        colors[i + 0] = kSource[0]; colors[i + 1] = kSource[1];
        colors[i + 2] = kSource[2]; colors[i + 3] = kSource[3];
    }
    upload_texture(device, color, colors.data(), u64(colors.size()) * sizeof(float), kWidth, kHeight);
    clear_depth(device, depth, 1.0f, ResourceState::Unknown);

    FluidRenderPass pass;
    FluidConfig config{};
    config.maximum_particle_count = 16;
    require(pass.Initialize(&device, kWidth, kHeight, config), "pass initialize");

    const std::vector<FluidParticle> smoke = {
        FluidParticle{{0.0f, 0.0f, 0.6f}, kRadius, kExtinctionPerMeter}};
    const auto visible = render_and_read(device, pass, color, depth, 0, smoke, 1.0f, ResourceState::ShaderResource);
    const float ndcX = (float(kProbeX) + 0.5f) / float(kWidth) * 2.0f - 1.0f;
    const float ndcY = 1.0f - (float(kProbeY) + 0.5f) / float(kHeight) * 2.0f;
    const float chord = 2.0f * std::sqrt(kRadius * kRadius - ndcX * ndcX - ndcY * ndcY);
    const float transmittance = std::exp(-kExtinctionPerMeter * chord);
    const float lightDirectionZ = 0.45f / std::sqrt(0.35f*0.35f + 0.8f*0.8f + 0.45f*0.45f);
    const float phase = 0.25f + 0.75f * std::max(0.0f, -lightDirectionZ);
    const float scatterFactor = 0.25f * phase * (1.0f - transmittance);
    const float expectedRed = kSource[0] * transmittance + 0.9f * scatterFactor;
    const float inScatteredRed = 0.9f * 0.25f * phase;
    const float measuredTransmission = (visible[0] - inScatteredRed) / (kSource[0] - inScatteredRed);
    std::printf("[FluidSmokeOpticsGPU] visibleRed=%.7f expectedRed=%.7f measuredT=%.7f analyticT=%.7f absError=%.7f\n",
                visible[0], expectedRed, measuredTransmission, transmittance,
                std::abs(measuredTransmission - transmittance));
    require(close(visible[0], expectedRed), "visible smoke matches analytic Beer-Lambert and single scatter");
    require(close(measuredTransmission, transmittance), "measured smoke transmittance is within 0.02");
    require(std::abs(visible[0] - kSource[0]) > 0.05f, "smoke visibly attenuates the source");

    const auto occluded = render_and_read(device, pass, color, depth, 1, smoke, 0.1f, ResourceState::ShaderResource);
    require(close(occluded[0], kSource[0], 0.002f), "scene depth fully occludes smoke behind the surface");

    const std::vector<FluidParticle> inside = {
        FluidParticle{{0.0f, 0.0f, 0.2f}, kRadius, kExtinctionPerMeter}};
    const auto cameraInside = render_and_read(device, pass, color, depth, 2, inside, 1.0f, ResourceState::ShaderResource);
    const float insideLength = 0.2f + 0.5f * chord;
    const float insideTransmittance = std::exp(-kExtinctionPerMeter * insideLength);
    const float insideScatter = 0.25f * phase * (1.0f - insideTransmittance);
    require(close(cameraInside[0], kSource[0] * insideTransmittance + 0.9f * insideScatter),
            "ray starting inside smoke integrates from camera to sphere exit");

    require(pass.SetParticles({}), "empty smoke upload");
    {
        rendergraph::RenderGraph graph(device);
        FluidInputs inputs{};
        const std::array<float, 16> identity = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        std::memcpy(&inputs.view_matrix, identity.data(), sizeof(identity));
        std::memcpy(&inputs.proj_matrix, identity.data(), sizeof(identity));
        inputs.scene_color = graph.ImportResource("FluidSmokeEmptyColor", color, ResourceState::ShaderResource);
        inputs.gbuffer_depth = graph.ImportResource("FluidSmokeEmptyDepth", depth, ResourceState::ShaderResource);
        inputs.width = kWidth; inputs.height = kHeight;
        require(!pass.AddPass(graph, inputs).valid, "empty smoke has no composite pass");
    }

    device.WaitIdle();
    pass.Shutdown();
    device.DestroyTexture(color);
    device.DestroyTexture(depth);
    std::printf("[FluidSmokeOpticsGPU] PASS analytic/empty/occluded/inside\n");
    return true;
}
} // namespace

int main() { return RunFluidDevices(run_smoke_optics); }

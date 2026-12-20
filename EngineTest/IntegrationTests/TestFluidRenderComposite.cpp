// Headless GPU fixture for the production particle composite. It exercises the
// same FluidRenderPass used by StandardRenderPipeline and reads the output back.
#include "Graphics/Fluid/FluidRenderPass.h"
#include "Graphics/Fluid/OceanMesh.h"
#include "Graphics/RenderPipeline/Modules/ForwardSceneRenderer.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Engine/Fluid/LiquidSolver.h"
#include "FluidTestDevices.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace prism;
using namespace prism::graphics;
using namespace prism::graphics::fluid;
using namespace prism::graphics::rhi;

namespace {
constexpr u32 kWidth = 64;
constexpr u32 kHeight = 64;

void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "[FluidCompositeGPU] FAIL: %s\n", what); std::exit(1); }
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
                            const char* name, u32 width = kWidth, u32 height = kHeight) {
    TextureDesc desc{};
    desc.size = {width, height, 1};
    desc.format = format;
    desc.type = TextureType::Texture2D;
    desc.usage = usage;
    desc.memoryUsage = GPUMemoryUsage::Static;
    desc.name = name;
    return device.CreateTexture(desc);
}

void upload_texture(RHIDeviceBase& device, ResourceHandle texture, const void* data,
                    u64 bytes, u32 rowLength, DataFormat format,
                    ResourceState finalState = ResourceState::ShaderResource,
                    u32 width = kWidth, u32 height = kHeight) {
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
    region.bufferImageHeight = height;
    region.imageExtent = {width, height, 1};
    cmd->CopyBufferToTexture(staging, texture, &region, 1);
    ResourceBarrier toSample{};
    toSample.resource = texture;
    toSample.beforeState = ResourceState::CopyDest;
    toSample.afterState = finalState;
    toSample.subresource = 0xffffffffu;
    cmd->InsertBarrier(&toSample, 1);
    require(cmd->End() && cmd->Submit() && cmd->WaitForCompletion(), "upload completion");
    device.DestroyCommandBuffer(handle);
    device.DestroyBuffer(staging);
    (void)format;
}

// Dawn/WebGPU does not permit buffer copies into a depth aspect. Build the
// same rectangular foreground occluder with a tiny depth-only triangle-list
// pass there; other backends keep using the identical authored D32 image.
void clear_and_draw_depth_occluder(RHIDeviceBase& device, ResourceHandle depth,
                                   u32 width, u32 height, ResourceState finalState) {
    static constexpr char kDepthQuadWGSL[] = R"WGSL(
struct VertexOut { @builtin(position) position: vec4<f32> };
@vertex fn main(@builtin(vertex_index) vertex_index: u32) -> VertexOut {
  let x0 = -0.13125;
  let x1 =  0.13125;
  let y0 =  0.26666668;
  let y1 = -0.23333333;
  var positions = array<vec2<f32>, 6>(
    vec2<f32>(x0, y0), vec2<f32>(x1, y0), vec2<f32>(x0, y1),
    vec2<f32>(x0, y1), vec2<f32>(x1, y0), vec2<f32>(x1, y1));
  var out: VertexOut;
  out.position = vec4<f32>(positions[vertex_index], 0.1, 1.0);
  return out;
}
)WGSL";
    const ShaderHandle shader = device.CreateShader(kDepthQuadWGSL, sizeof(kDepthQuadWGSL) - 1,
        ShaderStage::Vertex, "main");
    require(shader != handles::INVALID_SHADER, "Dawn depth occluder shader");
    GraphicsPipelineDesc pipelineDesc{};
    pipelineDesc.vertexShader = shader;
    pipelineDesc.depthStencilFormat = DataFormat::D32_Float;
    pipelineDesc.enableDepthTest = true;
    pipelineDesc.enableDepthWrite = true;
    pipelineDesc.depthFunc = ComparisonFunc::Less;
    pipelineDesc.cullMode = CullMode::None;
    const PipelineHandle pipeline = device.CreateGraphicsPipeline(pipelineDesc);
    require(pipeline != handles::INVALID_PIPELINE, "Dawn depth occluder pipeline");

    const CommandBufferHandle handle = device.CreateCommandBuffer(CommandQueueType::Graphics);
    auto* command = GetCommandBuffer(handle);
    require(command && command->Begin(), "Dawn depth occluder command begin");
    ResourceBarrier toDepth{};
    toDepth.resource = depth;
    toDepth.beforeState = ResourceState::Unknown;
    toDepth.afterState = ResourceState::DepthStencil;
    toDepth.subresource = 0xffffffffu;
    command->InsertBarrier(&toDepth, 1);
    RenderPassDesc pass{};
    pass.depthAttachment.texture = depth;
    pass.depthAttachment.loadOp = LoadAction::Clear;
    pass.depthAttachment.storeOp = StoreAction::Store;
    pass.depthAttachment.clearValue.depth = 1.0f;
    command->BeginRenderPass(pass);
    command->SetViewport({{0, 0}, {static_cast<float>(width), static_cast<float>(height)}, 0, 1});
    command->SetScissor({{0, 0}, {width, height}});
    command->BindGraphicsPipeline(pipeline);
    command->Draw(6, 0);
    command->EndRenderPass();
    if (finalState != ResourceState::DepthStencil) {
        ResourceBarrier toSample{};
        toSample.resource = depth;
        toSample.beforeState = ResourceState::DepthStencil;
        toSample.afterState = finalState;
        toSample.subresource = 0xffffffffu;
        command->InsertBarrier(&toSample, 1);
    }
    require(command->End() && command->Submit() && command->WaitForCompletion(),
            "Dawn depth occluder completion");
    device.DestroyCommandBuffer(handle);
    device.DestroyPipeline(pipeline);
    device.DestroyShader(shader);
}

struct SmokeMotionCapture {
    float shiftMeters{};
    bool carryMaterial{true};
    std::vector<float> red;
};

bool composite_frame(RHIDeviceBase& active, bool foreground, bool volumeMode = false, bool hot = false,
                     SmokeMotionCapture* motion = nullptr, float emptyCellKelvin = 293.15f) {
    auto* device = &active;
    std::printf("[FluidCompositeGPU] device=%s\n", device->GetDeviceInfo().deviceName);

    const auto sceneColor = make_texture(*device, DataFormat::RGBA32_Float,
        TextureUsage::ShaderResource | TextureUsage::CopyDest, "FluidFixtureSceneColor");
    const auto sceneDepth = make_texture(*device, DataFormat::D32_Float,
        TextureUsage::ShaderResource | TextureUsage::DepthStencil, "FluidFixtureSceneDepth");
    require(sceneColor != handles::INVALID_RESOURCE && sceneDepth != handles::INVALID_RESOURCE,
            "input texture allocation");
    std::vector<float> color(kWidth * kHeight * 4, 0.2f);
    color[3] = 1.0f;
    for (size_t i = 3; i < color.size(); i += 4) color[i] = 1.0f;
    upload_texture(*device, sceneColor, color.data(), u64(color.size()) * sizeof(float),
                   kWidth, DataFormat::RGBA32_Float);
    const auto clearHandle = device->CreateCommandBuffer(CommandQueueType::Graphics);
    auto* clear = GetCommandBuffer(clearHandle);
    require(clear && clear->Begin(), "depth clear command");
    ResourceBarrier depthBarrier{};
    depthBarrier.resource = sceneDepth;
    depthBarrier.beforeState = ResourceState::Unknown;
    depthBarrier.afterState = ResourceState::DepthStencil;
    depthBarrier.subresource = 0xffffffffu;
    clear->InsertBarrier(&depthBarrier, 1);
    RenderPassDesc clearPass{};
    clearPass.depthAttachment.texture = sceneDepth;
    clearPass.depthAttachment.loadOp = LoadAction::Clear;
    clearPass.depthAttachment.storeOp = StoreAction::Store;
    clearPass.depthAttachment.clearValue.depth = foreground ? 0.1f : 1.0f;
    clear->BeginRenderPass(clearPass);
    clear->EndRenderPass();
    depthBarrier.beforeState = ResourceState::DepthStencil;
    depthBarrier.afterState = ResourceState::ShaderResource;
    clear->InsertBarrier(&depthBarrier, 1);
    require(clear->End() && clear->Submit() && clear->WaitForCompletion(), "depth clear");
    device->DestroyCommandBuffer(clearHandle);

    FluidRenderPass pass;
    FluidConfig config{};
    config.maximum_particle_count = 128;
    require(pass.Initialize(device, kWidth, kHeight, config), "pass initialize");
    if (volumeMode) {
        constexpr u32 side = 12;
        std::vector<FluidVolumeCell> cells(size_t(side) * side * side);
        for (u32 z = 0; z < side; ++z)
            for (u32 y = 0; y < side; ++y)
                for (u32 x = 0; x < side; ++x) {
                    const float dx = (float(x) + 0.5f) / side * 2.0f - 1.0f;
                    const float dy = (float(y) + 0.5f) / side * 2.0f - 1.0f;
                    const float dz = (float(z) + 0.5f) / side * 2.0f - 1.0f;
                    const float radial = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const float density = std::max(0.0f, 1.0f - radial) * 2.5f;
                    cells[(size_t(z) * side + y) * side + x] = {
                        density, density == 0.0f ? emptyCellKelvin : (hot ? 1900.0f : 293.15f)};
                }
        FluidVolumeGrid grid;
        grid.dimensions = {side, side, side};
        grid.originMeters = {-0.7f, -0.7f, 0.2f};
        grid.extentMeters = {1.4f, 1.4f, 0.7f};
        grid.cells = cells;
        grid.extinctionSquareMetersPerKg = 1.0f;
        grid.heatEmissionScale = 4.0f;
        std::vector<std::array<float, 3>> offsets;
        if (motion) {
            grid.originMeters.x += motion->shiftMeters;
            offsets.assign(cells.size(), {motion->carryMaterial ? -motion->shiftMeters : 0.0f, 0.0f, 0.0f});
            grid.materialOffsetMeters = offsets;
        }
        require(pass.SetVolumeGrid(grid, 0), "volume grid upload");
    } else {
        require(pass.SetParticles({FluidParticle{{0.0f, 0.0f, 0.6f}, 0.4f}}), "non-empty particle upload");
    }
    const std::array<float, 16> identity = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    FluidInputs inputs{};
    std::memcpy(&inputs.view_matrix, identity.data(), sizeof(identity));
    std::memcpy(&inputs.proj_matrix, identity.data(), sizeof(identity));
    inputs.camera_position = {0.0f, 0.0f, 0.0f};
    inputs.width = kWidth;
    inputs.height = kHeight;

    rendergraph::RenderGraph graph(*device);
    inputs.scene_color = graph.ImportResource("FluidFixtureColor", sceneColor, ResourceState::ShaderResource);
    inputs.gbuffer_depth = graph.ImportResource("FluidFixtureDepth", sceneDepth, ResourceState::ShaderResource);
    inputs.frame_index = 0;
    const FluidOutput output = pass.AddPass(graph, inputs);
    require(output.valid, "non-empty frame was recorded");
    graph.MarkAsOutput(output.fluid_color);
    graph.Compile();
    const CommandBufferHandle commandHandle = device->CreateCommandBuffer(CommandQueueType::Graphics);
    auto* command = GetCommandBuffer(commandHandle);
    require(command && command->Begin(), "render command begin");
    graph.Execute(command);
    require(command->End() && command->Submit() && command->WaitForCompletion(), "render completion");

    const ResourceHandle outputTexture = graph.GetResource(output.fluid_color)->GetPhysicalHandle();
    ResourceBarrier toCopy{};
    toCopy.resource = outputTexture;
    toCopy.beforeState = ResourceState::UnorderedAccess;
    toCopy.afterState = ResourceState::CopySource;
    toCopy.subresource = 0xffffffffu;
    const CommandBufferHandle readbackCommandHandle = device->CreateCommandBuffer(CommandQueueType::Graphics);
    auto* readbackCommand = GetCommandBuffer(readbackCommandHandle);
    require(readbackCommand && readbackCommand->Begin(), "readback command begin");
    readbackCommand->InsertBarrier(&toCopy, 1);
    BufferDesc readbackDesc{};
    readbackDesc.size = u64(kWidth) * kHeight * 8;
    readbackDesc.type = BufferType::Unknown;
    readbackDesc.usage = GPUMemoryUsage::Readback;
    readbackDesc.memoryUsage = GPUMemoryUsage::Readback;
    const ResourceHandle readback = device->CreateBuffer(readbackDesc);
    require(readback != handles::INVALID_RESOURCE, "readback allocation");
    BufferTextureCopyRegion region{};
    region.bufferRowLength = kWidth;
    region.bufferImageHeight = kHeight;
    region.imageExtent = {kWidth, kHeight, 1};
    readbackCommand->CopyTextureToBuffer(outputTexture, readback, &region, 1);
    require(readbackCommand->End() && readbackCommand->Submit() && readbackCommand->WaitForCompletion(),
            "readback completion");
    const auto* pixels = static_cast<const u16*>(device->MapBuffer(readback));
    require(pixels != nullptr, "readback map");
    const float visible = half_to_float(pixels[(32 * kWidth + 44) * 4]);
    const float visibleBlue = half_to_float(pixels[(32 * kWidth + 44) * 4 + 2]);
    if (motion) {
        motion->red.resize(kWidth * kHeight);
        for (size_t i = 0; i < motion->red.size(); ++i)
            motion->red[i] = half_to_float(pixels[i * 4]);
    }
    const float original = color[(32 * kWidth + 20) * 4];
    device->UnmapBuffer(readback);
    if (foreground) require(std::abs(visible - original) < 0.002f, "foreground depth occludes fluid composite");
    else require(std::abs(visible - original) > 0.01f, "visible fluid changes final presentation pixel");
    if (volumeMode && !foreground && hot)
        require(visible > visibleBlue + 0.01f,
                "hot volume emits warm red light over cold smoke");

    if (!volumeMode) {
        require(pass.SetParticles({}), "empty particle update");
        rendergraph::RenderGraph emptyGraph(*device);
        inputs.scene_color = emptyGraph.ImportResource("FluidFixtureEmptyColor", sceneColor, ResourceState::ShaderResource);
        inputs.gbuffer_depth = emptyGraph.ImportResource("FluidFixtureEmptyDepth", sceneDepth, ResourceState::ShaderResource);
        require(!pass.AddPass(emptyGraph, inputs).valid, "empty frame safely falls back without dispatch");
    }

    device->DestroyBuffer(readback);
    device->DestroyCommandBuffer(commandHandle);
    device->DestroyCommandBuffer(readbackCommandHandle);
    device->WaitIdle();
    pass.Shutdown();
    device->DestroyTexture(sceneColor);
    device->DestroyTexture(sceneDepth);
    std::printf("[FluidCompositeGPU] PASS %s %s occlusion/presentation readback\n",
        volumeMode ? "volume" : "particle", hot ? "hot" : "cold");
    return true;
}

bool transported_smoke_detail(RHIDeviceBase& device) {
    // Under identity projection, this translation is exactly four pixels. After
    // registering both views, a shader sampling carried coordinates must recover the folds.
    constexpr int shift = 4;
    constexpr float shiftMeters = 2.0f * shift / kWidth;
    SmokeMotionCapture reference{}, carried{shiftMeters, true, {}}, worldFixed{shiftMeters, false, {}};
    composite_frame(device, false, true, false, &reference);
    composite_frame(device, false, true, false, &carried);
    composite_frame(device, false, true, false, &worldFixed);
    double carriedError = 0.0, worldFixedError = 0.0;
    for (u32 y = 16; y < 48; ++y) {
        for (u32 x = 16; x < 48; ++x) {
            const u32 i = y * kWidth + x;
            carriedError += std::abs(reference.red[i] - carried.red[i + shift]);
            worldFixedError += std::abs(reference.red[i] - worldFixed.red[i + shift]);
        }
    }
    std::printf("[FluidCompositeGPU] registered smoke MAE carried=%.6f worldFixed=%.6f\n",
                carriedError / 1024.0, worldFixedError / 1024.0);
    require(worldFixedError / 1024.0 > 0.001 && carriedError < 0.15 * worldFixedError,
            "translated smoke carries its detail and shading across the image");
    return true;
}

bool ignition_edge(RHIDeviceBase& device) {
    SmokeMotionCapture coolAir{}, hotAir{};
    composite_frame(device, false, true, true, &coolAir, 293.15f);
    composite_frame(device, false, true, true, &hotAir, 1900.0f);
    require(coolAir.red == hotAir.red,
            "temperature in zero-density neighbours cannot produce a grey fringe around the flame");
    return true;
}

constexpr u32 kWaterWidth = 640;
constexpr u32 kWaterHeight = 360;
constexpr u32 kOcclusionLeft = 278;
constexpr u32 kOcclusionTop = 132;
constexpr u32 kOcclusionRight = 362;
constexpr u32 kOcclusionBottom = 222;
constexpr float kWaterMaskThreshold = 0.02f;

u16 float_to_half(float value) {
    u32 bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const u32 sign = (bits >> 16) & 0x8000u;
    const int exponent = int((bits >> 23) & 0xffu) - 127 + 15;
    const u32 mantissa = bits & 0x7fffffu;
    if (exponent <= 0) {
        if (exponent < -10) return static_cast<u16>(sign);
        const u32 sub = (mantissa | 0x800000u) >> (1 - exponent);
        return static_cast<u16>(sign | ((sub + 0x1000u) >> 13));
    }
    if (exponent >= 31) return static_cast<u16>(sign | 0x7c00u | (mantissa ? 0x0200u : 0u));
    return static_cast<u16>(sign | (u32(exponent) << 10) | ((mantissa + 0x1000u) >> 13));
}

const char* platform_tag(RHIPlatform platform) {
    switch (platform) {
    case RHIPlatform::Metal: return "metal";
    case RHIPlatform::Vulkan: return "vulkan";
    case RHIPlatform::D3D12: return "d3d12";
    case RHIPlatform::Dawn: return "dawn";
    default: return "unknown";
    }
}

void save_half_image(const std::filesystem::path& path, const std::vector<u16>& pixels) {
    std::ofstream out(path, std::ios::binary);
    require(bool(out), "capture output open");
    out.write(reinterpret_cast<const char*>(pixels.data()),
              static_cast<std::streamsize>(pixels.size() * sizeof(u16)));
    require(bool(out), "capture output write");
}

bool render_ocean_camera(RHIDeviceBase& device, graphics::fluid::OceanMesh& ocean,
                         ForwardSceneRenderer& forward, u32 cameraIndex,
                         const rhi::math::v3& eye, const rhi::math::v3& target,
                         const std::filesystem::path& captureDirectory) {
    const size_t pixelCount = size_t(kWaterWidth) * kWaterHeight;
    std::vector<u16> scene(pixelCount * 4);
    std::vector<float> depth(pixelCount, 1.0f);
    for (u32 y = 0; y < kWaterHeight; ++y) {
        for (u32 x = 0; x < kWaterWidth; ++x) {
            const bool occluder = x >= kOcclusionLeft && x < kOcclusionRight &&
                                  y >= kOcclusionTop && y < kOcclusionBottom;
            const size_t i = (size_t(y) * kWaterWidth + x) * 4;
            scene[i + 0] = float_to_half(occluder ? 0.72f : 0.018f);
            scene[i + 1] = float_to_half(occluder ? 0.16f : 0.052f);
            scene[i + 2] = float_to_half(occluder ? 0.035f : 0.11f);
            scene[i + 3] = float_to_half(1.0f);
            if (occluder) depth[size_t(y) * kWaterWidth + x] = 0.1f;
        }
    }

    const auto colorTarget = make_texture(device, DataFormat::RGBA16_Float,
        TextureUsage::RenderTarget | TextureUsage::CopyDest | TextureUsage::CopySource,
        "OceanWaterFixtureColor", kWaterWidth, kWaterHeight);
    const TextureUsage oceanDepthUsage = device.GetPlatform() == RHIPlatform::Dawn
        ? TextureUsage::DepthStencil
        : TextureUsage::DepthStencil | TextureUsage::CopyDest;
    const auto depthTarget = make_texture(device, DataFormat::D32_Float,
        oceanDepthUsage,
        "OceanWaterFixtureDepth", kWaterWidth, kWaterHeight);
    require(colorTarget != handles::INVALID_RESOURCE && depthTarget != handles::INVALID_RESOURCE,
            "ocean input allocation");
    upload_texture(device, colorTarget, scene.data(), u64(scene.size()) * sizeof(u16),
                   kWaterWidth, DataFormat::RGBA16_Float, ResourceState::RenderTarget,
                   kWaterWidth, kWaterHeight);
    if (device.GetPlatform() == RHIPlatform::Dawn)
        clear_and_draw_depth_occluder(device, depthTarget, kWaterWidth, kWaterHeight,
                                      ResourceState::DepthStencil);
    else
        upload_texture(device, depthTarget, depth.data(), u64(depth.size()) * sizeof(float),
                       kWaterWidth, DataFormat::D32_Float, ResourceState::DepthStencil,
                       kWaterWidth, kWaterHeight);

    const rhi::math::m4x4 view = rhi::math::CreateLookAtMatrix(eye, target, rhi::math::v3{0, 1, 0});
    const rhi::math::m4x4 proj = rhi::math::CreatePerspectiveMatrix(
        48.0f * rhi::math::constants::DEG_TO_RAD,
        float(kWaterWidth) / float(kWaterHeight), 0.1f, 100.0f);
    auto commandHandle = device.CreateCommandBuffer(CommandQueueType::Graphics);
    auto* command = GetCommandBuffer(commandHandle);
    require(command && command->Begin(), "ocean render begin");
    const double seconds = 0.75; // fixed authored time shared by all devices
    require(ocean.PublishFrame(&device, nullptr, command, cameraIndex, seconds),
            "ocean mesh frame publication");
    forward.RenderOceanToTarget(command, colorTarget, depthTarget, cameraIndex,
        view, proj, eye, seconds, kWaterWidth, kWaterHeight);
    require(command->End() && command->Submit() && command->WaitForCompletion(),
            "ocean render completion");

    BufferDesc readbackDesc{};
    readbackDesc.size = u64(pixelCount) * 4 * sizeof(u16);
    readbackDesc.type = BufferType::Unknown;
    readbackDesc.usage = GPUMemoryUsage::Readback;
    readbackDesc.memoryUsage = GPUMemoryUsage::Readback;
    const ResourceHandle readback = device.CreateBuffer(readbackDesc);
    require(readback != handles::INVALID_RESOURCE, "ocean readback allocation");
    auto readbackHandle = device.CreateCommandBuffer(CommandQueueType::Graphics);
    auto* readbackCommand = GetCommandBuffer(readbackHandle);
    require(readbackCommand && readbackCommand->Begin(), "ocean readback begin");
    ResourceBarrier toCopy{};
    toCopy.resource = colorTarget;
    toCopy.beforeState = ResourceState::RenderTarget;
    toCopy.afterState = ResourceState::CopySource;
    toCopy.subresource = 0xffffffffu;
    readbackCommand->InsertBarrier(&toCopy, 1);
    BufferTextureCopyRegion region{};
    region.bufferRowLength = kWaterWidth;
    region.bufferImageHeight = kWaterHeight;
    region.imageExtent = {kWaterWidth, kWaterHeight, 1};
    readbackCommand->CopyTextureToBuffer(colorTarget, readback, &region, 1);
    require(readbackCommand->End() && readbackCommand->Submit() &&
            readbackCommand->WaitForCompletion(), "ocean readback completion");
    const auto* mapped = static_cast<const u16*>(device.MapBuffer(readback));
    require(mapped != nullptr, "ocean readback map");
    std::vector<u16> result(mapped, mapped + pixelCount * 4);
    device.UnmapBuffer(readback);

    size_t visiblePixels = 0;
    size_t occludedFalsePixels = 0;
    for (u32 y = 0; y < kWaterHeight; ++y) {
        for (u32 x = 0; x < kWaterWidth; ++x) {
            const size_t i = (size_t(y) * kWaterWidth + x) * 4;
            float maxDelta = 0.0f;
            for (u32 c = 0; c < 3; ++c)
                maxDelta = std::max(maxDelta, std::abs(half_to_float(result[i+c]) - half_to_float(scene[i+c])));
            if (x >= kOcclusionLeft && x < kOcclusionRight &&
                y >= kOcclusionTop && y < kOcclusionBottom) {
                if (maxDelta > kWaterMaskThreshold) ++occludedFalsePixels;
            } else if (maxDelta > kWaterMaskThreshold) {
                ++visiblePixels;
            }
        }
    }
    require(visiblePixels >= 1000, "ocean coverage has meaningful surface area");
    require(occludedFalsePixels <= 1, "fully occluded water region has at most one false pixel");

    if (!captureDirectory.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(captureDirectory, ec);
        require(!ec, "capture directory creation");
        const std::string prefix = "ocean_" + std::string(platform_tag(device.GetPlatform())) +
                                   "_camera" + std::to_string(cameraIndex);
        save_half_image(captureDirectory / (prefix + "_scene.rgba16f"), scene);
        save_half_image(captureDirectory / (prefix + "_water.rgba16f"), result);
    }
    std::printf("[FluidCompositeGPU] ocean platform=%s camera=%u visible=%zu occludedFalse=%zu\n",
        platform_tag(device.GetPlatform()), cameraIndex, visiblePixels, occludedFalsePixels);

    device.DestroyBuffer(readback);
    device.DestroyCommandBuffer(commandHandle);
    device.DestroyCommandBuffer(readbackHandle);
    device.DestroyTexture(colorTarget);
    device.DestroyTexture(depthTarget);
    return true;
}

bool ocean_composite(RHIDeviceBase& device) {
    ForwardSceneRenderer forward;
    require(forward.Initialize(&device, kWaterWidth, kWaterHeight, DataFormat::RGBA16_Float),
            "forward renderer initialize");
    forward.SetSkyboxEnabled(false);
    forward.SetLightColor({1.0f, 1.0f, 1.0f, 1.0f});
    forward.SetAmbientLight({0.35f, 0.42f, 0.50f}, 0.8f);

    graphics::fluid::OceanGridDesc desc;
    desc.minX = -7.0f; desc.maxX = 7.0f;
    desc.minZ = -7.0f; desc.maxZ = 7.0f;
    desc.depthMeters = 4.0f;
    desc.baseY = 0.5f;
    desc.resolution = 64;
    desc.waves = {{4.0f, 0.28f, 1.0f, 0.35f, 0.4f, 0.2f},
                  {2.4f, 0.10f, -0.2f, 1.0f, 0.25f, 1.1f}};
    graphics::fluid::OceanMesh ocean;
    require(ocean.Initialize(&device, nullptr, desc), "ocean mesh initialize");
    forward.SetOceanMesh(&ocean);

    std::filesystem::path captureDirectory;
    if (const char* path = std::getenv("PRIMAL_FLUID_WATER_CAPTURE_DIR"); path && *path)
        captureDirectory = std::filesystem::u8path(path);
    const rhi::math::v3 target{0.0f, 0.5f, 0.0f};
    require(render_ocean_camera(device, ocean, forward, 0,
            rhi::math::v3{0.0f, 3.4f, 6.0f}, target, captureDirectory), "ocean camera 0");
    require(render_ocean_camera(device, ocean, forward, 1,
            rhi::math::v3{0.08f, 3.4f, 6.0f}, rhi::math::v3{0.08f, 0.5f, 0.0f}, captureDirectory), "ocean camera 1");
    device.WaitIdle();
    forward.SetOceanMesh(nullptr);
    ocean.Shutdown(&device, nullptr);
    forward.Shutdown();
    return true;
}

bool render_pbf_camera(RHIDeviceBase& device, const std::vector<prism::fluid::Particle>& source,
                       u32 cameraIndex, const rhi::math::v3& eye,
                       const rhi::math::v3& target,
                       const std::filesystem::path& captureDirectory) {
    std::vector<u16> scene(size_t(kWaterWidth) * kWaterHeight * 4);
    std::vector<float> depth(size_t(kWaterWidth) * kWaterHeight, 1.0f);
    for (u32 y = 0; y < kWaterHeight; ++y) {
        for (u32 x = 0; x < kWaterWidth; ++x) {
            const bool occluder = x >= kOcclusionLeft && x < kOcclusionRight &&
                                  y >= kOcclusionTop && y < kOcclusionBottom;
            const size_t i = (size_t(y) * kWaterWidth + x) * 4;
            scene[i + 0] = float_to_half(occluder ? 0.72f : 0.018f);
            scene[i + 1] = float_to_half(occluder ? 0.16f : 0.052f);
            scene[i + 2] = float_to_half(occluder ? 0.035f : 0.11f);
            scene[i + 3] = float_to_half(1.0f);
            if (occluder) depth[size_t(y) * kWaterWidth + x] = 0.1f;
        }
    }
    const auto sceneColor = make_texture(device, DataFormat::RGBA16_Float,
        TextureUsage::ShaderResource | TextureUsage::CopyDest,
        "PbfWaterFixtureScene", kWaterWidth, kWaterHeight);
    const TextureUsage pbfDepthUsage = device.GetPlatform() == RHIPlatform::Dawn
        ? TextureUsage::ShaderResource | TextureUsage::DepthStencil
        : TextureUsage::ShaderResource | TextureUsage::DepthStencil | TextureUsage::CopyDest;
    const auto sceneDepth = make_texture(device, DataFormat::D32_Float,
        pbfDepthUsage,
        "PbfWaterFixtureDepth", kWaterWidth, kWaterHeight);
    require(sceneColor != handles::INVALID_RESOURCE && sceneDepth != handles::INVALID_RESOURCE,
            "pbf input allocation");
    upload_texture(device, sceneColor, scene.data(), u64(scene.size()) * sizeof(u16),
        kWaterWidth, DataFormat::RGBA16_Float, ResourceState::ShaderResource,
        kWaterWidth, kWaterHeight);
    if (device.GetPlatform() == RHIPlatform::Dawn)
        clear_and_draw_depth_occluder(device, sceneDepth, kWaterWidth, kWaterHeight,
                                      ResourceState::ShaderResource);
    else
        upload_texture(device, sceneDepth, depth.data(), u64(depth.size()) * sizeof(float),
            kWaterWidth, DataFormat::D32_Float, ResourceState::ShaderResource,
            kWaterWidth, kWaterHeight);

    FluidRenderPass pass;
    FluidConfig renderConfig{};
    renderConfig.maximum_particle_count = 4096;
    require(pass.Initialize(&device, kWaterWidth, kWaterHeight, renderConfig),
            "pbf surface pass initialize");
    std::vector<FluidParticle> particles;
    particles.reserve(source.size());
    for (const auto& p : source)
        particles.push_back({{p.position[0], p.position[1], p.position[2]}, 0.08f});
    require(pass.SetParticles(particles), "deterministic pbf particle sequence upload");

    const rhi::math::m4x4 view = rhi::math::CreateLookAtMatrix(eye, target, rhi::math::v3{0, 1, 0});
    const rhi::math::m4x4 proj = rhi::math::CreatePerspectiveMatrix(
        48.0f * rhi::math::constants::DEG_TO_RAD,
        float(kWaterWidth) / float(kWaterHeight), 0.1f, 100.0f);
    FluidInputs inputs{};
    std::memcpy(&inputs.view_matrix, &view, sizeof(view));
    std::memcpy(&inputs.proj_matrix, &proj, sizeof(proj));
    inputs.camera_position = eye;
    inputs.width = kWaterWidth;
    inputs.height = kWaterHeight;
    rendergraph::RenderGraph graph(device);
    inputs.scene_color = graph.ImportResource("PbfWaterSceneColor", sceneColor, ResourceState::ShaderResource);
    inputs.gbuffer_depth = graph.ImportResource("PbfWaterSceneDepth", sceneDepth, ResourceState::ShaderResource);
    const FluidOutput output = pass.AddPass(graph, inputs);
    require(output.valid, "pbf surface composite recorded");
    graph.MarkAsOutput(output.fluid_color);
    graph.Compile();
    const auto commandHandle = device.CreateCommandBuffer(CommandQueueType::Graphics);
    auto* command = GetCommandBuffer(commandHandle);
    require(command && command->Begin(), "pbf render begin");
    graph.Execute(command);
    require(command->End() && command->Submit() && command->WaitForCompletion(),
            "pbf render completion");

    const auto outputTexture = graph.GetResource(output.fluid_color)->GetPhysicalHandle();
    BufferDesc readbackDesc{};
    readbackDesc.size = u64(kWaterWidth) * kWaterHeight * 4 * sizeof(u16);
    readbackDesc.type = BufferType::Unknown;
    readbackDesc.usage = GPUMemoryUsage::Readback;
    readbackDesc.memoryUsage = GPUMemoryUsage::Readback;
    const auto readback = device.CreateBuffer(readbackDesc);
    require(readback != handles::INVALID_RESOURCE, "pbf readback allocation");
    const auto readbackHandle = device.CreateCommandBuffer(CommandQueueType::Graphics);
    auto* readbackCommand = GetCommandBuffer(readbackHandle);
    require(readbackCommand && readbackCommand->Begin(), "pbf readback begin");
    ResourceBarrier toCopy{};
    toCopy.resource = outputTexture;
    toCopy.beforeState = ResourceState::UnorderedAccess;
    toCopy.afterState = ResourceState::CopySource;
    toCopy.subresource = 0xffffffffu;
    readbackCommand->InsertBarrier(&toCopy, 1);
    BufferTextureCopyRegion region{};
    region.bufferRowLength = kWaterWidth;
    region.bufferImageHeight = kWaterHeight;
    region.imageExtent = {kWaterWidth, kWaterHeight, 1};
    readbackCommand->CopyTextureToBuffer(outputTexture, readback, &region, 1);
    require(readbackCommand->End() && readbackCommand->Submit() &&
            readbackCommand->WaitForCompletion(), "pbf readback completion");
    const auto* mapped = static_cast<const u16*>(device.MapBuffer(readback));
    require(mapped != nullptr, "pbf readback map");
    const size_t pixelCount = size_t(kWaterWidth) * kWaterHeight;
    std::vector<u16> result(mapped, mapped + pixelCount * 4);
    device.UnmapBuffer(readback);

    size_t visiblePixels = 0;
    size_t occludedFalsePixels = 0;
    for (u32 y = 0; y < kWaterHeight; ++y) {
        for (u32 x = 0; x < kWaterWidth; ++x) {
            const size_t i = (size_t(y) * kWaterWidth + x) * 4;
            float maxDelta = 0.0f;
            for (u32 c = 0; c < 3; ++c)
                maxDelta = std::max(maxDelta, std::abs(half_to_float(result[i+c]) - half_to_float(scene[i+c])));
            if (x >= kOcclusionLeft && x < kOcclusionRight &&
                y >= kOcclusionTop && y < kOcclusionBottom) {
                if (maxDelta > kWaterMaskThreshold) ++occludedFalsePixels;
            } else if (maxDelta > kWaterMaskThreshold) {
                ++visiblePixels;
            }
        }
    }
    if (!captureDirectory.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(captureDirectory, ec);
        require(!ec, "pbf capture directory creation");
        const std::string prefix = "pbf_" + std::string(platform_tag(device.GetPlatform())) +
                                   "_camera" + std::to_string(cameraIndex);
        save_half_image(captureDirectory / (prefix + "_scene.rgba16f"), scene);
        save_half_image(captureDirectory / (prefix + "_water.rgba16f"), result);
    }
    std::printf("[FluidCompositeGPU] pbf platform=%s camera=%u particles=%zu visible=%zu occludedFalse=%zu\n",
        platform_tag(device.GetPlatform()), cameraIndex, particles.size(), visiblePixels, occludedFalsePixels);
    require(visiblePixels >= 1000, "pbf water coverage has meaningful surface area");
    require(occludedFalsePixels <= 1, "pbf fully occluded water region has at most one false pixel");

    device.DestroyBuffer(readback);
    device.DestroyCommandBuffer(commandHandle);
    device.DestroyCommandBuffer(readbackHandle);
    device.DestroyTexture(sceneColor);
    device.DestroyTexture(sceneDepth);
    device.WaitIdle();
    pass.Shutdown();
    return true;
}

bool pbf_composite(RHIDeviceBase& device) {
    prism::fluid::LiquidSolver solver;
    prism::fluid::LiquidConfig config;
    config.bounds = {{-1.0f, 0.0f, -1.0f}, {1.5f, 1.5f, 1.0f}};
    config.smoothingRadiusMeters = 0.16f;
    config.particleRadiusMeters = 0.04f;
    config.maximumStepSeconds = 1.0f / 120.0f;
    config.solverIterations = 4;
    require(solver.Configure(config), "pbf reference solver configure");
    std::vector<prism::fluid::Particle> initial;
    constexpr float spacing = 0.08f;
    constexpr float mass = 1000.0f * spacing * spacing * spacing;
    for (int y = 0; y < 6; ++y)
        for (int z = 0; z < 14; ++z)
            for (int x = 0; x < 14; ++x)
                initial.push_back({{0.28f + x * spacing, 0.20f + y * spacing,
                                   -0.52f + z * spacing}, {0,0,0}, mass});
    require(solver.AddParticles(initial), "deterministic pbf block seed");
    require(solver.Step(1.0f / 120.0f), "deterministic pbf frame step");

    std::filesystem::path captureDirectory;
    if (const char* path = std::getenv("PRIMAL_FLUID_WATER_CAPTURE_DIR"); path && *path)
        captureDirectory = std::filesystem::u8path(path);
    const rhi::math::v3 target{0.0f, 0.5f, 0.0f};
    require(render_pbf_camera(device, solver.particles(), 0,
            rhi::math::v3{0.0f, 3.4f, 6.0f}, target, captureDirectory), "pbf camera 0");
    require(render_pbf_camera(device, solver.particles(), 1,
            rhi::math::v3{0.08f, 3.4f, 6.0f}, rhi::math::v3{0.08f, 0.5f, 0.0f}, captureDirectory), "pbf camera 1");
    return true;
}
} // namespace

int main() { return RunFluidDevices([](RHIDeviceBase& device) {
    return composite_frame(device, false) && composite_frame(device, true) &&
           composite_frame(device, false, true, false) && composite_frame(device, true, true, false) &&
           composite_frame(device, false, true, true) && ignition_edge(device) && transported_smoke_detail(device) &&
           ocean_composite(device) && pbf_composite(device);
}); }

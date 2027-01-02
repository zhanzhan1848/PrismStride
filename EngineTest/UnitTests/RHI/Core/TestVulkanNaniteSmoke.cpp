/**
 * @file TestVulkanNaniteSmoke.cpp
 * @brief Tier 4.4.6 — Nanite runtime smoke tests on Vulkan.
 * @details Validates that the 3 Nanite systems shipped in T4.4.0-T4.4.5
 *          (HZBSystem, GlobalSDF, GPUCullingPipeline) actually initialize +
 *          execute on a Vulkan device without validation errors.
 *
 *          This is a SMOKE test, not parity. Bar per system:
 *            - Initialize() returns true
 *            - Execute()/BuildHZB()/DebugFill() completes without crash
 *            - Zero validation errors
 *            - Non-trivial output (proves SPIR-V shader ran + wrote data)
 *
 *          GPUDrivenDrawPipeline consumes a registered procedural mesh. P1
 *          verifies its meshlet page bytes, visibility and albedo independently.
 *
 * Acceptance (overall):
 *   - Test 1 (HZBSystem): BuildHZB produces mip chain ≥1 level with non-zero data
 *   - Test 2 (GlobalSDF): DebugFill writes ≥1 non-sentinel texel
 *   - Test 3 (GPUCulling): indirect visibility and P1 meshlet page readback
 *   - Zero validation errors across all 3 tests
 */

#include "Graphics/Utilities/CPUStallAudit.h"
#include "../../TestFramework.h"
#include "Engine/Common/CoreLogStream.h"
#include "Utils/ImageCompare.h"

#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/Nanite/HZBSystem.h"
#include "Graphics/Nanite/GlobalSDF.h"
#include "Graphics/Nanite/GPUCullingPipeline.h"
#include "Graphics/Nanite/GPUDrivenDrawPipeline.h"
#include "Graphics/Nanite/GPUMaterialRegistry.h"
#include "Graphics/Nanite/NaniteResourceManager.h"
#include "Graphics/Nanite/NaniteStreamingManager.h"
#include "Graphics/Nanite/MeshletSynthesis.h"
#include "Graphics/RenderScene.h"
#include "Graphics/RenderProxy.h"
#include "Graphics/Scene/RenderSceneSnapshot.h"
#include "Content/ProceduralMesh.h"
#include "Content/ContentToEngine.h"
#include "Components/Entity.h"
#include "Components/Transform.h"
#include "Components/Cluster.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "Graphics/RHI/Platforms/Vulkan/VulkanDevice.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#endif

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace prism;
using namespace prism::graphics;
using namespace prism::graphics::rhi;
using namespace prism::graphics::nanite;
using namespace prism::math;
using namespace Engine::Test;
namespace et = EngineTest;

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN

namespace prism::graphics::nanite {
struct BatchRecordingProbe {
    // Withhold only the tail constants. The first dispatch is already encoded
    // when the second batch encounters the missing buffer.
    static bool CancelTail(GPUCullingPipeline& pipeline, RHICommandBuffer* cmd,
                           RenderSceneSnapshot& snapshot, const m4x4& view, const m4x4& lens) {
        if (pipeline.prepared_.count != 2 || pipeline.prepared_.slot != 0) return false;
        const auto previous = pipeline.GetResults();
        if (!pipeline.CanConsumeResults(previous, 0)) return false;
        auto& tail = pipeline.batches_[0][1].constants;
        const auto saved = tail;
        tail = handles::INVALID_RESOURCE;
        const bool recorded = pipeline.ExecuteBatched(cmd, snapshot, view, lens, 0);
        tail = saved;
        snapshot.ResolveUpload(false);
        return !recorded && !pipeline.CanConsumeResults(previous, 0) &&
               pipeline.GetResults().indirect_args_buffer == handles::INVALID_RESOURCE;
    }
};
}

namespace {

struct DeviceFixture {
    RHIDeviceBase* base{nullptr};
    VulkanDevice* vk{nullptr};
    DeviceDesc desc{};
    bool Init(RHIPlatform platform = RHIPlatform::Vulkan) {
        desc.platform = platform;
        desc.enableValidation = true;
        desc.enableDebug = true;
        base = CreateRHIDevice(desc);
        if (!base) return false;
        if (platform == RHIPlatform::Vulkan) vk = static_cast<VulkanDevice*>(base);
        return true;
    }
    ~DeviceFixture() { if (base) base->Shutdown(); }
};

m4x4 make_identity_m4x4() {
    m4x4 r{};
    std::memset(&r, 0, sizeof(r));
    set_elem(r, 0, 0, 1.0f);
    set_elem(r, 1, 1, 1.0f);
    set_elem(r, 2, 2, 1.0f);
    set_elem(r, 3, 3, 1.0f);
    return r;
}

} // anonymous namespace

// ============================================================================
// Test 1: HZBSystem smoke — SPIR-V load (HZBCopy + HZBMip) + dispatch
// ============================================================================

TestResult TestVulkanHZBSystem_Smoke() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");

    // 1. Create 256x256 D32 depth texture, cleared to 0.5 via render pass.
    constexpr u32 W = 256, H = 256;
    TextureDesc depthDesc{
        {W, H, 1},
        1,
        1,
        DataFormat::D32_Float,
        TextureType::Texture2D,
        TextureUsage::DepthStencil | TextureUsage::CopySource | TextureUsage::ShaderResource,
        GPUMemoryUsage::Static,
        "HZBDepthSrc"
    };
    ResourceHandle depth = fx.base->CreateTexture(depthDesc);
    TEST_ASSERT(depth != handles::INVALID_RESOURCE, "CreateTexture depth");

    // Clear depth to 0.5 via a render pass.
    CommandBufferHandle cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    VulkanCommandBuffer* vcmd = fx.vk->GetCommandBuffer(cmd);
    TEST_ASSERT(vcmd->Reset() && vcmd->Begin(), "Begin");

    RenderPassDesc passDesc{};
    passDesc.depthAttachment.texture = depth;
    passDesc.depthAttachment.format = DataFormat::D32_Float;
    passDesc.depthAttachment.loadOp = LoadAction::Clear;
    passDesc.depthAttachment.storeOp = StoreAction::Store;
    passDesc.depthAttachment.clearValue.depth = 0.5f;
    vcmd->BeginRenderPass(passDesc);
    vcmd->EndRenderPass();

    TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(), "Submit depth clear");
    fx.base->DestroyCommandBuffer(cmd);

    // 2. Initialize HZBSystem.
    HZBSystem hzb;
    HZBSystem::Config cfg{};
    cfg.max_width = W;
    cfg.max_height = H;
    cfg.min_mip_size = 8;
    cfg.enable_compression = false;
    cfg.generate_on_gpu = true;
    bool ok = hzb.Initialize(fx.base, cfg);
    TEST_ASSERT(ok, "HZBSystem::Initialize on Vulkan");

    // 3. Build HZB.
    cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    vcmd = fx.vk->GetCommandBuffer(cmd);
    TEST_ASSERT(vcmd->Reset() && vcmd->Begin(), "Begin HZB build");

    HZBSystem::BuildResult result = hzb.BuildHZB(depth, vcmd);

    TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(), "Submit HZB build");
    fx.base->DestroyCommandBuffer(cmd);

    TEST_ASSERT(result.mip_levels >= 1, "HZB mip chain generated");
    TEST_ASSERT(result.hzb_texture != handles::INVALID_RESOURCE, "HZB texture handle valid");

    // Known-bug diagnostic: T4.4.6 surfaced that HZBSystem's Vulkan branch
    // in GenerateHZBOnGPU is missing per-mip layout transitions
    // (UNDEFINED → GENERAL) before compute dispatches. Validation errors
    // fire and the compute writes don't land. Debugging this is a follow-up.
    // For now: verify the API surface (Initialize + BuildHZB) completes
    // without crashing and returns valid handles.

    // 4. Readback mip 0 via CopyTextureToBuffer → verify non-zero variance.
    BufferDesc readbackDesc{};
    readbackDesc.size = u64(W) * H * 4;  // R32F = 4 bytes/px
    readbackDesc.type = BufferType::Raw;
    readbackDesc.memoryUsage = GPUMemoryUsage::Readback;
    readbackDesc.name = "HZB_Readback";
    ResourceHandle readback = fx.base->CreateBuffer(readbackDesc);
    TEST_ASSERT(readback != handles::INVALID_RESOURCE, "CreateBuffer readback");

    cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    vcmd = fx.vk->GetCommandBuffer(cmd);
    TEST_ASSERT(vcmd->Reset() && vcmd->Begin(), "Begin readback");

    ResourceBarrier toCopy{};
    toCopy.resource = result.hzb_texture;
    toCopy.beforeState = ResourceState::UnorderedAccess;
    toCopy.afterState = ResourceState::CopySource;
    toCopy.subresource = 0xFFFFFFFF;
    toCopy.queueFamily = 0xFFFFFFFF;
    vcmd->InsertBarrier(&toCopy, 1);
    vcmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                        AccessFlag::ShaderWrite, AccessFlag::TransferRead);

    BufferTextureCopyRegion region{};
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {W, H, 1};
    vcmd->CopyTextureToBuffer(result.hzb_texture, readback, &region, 1);

    TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(), "Submit readback");
    fx.base->DestroyCommandBuffer(cmd);

    // 5. Sample pixels — verify non-trivial (not all zero, not all one).
    float* mapped = static_cast<float*>(fx.base->MapBuffer(readback, 0, readbackDesc.size));
    TEST_ASSERT(mapped != nullptr, "MapBuffer readback");

    u32 non_zero = 0;
    float first_val = mapped[0];
    for (u32 i = 0; i < W * H; ++i) {
        if (mapped[i] > 0.01f) ++non_zero;
    }
    std::cout << "[TestVulkanHZBSystem] first_val=" << first_val
              << " non_zero_count=" << non_zero << "/" << (W * H) << std::endl;
    fx.base->UnmapBuffer(readback);

    // HZB mip 0 should preserve source depth (~0.5) — the compute write must
    // land now that per-mip layout transitions are in place. Sample mip 0 with
    // a relaxed threshold: source cleared to 0.5, but HZBCopy is a straight
    // depth copy so non-zero should be near-total.
    TEST_ASSERT(non_zero > (W * H) / 2,
                "HZB mip 0 non-zero pixel count (compute dispatch wrote data)");

    // Cleanup.
    fx.base->DestroyBuffer(readback);
    fx.base->DestroyTexture(depth);
    hzb.Shutdown();
    return TestResult::Passed;
}

// ============================================================================
// Test 2: GlobalSDF smoke — DebugFill and production Nanite voxelization
// ============================================================================

static TestResult CheckTriangleSDF(RHIDeviceBase& device);

TestResult TestVulkanGlobalSDF_Smoke() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");

    // 1. Initialize GlobalSDF with default config (3 cascades, 128^3 base).
    GlobalSDF& sdf = GlobalSDF::Get();
    GlobalSDFConfig cfg{};
    cfg.cascade_count = 1;     // reduce to 1 cascade for smoke speed
    cfg.base_resolution = 64;  // smaller res = faster DebugFill
    bool ok = sdf.Initialize(fx.base, cfg);
    TEST_ASSERT(ok, "GlobalSDF::Initialize on Vulkan");

    // 2. DebugFill with unit-sphere SDF (distance to origin minus radius 1).
    bool fill_ok = sdf.DebugFill([](const v3& p) -> f32 {
        return std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 1.0f;
    });
    TEST_ASSERT(fill_ok, "GlobalSDF::DebugFill completed");

    // 3. Read back cascade 0 texture.
    const SDFCascade& cascade = sdf.GetCascade(0);
    TEST_ASSERT(cascade.sdf_texture != handles::INVALID_RESOURCE, "cascade 0 texture valid");

    constexpr u32 RES = 64;
    BufferDesc readbackDesc{};
    readbackDesc.size = u64(RES) * RES * RES * 4;  // R32F
    readbackDesc.type = BufferType::Raw;
    readbackDesc.memoryUsage = GPUMemoryUsage::Readback;
    readbackDesc.name = "GlobalSDF_Readback";
    ResourceHandle readback = fx.base->CreateBuffer(readbackDesc);
    TEST_ASSERT(readback != handles::INVALID_RESOURCE, "CreateBuffer readback");

    CommandBufferHandle cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    VulkanCommandBuffer* vcmd = fx.vk->GetCommandBuffer(cmd);
    TEST_ASSERT(vcmd->Reset() && vcmd->Begin(), "Begin readback");

    ResourceBarrier toCopy{};
    toCopy.resource = cascade.sdf_texture;
    toCopy.beforeState = ResourceState::UnorderedAccess;
    toCopy.afterState = ResourceState::CopySource;
    toCopy.subresource = 0xFFFFFFFF;
    toCopy.queueFamily = 0xFFFFFFFF;
    vcmd->InsertBarrier(&toCopy, 1);

    BufferTextureCopyRegion region{};
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {RES, RES, RES};
    vcmd->CopyTextureToBuffer(cascade.sdf_texture, readback, &region, 1);

    TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(), "Submit readback");
    fx.base->DestroyCommandBuffer(cmd);

    // 4. Sample — verify some texel differs from sentinel (1e10 or 0).
    float* mapped = static_cast<float*>(fx.base->MapBuffer(readback, 0, readbackDesc.size));
    TEST_ASSERT(mapped != nullptr, "MapBuffer readback");

    u32 non_sentinel = 0;
    float min_val = 1e30f, max_val = -1e30f;
    for (u32 i = 0; i < RES * RES * RES; ++i) {
        float v = mapped[i];
        if (v > -1e9f && v < 1e9f && v != 0.0f) ++non_sentinel;
        if (v < min_val) min_val = v;
        if (v > max_val) max_val = v;
    }
    std::cout << "[TestVulkanGlobalSDF] non_sentinel=" << non_sentinel
              << "/" << (RES * RES * RES)
              << " min=" << min_val << " max=" << max_val << std::endl;
    fx.base->UnmapBuffer(readback);

    TEST_ASSERT(non_sentinel > 0, "GlobalSDF DebugFill wrote at least one texel");

    // Cleanup.
    fx.base->DestroyBuffer(readback);
    sdf.Shutdown();
    return CheckTriangleSDF(*fx.base);
}

// DebugFill bypasses the production triangle distance kernel. Exercise it on
// one translated right triangle and read only the slice one voxel above it.
static TestResult CheckTriangleSDF(RHIDeviceBase& device) {
    auto& sdf = GlobalSDF::Get();
    GlobalSDFConfig cfg{};
    cfg.cascade_count = 1;
    cfg.base_resolution = 16;
    TEST_ASSERT(sdf.Initialize(&device, cfg), "triangle SDF cascade");
    const auto& field = sdf.GetCascade(0);
    const v3 a = field.origin + v3{2.5f, 2.5f, 2.5f};
    const float xyz[] = {a.x, a.y, a.z, a.x + 4, a.y, a.z, a.x, a.y + 4, a.z};
    RHIMeshlet mesh{};
    mesh.vertex_count = 3;
    mesh.triangle_count = 1;
    mesh.center[0] = a.x;
    mesh.center[1] = a.y;
    mesh.center[2] = a.z;
    mesh.radius = 4;
    const u32 vertices[] = {0, 1, 2};
    const u8 indices[] = {0, 1, 2, 0};
    InstanceData instance{};
    instance.world_matrix = make_identity_m4x4();
    instance.cluster_count = 1;
    instance.bounds_center = a;
    instance.bounds_radius = 4;

    std::vector<ResourceHandle> buffers;
    bool uploaded = true;
    auto upload = [&](const auto& src) {
        BufferDesc desc{};
        desc.size = sizeof(src);
        desc.type = BufferType::Raw;
        desc.bindFlags = u32(BufferUsageFlags::Storage);
        desc.usage = GPUMemoryUsage::Dynamic;
        auto buffer = device.CreateBuffer(desc);
        buffers.push_back(buffer);
        if (buffer == handles::INVALID_RESOURCE || !device.UpdateBufferData(buffer, &src, sizeof(src)))
            uploaded = false;
        return buffer;
    };
    SDFVoxelizationResources geometry{upload(xyz), upload(mesh), upload(vertices),
                                      upload(indices), upload(instance), 1};
    TEST_ASSERT(uploaded && sdf.InitVoxelization(geometry), "triangle upload and voxelization pipeline");
    BufferDesc desc{};
    desc.size = cfg.base_resolution * cfg.base_resolution * sizeof(float);
    desc.type = BufferType::Raw;
    desc.memoryUsage = GPUMemoryUsage::Readback;
    const auto rb = device.CreateBuffer(desc);
    const auto handle = device.CreateCommandBuffer(CommandQueueType::Graphics);
    auto* cmd = rhi::GetCommandBuffer(handle);
    TEST_ASSERT(rb != handles::INVALID_RESOURCE && cmd && cmd->Reset() && cmd->Begin(), "voxelization readback");
    sdf.DispatchVoxelization(cmd, 0);
    ResourceBarrier barrier{};
    barrier.resource = field.sdf_texture;
    barrier.resourceType = ResourceType::Texture;
    barrier.beforeState = ResourceState::ShaderResource;
    barrier.afterState = ResourceState::CopySource;
    barrier.subresource = 0xFFFFFFFFu;
    cmd->InsertBarrier(&barrier, 1);
    BufferTextureCopyRegion slice{};
    slice.imageSubresource.layerCount = 1;
    slice.imageOffset = {0, 0, 3};
    slice.imageExtent = {cfg.base_resolution, cfg.base_resolution, 1};
    cmd->CopyTextureToBuffer(field.sdf_texture, rb, &slice, 1);
    cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                       AccessFlag::TransferWrite, AccessFlag::HostRead);
    TEST_ASSERT(cmd->End() && cmd->Submit(0) && cmd->WaitForCompletion(), "complete voxelization");
    device.DestroyCommandBuffer(handle);
    const auto* values = static_cast<const float*>(device.MapBuffer(rb, 0, desc.size));
    TEST_ASSERT(values, "triangle distance slice");
    const float ab = values[1 * cfg.base_resolution + 4];
    const float ac = values[4 * cfg.base_resolution + 1];
    const float face = values[3 * cfg.base_resolution + 3];
    device.UnmapBuffer(rb);
    device.DestroyBuffer(rb);
    sdf.Shutdown();
    for (auto buffer : buffers) device.DestroyBuffer(buffer);
    PRIMAL_LOG_STREAM(Info, "Render") << "[TriangleSDF] AB=" << ab << " AC=" << ac << " face=" << face << std::endl;
    TEST_ASSERT(std::abs(ab - std::sqrt(2.f)) < 1e-5f && std::abs(ac - std::sqrt(2.f)) < 1e-5f &&
                std::abs(face - 1.f) < 1e-5f, "distance to the closest edge or triangle interior");
    return TestResult::Passed;
}

// This readback runs only after a failed baseline. Never replay or alter the draw.
template<u32 W, u32 H>
static bool InspectEmptyD3D12Visibility(RHIDeviceBase& device, const GPUDrivenDrawPipeline& draw,
                                         const CullingResults& results) {
    constexpr u64 imageBytes = u64(W) * H * 4;
    static_assert(W * 4 % 256 == 0 && imageBytes % 512 == 0);
    struct Input { const char* label; ResourceHandle buffer; u32 words; bool floats{}; };
    const Input inputs[]{
        {"indirect", results.indirect_args_buffer, 4},
        {"compact", results.visible_cluster_list_buffer, 6},
        {"headers", draw.GetGlobalMeshletBuffer(), 3 * sizeof(RHIMeshlet) / 4},
        {"world", draw.GetGlobalInstanceDataBuffer(), 16, true},
        {"vertex_ids", draw.GetGlobalMeshletVerticesBuffer(), 8},
        {"triangle_words", draw.GetGlobalMeshletTrianglesBuffer(), 4},
        {"positions", draw.GetGlobalVertexBuffer(), 9, true},
    };
    if (draw.GetTotalMeshletCount() < 3 || draw.GetClusterMapEntryCount() < 3) return false;
    BufferDesc desc{};
    desc.size = 2 * imageBytes;
    desc.type = BufferType::Raw;
    desc.memoryUsage = GPUMemoryUsage::Readback;
    desc.name = "P1EmptyVisibility";
    for (const auto& input : inputs) {
        u64 available{};
        if (!device.GetBufferByteSize(input.buffer, available) || available < input.words * 4) return false;
        desc.size += input.words * 4;
    }
    const auto rb = device.CreateBuffer(desc);
    if (rb == handles::INVALID_RESOURCE) return false;
    const auto handle = device.CreateCommandBuffer(CommandQueueType::Graphics);
    auto* cmd = handle == handles::INVALID_COMMAND_BUFFER ? nullptr : rhi::GetCommandBuffer(handle);
    const auto release = [&] {
        if (handle != handles::INVALID_COMMAND_BUFFER) device.DestroyCommandBuffer(handle);
        device.DestroyBuffer(rb);
    };
    if (!cmd || !cmd->Reset() || !cmd->Begin()) { release(); return false; }
    BufferTextureCopyRegion pixels{};
    pixels.imageSubresource = {0, 0, 1};
    pixels.imageExtent = {W, H, 1};
    cmd->CopyTextureToBuffer(draw.GetGBufferAlbedo(), rb, &pixels, 1);
    pixels.bufferOffset = imageBytes;
    cmd->CopyTextureToBuffer(draw.GetResolveOutputTexture(), rb, &pixels, 1);
    u64 offset = 2 * imageBytes;
    for (const auto& input : inputs) {
        cmd->CopyBuffer(input.buffer, rb, 0, offset, input.words * 4);
        offset += input.words * 4;
    }
    cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                       AccessFlag::TransferWrite, AccessFlag::HostRead);
    if (!cmd->End()) { release(); return false; }
    if (!cmd->Submit(0) || !cmd->WaitForCompletion()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[P1PageProbe] unconfirmed diagnostic submission" << std::endl;
        std::_Exit(7);
    }
    const auto* words = static_cast<const u32*>(device.MapBuffer(rb, 0, desc.size));
    if (!words) { release(); return false; }
    // Little-endian BGRA8 clear and RGBA8 resolve background (0,51,102,255).
    u32 albedo = 0, resolved = 0;
    for (u32 i = 0; i < W * H; ++i) {
        albedo += words[i] != 0xff000000u;
        resolved += words[W * H + i] != 0xff663300u;
    }
    PRIMAL_LOG_STREAM(Info, "Render") << "[P1PageProbe] albedo_nonclear=" << albedo
        << " resolve_nonbackground=" << resolved << std::endl;
    words += 2 * W * H;
    for (const auto& input : inputs) {
        auto line = PRIMAL_LOG_STREAM(Info, "Render");
        line << "[P1PageProbe] " << input.label << "=";
        for (u32 i = 0; i < input.words; ++i) {
            if (i) line << ',';
            if (input.floats) {
                float value{};
                std::memcpy(&value, words + i, sizeof(value));
                line << value;
            } else line << words[i];
        }
        words += input.words;
    }
    device.UnmapBuffer(rb);
    release();
    return true;
}

enum class DrawFixture { Page, InstanceStride, Batches };

template<u32 W, u32 H>
static TestResult CheckBatchedDraw(RHIDeviceBase& device, GPUCullingPipeline& cull, HZBSystem& hzb,
                                   GPUDrivenDrawPipeline& draw, RenderSceneSnapshot& snap, const RenderScene& scene,
                                   const m4x4& view, const m4x4& projection, ResourceHandle depth) {
    struct Frame {
        std::array<u32, W * H> visibility;
        std::array<float, W * H> depth;
        std::array<u32, W * H> albedo;
    };
    static_assert(sizeof(Frame) == 3 * W * H * 4);
    Frame frames[7]{};
    const auto& proxies = scene.GetProxies();
    TEST_ASSERT(proxies.size() == 2 && snap.GetInstanceCount() == 2 && snap.GetClusterRefCount() == 6 &&
                cull.GetResults().additional_draws.empty() && draw.GetResults().total_draw_calls == 1,
                "Single-draw reference must span both three-cluster spheres");
    RenderScene farFirst;
    farFirst.AddProxy(proxies[1]);
    farFirst.AddProxy(proxies[0]);

    // A near band covers the cluster centers, leaving both silhouettes exposed.
    BufferDesc upload{};
    upload.size = W * H * sizeof(float);
    upload.type = BufferType::Raw;
    upload.memoryUsage = GPUMemoryUsage::Staging;
    upload.bindFlags = static_cast<u32>(BufferUsageFlags::TransferSrc);
    const auto strip = device.CreateBuffer(upload);
    TEST_ASSERT(strip != handles::INVALID_RESOURCE, "Create stripe depth");
    auto* pixels = static_cast<float*>(device.MapBuffer(strip));
    TEST_ASSERT(pixels, "Map stripe depth");
    for (u32 y = 0; y < H; ++y)
        std::fill_n(pixels + y * W, W, y >= H * 3 / 8 && y < H * 5 / 8 ? 0.0f : 1.0f);
    device.UnmapBuffer(strip);

    u32 counts[4][2]{}, perBucket[4][2][5]{};
    BufferDesc desc{};
    desc.size = sizeof(frames) + sizeof(perBucket);
    desc.type = BufferType::Raw;
    desc.memoryUsage = GPUMemoryUsage::Readback;
    desc.name = "NaniteBatchFrames";
    const auto readback = device.CreateBuffer(desc);
    TEST_ASSERT(readback != handles::INVALID_RESOURCE, "Batch frame readback buffer");

    auto config = cull.GetConfig();
    config.max_clusters_per_dispatch = 3;
    cull.SetConfig(config);
    BufferTextureCopyRegion region{};
    region.imageSubresource = {0, 0, 1};
    region.imageExtent = {W, H, 1};
    // Draw the far sphere first once, then restore the original order for
    // merged depth, partial occlusion, the full blocker and the camera cut.
    enum : u32 { FarFirst, NearFirst, History, Stripe, Blocked, LensChange, JitterChange, Cut };
    for (u32 step = FarFirst; step <= Cut; ++step) {
        if (step == FarFirst || step == NearFirst) {
            TEST_ASSERT(snap.Rebind(step == FarFirst ? farFirst : scene) && draw.TryUpdateGeometryData(snap, true),
                        "Refresh sphere instances in registration order");
        }
        const bool moved = step == Cut;
        const bool render = step <= Stripe || moved;
        const v2 jitter = step == JitterChange ? v2{0.25f / W, 0.0f} : v2{};
        auto camera = view;
        auto lens = projection;
        if (moved) set_elem(camera, 3, 0, -0.65f);
        if (step == LensChange) set_elem(lens, 0, 0, elem(lens, 0, 0) * 0.9f);
        TEST_ASSERT(cull.PrepareBatches(snap, 0) == GPUCullingPipeline::BatchPreparation::Ready,
                    "Pack all batches before recording");
        if (step == Blocked) {
            const auto cancelled = device.CreateCommandBuffer(CommandQueueType::Graphics);
            auto* partial = rhi::GetCommandBuffer(cancelled);
            TEST_ASSERT(partial && partial->Reset() && partial->Begin(), "Begin same-slot cancellation");
            TEST_ASSERT(BatchRecordingProbe::CancelTail(cull, partial, snap, camera, lens) && partial->End(),
                        "Cancel the tail without publishing a stale or partial draw");
            device.DestroyCommandBuffer(cancelled);
            TEST_ASSERT(cull.PrepareBatches(snap, 0) == GPUCullingPipeline::BatchPreparation::Ready,
                        "Repack the same slot after discarding its command");
        }
        const auto cmd = device.CreateCommandBuffer(CommandQueueType::Graphics);
        auto* vcmd = rhi::GetCommandBuffer(cmd);
        TEST_ASSERT(vcmd && vcmd->Reset() && vcmd->Begin(), "Begin batch draw");
        const auto capture = [&] {
            for (auto texture : {draw.GetVisibilityBuffer(), draw.GetGBufferDepthSampleable(), draw.GetGBufferAlbedo()}) {
                vcmd->CopyTextureToBuffer(texture, readback, &region, 1);
                region.bufferOffset += W * H * 4;
            }
        };
        if (step == FarFirst) capture(); // Original near-first single draw.
        TEST_ASSERT(cull.ExecuteBatched(vcmd, snap, camera, lens, 0, jitter) && !cull.IsForcePassAll(),
                    "Cull two batches on slot 0");
        const auto& split = cull.GetResults();
        TEST_ASSERT(split.additional_draws.size() == 1 && cull.CanConsumeResults(split, 0),
                    "Published both draw lists");
        if (step >= Blocked) {
            vcmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                                AccessFlag::ShaderWrite, AccessFlag::TransferRead);
            u64 offset = sizeof(frames) + (step - Blocked) * sizeof(perBucket[0]);
            for (auto indirect : {split.indirect_args_buffer, split.additional_draws[0].indirect_args_buffer}) {
                for (u32 b = 0; b < split.draw_command_count; ++b)
                    vcmd->CopyBuffer(indirect, readback, (4 * b + 1) * sizeof(u32), offset + b * sizeof(u32), sizeof(u32));
                offset += sizeof(perBucket[0][0]);
            }
        }
        if (moved) {
            auto incomplete = split;
            incomplete.additional_draws.clear();
            TEST_ASSERT(!cull.CanConsumeResults(incomplete, 0), "Reject a missing trailing batch");
            TEST_ASSERT(!draw.Execute(vcmd, snap, camera, projection, incomplete, step + 1, 0) &&
                        draw.GetResults().total_draw_calls == 0, "Issue no draws for an incomplete list");
            capture();
        }
        if (render) {
            TEST_ASSERT(draw.Execute(vcmd, snap, camera, lens, split, step + 1, 0) &&
                        draw.GetResults().total_draw_calls == 2, "Draw both batches after culling");
        }
        if (step >= NearFirst && step <= Stripe) {
            if (step == History) {
                auto whole = region;
                whole.bufferOffset = 0;
                vcmd->CopyBufferToTexture(strip, depth, &whole, 1);
            } else if (step == Stripe) {
                RenderPassDesc blocker{};
                blocker.depthAttachment.texture = depth;
                blocker.depthAttachment.format = DataFormat::D32_Float;
                blocker.depthAttachment.loadOp = LoadAction::Clear;
                blocker.depthAttachment.storeOp = StoreAction::Store;
                blocker.depthAttachment.clearValue.depth = 0.0f;
                vcmd->BeginRenderPass(blocker);
                vcmd->EndRenderPass();
            }
            const auto source = step == NearFirst ? draw.GetGBufferDepthSampleable() : depth;
            const auto built = hzb.BuildHZB(source, vcmd, 0,
                HZBSystem::OcclusionSource{lens * camera, snap.GetDepthIdentity()});
            TEST_ASSERT(built.hzb_texture != handles::INVALID_RESOURCE && hzb.HasValidHistory(),
                        "Build HZB from the complete two-batch frame or blocker");
        }
        if (render) capture();
        if (moved) {
            // Check a mismatched attachment only after the same-sized cut has drawn.
            const auto smaller = device.CreateTexture(TextureDesc{
                {W / 2, H / 2, 1}, 1, 1, DataFormat::D32_Float, TextureType::Texture2D,
                TextureUsage::DepthStencil | TextureUsage::ShaderResource,
                GPUMemoryUsage::Static, "OtherViewportDepth"});
            TEST_ASSERT(smaller != handles::INVALID_RESOURCE, "Create smaller depth");
            const auto rejected = hzb.BuildHZB(smaller, vcmd, 0);
            TEST_ASSERT(rejected.hzb_texture == handles::INVALID_RESOURCE && !hzb.HasValidHistory(),
                        "Wrong-sized depth invalidates HZB before any dispatch");
            device.DestroyTexture(smaller);
        }
        vcmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                            AccessFlag::TransferWrite, AccessFlag::HostRead);
        TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(), "Complete batch draw");
        if (render) draw.CompleteStage3Slot(0, vcmd);
        device.DestroyCommandBuffer(cmd);
    }
    const auto* mapped = device.MapBuffer(readback, 0, desc.size);
    TEST_ASSERT(mapped, "Map reference, batched, HZB, held and recovered attachments");
    std::memcpy(perBucket, static_cast<const char*>(mapped) + sizeof(frames), sizeof(perBucket));
    for (u32 i = 0; i < 4; ++i)
        for (u32 j = 0; j < 2; ++j)
            for (u32 b = 0; b < cull.GetResults().draw_command_count; ++b) counts[i][j] += perBucket[i][j][b];
    std::memcpy(frames, mapped, sizeof(frames));
    device.UnmapBuffer(readback);
    device.DestroyBuffer(readback);
    device.DestroyBuffer(strip);

    if (const char* root = std::getenv("PRIMAL_BATCH_DRAW_DIR"); root && *root) {
        const auto dir = std::filesystem::path(root) / (device.GetPlatform() == RHIPlatform::Metal ? "metal" : "vulkan");
        std::filesystem::create_directories(dir);
        constexpr const char* names[] = {"reference", "far-first", "batched", "history", "stripe", "held", "recovered"};
        for (u32 i = 0; i < std::size(frames); ++i) {
            const std::string name = names[i];
            const auto write = [&](const char* extension, const auto& pixels) {
                std::ofstream file(dir / (name + extension), std::ios::binary);
                file.write(reinterpret_cast<const char*>(pixels.data()), sizeof(pixels));
                file.close();
                return file.good();
            };
            TEST_ASSERT(write(".r32", frames[i].visibility) && write(".d32", frames[i].depth) &&
                        write(".bgra", frames[i].albedo), "Save batch draw attachments");
        }
    }

    PRIMAL_LOG_STREAM(Info, "Render") << "[NaniteBatchDraw] blocked=" << counts[0][0] << "," << counts[0][1]
        << " lens=" << counts[1][0] << "," << counts[1][1]
        << " jitter=" << counts[2][0] << "," << counts[2][1]
        << " cut=" << counts[3][0] << "," << counts[3][1] << std::endl;
    TEST_ASSERT(!counts[0][0] && !counts[0][1], "Stable view occludes both batches");
    for (u32 i : {1u, 2u, 3u})
        TEST_ASSERT(counts[i][0] == 3 && counts[i][1] == 3, "Changed lens, raster sample or view keeps both batches");

    const auto& reference = frames[0];
    const auto& reversed = frames[1];
    const auto& batched = frames[2];
    u32 nearPixels = 0, farPixels = 0, invalid = 0, different = 0, reversedDifferent = 0;
    for (u32 i = 0; i < W * H; ++i) {
        const u32 id = batched.visibility[i];
        const float depth = batched.depth[i];
        const u32 color = batched.albedo[i] & 0x00FFFFFFu; // BGRA8, little endian
        if (id != reference.visibility[i] || batched.albedo[i] != reference.albedo[i] ||
            !(std::abs(depth - reference.depth[i]) <= 1e-6f)) ++different;
        // Swap the two three-cluster ranges, retaining the triangle byte and background.
        constexpr u32 sphereSpan = 3u << 8;
        const u32 ref = reference.visibility[i];
        const u32 swapped = !ref ? 0u : ref < sphereSpan ? ref + sphereSpan : ref - sphereSpan;
        if (reversed.visibility[i] != swapped || reversed.albedo[i] != reference.albedo[i] ||
            !(std::abs(reversed.depth[i] - reference.depth[i]) <= 1e-6f)) ++reversedDifferent;
        if (!id) {
            if (depth != 1.0f || color) ++invalid;
            continue;
        }
        const u32 cluster = id >> 8;
        if (!(id & 255u) || cluster >= 6 || !(depth >= 0.0f && depth < 1.0f)) ++invalid;
        if (cluster < 3) {
            ++nearPixels;
            if (color != 0xFF0000u) ++invalid;
        } else {
            ++farPixels;
            if (color != 0x0000FFu) ++invalid;
        }
    }
    PRIMAL_LOG_STREAM(Info, "Render") << "[NaniteBatchDraw] near=" << nearPixels
        << " far=" << farPixels << " invalid=" << invalid << " different=" << different
        << " farFirstDifferent=" << reversedDifferent << std::endl;
    TEST_ASSERT(!different, "Single and batched visibility, depth and albedo agree over the full frame");
    TEST_ASSERT(!reversedDifferent, "Far-first batches reproduce all remapped IDs, depths and colors");
    TEST_ASSERT(!invalid && nearPixels && farPixels, "Both materials agree with global cluster ownership");
    // Both silhouettes contain the center ray. The near sphere ends at z=-6,
    // where the far sphere starts, so the center hit must lie closer than that.
    constexpr u32 center = (H / 2) * W + W / 2;
    constexpr float boundary = 100.0f / 99.9f * (1.0f - 0.1f / 6.0f);
    TEST_ASSERT(batched.visibility[center] && (batched.visibility[center] >> 8) < 3 &&
                batched.depth[center] < boundary && (reversed.visibility[center] >> 8) >= 3 &&
                reversed.depth[center] < boundary, "Near sphere wins the overlap in both registration orders");
    const auto& history = frames[3];
    const auto& stripe = frames[4];
    const auto& held = frames[5];
    const auto& recovered = frames[6];
    TEST_ASSERT(std::memcmp(&history, &batched, sizeof(Frame)) == 0,
                "Culling against the preceding HZB preserves both visible silhouettes");
    TEST_ASSERT(std::memcmp(&stripe, &batched, sizeof(Frame)) == 0,
                "Partial occlusion cannot discard the exposed pixels of either sphere");
    TEST_ASSERT(std::memcmp(&held, &stripe, sizeof(Frame)) == 0,
                "Rejected draw leaves all prior IDs, depths and colors untouched");
    const u32 centerCluster = recovered.visibility[center] >> 8;
    TEST_ASSERT(centerCluster >= 3 && centerCluster < 6 && (recovered.visibility[center] & 255u) &&
                recovered.depth[center] > held.depth[center] && recovered.depth[center] < 1.0f &&
                (recovered.albedo[center] & 0x00FFFFFFu) == 0x0000FFu,
                "Restored tail draws the blue sphere at the new camera center");
    constexpr u32 left = (H / 2) * W + W / 4;
    TEST_ASSERT(recovered.visibility[left] && (recovered.visibility[left] >> 8) < 3 &&
                recovered.depth[left] < boundary && (recovered.albedo[left] & 0x00FFFFFFu) == 0xFF0000u,
                "Restored first batch still draws the red sphere at left");
    return TestResult::Passed;
}

template<u32 W, u32 H>
static TestResult CheckCardCapture(RHIDeviceBase& device, GPUDrivenDrawPipeline& draw,
                                   const RenderSceneSnapshot& snap, const m4x4& view,
                                   const m4x4& projection, ResourceHandle depth) {
    static_assert(W == H);
    TEST_ASSERT(draw.InitializeCardCaptureResources(3), "One card slot fits exactly one sphere");
    RenderPassDesc clear{};
    for (auto format : {DataFormat::RGBA8_UNorm, DataFormat::RG16_Float, DataFormat::R32_Float}) {
        RenderPassDesc::Attachment target{};
        target.texture = device.CreateTexture(TextureDesc{
            {W, H, 1}, 1, 1, format, TextureType::Texture2D,
            TextureUsage::RenderTarget | TextureUsage::CopySource, GPUMemoryUsage::Static, "CardAtlas"});
        TEST_ASSERT(target.texture != handles::INVALID_RESOURCE, "Create card attachment");
        target.format = format;
        target.loadOp = LoadAction::Clear;
        target.clearValue.color = v4{0, 0, 0, 0};
        clear.colorAttachments.push_back(target);
    }
    const auto& rt = clear.colorAttachments;
    std::array<u32, W * H> frames[5]{};
    BufferDesc desc{};
    desc.size = sizeof(frames);
    desc.type = BufferType::Raw;
    desc.memoryUsage = GPUMemoryUsage::Readback;
    desc.name = "CardCaptureFrames";
    const auto readback = device.CreateBuffer(desc);
    TEST_ASSERT(readback != handles::INVALID_RESOURCE, "Create card readback");

    // Leave the red atlas loaded while six clusters compete for the last slot.
    // Retry the same view in two slots and check depth across the page boundary.
    for (u32 i = 0; i < std::size(frames); ++i) {
        if (i == 4) {
            draw.ShutdownCardCaptureResources();
            TEST_ASSERT(draw.InitializeCardCaptureResources(2), "Split a single sphere into two plus one");
        }
        const auto handle = device.CreateCommandBuffer(CommandQueueType::Graphics);
        auto* cmd = rhi::GetCommandBuffer(handle);
        TEST_ASSERT(cmd && cmd->Reset() && cmd->Begin(), "Begin card capture");
        const bool ownerOnly = i != 1 && i != 3;
        if (i != 1) {
            cmd->BeginRenderPass(clear);
            cmd->EndRenderPass();
        }
        GPUDrivenDrawPipeline::CardCaptureReceipt receipt;
        const u32 slots = i >= 3 ? 2u : 1u;
        const u32 first = GPUDrivenDrawPipeline::kCardCaptureSlots - slots;
        const auto planned = draw.MeasureCardCapture(snap, projection * view, i == 2 ? 1u : 0u,
                                                     ownerOnly, draw.CardCaptureCapacity(0, slots * 2));
        const bool captured = draw.ExecuteCardCapturePass(cmd, snap, view, projection,
            v4{0, 0, 5, 1}, v4{0, 0, -1, 0}, 0.1f, 100.0f,
            first, slots, receipt, 0, 0, 0, W,
            rt[0].texture, rt[1].texture, rt[2].texture, depth, i == 2 ? 1u : 0u, ownerOnly);
        TEST_ASSERT(captured == (i != 1) && receipt.requiredClusters == (ownerOnly ? 3u : 6u) &&
                    receipt.capacity == slots * (i == 4 ? 2u : 3u) && receipt.pages == (i == 1 ? 0u : slots),
                    "Only complete card captures consume slots");
        TEST_ASSERT(planned.requiredClusters == receipt.requiredClusters && planned.capacity == receipt.capacity &&
                    planned.firstMissingCluster == receipt.firstMissingCluster && planned.pages == 0,
                    "Preflight agrees with the draw and publishes no page");
        if (!captured) TEST_ASSERT(receipt.firstMissingCluster == 3, "First cluster on missing page");
        BufferTextureCopyRegion region{};
        region.bufferOffset = i * sizeof(frames[0]);
        region.imageSubresource = {0, 0, 1};
        region.imageExtent = {W, H, 1};
        cmd->CopyTextureToBuffer(rt[0].texture, readback, &region, 1);
        cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                           AccessFlag::TransferWrite, AccessFlag::HostRead);
        TEST_ASSERT(cmd->End() && cmd->Submit(0) && cmd->WaitForCompletion(), "Complete card readback");
        device.DestroyCommandBuffer(handle);
    }
    const auto* data = device.MapBuffer(readback, 0, sizeof(frames));
    TEST_ASSERT(data, "Map card captures");
    std::memcpy(frames, data, sizeof(frames));
    device.UnmapBuffer(readback);
    device.DestroyBuffer(readback);
    for (const auto& target : rt) device.DestroyTexture(target.texture);

    if (const char* root = std::getenv("PRIMAL_BATCH_DRAW_DIR"); root && *root) {
        const auto dir = std::filesystem::path(root) / (device.GetPlatform() == RHIPlatform::Metal ? "metal" : "vulkan");
        constexpr const char* names[] = {"card-before.rgba", "card-held.rgba", "card-retry.rgba",
                                         "card-paged.rgba", "card-split.rgba"};
        for (u32 i = 0; i < std::size(frames); ++i) {
            std::ofstream file(dir / names[i], std::ios::binary);
            file.write(reinterpret_cast<const char*>(frames[i].data()), sizeof(frames[i]));
            file.close();
            TEST_ASSERT(file.good(), "Save card albedo");
        }
    }
    const auto singleColor = [](const auto& pixels, u32 expected) {
        bool seen = false;
        for (const auto pixel : pixels) {
            if (!pixel) continue;
            if ((pixel & 0x00FFFFFFu) != expected) return false;
            seen = true;
        }
        return seen;
    };
    TEST_ASSERT(singleColor(frames[0], 0x0000FFu), "First card captures only the red sphere");
    TEST_ASSERT(frames[1] == frames[0], "Rejected capture preserves every prior card texel");
    TEST_ASSERT(singleColor(frames[2], 0xFF0000u), "Same slot recovers with only the blue sphere");
    TEST_ASSERT(frames[4] == frames[0], "Split instance and short tail reproduce the single-page image");
    u32 overlap = 0, tail = 0;
    for (u32 p = 0; p < W * H; ++p) {
        const auto nearPixel = frames[0][p], farPixel = frames[2][p];
        overlap += nearPixel && farPixel;
        tail += !nearPixel && farPixel;
        TEST_ASSERT(frames[3][p] == (nearPixel ? nearPixel : farPixel), "Two pages share the same depth attachment");
    }
    TEST_ASSERT(overlap && tail, "Both occlusion and an exposed last-page region are visible");
    PRIMAL_LOG_STREAM(Info, "Render") << "[CardPages] overlap=" << overlap << " tail=" << tail << std::endl;
    return TestResult::Passed;
}

template<u32 W, u32 H>
static TestResult CheckReflectionPages(RHIDeviceBase& device, GPUDrivenDrawPipeline& draw,
                                       const RenderSceneSnapshot& snap, const m4x4& view,
                                       const m4x4& projection, ResourceHandle depth) {
    TEST_ASSERT(draw.IsBatchingEnabled(), "Reflection fixture requires batched visibility");
    const auto color = device.CreateTexture(TextureDesc{
        {W, H, 1}, 1, 1, DataFormat::RGBA16_Float, TextureType::Texture2D,
        TextureUsage::RenderTarget | TextureUsage::CopySource, GPUMemoryUsage::Static, "MirrorColor"});
    TEST_ASSERT(color != handles::INVALID_RESOURCE, "Create reflection target");
    using Pixel = std::array<u16, 4>;
    std::array<Pixel, W * H> frames[4]{};
    BufferDesc desc{};
    desc.size = sizeof(frames);
    desc.type = BufferType::Raw;
    desc.memoryUsage = GPUMemoryUsage::Readback;
    desc.name = "MirrorFrames";
    const auto readback = device.CreateBuffer(desc);
    TEST_ASSERT(readback != handles::INVALID_RESOURCE, "Create reflection readback");

    // Reflect in x = 0. Each sphere has three clusters, so the middle
    // two-cluster page straddles the boundary between the two materials.
    auto mirror = make_identity_m4x4();
    set_elem(mirror, 0, 0, -1.0f);
    auto reflected = view * mirror;
    for (u32 i = 0; i < std::size(frames); ++i) {
        if (i < 2) {
            if (i) draw.ShutdownReflectionResources();
            TEST_ASSERT(draw.InitializeReflectionResources(i ? 2 : 6), "Initialize reflection page size");
        } else if (i == 3) {
            set_elem(reflected, 3, 0, 50.0f); // Reuse the same slot with an empty frustum.
        }
        const auto handle = device.CreateCommandBuffer(CommandQueueType::Graphics);
        auto* cmd = rhi::GetCommandBuffer(handle);
        TEST_ASSERT(cmd && cmd->Reset() && cmd->Begin(), "Begin reflection pass");
        TEST_ASSERT(draw.ExecuteReflectionPass(cmd, snap, projection * reflected,
                    v4{0, 0, 1, 0}, v4{0, 0, 0, 0}, v4{1, 1, 1, 0}, color, depth, 0,
                    i == 2 ? v4{0, 0, -1, -1} : v4{0, 0, 0, 0}),
                    "Draw ambient-only reflection");
        BufferTextureCopyRegion region{};
        region.bufferOffset = i * sizeof(frames[0]);
        region.imageSubresource = {0, 0, 1};
        region.imageExtent = {W, H, 1};
        cmd->CopyTextureToBuffer(color, readback, &region, 1);
        cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                           AccessFlag::TransferWrite, AccessFlag::HostRead);
        TEST_ASSERT(cmd->End() && cmd->Submit(0) && cmd->WaitForCompletion(), "Complete reflection readback");
        device.DestroyCommandBuffer(handle);
    }
    const auto* data = device.MapBuffer(readback, 0, sizeof(frames));
    TEST_ASSERT(data, "Map reflection captures");
    std::memcpy(frames, data, sizeof(frames));
    device.UnmapBuffer(readback);
    device.DestroyBuffer(readback);
    device.DestroyTexture(color);
    if (const char* root = std::getenv("PRIMAL_BATCH_DRAW_DIR"); root && *root) {
        const auto dir = std::filesystem::path(root) / (device.GetPlatform() == RHIPlatform::Metal ? "metal" : "vulkan");
        constexpr const char* names[] = {"mirror-single.rgba16f", "mirror-paged.rgba16f",
                                         "mirror-clipped.rgba16f", "mirror-empty.rgba16f"};
        for (u32 i = 0; i < std::size(frames); ++i) {
            std::ofstream file(dir / names[i], std::ios::binary);
            file.write(reinterpret_cast<const char*>(frames[i].data()), sizeof(frames[i]));
            file.close();
            TEST_ASSERT(file.good(), "Save reflection color");
        }
    }
    constexpr u16 one = 0x3c00; // binary16
    constexpr Pixel red{one, 0, 0, one}, blue{0, 0, one, one}, clear{0, 0, 0, one};
    constexpr u32 center = H / 2 * W + W / 2;
    TEST_ASSERT(frames[0] == frames[1], "All reflection texels match the single draw");
    TEST_ASSERT(frames[1][center] == red && frames[1][center + W / 8] == red &&
                frames[1][center - W / 8] == blue, "Near red wins the overlap and far blue remains visible on the left");
    TEST_ASSERT(frames[2][center] == blue && frames[2][center + W / 8] == clear,
                "Clipping at z = -1 removes the near sphere and reveals the far sphere");
    for (const auto& pixel : frames[3])
        TEST_ASSERT(pixel == clear, "Empty reflection clears every previous page");
    return TestResult::Passed;
}

// ============================================================================
// Test 3: GPUCullingPipeline + GPUDrivenDrawPipeline end-to-end smoke
// ============================================================================
//
// T4.6.5 part 18 — first runtime exercise of the full Nanite visibility
// pipeline on Vulkan. Builds a synthetic scene (1 sphere via create_sphere_mesh
// → cluster::create → RenderProxy → RenderScene → RenderSceneSnapshot), then
// prepares the live meshlet map, runs culling with HZB occlusion, then
// runs gpuDraw.Execute (meshlet binning + VisibilityBuffer raster).
// Verifies indirect_args_buffer is non-zero (≥1 draw call enqueued) and that
// the whole path completes with zero validation errors.
//
// Init order mirrors TestDawnForwardRenderer::InitializeMeshletPipeline:
//   1. device
//   2. NaniteResourceManager.Initialize(device)  ← CRITICAL: before cluster::create
//   3. cluster::create({geom_id}, entity)        ← registers resource with manager
//   4. snapshot.Rebind(scene)                     ← walks proxies, reads cluster data
//   5. gpuDraw.Initialize + cull.Initialize + cross-wire
//   6. gpuDraw.TryUpdateGeometryData + snapshot.UploadToGPUBuffers
//   7. cull.Execute + gpuDraw.Execute

static TestResult TestGPUCullingPageDraw(RHIPlatform platform, DrawFixture mode = DrawFixture::Page) {
    const bool instanceStride = mode == DrawFixture::InstanceStride;
    const bool batchDraw = mode == DrawFixture::Batches;
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(platform) && fx.base->GetPlatform() == platform, "page fixture device init");
    if (platform != RHIPlatform::Vulkan) {
        const auto& info = fx.base->GetDeviceInfo();
        TEST_ASSERT(info.adapterKind == AdapterKind::Hardware && info.deviceName[0] && fx.base->IsValid(),
                    "page fixture requires a physical GPU");
        PRIMAL_LOG_STREAM(Info, "Render") << "[P1PageDevice] backend="
            << (platform == RHIPlatform::Metal ? "metal" : "d3d12")
            << " hardware=1 adapter=" << info.deviceName << std::endl;
    }

    if (batchDraw) TEST_ASSERT(CheckTriangleSDF(*fx.base) == TestResult::Passed, "global SDF triangle");

    constexpr u32 W = 64, H = 64;

    // 1. NaniteResourceManager — MUST be initialized before cluster::create,
    // otherwise GetOrCreateResource returns nullptr and instances end up with
    // cluster_count=0 (silent no-op in UpdateGeometryData).
    auto& resourceManager = NaniteResourceManager::Get();
    TEST_ASSERT(resourceManager.Initialize(fx.base),
                "NaniteResourceManager::Initialize");

    // 2. Synthetic sphere mesh via procedural mesh generator.
    // create_sphere_mesh → register_mesh_asset → returns geometry_content_id.
    // segments=16, rings=12 = 192 triangles, well above kMeshletMaxTriangles floor.
    id::id_type geom_id = content::create_sphere_mesh(1.0f, 16, 12);
    TEST_ASSERT(geom_id != id::invalid_id, "create_sphere_mesh");
    RHIMeshAsset sphere{};
    TEST_ASSERT(content::get_rhi_mesh_asset(content::get_rhi_mesh_id(geom_id), sphere), "registered sphere");
    for (u32 axis = 0; axis < 3; ++axis) {
        TEST_ASSERT(sphere.sdf.resolution[axis] == 0 &&
                    std::abs(sphere.sdf.bounds_min[axis] + 1.f) < 1e-5f &&
                    std::abs(sphere.sdf.bounds_max[axis] - 1.f) < 1e-5f,
                    "procedural bounds without baked volume");
    }

    // 3. Game entity + cluster component.
    transform::init_info tfInfo{};
    tfInfo.rotation[0] = 0.0f;  // identity quaternion {x,y,z,w}
    tfInfo.rotation[1] = 0.0f;
    tfInfo.rotation[2] = 0.0f;
    tfInfo.rotation[3] = 1.0f;
    tfInfo.scale[0] = 1.0f;
    tfInfo.scale[1] = 1.0f;
    tfInfo.scale[2] = 1.0f;
    game_entity::entity_info entInfo{};
    entInfo.transform = &tfInfo;
    game_entity::entity entity = game_entity::create(entInfo);
    TEST_ASSERT(entity.is_valid(), "game_entity::create");

    cluster::init_info clusterInfo{};
    clusterInfo.geometry_content_id = geom_id;
    cluster::component clusterComp = cluster::create(clusterInfo, entity);
    TEST_ASSERT(clusterComp != id::invalid_id, "cluster::create");

    // 4. RenderScene with directional light + 1 proxy.
    RenderScene scene;
    RenderLight light;
    light.type = LightType::Directional;
    light.direction = v3{0.0f, -1.0f, 0.0f};
    light.color = v3{1.0f, 1.0f, 1.0f};
    light.intensity = 1.0f;
    scene.AddLight(light);

    RenderProxy proxy = RenderProxy::Create(entity.get_id(), clusterComp,
                                            id::invalid_id);
    // The stride test uses disjoint copies. For batching, register the nearer
    // sphere first and leave the right side of the second sphere exposed.
    game_entity::entity second;
    cluster::component secondCluster = id::invalid_id;
    auto addSphere = [&](RenderProxy& sphere, float x, float z) {
        sphere.transform = make_identity_m4x4();
        set_elem(sphere.transform, 3, 0, x);
        set_elem(sphere.transform, 3, 2, z);
        sphere.worldAABB = rhi::AABB(v3{x - 1.0f, -1.0f, z - 1.0f},
                                     v3{x + 1.0f,  1.0f, z + 1.0f});
        scene.AddProxy(sphere);
    };
    if (batchDraw) proxy.materialId = 0;
    addSphere(proxy, batchDraw ? -0.55f : instanceStride ? -1.25f : 0.0f, 0.0f);
    if (instanceStride || batchDraw) {
        second = game_entity::create(entInfo);
        TEST_ASSERT(second.is_valid(), "second sphere entity");
        secondCluster = cluster::create(clusterInfo, second);
        TEST_ASSERT(secondCluster != id::invalid_id, "second sphere cluster");
        auto other = RenderProxy::Create(second.get_id(), secondCluster, id::invalid_id);
        if (batchDraw) other.materialId = 1;
        addSphere(other, batchDraw ? 0.65f : 1.25f, batchDraw ? -2.0f : 0.0f);
    }

    // 5. View + projection matrices (camera at z=+5 looking at origin).
    // Right-handed view space (matches Stage1 frustum shader at
    // GPUCullingPipeline.wgsl:230-232: "camera looks down -Z, visible objects
    // have negative Z"). view_matrix must put the sphere at view_z=-5, so the
    // translation column is -5 (inverse of camera world position). With the
    // prior +5 sign the sphere landed behind the camera, Stage1 correctly
    // marked is_visible=0, and Stage4 with ForcePassAll=false skipped it.
    m4x4 viewMat = make_identity_m4x4();
    set_elem(viewMat, 3, 2, -5.0f);
    // T4.6.5 part 22.1: projection uses right-handed Vulkan/Metal convention
    // (NDC z [0,1], camera looks down -Z). P[3][2] = -1 so clip.w = -view.z,
    // which is positive for visible points (view.z negative). The prior
    // +1 sign produced clip.w < 0 for all sphere vertices → clipped by GPU,
    // empty visibility_buffer_, all-background resolve. The HZB occlusion
    // test passes anyway because the shader defensively returns "visible"
    // when clip.w <= 0 (GPUCullingPipeline.wgsl:458-460), but rasterization
    // has no such out — vertices are simply clipped.
    m4x4 projMat{};
    std::memset(&projMat, 0, sizeof(projMat));
    constexpr float pi = 3.14159265358979323846f;
    float fov = 60.0f * (pi / 180.0f);
    float aspect = float(W) / float(H);
    float f = 1.0f / std::tan(fov * 0.5f);
    set_elem(projMat, 0, 0, f / aspect);
    set_elem(projMat, 1, 1, f);
    set_elem(projMat, 2, 2, 50.0f / (0.1f - 100.0f));
    set_elem(projMat, 2, 3, -1.0f);
    set_elem(projMat, 3, 2, -(0.1f * 100.0f) / (0.1f - 100.0f));
    if (batchDraw) projMat = rhi::math::CreatePerspectiveMatrix(fov, aspect, 0.1f, 100.0f);

    // 6. RenderSceneSnapshot — walks proxies, resolves cluster components,
    // builds InstanceData + ClusterRef GPU buffers.
    RenderSceneSnapshot snap;
    TEST_ASSERT(snap.Initialize(fx.base, /*instance_cap=*/10,
                                 /*cluster_cap=*/100),
                "snapshot.Initialize");
    TEST_ASSERT(snap.Rebind(scene), "snapshot.Rebind");
    std::cout << "[TestGPUCulling] snapshot.InstanceCount="
              << snap.GetInstanceCount()
              << " ClusterRefCount=" << snap.GetClusterRefCount() << std::endl;
    TEST_ASSERT(snap.GetInstanceCount() >= 1, "snapshot has 1+ instance");

    // 6b. Depth texture + HZBSystem for occlusion culling.
    // Mip zero is a 1:1 copy. The first clear and subsequent GBuffer depths
    // must both match the HZB dimensions.
    TextureDesc depthDesc{
        {W, H, 1}, 1, 1,
        DataFormat::D32_Float,
        TextureType::Texture2D,
        TextureUsage::DepthStencil | TextureUsage::CopyDest | TextureUsage::CopySource | TextureUsage::ShaderResource,
        GPUMemoryUsage::Static,
        "Test3_HZBDepth"
    };
    ResourceHandle depthTex = fx.base->CreateTexture(depthDesc);
    TEST_ASSERT(depthTex != handles::INVALID_RESOURCE, "CreateTexture depthTex");

    HZBSystem hzb;
    HZBSystem::Config hzbCfg{};
    hzbCfg.max_width = W;
    hzbCfg.max_height = H;
    hzbCfg.min_mip_size = 8;
    hzbCfg.enable_compression = false;
    hzbCfg.generate_on_gpu = true;
    TEST_ASSERT(hzb.Initialize(fx.base, hzbCfg), "HZBSystem::Initialize");

    // 7. Pipeline initialization + cross-wiring.
    GPUDrivenDrawPipeline& gpuDraw = GPUDrivenDrawPipeline::Get();
    VisibilityBufferConfig visCfg{};
    visCfg.width = W;
    visCfg.height = H;
    visCfg.format = DataFormat::R32_UInt;
    visCfg.enable_depth = true;
    TEST_ASSERT(gpuDraw.Initialize(fx.base, BinningConfig{}, visCfg),
                "GPUDrivenDrawPipeline::Initialize");

    ResourceHandle materials = handles::INVALID_RESOURCE;
    ResourceHandle texel = handles::INVALID_RESOURCE;
    if (batchDraw) {
        gpuDraw.SetRenderMode(GPURenderMode::Hybrid);
        gpuDraw.SetJitterEnabled(false);
        constexpr u32 none = 0xFFFFFFFFu;
        const GPUMaterialRegistry::MaterialData tints[] = {
            {0, none, none, {1, 0, 0}, 0, 1, 1, {1, 1}, 0},
            {0, none, none, {0, 0, 1}, 0, 1, 1, {1, 1}, 0},
        };
        BufferDesc desc{};
        desc.size = sizeof(tints);
        desc.type = BufferType::Structured;
        desc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
        desc.memoryUsage = platform == RHIPlatform::Metal ? GPUMemoryUsage::Unknown : GPUMemoryUsage::Dynamic;
        desc.name = "NaniteBatchMaterials";
        materials = fx.base->CreateBuffer(desc);
        TEST_ASSERT(materials != handles::INVALID_RESOURCE, "Create batch materials");
        auto* dst = fx.base->MapBuffer(materials);
        TEST_ASSERT(dst, "Map batch materials");
        std::memcpy(dst, tints, sizeof(tints));
        fx.base->UnmapBuffer(materials);
        gpuDraw.SetMaterialDataBuffer(materials);

        // Populate the pipeline's 1x1 placeholder so both shaders sample white
        // before tinting, independent of backend-specific missing-texture colors.
        desc.size = 256;
        desc.type = BufferType::Raw;
        desc.bindFlags = static_cast<u32>(BufferUsageFlags::TransferSrc);
        desc.memoryUsage = GPUMemoryUsage::Staging;
        desc.name = "NaniteBatchWhite";
        texel = fx.base->CreateBuffer(desc);
        TEST_ASSERT(texel != handles::INVALID_RESOURCE, "Create albedo staging buffer");
        dst = fx.base->MapBuffer(texel);
        TEST_ASSERT(dst, "Map albedo staging buffer");
        std::memset(dst, 0xFF, desc.size);
        fx.base->UnmapBuffer(texel);
    }

    GPUCullingPipeline& cull = GPUCullingPipeline::Get();
    CullingConfig cullCfg{};
    cullCfg.enable_occlusion_culling = true;  // T4.6.5 part 22.1: real HZB occlusion
    cullCfg.enable_lod_selection = false;
    cullCfg.enable_streaming_feedback = false;
    TEST_ASSERT(cull.Initialize(fx.base, cullCfg),
                "GPUCullingPipeline::Initialize");

    // The first merged upload precedes lazy creation of the traversal PSOs.
    if (std::getenv("PRIMAL_TEST_GEO_AUDIT"))
        TEST_ASSERT(cull.DagTraversalEnabled(), "First upload must allow streamed DAG geometry");
    cull.SetGPUDrawPipeline(&gpuDraw);
    // ForcePassAll=false runs the real Stage1 (near/far frustum) + Stage4
    // (per-instance visibility check) + Stage5 (HZB occlusion) pipeline.
    // Sphere at view_z=-5 with HZB cleared to 1.0 (no occluders) survives
    // all three stages.
    cull.SetForcePassAll(false);
    cull.SetHZBSystem(&hzb);      // wire HZB texture to descriptor slot 8
    gpuDraw.SetCullingPipeline(&cull);

    // Match StandardRenderPipeline's full-rebind order. Without this map,
    // the first cull uses fallback bounds and skips the Stage5 dispatch.
    namespace audit = prism::graphics::cpu_stall_audit;
    audit::RunGuard timing(1);
    TEST_ASSERT(gpuDraw.TryUpdateGeometryData(snap, true) && gpuDraw.GetCullingMeshletCount(snap) > 0,
                "Current meshlets and cluster map required before HZB culling");

    if (audit::Flag("PRIMAL_TEST_GEO_AUDIT")) {
        TEST_ASSERT(!audit::state.overflow, "Timing records overflowed");
        if (audit::Timing()) {
            for (const char* stage : {"fast_path", "destroy_old", "asset_lock", "cpu_pack",
                                      "create_buffers", "upload_static", "dag_upload", "replace_instances"}) {
                bool found = false;
                for (u32 i = 0; i < audit::state.count; ++i) {
                    const auto& r = audit::state.records[i];
                    if (std::string("draw_geo.") + stage == r.name)
                        found = r.ms >= 0 && (std::strcmp(stage, "asset_lock") || r.calls);
                }
                TEST_ASSERT(found, stage);
            }
        } else {
            TEST_ASSERT(!audit::state.count, "Disabled timing produced records");
        }
    }
    timing.Finish();

    // 8. Execute: snapshot upload → cull → draw.
    CommandBufferHandle cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    RHICommandBuffer* vcmd = rhi::GetCommandBuffer(cmd);
    TEST_ASSERT(vcmd && vcmd->Reset() && vcmd->Begin(), "Begin");

    TEST_ASSERT(snap.UploadToGPUBuffers(vcmd), "Upload page fixture snapshot");
    if (batchDraw) {
        BufferTextureCopyRegion pixel{};
        pixel.bufferRowLength = 64;
        pixel.imageSubresource = {0, 0, 1};
        pixel.imageExtent = {1, 1, 1};
        vcmd->CopyBufferToTexture(texel, gpuDraw.GetAlbedoTextureArray(), &pixel, 1);
    }

    // Render-pass clear depth to 1.0 (far plane = "no occluders present"),
    // then build HZB. HZB stores closest-geometry depth per tile; with depth
    // = far everywhere, Stage5 occlusion test passes for all clusters in frustum.
    // (Clearing to a mid-value like 0.5 false-occludes the sphere which sits at
    // NDC depth ~0.98 with camera at z=5, near=0.1, far=100.)
    RenderPassDesc depthPassDesc{};
    depthPassDesc.depthAttachment.texture = depthTex;
    depthPassDesc.depthAttachment.format = DataFormat::D32_Float;
    depthPassDesc.depthAttachment.loadOp = LoadAction::Clear;
    depthPassDesc.depthAttachment.storeOp = StoreAction::Store;
    depthPassDesc.depthAttachment.clearValue.depth = 1.0f;
    vcmd->BeginRenderPass(depthPassDesc);
    vcmd->EndRenderPass();

    HZBSystem::BuildResult hzbResult = hzb.BuildHZB(depthTex, vcmd, 0,
        HZBSystem::OcclusionSource{projMat * viewMat, snap.GetDepthIdentity()});
    TEST_ASSERT(hzbResult.hzb_texture != handles::INVALID_RESOURCE, "BuildHZB hzb_texture");
    TEST_ASSERT(hzbResult.mip_levels >= 1, "BuildHZB mip_levels >= 1");

    TEST_ASSERT(hzb.HasValidHistory(), "GPU HZB history required");
    bool cullOk = cull.Execute(vcmd, snap, viewMat, projMat, nullptr, 0);
    TEST_ASSERT(cullOk && !cull.IsForcePassAll(), "GPUCullingPipeline::Execute without forced visibility");

    const CullingResults published = cull.GetResults();
    TEST_ASSERT(cull.CanConsumeResults(published, 0), "Same-slot result is ready");
    TEST_ASSERT(!cull.CanConsumeResults(published, 1) && !cull.CanConsumeResults(published, 3),
                "Reject an unrecorded or out-of-range frame slot");
    auto mixed = published;
    mixed.indirect_args_buffer = cull.GetIndirectBuffer(1);
    TEST_ASSERT(!cull.CanConsumeResults(mixed, 0), "Reject mixed indirect args");
    mixed = published;
    mixed.visible_cluster_list_buffer = cull.GetVisibleClusterListBuffer(1);
    TEST_ASSERT(!cull.CanConsumeResults(mixed, 0), "Reject mixed visibility data");

    // T4.6.5 part 22.1 → 07469f3 语义修正:GPUDrivenDrawPipeline 与 GPUCullingPipeline
    // 现在按"同帧同槽"约定工作 —— Stage2/Stage3 用 buffer_index 直接读 cull 本帧
    // 写入的 slot（生产侧 StandardRenderPipeline 对两者传同一个 cbIdx；cull 结尾的
    // ComputeShader→DrawIndirect|VertexInput 内存屏障保证同帧可见性）。旧的
    // (cbIdx+N-1)%N 上一帧轮转读法已废弃:若按旧约定传 cull(0)+gpuDraw(1)，
    // Stage2 会读 slot 1 —— 一个从未被写过的空槽，DrawIndirect 拿到
    // vertexCount=0，光栅输出为空（本测试此前长期失败的根因，非 MoltenVK 问题）。
    bool drawOk = gpuDraw.Execute(vcmd, snap, viewMat, projMat,
                                   cull.GetResults(), /*frame=*/0, /*cbIdx=*/0);
    TEST_ASSERT(drawOk, "GPUDrivenDrawPipeline::Execute");

    // T4.6.5 part 23: ResolveVisibilityBuffer is now auto-called at the end of
    // Execute(). Stage2 rasterized meshlets into visibility_buffer_ (R32_UINT
    // packed meshlet_id/primitive_id); Execute's auto-resolve decodes that +
    // depth into RGBA8 colors. Non-background pixels in the readback prove
    // Stage2 actually rasterized visible geometry.

    TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(),
                "Submit cull + draw");
    gpuDraw.CompleteStage3Slot(0, vcmd);
    fx.base->DestroyCommandBuffer(cmd);

    // 9. Verify indirect_args_buffer has ≥1 draw command.
    const CullingResults& results = cull.GetResults();
    TEST_ASSERT(results.indirect_args_buffer != handles::INVALID_RESOURCE,
                "indirect_args_buffer valid");

    const u64 kIndirectArgsSize = 16u * results.draw_command_count;
    BufferDesc readbackDesc{};
    readbackDesc.size = kIndirectArgsSize;
    readbackDesc.type = BufferType::Raw;
    readbackDesc.memoryUsage = GPUMemoryUsage::Readback;
    readbackDesc.name = "CullIndirect_Readback";
    ResourceHandle readback = fx.base->CreateBuffer(readbackDesc);
    TEST_ASSERT(readback != handles::INVALID_RESOURCE, "CreateBuffer readback");

    cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    vcmd = rhi::GetCommandBuffer(cmd);
    TEST_ASSERT(vcmd && vcmd->Reset() && vcmd->Begin(), "Begin readback");

    // The smoke reads the indirect buffer even when culling diagnostics are
    // disabled. This buffer dependency must not rely on a diagnostic copy.
    vcmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                        AccessFlag::ShaderWrite, AccessFlag::TransferRead);

    vcmd->CopyBuffer(results.indirect_args_buffer, readback,
                     /*srcOffset=*/0, /*dstOffset=*/0, /*size=*/kIndirectArgsSize);
    vcmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                        AccessFlag::TransferWrite, AccessFlag::HostRead);

    TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(),
                "Submit readback");
    fx.base->DestroyCommandBuffer(cmd);

    // Inspect first VkDrawIndirectCommand:
    //   u32 index_count_per_instance;
    //   u32 instance_count;
    //   u32 first_index;
    //   s32 vertex_offset;
    //   u32 first_instance;
    u32* mapped = static_cast<u32*>(fx.base->MapBuffer(readback, 0, readbackDesc.size));
    TEST_ASSERT(mapped != nullptr, "MapBuffer readback");
    u32 index_count = mapped[0];
    u32 instance_count = 0;
    for (u32 b = 0; b < results.draw_command_count; ++b) {
        TEST_ASSERT(mapped[4*b+3] == instance_count, "bucket prefix");
        instance_count += mapped[4*b+1];
    }
    std::cout << "[TestGPUCulling] indirect[0]: index_count=" << index_count
              << " instance_count=" << instance_count << std::endl;
    fx.base->UnmapBuffer(readback);

    TEST_ASSERT(instance_count >= 1, "indirect args non-zero instance_count");

    const auto shutdownFixture = [&] {
        fx.base->DestroyBuffer(readback);
        gpuDraw.Shutdown();
        if (batchDraw) {
            fx.base->DestroyBuffer(materials);
            fx.base->DestroyBuffer(texel);
        }
        cull.Shutdown();
        hzb.Shutdown();
        fx.base->DestroyTexture(depthTex);
        snap.Shutdown();
        if (second.is_valid()) {
            cluster::remove(secondCluster);
            game_entity::remove(second.get_id());
        }
        cluster::remove(clusterComp);
        game_entity::remove(entity.get_id());
        resourceManager.Shutdown();
        content::destroy_resource(geom_id, content::asset_type::mesh);
    };

    if (batchDraw) {
        auto result = CheckBatchedDraw<W, H>(*fx.base, cull, hzb, gpuDraw, snap, scene, viewMat, projMat, depthTex);
        if (result == TestResult::Passed)
            result = CheckCardCapture<W, H>(*fx.base, gpuDraw, snap, viewMat, projMat, depthTex);
        if (result == TestResult::Passed)
            result = CheckReflectionPages<W, H>(*fx.base, gpuDraw, snap, viewMat, projMat, depthTex);
        shutdownFixture();
        TEST_ASSERT(fx.base->WaitIdleConfirmed() && fx.base->IsValid(), "Batch fixture drain");
        TEST_ASSERT(instance_count == 6, "Reference draw includes six visible clusters");
        return result;
    }

    utl::vector<u32> baselineVis(W * H);
    utl::vector<u32> baselineAlbedo(W * H);

    // 9a. T4.6.5 part 22.1: read back visibility_buffer_ directly to verify
    // Stage2 rasterized geometry. R32_UInt = 4 bytes/pixel. The buffer is
    // cleared to 0 by the visibility render pass; non-zero u32s indicate
    // meshlet fragments were written. Also read final_color_texture_ for
    // Stage3 comparison — both should show non-trivial content.
    {
        ResourceHandle visTex = gpuDraw.GetVisibilityBuffer();
        constexpr u64 kVisBytes = (u64)W * H * 4;
        BufferDesc visRbDesc{};
        visRbDesc.size = kVisBytes;
        visRbDesc.type = BufferType::Raw;
        visRbDesc.memoryUsage = GPUMemoryUsage::Readback;
        visRbDesc.name = "VisBuffer_Readback";
        ResourceHandle visRb = fx.base->CreateBuffer(visRbDesc);
        TEST_ASSERT(visRb != handles::INVALID_RESOURCE, "CreateBuffer visRb");

        cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
        vcmd = rhi::GetCommandBuffer(cmd);
        TEST_ASSERT(vcmd && vcmd->Reset() && vcmd->Begin(), "Begin vis readback");
        BufferTextureCopyRegion visRegion{};
        visRegion.imageSubresource = { 0, 0, 1 };
        visRegion.imageExtent = { W, H, 1 };
        vcmd->CopyTextureToBuffer(visTex, visRb, &visRegion, 1);
        vcmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                            AccessFlag::TransferWrite, AccessFlag::HostRead);
        TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(),
                    "Submit vis readback");
        fx.base->DestroyCommandBuffer(cmd);

        u32 nonZero = 0;
        u32* visMapped = static_cast<u32*>(fx.base->MapBuffer(visRb, 0, kVisBytes));
        if (visMapped) {
            std::memcpy(baselineVis.data(), visMapped, kVisBytes);
            for (u64 i = 0; i < kVisBytes / 4; ++i) {
                if (visMapped[i] != 0) ++nonZero;
            }
            std::cout << "[TestGPUCulling] visibility_buffer_ non-zero u32s: "
                      << nonZero << "/" << (kVisBytes / 4) << std::endl;
            fx.base->UnmapBuffer(visRb);
        }
        fx.base->DestroyBuffer(visRb);
        if (instanceStride) {
            u32 left = 0, right = 0, gap = 0;
            for (u32 y = 0; y < H; ++y) {
                for (u32 x = 0; x < W; ++x) {
                    if (!baselineVis[y * W + x]) continue;
                    if (x < W / 2 - 2) ++left;
                    else if (x >= W / 2 + 2) ++right;
                    else ++gap;
                }
            }
            PRIMAL_LOG_STREAM(Info, "Render") << "[P1Instances] count=" << snap.GetInstanceCount()
                << " draw=" << instance_count << " left=" << left << " right=" << right
                << " gap=" << gap << std::endl;
            const bool bothVisible = snap.GetInstanceCount() == 2 && instance_count == 6 &&
                left >= 300 && right >= 300 && !gap;
            shutdownFixture();
            TEST_ASSERT(fx.base->WaitIdleConfirmed() && fx.base->IsValid(), "instance stride drain");
            TEST_ASSERT(bothVisible, "two non-overlapping transformed instances");
            return TestResult::Passed;
        }
        if (!nonZero && platform == RHIPlatform::D3D12) {
            if (!InspectEmptyD3D12Visibility<W, H>(*fx.base, gpuDraw, results)) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[P1PageProbe] readback unavailable" << std::endl;
            }
            shutdownFixture();
        }
        TEST_ASSERT(nonZero > 0, "Stage2 wrote visibility_buffer_ (meshlet fragments)");

        // Also read back final_color_texture_ (Stage3 output) for comparison.
        ResourceHandle finalTex = gpuDraw.GetFinalOutputTexture();
        BufferDesc finalRbDesc{};
        finalRbDesc.size = kVisBytes;  // RGBA16F or RGBA8 = 4 bytes/pixel min
        finalRbDesc.type = BufferType::Raw;
        finalRbDesc.memoryUsage = GPUMemoryUsage::Readback;
        finalRbDesc.name = "FinalColor_Readback";
        ResourceHandle finalRb = fx.base->CreateBuffer(finalRbDesc);
        TEST_ASSERT(finalRb != handles::INVALID_RESOURCE, "CreateBuffer finalRb");

        cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
        vcmd = rhi::GetCommandBuffer(cmd);
        TEST_ASSERT(vcmd && vcmd->Reset() && vcmd->Begin(), "Begin final readback");
        BufferTextureCopyRegion finalRegion{};
        finalRegion.imageSubresource = { 0, 0, 1 };
        finalRegion.imageExtent = { W, H, 1 };
        vcmd->CopyTextureToBuffer(finalTex, finalRb, &finalRegion, 1);
        vcmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                            AccessFlag::TransferWrite, AccessFlag::HostRead);
        TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(),
                    "Submit final readback");
        fx.base->DestroyCommandBuffer(cmd);

        u8* finalMapped = static_cast<u8*>(fx.base->MapBuffer(finalRb, 0, kVisBytes));
        TEST_ASSERT(finalMapped, "map baseline albedo");
        if (finalMapped) {
            std::memcpy(baselineAlbedo.data(), finalMapped, kVisBytes);
            u64 nonZero = 0;
            for (u64 i = 0; i < kVisBytes; ++i) {
                if (finalMapped[i] != 0) ++nonZero;
            }
            std::cout << "[TestGPUCulling] final_color non-zero bytes: "
                      << nonZero << "/" << kVisBytes << std::endl;
            fx.base->UnmapBuffer(finalRb);
        }
        fx.base->DestroyBuffer(finalRb);
    }

    // 9b. T4.6.5 part 20: read back resolve_output_texture_ to verify the resolve
    // compute shader actually wrote pixels. Pattern mirrors TestVulkanCommandBuffer
    // :222-248 (CopyTextureToBuffer + non-zero byte check). The output is RGBA8_UNorm
    // so each pixel is 4 bytes; total size = W*H*4.
    ResourceHandle resolveTex = gpuDraw.GetResolveOutputTexture();
    TEST_ASSERT(resolveTex != handles::INVALID_RESOURCE, "resolve_output_texture valid");

    constexpr u64 kResolveBytes = (u64)W * H * 4;
    BufferDesc resolveRbDesc{};
    resolveRbDesc.size = kResolveBytes;
    resolveRbDesc.type = BufferType::Raw;
    resolveRbDesc.memoryUsage = GPUMemoryUsage::Readback;
    resolveRbDesc.name = "ResolveOutput_Readback";
    ResourceHandle resolveRb = fx.base->CreateBuffer(resolveRbDesc);
    TEST_ASSERT(resolveRb != handles::INVALID_RESOURCE, "CreateBuffer resolveRb");

    cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    vcmd = rhi::GetCommandBuffer(cmd);
    TEST_ASSERT(vcmd && vcmd->Reset() && vcmd->Begin(), "Begin resolve readback");

    BufferTextureCopyRegion region{};
    region.imageSubresource = { 0, 0, 1 };  // { baseArrayLayer, mipLevel, layerCount }
    region.imageExtent = { W, H, 1 };
    vcmd->CopyTextureToBuffer(resolveTex, resolveRb, &region, 1);

    TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(),
                "Submit resolve readback");
    fx.base->DestroyCommandBuffer(cmd);

    u8* resolveMapped = static_cast<u8*>(fx.base->MapBuffer(resolveRb, 0, kResolveBytes));
    TEST_ASSERT(resolveMapped != nullptr, "MapBuffer resolveRb");
    if (resolveMapped) {
        bool anyNonZero = false;
        for (u64 i = 0; i < kResolveBytes; ++i) {
            if (resolveMapped[i] != 0) { anyNonZero = true; break; }
        }
        TEST_ASSERT(anyNonZero, "resolve output non-trivial (shader wrote pixels)");
        // T4.6.5 part 22.1: stronger bar — Stage2 rasterized real geometry via
        // the rewritten meshlet-aware vertex puller, so the resolve output
        // should NOT be uniformly background blue (0, 51, 102, 255).
        u32 nonBgCount = 0;
        for (u64 i = 0; i + 3 < kResolveBytes; i += 4) {
            if (resolveMapped[i] != 0   || resolveMapped[i + 1] != 51 ||
                resolveMapped[i + 2] != 102 || resolveMapped[i + 3] != 255) {
                ++nonBgCount;
            }
        }
        std::cout << "[TestGPUCulling] resolve non-background pixels: "
                  << nonBgCount << "/" << (kResolveBytes / 4) << std::endl;
        TEST_ASSERT(nonBgCount >= 1,
                    "resolve output has non-background pixels (Stage2 wrote geometry)");
        fx.base->UnmapBuffer(resolveRb);
    }
    fx.base->DestroyBuffer(resolveRb);

    // 9c. Replay the same indirect command and slot after its fence. Only the
    // meshlet header SSBO changes. A mutated page must change visibility even
    // though the global copy, scene snapshot and culling output are untouched.
    RHIMeshAsset sourceAsset{};
    TEST_ASSERT(content::get_rhi_mesh_asset(content::get_rhi_mesh_id(geom_id), sourceAsset),
                "load sphere source for independent payload comparison");
    SynthesizedMeshlets generated;
    if (sourceAsset.meshlets.empty()) SynthesizeMeshlets(sourceAsset, generated);
    const auto& headers = sourceAsset.meshlets.empty() ? generated.meshlets : sourceAsset.meshlets;
    const u64 headerBytes = headers.size() * sizeof(RHIMeshlet);
    TEST_ASSERT(headerBytes && headers.size() == gpuDraw.GetTotalMeshletCount(), "source header count");
    const auto digest = card_surface_identity::Hash(headers.data(), headerBytes);
    auto blank = headers;
    for (auto& h : blank) h.triangle_count = 0;
    BufferDesc probeDesc{};
    probeDesc.type = BufferType::Raw;
    probeDesc.memoryUsage = GPUMemoryUsage::Readback;
    // Both R32_UINT visibility and BGRA8 albedo have a 256-byte row.
    // Each D3D12 placed texture footprint starts on a 512-byte boundary.
    static_assert(W * sizeof(u32) % 256 == 0 && kResolveBytes % 512 == 0);
    const u64 pixelStart = (headerBytes + 511) & ~u64(511);
    probeDesc.size = pixelStart + 2 * kResolveBytes;
    probeDesc.name = "P1_NanitePayloadAndDraw";
    const auto probe = fx.base->CreateBuffer(probeDesc);
    TEST_ASSERT(probe != handles::INVALID_RESOURCE, "allocate P1 readback");

    for (u32 variant = 0; variant < 3; ++variant) {
        const bool lazy = variant != 0;
        const bool multiPage = variant == 2;
        RHIResourceLedger ledger;
        NaniteStreamingManager stream;
        stream.SetResourceLedger(&ledger);
        NaniteStreamingConfig streamConfig{};
        streamConfig.on_demand_page_pool = lazy;
        streamConfig.enable_meshlet_page_draw = true;
        // Preserve the two default-geometry runs and their ten receipt lines.
        // Replay the same sphere and its negative control across a deliberately
        // small page boundary, without changing a shader or a draw command.
        if (multiPage) {
            streamConfig.page_size_bytes = sizeof(RHIMeshlet);
            streamConfig.page_pool_size_bytes = ((headerBytes + 255) / 256 + 1) * 256;
        }
        const auto pages = u32((headerBytes + streamConfig.page_size_bytes - 1) / streamConfig.page_size_bytes);
        TEST_ASSERT(multiPage ? pages > 1 : pages == 1, "exercise both page geometries");
        TEST_ASSERT(stream.Initialize(fx.base, streamConfig), "initialize real page manager");
        const auto& owner = ledger.GetOwnerStats(ResourceOwner::Nanite);
        const u64 emptyBytes = owner.liveBytes;
        TEST_ASSERT(stream.IsPagePoolAllocated() == !lazy &&
                    emptyBytes == (lazy ? 0 : streamConfig.page_pool_size_bytes), "empty pool allocation policy");
        u32 firstVisible = 0;
        u64 firstOffset = 0;
        ResourceHandle firstPool = handles::INVALID_RESOURCE;
        // Only the tiny multi-page pool gets a sixth, independent lifetime probe.
        for (u32 step = 0; step < (multiPage ? 6u : 5u); ++step) {
            const bool detach = step == 5;
            // Initial draw, repeat, negative control, restoration, new scene.
            const bool negative = step == 2;
            const u64 ticket = step + 1;
            const auto* expected = negative ? blank.data() : headers.data();
            if (negative || step == 3) {
                TEST_ASSERT(fx.base->UpdateBufferData(firstPool, expected, headerBytes, firstOffset),
                            "mutate only the already submitted page");
            }
            if (step == 4) {
                TEST_ASSERT(stream.BeginSceneUnload(step, 0, 0) && !owner.retiringHandles &&
                            !owner.liveHandles, "drain the first generation");
                TEST_ASSERT(stream.SetOnDemandPagePoolEnabled(lazy, step), "rebind scene");
            }
            cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
            vcmd = rhi::GetCommandBuffer(cmd);
            TEST_ASSERT(vcmd && vcmd->Reset() && vcmd->Begin(), "begin page draw");
            TEST_ASSERT(gpuDraw.Execute(vcmd, snap, viewMat, projMat, results, step, 0, &stream),
                        "execute meshlet page draw");
            ClusterPageInfo info{};
            TEST_ASSERT(stream.GetMeshletTableInfo(geom_id, info) && info.payload_bytes == headerBytes &&
                        info.page_count == pages && info.payload_checksum == digest &&
                        !stream.IsClusterResident(geom_id, 0), "table extent and isolated cluster key");
            const auto pool = stream.GetPagePoolBuffer();
            const u64 offset = u64(info.page_index) * streamConfig.page_size_bytes;
            TEST_ASSERT(offset && offset % 256 == 0 && offset + headerBytes <= streamConfig.page_pool_size_bytes,
                        "aligned and bounded payload");
            if (!step) {
                firstPool = pool;
                firstOffset = offset;
            } else if (step < 4) {
                TEST_ASSERT(firstPool == pool && firstOffset == offset &&
                            stream.GetStats().logical_page_alloc_count == pages, "duplicate uses original span");
            }
            TEST_ASSERT(info.pool_generation == (step >= 4 ? 2u : 1u), "generation tracks scene");
            // Rotate the readback layout for the extra draw. Stale step-4
            // pixels cannot stand in for a completed copy. All texture
            // placements still satisfy D3D12's 512-byte alignment.
            const u64 headerStart = detach ? 2 * kResolveBytes : 0;
            const u64 visStart = detach ? 0 : pixelStart;
            vcmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Transfer,
                                AccessFlag::TransferWrite, AccessFlag::TransferRead);
            vcmd->CopyBuffer(pool, probe, offset, headerStart, headerBytes);
            BufferTextureCopyRegion pixels{};
            pixels.imageSubresource = {0, 0, 1};
            pixels.imageExtent = {W, H, 1};
            pixels.bufferOffset = visStart;
            vcmd->CopyTextureToBuffer(gpuDraw.GetVisibilityBuffer(), probe, &pixels, 1);
            pixels.bufferOffset += kResolveBytes;
            vcmd->CopyTextureToBuffer(gpuDraw.GetFinalOutputTexture(), probe, &pixels, 1);
            vcmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                                AccessFlag::TransferWrite, AccessFlag::HostRead);
            TEST_ASSERT(vcmd->End(), "end page draw");
            // Never unwind through fixture cleanup with an unconfirmed submit.
            if (!vcmd->Submit(0) || !stream.OnDrawSubmitted(step, 0, ticket) ||
                stream.VerifyMeshletTableForDraw(geom_id, ticket)) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[P1Page] unconfirmed page submission" << std::endl;
                std::_Exit(7);
            }
            const auto poolId = stream.GetPagePoolLedgerHandle();
            const auto& events = ledger.GetEvents();
            const auto useCount = events.size();
            u64 retainedBytes = 0;
            if (detach) {
                // No caller-supplied retirement ticket. The pool must retain
                // the sixth draw, even though upload 5 was already completed.
                if (!stream.GetMeshletTableInfo(geom_id, info) || info.upload_ticket != ticket - 1 ||
                    info.last_draw_ticket != ticket || info.last_use_ticket != ticket ||
                    !stream.BeginSceneUnload(step, 0, 0) || stream.IsPagePoolAllocated() ||
                    owner.liveHandles || owner.liveBytes || owner.retiringHandles != 1 ||
                    owner.retiringBytes != streamConfig.page_pool_size_bytes ||
                    stream.GetStats().retiring_pool_count != 1 ||
                    !fx.base->GetBufferByteSize(pool, retainedBytes) || retainedBytes < owner.retiringBytes ||
                    !useCount || events.size() != useCount + 1) {
                    PRIMAL_LOG_STREAM(Error, "Render") << "[P1Page] detached pool lost before completion" << std::endl;
                    std::_Exit(7);
                }
            }
            if (!vcmd->WaitForCompletion()) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[P1Page] page fence completion unknown" << std::endl;
                std::_Exit(7);
            }
            gpuDraw.CompleteStage3Slot(0, vcmd);
            stream.OnFenceCompleted(ticket, step);
            fx.base->DestroyCommandBuffer(cmd);
            if (detach) {
                TEST_ASSERT(events.size() == useCount + 2 && !owner.liveHandles && !owner.liveBytes &&
                            !owner.retiringHandles && !owner.retiringBytes && !stream.GetStats().retiring_pool_count,
                            "retire detached page only after command completion");
                const auto matches = [&](const ResourceLedgerEvent& event, ResourceLedgerEventKind kind) {
                    return event.kind == kind && event.owner == ResourceOwner::Nanite &&
                        event.handleId == poolId && event.generation == info.pool_generation &&
                        event.backingId == pool && event.bytes == streamConfig.page_pool_size_bytes &&
                        event.frame == step && event.frameSlot == 0 && event.completionTicket == ticket;
                };
                TEST_ASSERT(matches(events[useCount - 1], ResourceLedgerEventKind::LastUseSubmit) &&
                            matches(events[useCount], ResourceLedgerEventKind::LogicalRelease) &&
                            matches(events[useCount + 1], ResourceLedgerEventKind::RetireCompleted),
                            "matching page identity and last-use, detach and completion tickets");
            } else {
                TEST_ASSERT(stream.VerifyMeshletTableForDraw(geom_id, ticket) &&
                            stream.GetMeshletTableInfo(geom_id, info) && info.last_draw_ticket == ticket &&
                            info.upload_ticket == (step == 4 ? ticket : 1), "certified page draw");
            }
            const auto* read = static_cast<const u8*>(fx.base->MapBuffer(probe, 0, probeDesc.size));
            TEST_ASSERT(read, "map payload and draw output");
            const bool exact = std::memcmp(read + headerStart, expected, headerBytes) == 0;
            const auto* visibility = reinterpret_cast<const u32*>(read + visStart);
            u32 visible = 0;
            for (u32 i = 0; i < W * H; ++i) visible += visibility[i] != 0;
            const bool sameVisibility = !std::memcmp(visibility, baselineVis.data(), kResolveBytes);
            const bool sameAlbedo = !std::memcmp(read + visStart + kResolveBytes, baselineAlbedo.data(), kResolveBytes);
            bool emptyAlbedo = true;
            if (negative) {
                const auto* color = read + visStart + kResolveBytes;
                for (u32 i = 0; i < W * H; ++i) {
                    const auto* bgra = color + 4 * i;
                    emptyAlbedo &= !bgra[0] && !bgra[1] && !bgra[2] && bgra[3] == 255;
                }
            }
            const u64 readDigest = card_surface_identity::Hash(read + headerStart, headerBytes);
            fx.base->UnmapBuffer(probe);
            TEST_ASSERT(exact, "page must match actual asset or injected bytes");
            TEST_ASSERT(negative ? (visible == 0 && !sameVisibility && !sameAlbedo && emptyAlbedo) : (visible > 0 && sameVisibility && sameAlbedo),
                        "visibility follows mutated page and restores baseline pixels");
            if (detach) {
                PRIMAL_LOG_STREAM(Info, "Render") << "[P1PageDetach] generation=" << info.pool_generation
                    << " upload=" << info.upload_ticket << " draw=" << info.last_draw_ticket
                    << " release=" << events[useCount].completionTicket
                    << " completed=" << events[useCount + 1].completionTicket
                    << " pool_bytes=" << events[useCount].bytes << " retained_bytes=" << retainedBytes
                    << " remaining=" << owner.retiringHandles << " readback_digest=" << readDigest
                    << " visible=" << visible << " albedo_equal=" << u32(sameAlbedo) << std::endl;
                continue;
            }
            if (!step) firstVisible = visible;
            if (multiPage) std::cout << "[P1NaniteSpan] pages=" << pages
                                     << " page_size=" << streamConfig.page_size_bytes;
            else std::cout << "[P1Nanite]";
            std::cout << " lazy=" << lazy << " empty_bytes=" << emptyBytes
                      << " step=" << step << " generation=" << info.pool_generation << " page=" << info.page_index
                      << " offset=" << offset << " bytes=" << headerBytes << " source_digest=" << digest
                      << " readback_digest=" << readDigest << " upload=" << info.upload_ticket
                      << " draw=" << info.last_draw_ticket << " visible=" << visible << " albedo_equal=" << sameAlbedo
                      << " allocations=" << stream.GetStats().logical_page_alloc_count << std::endl;
        }
        TEST_ASSERT(firstVisible && stream.GetStats().submitted_page_draws >= (multiPage ? 6u : 5u) &&
                    stream.GetStats().logical_page_alloc_count == 2 * pages && !stream.GetStats().page_fallback_count,
                    "real draw statistics");
        TEST_ASSERT(stream.Shutdown() && !owner.liveHandles && !owner.retiringHandles,
                    "page owner empty after drain");
    }
    fx.base->DestroyBuffer(probe);

    // 10. Cleanup. Order matters: pipelines → snapshot → cluster → entity →
    // resourceManager → procedural mesh asset. The cluster::remove path releases
    // the geometry refcount in NaniteResourceManager; the procedural mesh
    // destroy_resource releases the underlying mesh asset (otherwise
    // ~free_list asserts !_size at process exit).

    // Note: previously 7-10 validation errors fired during cull.Execute +
    // gpuDraw.Execute (Bug A: GPUCullingPipeline MemoryBarrier had invalid
    // ShaderRead in dstAccessMask for DrawIndirect/VertexInput stages;
    // Bug B: GPUDrivenDrawPipeline placeholder texture arrays never transitioned
    // UNDEFINED→SHADER_READ_ONLY; Bug C: binding 9 material data descriptor
    // was VK_NULL_HANDLE). All three fixed in T4.6.5 part 18.5. Test now runs
    // zero validation errors and produces valid indirect args (index_count=384
    // instance_count=3 matching ClusterRefCount).
    gpuDraw.SetJitterEnabled(true);
    shutdownFixture();
    v2 staleJitter{};
    TEST_ASSERT(!gpuDraw.IsJitterEnabled() && !gpuDraw.GetLastRasterJitterNDC(5, staleJitter),
                "shutdown must invalidate the raster generation and jitter gate");
    TEST_ASSERT(fx.base->WaitIdleConfirmed() && fx.base->IsValid(), "confirmed page fixture drain");
    PRIMAL_LOG_STREAM(Info, "Render") << "[P1PageDrain] variants=3 draws=15 live=0 retiring=0 detach_draws=1" << std::endl;
    return TestResult::Passed;
}

// ============================================================================
// Registration + main
// ============================================================================

TestResult TestVulkanGPUCullingPipeline_Smoke() {
    return TestGPUCullingPageDraw(RHIPlatform::Vulkan);
}

void RegisterVulkanNaniteSmoke_Tests() {
    auto suite = std::make_shared<TestSuite>("VulkanNaniteSmoke_Tests");
    suite->AddTestCase(TestCase("HZBSystem_Smoke",    TestVulkanHZBSystem_Smoke));
    suite->AddTestCase(TestCase("GlobalSDF_Smoke",    TestVulkanGlobalSDF_Smoke));
    suite->AddTestCase(TestCase("GPUCulling_Smoke",   TestVulkanGPUCullingPipeline_Smoke));
    TestRunner::RegisterTestSuite(suite);
}

int main(int argc, char** argv) {
    if (argc == 1) {
        RegisterVulkanNaniteSmoke_Tests();
    } else if (argc == 2 && (!std::strcmp(argv[1], "--metal-batches") ||
                            !std::strcmp(argv[1], "--vulkan-batches"))) {
        const auto platform = !std::strcmp(argv[1], "--metal-batches") ? RHIPlatform::Metal : RHIPlatform::Vulkan;
        auto suite = std::make_shared<TestSuite>("NativeBatchDraw");
        suite->AddTestCase(TestCase("BatchDraw", [platform]() {
            return TestGPUCullingPageDraw(platform, DrawFixture::Batches);
        }));
        TestRunner::RegisterTestSuite(suite);
    } else if (argc == 2 && (!std::strcmp(argv[1], "--vulkan-instances") ||
                            !std::strcmp(argv[1], "--d3d12-instances"))) {
        const auto platform = !std::strcmp(argv[1], "--vulkan-instances") ? RHIPlatform::Vulkan : RHIPlatform::D3D12;
        auto suite = std::make_shared<TestSuite>("NativeVisibility");
        suite->AddTestCase(TestCase("InstanceStride", [platform]() {
            return TestGPUCullingPageDraw(platform, DrawFixture::InstanceStride);
        }));
        TestRunner::RegisterTestSuite(suite);
    } else if (argc == 2 && (!std::strcmp(argv[1], "--metal-pages") ||
                            !std::strcmp(argv[1], "--d3d12-pages"))) {
        const auto platform = !std::strcmp(argv[1], "--metal-pages") ? RHIPlatform::Metal : RHIPlatform::D3D12;
        auto suite = std::make_shared<TestSuite>("NativePageDraw");
        suite->AddTestCase(TestCase("PayloadAndDraw", [platform]() { return TestGPUCullingPageDraw(platform); }));
        TestRunner::RegisterTestSuite(suite);
    } else {
        return 2;
    }
    const auto runStats = TestRunner::RunAllSuites();
    return runStats.failedTests == 0 ? 0 : 1;
}

#else

int main() {
    std::cout << "Vulkan backend disabled; TestVulkanNaniteSmoke is a no-op." << std::endl;
    return 0;
}

#endif

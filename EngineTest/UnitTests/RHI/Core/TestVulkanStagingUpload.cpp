/**
 * @file TestVulkanStagingUpload.cpp
 * @brief P4c-F4 — StagingAllocator 上传队列验收
 * @details 用例:
 *   1) RollingGradient300Frames — 300 帧连续 staged 上传(每帧 1-2 个子矩形,
 *      直接驱动 allocator API:Allocate + QueueBlit_Texture,Begin 时自动
 *      EncodePendingBlits),第 300 帧 readback 与 CPU 同步计算的期望帧
 *      max-abs-diff ≤ 2/255;第 1 帧写入后不再更新的区域在两帧 readback 间
 *      像素精确一致(验证无 pool 踩踏);零 validation error。
 *   2) OverflowFallback — 帧内单次 >16MB(pool 容量)上传触发 overflow →
 *      FlushBlocking + 一次性路径,数据仍正确。
 *   3) FlushBlockingNoFrameContext — 无帧上下文(资产加载期)手动
 *      Allocate + QueueBlit + FlushBlocking,数据落 GPU 正确。
 */

#include "../../TestFramework.h"
#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHITypes.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "Graphics/RHI/Platforms/Vulkan/VulkanDevice.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanTexture.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanStagingAllocator.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanUploadAudit.h"
#include "Graphics/RenderGraph/LumenCompareCapture.h"
#endif

#include "Utils/ImageCompare.h"
#include <algorithm>

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

using namespace prism::graphics::rhi;
using namespace Engine::Test;
namespace et = EngineTest;

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN

namespace {

struct DeviceFixture {
    RHIDeviceBase* base{nullptr};
    VulkanDevice* vk{nullptr};
    DeviceDesc desc{};
    bool Init() {
        desc.platform = RHIPlatform::Vulkan;
        desc.enableValidation = true;
        desc.enableDebug = true;
        base = CreateRHIDevice(desc);
        if (!base) return false;
        vk = static_cast<VulkanDevice*>(base);
        return true;
    }
    ~DeviceFixture() { if (base) base->Shutdown(); }
};

ResourceHandle MakeTexture(DeviceFixture& fx, u32 w, u32 h, const char* name) {
    TextureDesc td{};
    td.size = {w, h, 1};
    td.mipLevels = 1;
    td.arraySize = 1;
    td.format = DataFormat::RGBA8_UNorm;
    td.type = TextureType::Texture2D;
    td.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest | TextureUsage::CopySource;
    td.memoryUsage = GPUMemoryUsage::Static;
    td.name = name;
    return fx.base->CreateTexture(td);
}

std::vector<u8> ReadbackTexture(DeviceFixture& fx, ResourceHandle tex, u32 w, u32 h) {
    BufferDesc rdesc{};
    rdesc.size = u64(w) * h * 4;
    rdesc.type = BufferType::Raw;
    rdesc.memoryUsage = GPUMemoryUsage::Readback;
    rdesc.name = "StagingReadback";
    ResourceHandle rb = fx.base->CreateBuffer(rdesc);
    if (rb == handles::INVALID_RESOURCE) return {};
    CommandBufferHandle cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    VulkanCommandBuffer* vcmd = fx.vk->GetCommandBuffer(cmd);
    std::vector<u8> out;
    if (vcmd && vcmd->Reset() && vcmd->Begin()) {
        BufferTextureCopyRegion region{};
        region.imageSubresource.mipLevel = 0;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {w, h, 1};
        vcmd->CopyTextureToBuffer(tex, rb, &region, 1);
        if (vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion()) {
            void* mapped = fx.base->MapBuffer(rb, 0, rdesc.size);
            if (mapped) {
                out.resize(size_t(rdesc.size));
                std::memcpy(out.data(), mapped, size_t(rdesc.size));
                fx.base->UnmapBuffer(rb);
            }
        }
    }
    fx.base->DestroyCommandBuffer(cmd);
    fx.base->DestroyBuffer(rb);
    return out;
}

} // anonymous namespace

// ============================================================================
// Case 1: 300 帧滚动渐变 staged 上传
// ============================================================================
TestResult TestRollingGradient300Frames() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");

    constexpr u32 kW = 128, kH = 128;
    constexpr u32 kTile = 16;              // 每帧更新的子矩形 16x16
    constexpr u32 kFrames = 300;
    constexpr u32 kTilesX = kW / kTile;
    constexpr u32 kTilesY = kH / kTile;
    constexpr u64 tileBytes = u64(kTile) * kTile * 4;

    ResourceHandle tex = MakeTexture(fx, kW, kH, "RollingTex");
    TEST_ASSERT(tex != handles::INVALID_RESOURCE, "CreateTexture rolling");
    VulkanTexture* vtex = fx.vk->GetTexture(tex);
    TEST_ASSERT(vtex != nullptr, "GetTexture");

    // CPU shadow — 与 GPU 上传同步更新,作为期望帧
    std::vector<u8> shadow(size_t(kW) * kH * 4, 0);
    for (u32 i = 0; i < kW * kH; ++i) shadow[i * 4 + 3] = 255;

    // 初始化:整图写入 shadow 初值(无帧上下文 → F3 同步路径),
    // 消除"未写入区域 = 未定义内容"的不确定性。
    TEST_ASSERT(vtex->UpdateData(shadow.data(), shadow.size(), 0),
                "initial full-image upload (deterministic base)");

    CommandBufferHandle cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    VulkanCommandBuffer* vcmd = fx.vk->GetCommandBuffer(cmd);
    TEST_ASSERT(vcmd != nullptr, "GetCommandBuffer");

    std::vector<u8> frame1Snapshot;
    u32 seq = 0;  // 连续 tile 序号 — 确定性覆盖全部可更新 tile

    for (u32 f = 0; f < kFrames; ++f) {
        fx.base->BeginFrame();  // 旋转 staging pool

        // 每帧 1-2 个子矩形:tile 索引推进,值 = f 的确定性函数。
        // tile 行限定在 [0, kTilesY-2] — 底部 tile 行(y ∈ [112,128))是从不
        // 更新的保护区,用于第 1 帧 vs 第 300 帧的一致性对照。
        const u32 updates = 1 + (f % 2);
        for (u32 u = 0; u < updates; ++u, ++seq) {
            const u32 tx = seq % kTilesX;
            const u32 ty = (seq / kTilesX) % (kTilesY - 1);
            const u8 r = static_cast<u8>((f * 7 + u * 31) & 0xFF);
            const u8 g = static_cast<u8>((f * 13 + u * 3) & 0xFF);
            const u8 b = static_cast<u8>((f * 29 + u * 11) & 0xFF);

            // CPU shadow
            for (u32 y = 0; y < kTile; ++y) {
                for (u32 x = 0; x < kTile; ++x) {
                    u8* p = &shadow[((ty * kTile + y) * kW + (tx * kTile + x)) * 4];
                    p[0] = r; p[1] = g; p[2] = b; p[3] = 255;
                }
            }
            // staged 上传(currentLayout 用 RHI 跟踪真值 — snapshot 读回等
            // 操作会改变 tracked 状态,本地变量会失真)
            VulkanStagingAllocator& staging = fx.vk->GetStagingAllocator();
            VulkanStagingAllocator::Allocation alloc = staging.Allocate(tileBytes, 256);
            TEST_ASSERT(!alloc.overflow, "staging Allocate (300-frame churn fits in 16MB pool)");
            for (u32 y = 0; y < kTile; ++y) {
                std::memcpy(static_cast<u8*>(alloc.cpuPtr) + y * kTile * 4,
                            &shadow[((ty * kTile + y) * kW + tx * kTile) * 4], kTile * 4);
            }
            staging.QueueBlit_Texture(alloc, vtex->GetNativeImage(),
                                      /*mip=*/0, /*slice=*/0,
                                      /*origin=*/tx * kTile, ty * kTile, 0,
                                      /*extent=*/kTile, kTile, 1,
                                      /*bytesPerRow=*/kTile * 4, /*bytesPerImage=*/0,
                                      vtex->GetCurrentLayout(),
                                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                      VK_IMAGE_ASPECT_COLOR_BIT,
                                      /*texelSize=*/4);
            // 契约:queue 后同步 RHI 层 tracked layout(见 VulkanStagingAllocator.h)
            vtex->SetCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }

        // Begin 自动 EncodePendingBlits(帧首,用户 pass 之前)
        TEST_ASSERT(vcmd->Reset(), "Reset");
        TEST_ASSERT(vcmd->Begin(), "Begin (encodes pending blits)");
        TEST_ASSERT(vcmd->End(), "End");
        TEST_ASSERT(vcmd->Submit(0), "Submit");
        TEST_ASSERT(vcmd->WaitForCompletion(), "WaitForCompletion");

        // 第 1 帧 snapshot(未更新区域对照)
        if (f == 1) {
            frame1Snapshot = ReadbackTexture(fx, tex, kW, kH);
            TEST_ASSERT(!frame1Snapshot.empty(), "frame-1 snapshot readback");
        }
    }
    fx.vk->GetStagingAllocator().FlushBlocking();  // 排干残留(应已空)

    std::vector<u8> finalRB = ReadbackTexture(fx, tex, kW, kH);
    TEST_ASSERT(!finalRB.empty(), "final readback");

    // 主断言:与 CPU 期望帧 max-abs-diff ≤ 2/255
    const int maxDiff = et::MaxAbsDiff(finalRB.data(), shadow.data(), kW, kH);
    std::cout << "[TestVulkanStagingUpload] 300-frame rolling max-abs-diff = " << maxDiff << std::endl;
    if (maxDiff > 2) {
        et::SavePNG("P4cF4_rolling_final.png", finalRB.data(), kW, kH);
        et::SavePNG("P4cF4_rolling_shadow.png", shadow.data(), kW, kH);
        u32 diffTiles[8][8] = {};
        for (u32 y = 0; y < kH; ++y) {
            for (u32 x = 0; x < kW; ++x) {
                const size_t i = (y * kW + x) * 4;
                if (std::abs(int(finalRB[i]) - int(shadow[i])) > 2 ||
                    std::abs(int(finalRB[i + 1]) - int(shadow[i + 1])) > 2) {
                    ++diffTiles[y / kTile][x / kTile];
                }
            }
        }
        for (u32 ty = 0; ty < 8; ++ty) {
            std::cout << "  tileRow " << ty << ": ";
            for (u32 tx = 0; tx < 8; ++tx) std::cout << (diffTiles[ty][tx] ? 'X' : '.');
            std::cout << std::endl;
        }
    }
    TEST_ASSERT(maxDiff <= 2, "final frame matches CPU-computed expectation within 2/255");

    // 未更新区域:底部 tile 行(y ∈ [112,128))从不更新 — 第 1 帧与第 300 帧
    // 的 readback 必须逐字节相等,且等于初始值(0,0,0,255)。
    const u32 guardY = (kTilesY - 1) * kTile;
    u32 mismatched = 0;
    for (u32 y = guardY; y < kH; ++y) {
        for (u32 x = 0; x < kW; ++x) {
            const size_t i = (y * kW + x) * 4;
            // 保护区从未被写:期望值即初始(0,0,0,255),两帧快照须一致且等于初值
            if (finalRB[i] != 0 || finalRB[i + 1] != 0 || finalRB[i + 2] != 0 ||
                finalRB[i + 3] != 255) ++mismatched;
            if (frame1Snapshot[i] != finalRB[i] || frame1Snapshot[i + 1] != finalRB[i + 1]) ++mismatched;
        }
    }
    std::cout << "[TestVulkanStagingUpload] untouched-region mismatches: " << mismatched << std::endl;
    TEST_ASSERT(mismatched == 0, "untouched guard rows byte-identical across frames 1→300");

    // P4c-F4 跨后端:与 Metal staged 路径参照帧(TestMetalP4cReferences 以
    // updateData 上传同一 CPU 期望帧生成)SSIM ≥ 0.95，缺少已入库的参照时失败。
    {
        std::vector<u8> ref;
        u32 rw = 0, rh = 0;
        const bool loaded = et::LoadPNG("Assets/ReferenceImages/P4c-F4/rolling_final_metal.png", ref, rw, rh);
        TEST_ASSERT(loaded && rw == kW && rh == kH, "Metal staged reference missing or wrong extent");
        const float ssim = et::ComputeSSIM(finalRB.data(), ref.data(), kW, kH);
        std::cout << "[TestVulkanStagingUpload] SSIM vs Metal staged ref: " << ssim << std::endl;
        TEST_ASSERT(ssim >= 0.95f, "rolling final vs Metal staged path SSIM >= 0.95");
    }

    fx.base->DestroyCommandBuffer(cmd);
    fx.base->DestroyTexture(tex);
    return TestResult::Passed;
}

// ============================================================================
// Case 2: 单帧 >16MB overflow fallback
// ============================================================================
TestResult TestOverflowFallback() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");

    // 2080x2080 RGBA8 ≈ 17.3MB > 16MB pool 容量
    constexpr u32 kW = 2080, kH = 2080;
    ResourceHandle tex = MakeTexture(fx, kW, kH, "OverflowTex");
    TEST_ASSERT(tex != handles::INVALID_RESOURCE, "CreateTexture overflow");
    VulkanTexture* vtex = fx.vk->GetTexture(tex);

    // 确定性 pattern(全图)
    std::vector<u8> pattern(size_t(kW) * kH * 4);
    for (u32 y = 0; y < kH; ++y) {
        for (u32 x = 0; x < kW; ++x) {
            u8* p = &pattern[(y * kW + x) * 4];
            p[0] = static_cast<u8>(x & 0xFF);
            p[1] = static_cast<u8>(y & 0xFF);
            p[2] = static_cast<u8>((x ^ y) & 0xFF);
            p[3] = 255;
        }
    }

    // 帧内上下文:开一个 recording cmdbuf,使 updateDataImpl 走 staged 分支
    CommandBufferHandle cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    VulkanCommandBuffer* vcmd = fx.vk->GetCommandBuffer(cmd);
    TEST_ASSERT(vcmd->Reset() && vcmd->Begin(), "Begin (frame context active)");

    // >16MB 单次上传:Allocate 必 overflow → FlushBlocking + one-shot 路径
    const u64 fullBytes = u64(kW) * kH * 4;
    TEST_ASSERT(vtex->UpdateData(pattern.data(), fullBytes, 0),
                "updateData >16MB overflow fallback succeeds");

    TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(), "Submit frame");

    // 抽样验证(全量 readback 17MB 也行,抽样省时间:对角线 + 角落)
    std::vector<u8> rb = ReadbackTexture(fx, tex, kW, kH);
    TEST_ASSERT(!rb.empty(), "readback overflow texture");
    const int maxDiff = et::MaxAbsDiff(rb.data(), pattern.data(), kW, kH);
    std::cout << "[TestVulkanStagingUpload] overflow fallback max-abs-diff = " << maxDiff << std::endl;
    TEST_ASSERT(maxDiff == 0, "overflow fallback data exact");

    fx.base->DestroyCommandBuffer(cmd);
    fx.base->DestroyTexture(tex);
    return TestResult::Passed;
}

// ============================================================================
// Case 3: 无帧上下文 FlushBlocking
// ============================================================================
TestResult TestFlushBlockingNoFrameContext() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");
    TEST_ASSERT(!fx.vk->IsFrameRecording(), "no frame context at start");

    constexpr u32 kW = 64, kH = 64;
    ResourceHandle tex = MakeTexture(fx, kW, kH, "FlushTex");
    TEST_ASSERT(tex != handles::INVALID_RESOURCE, "CreateTexture flush");
    VulkanTexture* vtex = fx.vk->GetTexture(tex);

    // 上半红下半蓝,两个 blit 一次 Flush
    std::vector<u8> top(size_t(kW) * (kH / 2) * 4), bottom(size_t(kW) * (kH / 2) * 4);
    for (u32 i = 0; i < kW * (kH / 2); ++i) {
        top[i * 4 + 0] = 200; top[i * 4 + 3] = 255;
        bottom[i * 4 + 2] = 200; bottom[i * 4 + 3] = 255;
    }

    VulkanStagingAllocator& staging = fx.vk->GetStagingAllocator();
    VulkanStagingAllocator::Allocation a1 = staging.Allocate(top.size(), 256);
    VulkanStagingAllocator::Allocation a2 = staging.Allocate(bottom.size(), 256);
    TEST_ASSERT(!a1.overflow && !a2.overflow, "Allocate flush case");
    std::memcpy(a1.cpuPtr, top.data(), top.size());
    std::memcpy(a2.cpuPtr, bottom.data(), bottom.size());
    staging.QueueBlit_Texture(a1, vtex->GetNativeImage(), 0, 0, 0, 0, 0, kW, kH / 2, 1,
                              kW * 4, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_IMAGE_ASPECT_COLOR_BIT, 4);
    staging.QueueBlit_Texture(a2, vtex->GetNativeImage(), 0, 0, 0, kH / 2, 0, kW, kH / 2, 1,
                              kW * 4, 0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_IMAGE_ASPECT_COLOR_BIT, 4);
    TEST_ASSERT(staging.HasPendingBlits(), "pending before flush");
    staging.FlushBlocking();   // 无帧上下文:资产加载期语义
    TEST_ASSERT(!staging.HasPendingBlits(), "queue drained after flush");
    // 契约:flush 后同步 tracked layout(backLayout)
    vtex->SetCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    std::vector<u8> rb = ReadbackTexture(fx, tex, kW, kH);
    TEST_ASSERT(!rb.empty(), "readback flush texture");
    u32 bad = 0;
    for (u32 y = 0; y < kH; ++y) {
        for (u32 x = 0; x < kW; ++x) {
            const u8* p = &rb[(y * kW + x) * 4];
            const bool isTop = y < kH / 2;
            if (isTop ? (p[0] != 200) : (p[2] != 200)) ++bad;
        }
    }
    std::cout << "[TestVulkanStagingUpload] FlushBlocking mismatches: " << bad << std::endl;
    TEST_ASSERT(bad == 0, "FlushBlocking (no frame context) data correct");

    fx.base->DestroyTexture(tex);
    return TestResult::Passed;
}

TestResult TestSingleSubmissionUpload() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");
    constexpr u32 side = 16;
    auto tex = MakeTexture(fx, side, side, "SingleSubmission");
    auto* texture = fx.vk->GetTexture(tex);
    auto handle = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    auto* cmd = fx.vk->GetCommandBuffer(handle);
    std::vector<u8> bytes(side * side * 4, 0x19);
    TEST_ASSERT(texture && cmd && texture->UpdateData(bytes.data(), bytes.size(), 0), "seed old texture");

    fx.base->BeginFrame();
    TEST_ASSERT(cmd->Reset() && cmd->Begin(), "begin the frame's only graphics command");
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<u8>(i * 17u);
    TEST_ASSERT(texture->UpdateData(bytes.data(), bytes.size(), 0), "stage during recording");
    TEST_ASSERT(cmd->End() && cmd->Submit(0) && cmd->WaitForCompletion(), "submit once");
    fx.base->EndFrame();
    fx.base->BeginFrame();
    const auto actual = ReadbackTexture(fx, tex, side, side);
    TEST_ASSERT(actual == bytes, "the next frame must see the staged payload after pool rotation");
    // A later immediate write must not be undone when a cancelled upload is retried.
    std::fill(bytes.begin(), bytes.end(), 0x27);
    TEST_ASSERT(cmd->Reset() && cmd->Begin() && texture->UpdateData(bytes.data(), bytes.size(), 0) &&
                cmd->End() && cmd->Reset(), "cancel a complete texture upload before submission");
    std::fill_n(bytes.begin(), side * 4, 0x92);
    TEST_ASSERT(texture->UpdateData(bytes.data(), side * 4, 0), "replace just the first row immediately");
    const auto retried = ReadbackTexture(fx, tex, side, side);
    fx.base->EndFrame();
    fx.base->DestroyCommandBuffer(handle);
    fx.base->DestroyTexture(tex);
    TEST_ASSERT(retried == bytes, "cancelled upload must precede the newer row update");
    return TestResult::Passed;
}

// The same two writes run twice. Reserve unused address space (no extra GPU
// work) so only the second write overflows, with the first blit still pending.
TestResult TestAuditUploadPair() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");
    constexpr u32 patchSide = 64, payloadSide = 1024;
    constexpr u64 bigBytes = u64(payloadSide) * payloadSide * 4;
    auto& pool = fx.vk->GetStagingAllocator();
    std::vector<u8> data(bigBytes);
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = static_cast<u8>(i * 17u + (i >> 11) + (i >> 17));
    for (unsigned force = 0; force != 2; ++force) {
        fx.base->BeginFrame();
        auto a = MakeTexture(fx, patchSide, patchSide, "AuditPrefix");
        auto b = MakeTexture(fx, payloadSide, payloadSide, "AuditPayload");
        TEST_ASSERT(a != handles::INVALID_RESOURCE && b != handles::INVALID_RESOURCE, "upload pair textures");
        auto* prefix = fx.vk->GetTexture(a);
        auto* payload = fx.vk->GetTexture(b);
        auto cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
        auto* vcmd = fx.vk->GetCommandBuffer(cmd);
        TEST_ASSERT(prefix && payload && vcmd && vcmd->Reset() && vcmd->Begin(), "upload recording context");
        TEST_ASSERT(!pool.HasPendingBlits(), "clean ring");
        upload_audit::Begin(force ? "ring_overflow" : "ring_normal");
        auto* audit = upload_audit::active;
        TEST_ASSERT(audit != nullptr, "upload audit requested");
        audit->fixture = true;
        if (force) {
            audit->reserve = pool.GetPoolCapacity() - bigBytes;
            TEST_ASSERT(pool.Allocate(audit->reserve).cpuPtr, "reserve only, no copy or blit");
        }
        const auto uploadStart = upload_audit::Now();
        TEST_ASSERT(prefix->UpdateData(data.data(), patchSide * patchSide * 4, 0), "queued prefix");
        TEST_ASSERT(pool.HasPendingBlits(), "prefix pending before second update");
        TEST_ASSERT(payload->UpdateData(data.data(), bigBytes, 0), "second upload");
        TEST_ASSERT(pool.HasPendingBlits() == !force && vcmd->End(), "pending normal or drained overflow");
        if (!force) {
            // Cancelling the primary must requeue its two uploads in order.
            TEST_ASSERT(!pool.HasPendingBlits() && vcmd->Reset() && pool.HasPendingBlits(), "requeue cancelled pair");
            TEST_ASSERT(vcmd->Begin() && !pool.HasPendingBlits() && vcmd->End(), "encode pair");
            audit->command = &audit->ring;
            TEST_ASSERT(vcmd->Submit(0) && vcmd->WaitForCompletion(), "fenced upload");
            audit->command = nullptr;
        }
        audit->uploadNs = upload_audit::Now() - uploadStart;
        audit->fixture = false; // Keep readback work out of the upload counters.
        const auto first = ReadbackTexture(fx, a, patchSide, patchSide);
        const auto second = ReadbackTexture(fx, b, payloadSide, payloadSide);
        TEST_ASSERT(first.size() == patchSide * patchSide * 4 && second.size() == bigBytes, "readback sizes");
        TEST_ASSERT(!std::memcmp(first.data(), data.data(), first.size()) && second == data,
                    "both payloads exact, including the flushed prefix");
        audit->readbackBytes = first.size() + second.size();
        audit->fingerprint = 14695981039346656037ULL;
        for (const auto* bytes : {&first, &second})
            for (const auto byte : *bytes)
                audit->fingerprint = (audit->fingerprint ^ byte) * 1099511628211ULL;
        upload_audit::End(*fx.vk);
        fx.base->DestroyCommandBuffer(cmd);
        fx.base->DestroyTexture(a);
        fx.base->DestroyTexture(b);
        fx.base->EndFrame();
    }
    return TestResult::Passed;
}

// ============================================================================
// Case 4: P2 Staging Budget Ceiling & Telemetry (6 GB discrete <= 32 MiB)
// ============================================================================
TestResult TestStagingBudgetPolicy() {
    // Pure policy checks across device tiers.
    constexpr u64 kMiB = 1024ULL * 1024ULL;
    TEST_ASSERT(VulkanStagingAllocator::PoolSizeForDevice(true, 6ULL * 1024ULL * kMiB) *
                    VulkanStagingAllocator::FRAME_COUNT == 32ULL * kMiB,
                "6 GB discrete GPU total staging must be <= 32 MiB (4x8 MiB)");
    TEST_ASSERT(VulkanStagingAllocator::PoolSizeForDevice(false, 48ULL * 1024ULL * kMiB) *
                    VulkanStagingAllocator::FRAME_COUNT == 64ULL * kMiB,
                "Desktop/unified total staging defaults to 64 MiB (4x16 MiB)");

    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");
    auto& staging = fx.vk->GetStagingAllocator();
    const u64 expectedPool = VulkanStagingAllocator::PoolSizeForDevice(
        fx.vk->IsDiscreteGpu(), fx.vk->GetDeviceLocalHeapBytes());
    const u64 expectedTotal = expectedPool * VulkanStagingAllocator::FRAME_COUNT;
    TEST_ASSERT(staging.GetPoolCapacity() == expectedPool, "live pool capacity matches device tier");
    TEST_ASSERT(staging.GetTotalAllocatedBytes() == expectedTotal, "live total staging matches device tier");
    if (fx.vk->IsDiscreteGpu() && fx.vk->GetDeviceLocalHeapBytes() <= VulkanStagingAllocator::DISCRETE_6GB_VRAM_THRESHOLD) {
        TEST_ASSERT(staging.GetTotalAllocatedBytes() <= 32ULL * kMiB, "6 GB discrete staging <= 32 MiB");
    } else {
        TEST_ASSERT(staging.GetTotalAllocatedBytes() <= 64ULL * kMiB, "desktop staging <= 64 MiB");
    }

    // Exercise a small allocation so high-water telemetry reflects real usage.
    auto alloc = staging.Allocate(64 * 1024, 256);
    TEST_ASSERT(!alloc.overflow && alloc.cpuPtr != nullptr, "budget telemetry allocation");
    TEST_ASSERT(staging.GetHighWaterBytes() >= 64 * 1024, "high-water tracks real usage");
    TEST_ASSERT(staging.GetHighWaterBytes() <= staging.GetTotalAllocatedBytes(), "high-water within ceiling");
    std::cout << "[VulkanStagingAllocator] staging_total_bytes=" << staging.GetTotalAllocatedBytes()
              << " staging_pool_bytes=" << staging.GetPoolCapacity()
              << " staging_high_water_bytes=" << staging.GetHighWaterBytes()
              << " staging_physical_peak_bytes=" << staging.GetPhysicalPeakBytes()
              << " discrete_gpu=" << (fx.vk->IsDiscreteGpu() ? 1 : 0)
              << " device_local_bytes=" << fx.vk->GetDeviceLocalHeapBytes() << std::endl;
    TEST_ASSERT(staging.GetPhysicalPeakBytes() >= staging.GetTotalAllocatedBytes(),
                "physical peak includes resident pool bytes");
    if (fx.vk->IsDiscreteGpu() && fx.vk->GetDeviceLocalHeapBytes() <= VulkanStagingAllocator::DISCRETE_6GB_VRAM_THRESHOLD) {
        TEST_ASSERT(staging.GetPhysicalPeakBytes() <= 32ULL * kMiB, "6 GB discrete physical staging peak <= 32 MiB");
    } else {
        TEST_ASSERT(staging.GetPhysicalPeakBytes() <= 64ULL * kMiB, "desktop physical staging peak <= 64 MiB");
    }
    return TestResult::Passed;
}

// ============================================================================
// Case 5: P2 Non-Coherent HOST_VISIBLE && !HOST_COHERENT Flush Probe
// ============================================================================
TestResult TestNonCoherentFlushProbe() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");

    VulkanStagingAllocator::NonCoherentProbeResult probe{};
    const bool ok = fx.vk->GetStagingAllocator().RunNonCoherentFlushProbe(
        fx.vk->GetNativePhysicalDevice(), probe, /*simulateWaitTimeout=*/false);
    if (probe.allocationFailed) {
        std::cout << "[P2NonCoherent] status=allocation_failed non_coherent_heap_count="
                  << probe.nonCoherentHeapCount << " memory_property_flags=0x0" << std::endl;
        TEST_ASSERT(false, "non-coherent heap exists but allocation failed (must not misclassify as unavailable)");
    }
    TEST_ASSERT(ok, "non-coherent flush probe execution succeeded");

    if (probe.unavailable) {
        std::cout << "[P2NonCoherent] status=unavailable non_coherent_heap_count=" << probe.nonCoherentHeapCount
                  << " memory_property_flags=0x0" << std::endl;
        return TestResult::Passed;
    }

    TEST_ASSERT(probe.verified, "non-coherent flush + copy + readback verified");
    TEST_ASSERT((probe.memoryPropertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 &&
                    (probe.memoryPropertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0,
                "verified memory type must be HOST_VISIBLE && !HOST_COHERENT");
    std::cout << "[P2NonCoherent] status=verified non_coherent_heap_count=" << probe.nonCoherentHeapCount
              << " memory_type_index=" << probe.memoryTypeIndex
              << " memory_property_flags=0x" << std::hex << probe.memoryPropertyFlags << std::dec
              << " atom_size=" << probe.atomSize
              << " payload_bytes=" << probe.payloadBytes
              << " guard_ok=1" << std::endl;
    return TestResult::Passed;
}

// ============================================================================
// Case 6: P2 Probe Wait-Timeout Quarantine Fault Injection (No In-Flight UAF)
// ============================================================================
TestResult TestNonCoherentTimeoutQuarantine() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");
    auto& staging = fx.vk->GetStagingAllocator();
    TEST_ASSERT(staging.GetQuarantinedCount() == 0, "clean quarantine before fault");

    VulkanStagingAllocator::NonCoherentProbeResult probe{};
    const bool ok = staging.RunNonCoherentFlushProbe(
        fx.vk->GetNativePhysicalDevice(), probe, /*simulateWaitTimeout=*/true);
    TEST_ASSERT(!ok, "simulated wait timeout must fail probe");
    TEST_ASSERT(probe.waitTimedOut && probe.quarantined, "timeout must quarantine in-flight resources");
    TEST_ASSERT(staging.GetQuarantinedCount() == 1, "in-flight probe resources held in quarantine");
    TEST_ASSERT(staging.DrainQuarantinedAfterDeviceIdle(), "confirmed device idle drains quarantine");
    TEST_ASSERT(staging.GetQuarantinedCount() == 0, "quarantine empty after confirmed idle");
    std::cout << "[P2NonCoherentQuarantine] status=verified quarantined_before_idle=1 drained_after_idle=1"
              << std::endl;
    return TestResult::Passed;
}

// ============================================================================
// Case 7: P2 Unconfirmed Pool Return Isolation Across Full Ring Rotations
// ============================================================================
TestResult TestUnconfirmedPoolReturnIsolation() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");
    auto& ring = fx.vk->GetStagingAllocator();
    constexpr u64 span = 65536;

    VkBuffer qBuf = VK_NULL_HANDLE;
    VmaAllocation qAlloc = nullptr;
    void* qPtr = nullptr;
    u32 qSlot = UINT32_MAX;
    TEST_ASSERT(ring.BorrowIdlePoolSlice(span, qBuf, qAlloc, qPtr, qSlot), "borrow idle pool slice");
    // Simulate unknown GPU completion without touching the slice.
    ring.ReleaseIdlePoolSlice(qSlot, false);
    TEST_ASSERT(ring.GetQuarantinedCount() == 1, "quarantined pool counted");

    for (u32 i = 0; i < VulkanStagingAllocator::FRAME_COUNT * 2; ++i) {
        ring.BeginFrame();
        auto alloc = ring.Allocate(span, 256);
        TEST_ASSERT(!alloc.overflow, "healthy slots remain allocatable while 1 slot quarantined");
        TEST_ASSERT(alloc.stagingBuffer != qBuf,
                    "BeginFrame/Allocate must never reuse an unconfirmed quarantined slot");
    }

    // Also quarantine the remaining slots and verify Allocate refuses reuse rather than clobbering.
    for (u32 i = 0; i < VulkanStagingAllocator::FRAME_COUNT; ++i) {
        ring.BeginFrame();
    }
    std::vector<u32> extraSlots;
    for (u32 k = 0; k < VulkanStagingAllocator::FRAME_COUNT; ++k) {
        VkBuffer b = VK_NULL_HANDLE;
        VmaAllocation a = nullptr;
        void* p = nullptr;
        u32 s = UINT32_MAX;
        if (ring.BorrowIdlePoolSlice(span, b, a, p, s)) {
            ring.ReleaseIdlePoolSlice(s, false);
            extraSlots.push_back(s);
        }
    }
    TEST_ASSERT(ring.GetQuarantinedCount() == VulkanStagingAllocator::FRAME_COUNT,
                "all slots quarantined");
    ring.BeginFrame();
    auto allBlocked = ring.Allocate(span, 256);
    TEST_ASSERT(allBlocked.overflow, "all-quarantined ring must refuse allocation with overflow");

    TEST_ASSERT(ring.DrainQuarantinedAfterDeviceIdle(), "confirmed device idle drains all quarantined pools");
    TEST_ASSERT(ring.GetQuarantinedCount() == 0, "quarantine cleared after confirmed idle");
    ring.BeginFrame();
    auto recovered = ring.Allocate(span, 256);
    TEST_ASSERT(!recovered.overflow && recovered.cpuPtr != nullptr, "ring recovers after confirmed drain");
    std::cout << "[P2PoolIsolation] status=verified reused_before_drain=0 all_quarantined_overflow=1 drained=1"
              << std::endl;
    return TestResult::Passed;
}

void RegisterVulkanStagingUploadTests() {
    auto suite = std::make_shared<TestSuite>("VulkanStagingUploadTests");
    suite->AddTestCase(TestCase("RollingGradient300Frames",   TestRollingGradient300Frames));
    suite->AddTestCase(TestCase("OverflowFallback",           TestOverflowFallback));
    suite->AddTestCase(TestCase("FlushBlockingNoFrameContext", TestFlushBlockingNoFrameContext));
    suite->AddTestCase(TestCase("SingleSubmissionUpload", TestSingleSubmissionUpload));
    suite->AddTestCase(TestCase("StagingBudgetPolicy",        TestStagingBudgetPolicy));
    suite->AddTestCase(TestCase("NonCoherentFlushProbe",      TestNonCoherentFlushProbe));
    suite->AddTestCase(TestCase("NonCoherentTimeoutQuarantine", TestNonCoherentTimeoutQuarantine));
    suite->AddTestCase(TestCase("UnconfirmedPoolReturnIsolation", TestUnconfirmedPoolReturnIsolation));
    if (upload_audit::Requested())
        suite->AddTestCase(TestCase("AuditUploadPair", TestAuditUploadPair));
    TestRunner::RegisterTestSuite(suite);
}

int main(int argc, char** argv) {
    // CPU fault injection. A failed completion must stop this isolated
    // measurement before simulated cleanup, with no GPU work or receipt.
    if (argc == 2 && std::strcmp(argv[1], "--probe-failed-wait") == 0) {
        if (!upload_audit::Requested()) return 2;
        upload_audit::Begin("failed_wait_control");
        if (!upload_audit::active) return 2;
        upload_audit::Record(upload_audit::active->ring.idle, upload_audit::Now(), VK_TIMEOUT);
        return 3;
    }
    if (argc == 2 && std::strcmp(argv[1], "--probe-unconfirmed-drain") == 0) {
        namespace capture = primal::graphics::lumencompare;
        DeviceFixture fx;
        if (!fx.Init() || !std::getenv("LUMEN_COMPARE_DIR")) return 2;
        BufferDesc d{};
        d.type = BufferType::Raw;
        d.size = 64;
        d.memoryUsage = GPUMemoryUsage::Readback;
        capture::Item item;
        item.bytes = item.stagingBytes = d.size;
        item.staging = fx.base->CreateBuffer(d);
        if (item.staging == handles::INVALID_RESOURCE) return 2;
        capture::items.push_back(item);
        capture::enabled = true;
        const bool ok = capture::Drain(fx.base, 0, 0, capture::DrainMode::SimulateUnconfirmedForTest);
        if (ok || capture::items.size() != 1 || capture::items[0].status != "pending" ||
            !fx.vk->GetBufferAllocation(item.staging)) std::_Exit(3);
        std::_Exit(7);
    }
    RegisterVulkanStagingUploadTests();
    const auto runStats = TestRunner::RunAllSuites();
    return runStats.failedTests == 0 ? 0 : 1;
}

#else // ENABLE_VULKAN undefined

int main() {
    std::cout << "[TestVulkanStagingUpload] ENABLE_Vulkan not defined — no-op." << std::endl;
    return 0;
}

#endif

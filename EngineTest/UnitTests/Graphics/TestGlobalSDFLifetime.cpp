#include "MockStreamingDevice.h"
#include "Graphics/Nanite/GlobalSDF.h"
#include "Graphics/Field/FieldRegistry.h"
#include "Graphics/PCG/PCGSDFReadbackManager.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

using namespace primal::graphics;
using namespace primal::graphics::nanite;
using namespace primal::graphics::rhi;
using namespace primal::graphics::field;
namespace math = primal::math;

namespace {

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "UnitGlobalSDFLifetime failed at line %d: %s\n", __LINE__, #expr); \
    std::abort(); } } while (false)

class GlobalSDFLifetimeDevice : public MockRHIDeviceForStreaming {
public:
    enum class Kind { Buffer, Texture, Shader, Pipeline, Set, SetLayout, Layout };

    std::unordered_map<u64, Kind> live;
    std::unordered_map<u64, TextureDesc> liveTextures;
    u32 texCreateCalls{0};
    u32 failTexAt{0};
    u32 anyCreateCalls{0};
    u32 failAnyAt{0};
    u32 totalTexturesCreated{0};
    RHIPlatform platform_{RHIPlatform::Vulkan};
    bool supportsR16FStorage_{true};

    GlobalSDFLifetimeDevice() { nextBufferHandle_ = 1000; }

    void ResetCounters() {
        texCreateCalls = 0;
        failTexAt = 0;
        anyCreateCalls = 0;
        failAnyAt = 0;
        totalTexturesCreated = 0;
        doubleDestroy = false;
    }

    size_t LiveCount() const { return live.size(); }

    RHIPlatform GetPlatform() const override { return platform_; }
    bool SupportsTexture3DStorageFormat(DataFormat format) const override {
        if (format == DataFormat::R32_Float) return true;
        if (format == DataFormat::R16_Float) return supportsR16FStorage_;
        return false;
    }

    ResourceHandle CreateTexture(const TextureDesc& desc) override {
        ++texCreateCalls;
        ++anyCreateCalls;
        if ((failTexAt != 0 && texCreateCalls == failTexAt) ||
            (failAnyAt != 0 && anyCreateCalls == failAnyAt)) {
            return handles::INVALID_RESOURCE;
        }
        const u64 h = ++nextBufferHandle_;
        CHECK(live.emplace(h, Kind::Texture).second);
        liveTextures.emplace(h, desc);
        ++totalTexturesCreated;
        return static_cast<ResourceHandle>(h);
    }

    void DestroyTexture(ResourceHandle h) override {
        auto it = live.find(h);
        if (it == live.end() || it->second != Kind::Texture) {
            doubleDestroy = true;
            CHECK(false && "DestroyTexture called on non-live handle");
        }
        live.erase(it);
        liveTextures.erase(h);
    }

    ResourceHandle CreateBuffer(const BufferDesc& desc) override {
        ++anyCreateCalls;
        if (failAnyAt != 0 && anyCreateCalls == failAnyAt) {
            return handles::INVALID_RESOURCE;
        }
        ResourceHandle h = MockRHIDeviceForStreaming::CreateBuffer(desc);
        if (h != handles::INVALID_RESOURCE) {
            CHECK(live.emplace(h, Kind::Buffer).second);
        }
        return h;
    }

    void DestroyBuffer(ResourceHandle h) override {
        auto it = live.find(h);
        if (it == live.end() || it->second != Kind::Buffer) {
            doubleDestroy = true;
            CHECK(false && "DestroyBuffer called on non-live handle");
        }
        live.erase(it);
        MockRHIDeviceForStreaming::DestroyBuffer(h);
    }

    ShaderHandle CreateShader(const void*, size_t, ShaderStage, const char*) override {
        ++anyCreateCalls;
        if (failAnyAt != 0 && anyCreateCalls == failAnyAt) {
            return handles::INVALID_SHADER;
        }
        const u64 h = ++nextBufferHandle_;
        CHECK(live.emplace(h, Kind::Shader).second);
        return static_cast<ShaderHandle>(h);
    }

    void DestroyShader(ShaderHandle h) override {
        auto it = live.find(h);
        if (it == live.end() || it->second != Kind::Shader) {
            doubleDestroy = true;
            CHECK(false && "DestroyShader called on non-live handle");
        }
        live.erase(it);
    }

    DescriptorSetLayoutHandle CreateDescriptorSetLayout(const DescriptorSetLayoutDesc&) override {
        ++anyCreateCalls;
        if (failAnyAt != 0 && anyCreateCalls == failAnyAt) {
            return handles::INVALID_DESCRIPTOR_SET_LAYOUT;
        }
        const u64 h = ++nextBufferHandle_;
        CHECK(live.emplace(h, Kind::SetLayout).second);
        return static_cast<DescriptorSetLayoutHandle>(h);
    }

    void DestroyDescriptorSetLayout(DescriptorSetLayoutHandle h) override {
        auto it = live.find(h);
        if (it == live.end() || it->second != Kind::SetLayout) {
            doubleDestroy = true;
            CHECK(false && "DestroyDescriptorSetLayout called on non-live handle");
        }
        live.erase(it);
    }

    PipelineLayoutHandle CreatePipelineLayout(const PipelineLayoutDesc& desc) override {
        for (u32 i = 0; i < desc.setLayoutCount; ++i) {
            auto it = live.find(desc.setLayouts[i]);
            CHECK(it != live.end() && it->second == Kind::SetLayout);
        }
        ++anyCreateCalls;
        if (failAnyAt != 0 && anyCreateCalls == failAnyAt) {
            return handles::INVALID_PIPELINE_LAYOUT;
        }
        const u64 h = ++nextBufferHandle_;
        CHECK(live.emplace(h, Kind::Layout).second);
        return static_cast<PipelineLayoutHandle>(h);
    }

    void DestroyPipelineLayout(PipelineLayoutHandle h) override {
        auto it = live.find(h);
        if (it == live.end() || it->second != Kind::Layout) {
            doubleDestroy = true;
            CHECK(false && "DestroyPipelineLayout called on non-live handle");
        }
        live.erase(it);
    }

    PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc) override {
        auto sit = live.find(desc.computeShader);
        CHECK(sit != live.end() && sit->second == Kind::Shader);
        auto lit = live.find(desc.layout);
        CHECK(lit != live.end() && lit->second == Kind::Layout);
        ++anyCreateCalls;
        if (failAnyAt != 0 && anyCreateCalls == failAnyAt) {
            return handles::INVALID_PIPELINE;
        }
        const u64 h = ++nextBufferHandle_;
        CHECK(live.emplace(h, Kind::Pipeline).second);
        return static_cast<PipelineHandle>(h);
    }

    void DestroyPipeline(PipelineHandle h) override {
        auto it = live.find(h);
        if (it == live.end() || it->second != Kind::Pipeline) {
            doubleDestroy = true;
            CHECK(false && "DestroyPipeline called on non-live handle");
        }
        live.erase(it);
    }

    DescriptorSetHandle CreateDescriptorSet(const DescriptorSetDesc& desc) override {
        auto it = live.find(desc.layout);
        CHECK(it != live.end() && it->second == Kind::SetLayout);
        ++anyCreateCalls;
        if (failAnyAt != 0 && anyCreateCalls == failAnyAt) {
            return handles::INVALID_DESCRIPTOR_SET;
        }
        const u64 h = ++nextBufferHandle_;
        CHECK(live.emplace(h, Kind::Set).second);
        return static_cast<DescriptorSetHandle>(h);
    }

    void DestroyDescriptorSet(DescriptorSetHandle h) override {
        auto it = live.find(h);
        if (it == live.end() || it->second != Kind::Set) {
            doubleDestroy = true;
            CHECK(false && "DestroyDescriptorSet called on non-live handle");
        }
        live.erase(it);
    }
};

u64 ExpectedCascadeBytesR32F(u32 res, u32 mipCount) {
    u64 bytes = static_cast<u64>(res) * res * res * 4ull;
    u32 mipRes = res / 2u;
    for (u32 k = 0; k < mipCount; ++k) {
        bytes += static_cast<u64>(mipRes) * mipRes * mipRes * 4ull;
        mipRes /= 2u;
    }
    return bytes;
}

void TestInvalidConfigs(GlobalSDFLifetimeDevice& dev) {
    auto& sdf = GlobalSDF::Get();
    sdf.Shutdown();

    GlobalSDFConfig cfg{};
    CHECK(!sdf.Initialize(nullptr, cfg));
    CHECK(!sdf.IsInitialized());
    CHECK(FieldRegistry::Get().Find(FieldSemantic::GlobalSDF) == nullptr);

    cfg.cascade_count = 0;
    CHECK(!sdf.Initialize(&dev, cfg));
    CHECK(!sdf.IsInitialized());
    CHECK(dev.LiveCount() == 0);

    cfg.cascade_count = 3;
    cfg.base_resolution = 0;
    CHECK(!sdf.Initialize(&dev, cfg));
    CHECK(!sdf.IsInitialized());
    CHECK(dev.LiveCount() == 0);
}

void TestSuccessInitStatsAndDoubleShutdown(GlobalSDFLifetimeDevice& dev) {
    auto& sdf = GlobalSDF::Get();
    dev.ResetCounters();

    GlobalSDFConfig cfg{};
    cfg.cascade_count = 3;
    cfg.base_resolution = 80;
    cfg.cascade_scale_factor = 2;
    cfg.voxel_size_base = 1.0f;

    CHECK(sdf.Initialize(&dev, cfg));
    CHECK(sdf.IsInitialized());
    // P9A-1: unused global_sdf_texture_ is no longer allocated by default.
    CHECK(sdf.GetGlobalTexture() == handles::INVALID_RESOURCE);
    // 3 cascades × (1 main + 4 mips: 40, 20, 10, 5) = 15 textures.
    CHECK(dev.totalTexturesCreated == 15);
    CHECK(dev.LiveCount() == 15);
    CHECK(FieldRegistry::Get().Find(FieldSemantic::GlobalSDF) != nullptr);

    const auto stats = sdf.GetStats();
    const u64 expectedBytes = 3ull * ExpectedCascadeBytesR32F(80u, 4u);
    CHECK(stats.cascade_count == 3);
    CHECK(stats.active_cascades == 3);
    CHECK(stats.skipped_updates == 0);
    CHECK(stats.total_memory_bytes == expectedBytes);
    CHECK(stats.total_memory_mb == static_cast<u32>(expectedBytes / (1024ull * 1024ull)));

    // Verify 64-bit math matches actual TextureDesc dimensions × 4B.
    u64 sumFromDevice = 0;
    for (const auto& [h, desc] : dev.liveTextures) {
        (void)h;
        CHECK(desc.format == DataFormat::R32_Float);
        CHECK(desc.mipLevels == 1);
        sumFromDevice += static_cast<u64>(desc.size.x) * desc.size.y * desc.size.z * 4ull;
    }
    CHECK(sumFromDevice == stats.total_memory_bytes);

    // Double Shutdown must be idempotent and leave zero live handles.
    sdf.Shutdown();
    CHECK(!sdf.IsInitialized());
    CHECK(dev.LiveCount() == 0);
    CHECK(!dev.doubleDestroy);
    CHECK(FieldRegistry::Get().Find(FieldSemantic::GlobalSDF) == nullptr);
    CHECK(sdf.GetStats().active_cascades == 0);
    CHECK(sdf.GetStats().total_memory_bytes == 0);

    sdf.Shutdown();
    CHECK(!sdf.IsInitialized());
    CHECK(dev.LiveCount() == 0);
    CHECK(!dev.doubleDestroy);
}

void TestMainTextureFailureAndRetry(GlobalSDFLifetimeDevice& dev) {
    auto& sdf = GlobalSDF::Get();
    GlobalSDFConfig cfg{};
    cfg.cascade_count = 3;
    cfg.base_resolution = 80;

    // Case 1: cascade 0 mips (1..4) succeed, cascade 0 main texture (#5) fails.
    dev.ResetCounters();
    dev.failTexAt = 5;
    CHECK(!sdf.Initialize(&dev, cfg));
    CHECK(!sdf.IsInitialized());
    CHECK(dev.LiveCount() == 0);
    CHECK(!dev.doubleDestroy);
    CHECK(FieldRegistry::Get().Find(FieldSemantic::GlobalSDF) == nullptr);

    // Case 2: cascade 0 (5 textures) + cascade 1 mips (4 textures) succeed,
    // cascade 1 main texture (#10) fails.
    dev.ResetCounters();
    dev.failTexAt = 10;
    CHECK(!sdf.Initialize(&dev, cfg));
    CHECK(!sdf.IsInitialized());
    CHECK(dev.LiveCount() == 0);
    CHECK(!dev.doubleDestroy);
    CHECK(FieldRegistry::Get().Find(FieldSemantic::GlobalSDF) == nullptr);

    // Retry with no failure must succeed cleanly.
    dev.ResetCounters();
    CHECK(sdf.Initialize(&dev, cfg));
    CHECK(sdf.IsInitialized());
    CHECK(dev.LiveCount() == 15);
    CHECK(FieldRegistry::Get().Find(FieldSemantic::GlobalSDF) != nullptr);

    sdf.Shutdown();
    CHECK(dev.LiveCount() == 0);
    CHECK(!dev.doubleDestroy);
}

void TestOptionalMipFailureDegradation(GlobalSDFLifetimeDevice& dev) {
    auto& sdf = GlobalSDF::Get();
    GlobalSDFConfig cfg{};
    cfg.cascade_count = 2;
    cfg.base_resolution = 64;

    // Texture #1 = cascade 0 mip0 (32), #2 = cascade 0 mip1 (16) -> FAIL.
    // Cascade 0 degrades to mip_count=1; main texture (#3) succeeds;
    // Cascade 1 gets full 4 mips + main texture (5 textures).
    // Total live textures = (1 mip + 1 main) + (4 mips + 1 main) = 7.
    dev.ResetCounters();
    dev.failTexAt = 2;
    CHECK(sdf.Initialize(&dev, cfg));
    CHECK(sdf.IsInitialized());
    CHECK(sdf.GetCascade(0).mip_count == 1);
    CHECK(sdf.GetCascade(1).mip_count == 4);
    CHECK(dev.LiveCount() == 7);

    const u64 expectedBytes = ExpectedCascadeBytesR32F(64u, 1u) + ExpectedCascadeBytesR32F(64u, 4u);
    CHECK(sdf.GetStats().active_cascades == 2);
    CHECK(sdf.GetStats().total_memory_bytes == expectedBytes);

    sdf.Shutdown();
    CHECK(dev.LiveCount() == 0);
    CHECK(!dev.doubleDestroy);

    // Fail texture #1 (cascade 0 mip0) -> cascade 0 degrades to mip_count=0.
    dev.ResetCounters();
    dev.failTexAt = 1;
    CHECK(sdf.Initialize(&dev, cfg));
    CHECK(sdf.IsInitialized());
    CHECK(sdf.GetCascade(0).mip_count == 0);
    CHECK(sdf.GetCascade(1).mip_count == 4);
    CHECK(dev.LiveCount() == 6);
    CHECK(sdf.GetStats().total_memory_bytes ==
          ExpectedCascadeBytesR32F(64u, 0u) + ExpectedCascadeBytesR32F(64u, 4u));

    sdf.Shutdown();
    CHECK(dev.LiveCount() == 0);
    CHECK(!dev.doubleDestroy);
}

void TestVoxelizationFailureAndRepeatedRoundTrips(GlobalSDFLifetimeDevice& dev) {
    auto& sdf = GlobalSDF::Get();
    GlobalSDFConfig cfg{};
    cfg.cascade_count = 2;
    cfg.base_resolution = 32; // mips: 16, 8, 4 -> 3 mips + 1 main = 4 tex/cascade = 8 tex total

    SDFVoxelizationResources dummyRes{};
    dummyRes.num_instances = 4;

    // First verify normal InitVoxelization + Shutdown round-trip 5 times.
    for (int round = 0; round < 5; ++round) {
        dev.ResetCounters();
        CHECK(sdf.Initialize(&dev, cfg));
        CHECK(sdf.InitVoxelization(dummyRes));
        CHECK(sdf.IsInitialized());
        CHECK(sdf.IsVoxelizationReady());
        // Duplicate InitVoxelization must not leak handles.
        const size_t liveBeforeDup = dev.LiveCount();
        CHECK(sdf.InitVoxelization(dummyRes));
        CHECK(dev.LiveCount() == liveBeforeDup);

        sdf.Shutdown();
        CHECK(!sdf.IsInitialized());
        CHECK(!sdf.IsVoxelizationReady());
        CHECK(dev.LiveCount() == 0);
        CHECK(!dev.doubleDestroy);
    }

    // Inject failure at every single Create* point inside InitVoxelization
    // (shader, setLayout, pipelineLayout, pipeline, uniform buffers, descriptor sets).
    // Initialize allocates 8 textures, so InitVoxelization starts at anyCreateCalls == 9.
    for (u32 failPoint = 9; failPoint <= 24; ++failPoint) {
        dev.ResetCounters();
        CHECK(sdf.Initialize(&dev, cfg));
        CHECK(dev.anyCreateCalls == 8);
        dev.failAnyAt = failPoint;
        const bool ok = sdf.InitVoxelization(dummyRes);
        if (!ok) {
            CHECK(!sdf.IsInitialized());
            CHECK(!sdf.IsVoxelizationReady());
            CHECK(dev.LiveCount() == 0);
            CHECK(!dev.doubleDestroy);
            CHECK(FieldRegistry::Get().Find(FieldSemantic::GlobalSDF) == nullptr);
        } else {
            // Reached past the last Create* inside InitVoxelization.
            sdf.Shutdown();
            CHECK(dev.LiveCount() == 0);
            CHECK(!dev.doubleDestroy);
            break;
        }
    }
}

class RecordingComputeCommandBuffer : public RHICommandBuffer {
public:
    struct DispatchCall { u32 gx, gy, gz; };
    std::vector<DispatchCall> dispatches;

    explicit RecordingComputeCommandBuffer(RHIDeviceBase& dev)
        : RHICommandBuffer(dev, CommandQueueType::Compute) {}

    void ClearDispatches() { dispatches.clear(); }

    bool Initialize() override { return true; }
    void BeginRenderPass(const RenderPassDesc&) override {}
    void BeginRenderPass(RenderPassHandle) override {}
    void EndRenderPass() override {}
    void SetViewport(const ViewportDesc&) override {}
    void SetScissor(const Rect&) override {}
    void BindGraphicsPipeline(PipelineHandle) override {}
    void BindVertexBuffers(u32, u32, const ResourceHandle*, const u64*) override {}
    void BindIndexBuffer(ResourceHandle, DataFormat, u64) override {}
    void BindDescriptorSets(PipelineBindPoint, PipelineLayoutHandle, u32, u32,
                            const DescriptorSetHandle*, u32, const u32*) override {}
    void PushConstants(PipelineLayoutHandle, ShaderStage, u32, u32, const void*) override {}
    void SetComputeBytes(u32, const void*, u32) override {}
    void WriteTimestamp(QueryPoolHandle, u32) override {}
    void Draw(u32, u32, u32, u32) override {}
    void DrawIndexed(u32, u32, u32, u32, u32) override {}
    void DrawIndirect(ResourceHandle, u64, u32) override {}
    void BindComputePipeline(PipelineHandle) override {}
    void Dispatch(u32 gx, u32 gy, u32 gz) override { dispatches.push_back({gx, gy, gz}); }
    void DispatchIndirect(ResourceHandle, u64) override {}
    void MemoryBarrier(PipelineStage, PipelineStage, AccessFlag, AccessFlag) override {}
    void CopyBuffer(ResourceHandle, ResourceHandle, u64, u64, u64) override {}
    void CopyBufferToTexture(ResourceHandle, ResourceHandle, const BufferTextureCopyRegion*, u32) override {}
    void CopyTextureToBuffer(ResourceHandle, ResourceHandle, const BufferTextureCopyRegion*, u32) override {}
    void BlitTexture(ResourceHandle, ResourceHandle, const TextureBlitRegion*, u32, FilterMode) override {}
    void GenerateMipmaps(ResourceHandle) override {}
    void InsertBarrier(const ResourceBarrier*, u32) override {}
protected:
    bool resetImpl() override { dispatches.clear(); return true; }
    bool beginImpl() override { return true; }
    bool endImpl() override { return true; }
    bool submitImpl(u32) override { return true; }
    bool waitForCompletionImpl() override { return true; }
};

void TestDynamicR16FFormatAndFailClosed(GlobalSDFLifetimeDevice& dev) {
    auto& sdf = GlobalSDF::Get();
    GlobalSDFConfig cfg{};
    cfg.cascade_count = 3;
    cfg.base_resolution = 64;
    cfg.prefer_r16f = true;

    // 1. Vulkan + R16F storage supported -> R16_Float active, exact 50% bytes.
    dev.platform_ = RHIPlatform::Vulkan;
    dev.supportsR16FStorage_ = true;
    dev.ResetCounters();
    CHECK(sdf.Initialize(&dev, cfg));
    CHECK(sdf.GetCascadeFormat() == DataFormat::R16_Float);
    CHECK(sdf.IsDynamicR16FActive());
    CHECK(sdf.GetBytesPerTexel() == 2u);
    const u64 expectedR16Bytes = 3ull * ExpectedCascadeBytesR32F(64u, 4u) / 2ull;
    CHECK(sdf.GetStats().total_memory_bytes == expectedR16Bytes);
    CHECK(sdf.GetStats().cascade_format == DataFormat::R16_Float);
    for (const auto& [h, desc] : dev.liveTextures) {
        (void)h;
        CHECK(desc.format == DataFormat::R16_Float);
    }
    SDFVoxelizationResources dummyRes{};
    dummyRes.num_instances = 2;
    CHECK(sdf.InitVoxelization(dummyRes));
    sdf.Shutdown();
    CHECK(dev.LiveCount() == 0);
    CHECK(!dev.doubleDestroy);

    // 2. Device lacks 3D R16F storage/typed-UAV -> fail-closed to R32_Float.
    dev.supportsR16FStorage_ = false;
    dev.ResetCounters();
    CHECK(sdf.Initialize(&dev, cfg));
    CHECK(sdf.GetCascadeFormat() == DataFormat::R32_Float);
    CHECK(!sdf.IsDynamicR16FActive());
    CHECK(sdf.GetBytesPerTexel() == 4u);
    CHECK(sdf.GetStats().total_memory_bytes == 3ull * ExpectedCascadeBytesR32F(64u, 4u));
    for (const auto& [h, desc] : dev.liveTextures) {
        (void)h;
        CHECK(desc.format == DataFormat::R32_Float);
    }
    sdf.Shutdown();
    CHECK(dev.LiveCount() == 0);

    // 3. Dawn always stays R32_Float even if prefer_r16f is true.
    dev.platform_ = RHIPlatform::Dawn;
    dev.supportsR16FStorage_ = true;
    dev.ResetCounters();
    CHECK(sdf.Initialize(&dev, cfg));
    CHECK(sdf.GetCascadeFormat() == DataFormat::R32_Float);
    CHECK(!sdf.IsDynamicR16FActive());
    sdf.Shutdown();
    CHECK(dev.LiveCount() == 0);
    dev.platform_ = RHIPlatform::Vulkan;
}

void TestIncrementalDirtyRegionDispatch(GlobalSDFLifetimeDevice& dev) {
    auto& sdf = GlobalSDF::Get();
    dev.platform_ = RHIPlatform::Vulkan;
    dev.supportsR16FStorage_ = true;
    dev.ResetCounters();

    GlobalSDFConfig cfg{};
    cfg.cascade_count = 2;
    cfg.base_resolution = 64; // mips: 32, 16, 8, 4
    cfg.voxel_size_base = 1.0f;
    cfg.cascade_scale_factor = 2;
    cfg.prefer_r16f = true;
    CHECK(sdf.Initialize(&dev, cfg));

    // Create dummy geometry buffers so DispatchVoxelization executes instead of early-skipping.
    BufferDesc bd{};
    bd.size = 256;
    bd.type = BufferType::Structured;
    bd.usage = GPUMemoryUsage::Dynamic;
    bd.memoryUsage = GPUMemoryUsage::Dynamic;
    SDFVoxelizationResources res{};
    res.vertex_buffer = dev.CreateBuffer(bd);
    res.meshlet_buffer = dev.CreateBuffer(bd);
    res.meshlet_vertices_buffer = dev.CreateBuffer(bd);
    res.meshlet_triangles_buffer = dev.CreateBuffer(bd);
    res.cluster_map_buffer = dev.CreateBuffer(bd);
    res.instance_data_buffer = dev.CreateBuffer(bd);
    res.num_instances = 1;
    CHECK(sdf.InitVoxelization(res));

    // Position cascades centered around origin: cascade 0 covers [-32, +32]^3.
    RenderSceneSnapshot emptySnap{};
    sdf.Update(emptySnap, 1, math::v3{0.0f, 0.0f, 0.0f});
    CHECK(sdf.CascadeNeedsVoxelization(0));

    // 1. First dispatch MUST be full cascade: (16,16,16) + 4 mip dispatches (8,4,2,1).
    RecordingComputeCommandBuffer cmd(dev);
    sdf.DispatchVoxelization(&cmd, 0, 0);
    CHECK(!sdf.CascadeNeedsVoxelization(0));
    CHECK(cmd.dispatches.size() == 5);
    CHECK(cmd.dispatches[0].gx == 16 && cmd.dispatches[0].gy == 16 && cmd.dispatches[0].gz == 16);
    CHECK(cmd.dispatches[1].gx == 8  && cmd.dispatches[1].gy == 8  && cmd.dispatches[1].gz == 8);
    CHECK(sdf.GetStats().full_cascade_dispatches == 1);
    CHECK(sdf.GetStats().dirty_region_dispatches == 0);

    // 2. Out-of-bounds dirty AABB must NOT trigger cascade 0 revox.
    sdf.MarkDirtyWorldBounds(math::v3{200.0f, 200.0f, 200.0f}, math::v3{202.0f, 202.0f, 202.0f});
    CHECK(!sdf.CascadeNeedsVoxelization(0));

    // 3. Small moving object [-1, +1]^3 in cascade 0 -> incremental dirty box!
    // Padded by 4 voxels => [-5, +5]^3 = 10x10x10 voxels -> (3,3,3) workgroups (1000 vs 262144 voxels = -99.6%).
    sdf.MarkDirtyWorldBounds(math::v3{-1.0f, -1.0f, -1.0f}, math::v3{1.0f, 1.0f, 1.0f});
    CHECK(sdf.CascadeNeedsVoxelization(0));
    CHECK(sdf.GetCascade(0).dirty_region_valid);
    CHECK(!sdf.GetCascade(0).full_revox_required);

    cmd.ClearDispatches();
    sdf.DispatchVoxelization(&cmd, 0, 1);
    CHECK(!sdf.CascadeNeedsVoxelization(0));
    CHECK(cmd.dispatches.size() == 5);
    CHECK(cmd.dispatches[0].gx == 3 && cmd.dispatches[0].gy == 3 && cmd.dispatches[0].gz == 3);
    CHECK(cmd.dispatches[1].gx < 8 && cmd.dispatches[1].gy < 8 && cmd.dispatches[1].gz < 8);
    CHECK(sdf.GetStats().dirty_region_dispatches == 1);
    CHECK(sdf.GetStats().voxels_saved_by_dirty_region > 250000ull);
    CHECK(sdf.GetCascade(0).last_dispatch_voxels == 1000ull);

    // 4. Huge dirty box (>= 50% volume) promotes automatically to full revox.
    sdf.MarkDirtyWorldBounds(math::v3{-30.0f, -30.0f, -30.0f}, math::v3{30.0f, 30.0f, 30.0f});
    CHECK(sdf.CascadeNeedsVoxelization(0));
    CHECK(sdf.GetCascade(0).full_revox_required);
    cmd.ClearDispatches();
    sdf.DispatchVoxelization(&cmd, 0, 2);
    CHECK(cmd.dispatches[0].gx == 16 && cmd.dispatches[0].gy == 16 && cmd.dispatches[0].gz == 16);
    CHECK(sdf.GetStats().full_cascade_dispatches == 2);

    // Cleanup all handles (including mip UBOs and dummy geometry buffers) -> zero leaks!
    sdf.Shutdown();
    dev.DestroyBuffer(res.vertex_buffer);
    dev.DestroyBuffer(res.meshlet_buffer);
    dev.DestroyBuffer(res.meshlet_vertices_buffer);
    dev.DestroyBuffer(res.meshlet_triangles_buffer);
    dev.DestroyBuffer(res.cluster_map_buffer);
    dev.DestroyBuffer(res.instance_data_buffer);
    CHECK(dev.LiveCount() == 0);
    CHECK(!dev.doubleDestroy);
}

void TestPCGReadbackR16F(GlobalSDFLifetimeDevice& dev) {
    dev.ResetCounters();
    pcg::PCGSDFReadbackManager mgr;
    CHECK(mgr.Initialize(&dev, 4u, DataFormat::R16_Float));
    CHECK(mgr.GetFormat() == DataFormat::R16_Float);
    CHECK(dev.LiveCount() == 1);
    // Verify staging buffer is 4^3 * 2B = 128B (half of R32F 256B).
    const ResourceHandle rbHandle = static_cast<ResourceHandle>(dev.live.begin()->first);
    const auto bsIt = dev.bufferStorage_.find(static_cast<u64>(rbHandle));
    CHECK(bsIt != dev.bufferStorage_.end());
    CHECK(bsIt->second.size() == 4ull * 4ull * 4ull * 2ull);

    // Seed half-float values (32768.0 = 0x7800, -1.0 = 0xBC00, 0.5 = 0x3800) and verify decode.
    std::vector<u16> halves(64, 0x7800u);
    halves[0] = 0xBC00u; // -1.0
    halves[1] = 0x3800u; // +0.5
    CHECK(dev.UpdateBufferData(rbHandle, halves.data(), halves.size() * sizeof(u16), 0));

    RecordingComputeCommandBuffer cmd(dev);
    mgr.IssueReadback(&cmd, handles::INVALID_RESOURCE);
    CHECK(mgr.ReadbackData());
    CHECK(mgr.IsDataReady());
    CHECK(std::fabs(mgr.SampleSDF(math::v3{0.0f, 0.0f, 0.0f}, math::v3{0.0f, 0.0f, 0.0f}, 1.0f) - (-1.0f)) < 1e-4f);
    CHECK(std::fabs(mgr.SampleSDF(math::v3{1.0f, 0.0f, 0.0f}, math::v3{0.0f, 0.0f, 0.0f}, 1.0f) - 0.5f) < 1e-4f);
    CHECK(std::fabs(mgr.SampleSDF(math::v3{2.0f, 2.0f, 2.0f}, math::v3{0.0f, 0.0f, 0.0f}, 1.0f) - 32768.0f) < 1e-2f);
    mgr.Shutdown();
    CHECK(dev.LiveCount() == 0);
}

} // namespace

int main() {
    GlobalSDFLifetimeDevice dev;
    TestInvalidConfigs(dev);
    TestSuccessInitStatsAndDoubleShutdown(dev);
    TestMainTextureFailureAndRetry(dev);
    TestOptionalMipFailureDegradation(dev);
    TestVoxelizationFailureAndRepeatedRoundTrips(dev);
    TestDynamicR16FFormatAndFailClosed(dev);
    TestIncrementalDirtyRegionDispatch(dev);
    TestPCGReadbackR16F(dev);
    std::printf("UnitGlobalSDFLifetime: ALL PASSED\n");
    return 0;
}

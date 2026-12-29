#include "MockStreamingDevice.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/Lumen/DDGI/LumenDDGIPass.h"
#include "Graphics/Lumen/WRC/LumenWRCPass.h"

#include "Graphics/Lumen/SurfaceCache/SurfaceCacheTypes.h"
#include "Graphics/Lumen/SurfaceCache/CardGenerator.h"
#include "Graphics/Lumen/SurfaceCache/SurfaceCachePass.h"
#include "Graphics/MaterialInstance.h"
#include "Graphics/Nanite/GPUDrivenDrawPipeline.h"
#include "EngineTest/Utils/TestEnv.h"
#include "Utilities/MathAccess.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <unordered_map>

using namespace primal::graphics;
using namespace primal::graphics::lumen;
using namespace primal::graphics::rhi;

namespace {
#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Lumen lifecycle check failed at %d: %s\n", __LINE__, #expr); \
    std::abort(); } } while (false)

// Exercise the real pass owners and shader loaders on the CPU. No driver is
// created and no work is submitted. Each failure point is a single Create* call.
class LifetimeDevice : public MockRHIDeviceForStreaming {
    enum class Kind { Buffer, Texture, Shader, Pipeline, Set, SetLayout, Layout, Sync };
    std::unordered_map<u64, Kind> live_;

    u64 Create(Kind kind) {
        if (++createCalls == failAt) return handles::INVALID_RESOURCE;
        const auto handle = ++nextBufferHandle_;
        CHECK(live_.emplace(handle, kind).second);
        return handle;
    }

    void Require(u64 handle, Kind kind) const {
        const auto it = live_.find(handle);
        CHECK(it != live_.end() && it->second == kind);
    }

    void Destroy(u64 handle, Kind kind) {
        Require(handle, kind);
        live_.erase(handle);
    }

public:
    bool rejectWrites{};
    u32 mapCalls{}, failMapAt{};
    ResourceHandle rejectMap{handles::INVALID_RESOURCE}, lastReadback{handles::INVALID_RESOURCE};
    std::unordered_map<ResourceHandle, u64> readbackBytes;
    u32 readbackMaps{};

    LifetimeDevice() { nextBufferHandle_ = ~u64(0); } // handle zero is valid

    RHIPlatform GetPlatform() const override { return RHIPlatform::Vulkan; }
    bool Submit(const QueueSubmitInfo&) override { std::abort(); }

    ResourceHandle CreateBuffer(const BufferDesc& desc) override {
        // The eight-probe WRC priority copy is independent of the 64-byte funnel.
        if (desc.memoryUsage == GPUMemoryUsage::Readback) CHECK(desc.size == 32 || desc.size >= 64);
        auto h = MockRHIDeviceForStreaming::CreateBuffer(desc);
        if (h != handles::INVALID_RESOURCE) {
            CHECK(live_.emplace(h, Kind::Buffer).second);
            if (desc.memoryUsage == GPUMemoryUsage::Readback) readbackBytes.emplace(h, desc.size);
        }
        return h;
    }
    void DestroyBuffer(ResourceHandle h) override {
        Destroy(h, Kind::Buffer);
        readbackBytes.erase(h);
        MockRHIDeviceForStreaming::DestroyBuffer(h);
    }
    void* MapBuffer(ResourceHandle h, u64 offset, u64 size) override {
        Require(h, Kind::Buffer);
        if (readbackBytes.count(h)) {
            ++readbackMaps;
            lastReadback = h;
        }
        if (++mapCalls == failMapAt) {
            CHECK(bufferStorage_.at(h).size() == (failMapAt == 1 ? sizeof(WRCVolumeData) : 3 * sizeof(u32)));
            return nullptr;
        }
        return rejectWrites || h == rejectMap ? nullptr : MockRHIDeviceForStreaming::MapBuffer(h, offset, size);
    }
    ResourceHandle CreateTexture(const TextureDesc&) override { return Create(Kind::Texture); }
    void DestroyTexture(ResourceHandle h) override { Destroy(h, Kind::Texture); }
    ShaderHandle CreateShader(const void* data, size_t bytes, ShaderStage stage, const char*) override {
        // Fixtures use the production .comp.spv paths, including case on Linux.
        u32 magic = 0;
        CHECK(stage == ShaderStage::Compute && data && bytes >= 5 * sizeof(u32));
        std::memcpy(&magic, data, sizeof(magic));
        CHECK(magic == 0x07230203u);
        return Create(Kind::Shader);
    }
    void DestroyShader(ShaderHandle h) override { Destroy(h, Kind::Shader); }
    DescriptorSetLayoutHandle CreateDescriptorSetLayout(const DescriptorSetLayoutDesc&) override {
        return Create(Kind::SetLayout);
    }
    void DestroyDescriptorSetLayout(DescriptorSetLayoutHandle h) override { Destroy(h, Kind::SetLayout); }
    PipelineLayoutHandle CreatePipelineLayout(const PipelineLayoutDesc& desc) override {
        for (u32 i = 0; i < desc.setLayoutCount; ++i) Require(desc.setLayouts[i], Kind::SetLayout);
        return Create(Kind::Layout);
    }
    void DestroyPipelineLayout(PipelineLayoutHandle h) override { Destroy(h, Kind::Layout); }
    PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc) override {
        Require(desc.computeShader, Kind::Shader);
        Require(desc.layout, Kind::Layout);
        return Create(Kind::Pipeline);
    }
    void DestroyPipeline(PipelineHandle h) override { Destroy(h, Kind::Pipeline); }
    DescriptorSetHandle CreateDescriptorSet(const DescriptorSetDesc& desc) override {
        Require(desc.layout, Kind::SetLayout);
        return Create(Kind::Set);
    }
    void DestroyDescriptorSet(DescriptorSetHandle h) override { Destroy(h, Kind::Set); }
    SyncHandle CreateSync() override { return Create(Kind::Sync); }
    void DestroySync(SyncHandle h) override { Destroy(h, Kind::Sync); }

    void CheckDrained() const {
        CHECK(live_.empty() && bufferStorage_.empty() && readbackBytes.empty() && !doubleDestroy);
    }
};

// Only CPU recording is allowed. Submission through either the device or
// the command buffer is a test failure.
class WRCUploadCommands : public RHICommandBuffer {
public:
    explicit WRCUploadCommands(RHIDeviceBase& device) : RHICommandBuffer(device, CommandQueueType::Graphics) {}
    u32 dispatches{}, barriers{}, copies{}, binds{}, hostWrites{};

    bool Initialize() override { return true; }
    void BeginRenderPass(const RenderPassDesc&) override { std::abort(); }
    void BeginRenderPass(RenderPassHandle) override { std::abort(); }
    void EndRenderPass() override { std::abort(); }
    void SetViewport(const ViewportDesc&) override {}
    void SetScissor(const Rect&) override {}
    void BindGraphicsPipeline(PipelineHandle) override { std::abort(); }
    void BindVertexBuffers(u32, u32, const ResourceHandle*, const u64*) override {}
    void BindIndexBuffer(ResourceHandle, DataFormat, u64) override {}
    void BindDescriptorSets(PipelineBindPoint, PipelineLayoutHandle, u32, u32, const DescriptorSetHandle*,
                            u32, const u32*) override { ++binds; }
    void PushConstants(PipelineLayoutHandle, ShaderStage, u32, u32, const void*) override {}
    void SetComputeBytes(u32, const void*, u32) override {}
    void WriteTimestamp(QueryPoolHandle, u32) override {}
    void Draw(u32, u32, u32, u32) override { std::abort(); }
    void DrawIndexed(u32, u32, u32, u32, u32) override { std::abort(); }
    void DrawIndirect(ResourceHandle, u64, u32) override { std::abort(); }
    void BindComputePipeline(PipelineHandle) override {}
    void Dispatch(u32 x, u32 y, u32 z) override {
        CHECK(x == (dispatches < 2 ? 3u : 1u) && y == 1 && z == 1);
        ++dispatches;
    }
    void DispatchIndirect(ResourceHandle, u64) override { std::abort(); }
    void CopyBuffer(ResourceHandle, ResourceHandle, u64, u64, u64) override { ++copies; }
    void CopyBufferToTexture(ResourceHandle, ResourceHandle, const BufferTextureCopyRegion*, u32) override {}
    void CopyTextureToBuffer(ResourceHandle, ResourceHandle, const BufferTextureCopyRegion*, u32) override {}
    void BlitTexture(ResourceHandle, ResourceHandle, const TextureBlitRegion*, u32, FilterMode) override {}
    void GenerateMipmaps(ResourceHandle) override {}
    void InsertBarrier(const ResourceBarrier*, u32 count) override { barriers += count; }
    void MemoryBarrier(PipelineStage src, PipelineStage dst, AccessFlag writes, AccessFlag reads) override {
        if (src == PipelineStage::Host && dst == PipelineStage::ComputeShader &&
            writes == AccessFlag::HostWrite && reads == (AccessFlag::ShaderRead | AccessFlag::UniformRead))
            ++hostWrites;
    }

protected:
    bool resetImpl() override { return true; }
    bool beginImpl() override { return true; }
    bool endImpl() override { return true; }
    bool submitImpl(u32) override { std::abort(); }
    bool waitForCompletionImpl() override { std::abort(); }
};

void CheckWorldBounceMaterialIdReuse() {
    auto& draw = nanite::GPUDrivenDrawPipeline::Get();
    constexpr u32 materialId = 7;
    MaterialInstance original(nullptr), replacement(nullptr);
    original.CertifySurfaceBakeTexture(101);
    replacement.CertifySurfaceBakeTexture(102);

    draw.SetSurfaceBakeMaterialSource(materialId, &original);
    const u64 first = draw.GetWorldBounceMaterialDigest(materialId);
    CHECK(first != 0);
    draw.RemoveSurfaceBakeMaterialSource(&original);
    CHECK(draw.GetWorldBounceMaterialDigest(materialId) == 0);

    draw.SetSurfaceBakeMaterialSource(materialId, &replacement);
    const u64 second = draw.GetWorldBounceMaterialDigest(materialId);
    CHECK(second != 0 && second != first);
    draw.RemoveSurfaceBakeMaterialSource(&replacement);
}

void CheckWRCFrameUploads() {
    using namespace primal::graphics::rendergraph;
    CHECK(!primaltest::SetEnv("PRIMAL_WRC_PREFILTER", "0"));
    CHECK(!primaltest::SetEnv("PRIMAL_WRC_DUMP", "0"));
    LifetimeDevice device;
    LumenWRCPass pass;
    WRCRuntimeParams params{};
    params.probe_count_x = params.probe_count_y = params.probe_count_z = 2;
    params.update_budget_probes_per_frame = 3;
    auto record = [&](u32 fail) {
        RenderGraph graph(device);
        WRCUploadCommands commands(device);
        u32 consumers = 0;
        pass.AddPass(graph, {}, 1);
        struct Data {};
        graph.AddPass<Data>("ConsumeWRC", RGPassType::Compute, RGPassCategory::Lighting,
            [](Data&, RenderGraphBuilder& builder) { builder.SideEffect(); },
            [&](const Data&, RenderGraphContext&) { ++consumers; });
        graph.Compile();
        device.mapCalls = 0;
        device.failMapAt = fail;
        const bool executed = graph.ExecuteChecked(&commands);
        device.failMapAt = 0;
        if (fail) {
            CHECK(!executed && device.mapCalls == fail && !consumers);
            CHECK(!commands.dispatches && !commands.binds && !commands.barriers && !commands.copies);
            CHECK(!commands.hostWrites);
        } else {
            CHECK(executed && consumers == 1 && commands.dispatches == 3 && commands.binds == 3);
            CHECK(commands.barriers == 4 && commands.hostWrites == 1);
        }
    };
    for (u32 fail : {1u, 2u}) {
        // Discard each failed recording, then reconstruct the pass and retry
        // exactly the same frame, including its first dummy layout transition.
        for (u32 fault : {fail, 0u}) {
            CHECK(pass.Initialize(&device, params));
            pass.SetOfflineSDFSource(0xF007, {}, {1, 1, 1}, 1);
            record(fault);
            pass.Shutdown();
            device.CheckDrained();
        }
    }
}

void CheckWRCCounterClears() {
    using namespace primal::graphics::rendergraph;
    struct Device final : LifetimeDevice {
        ResourceHandle zeros{handles::INVALID_RESOURCE};
        std::array<ResourceHandle, 3> counters{};
        u32 created{}, zeroMaps{}, fail{};
        ResourceHandle CreateBuffer(const BufferDesc& desc) override {
            const bool source = desc.name == "WRC.CounterZeros";
            const bool target = (desc.bindFlags & u32(BufferUsageFlags::TransferDst)) &&
                                (desc.bindFlags & u32(ResourceUsage::UnorderedAccess));
            if (!source && !target) return LifetimeDevice::CreateBuffer(desc);
            if (++created == fail) return handles::INVALID_RESOURCE;
            const auto h = LifetimeDevice::CreateBuffer(desc);
            if (source) {
                CHECK(created == 1 && desc.size == 16384 && desc.memoryUsage == GPUMemoryUsage::Dynamic);
                CHECK(desc.bindFlags == u32(BufferUsageFlags::TransferSrc));
                zeros = h;
            } else {
                CHECK(created >= 2 && created <= 4);
                counters[created - 2] = h;
            }
            auto& bytes = bufferStorage_.at(h);
            std::fill(bytes.begin(), bytes.end(), 0xab);
            return h;
        }
        void* MapBuffer(ResourceHandle h, u64 offset, u64 size) override {
            if (h == zeros) {
                CHECK(++zeroMaps == 1);
                if (fail == 5) return nullptr;
            }
            for (u32 i = 1; i < created; ++i) CHECK(h != counters[i - 1]);
            return LifetimeDevice::MapBuffer(h, offset, size);
        }
    };
    struct Commands final : WRCUploadCommands {
        Device& dev;
        u32 clears{}, restored{}, reports{};
        bool canClear{}, ready{}, canRead{};
        explicit Commands(Device& d) : WRCUploadCommands(d), dev(d) {}
        void MemoryBarrier(PipelineStage from, PipelineStage to, AccessFlag src, AccessFlag dst) override {
            WRCUploadCommands::MemoryBarrier(from, to, src, dst);
            if (from == (PipelineStage::Host | PipelineStage::ComputeShader | PipelineStage::Transfer) &&
                to == PipelineStage::Transfer && (u32(src) & u32(AccessFlag::ShaderWrite)) &&
                (u32(src) & u32(AccessFlag::TransferRead)) && (u32(src) & u32(AccessFlag::HostWrite)) &&
                dst == (AccessFlag::TransferRead | AccessFlag::TransferWrite)) canClear = true;
            if (from == PipelineStage::Transfer && to == PipelineStage::ComputeShader &&
                src == AccessFlag::TransferWrite && dst == (AccessFlag::ShaderRead | AccessFlag::ShaderWrite))
                ready = restored == 3;
            if (dispatches >= 2 && to == PipelineStage::Transfer && (u32(src) & u32(AccessFlag::ShaderWrite)) &&
                dst == AccessFlag::TransferRead) canRead = true;
        }
        void CopyBuffer(ResourceHandle src, ResourceHandle dst, u64 from, u64 to, u64 bytes) override {
            if (src == dev.zeros) {
                constexpr u64 sizes[]{64, 8192, 16384};
                CHECK(canClear && !dispatches && clears < 3 && dst == dev.counters[clears]);
                auto& data = dev.bufferStorage_.at(dst);
                CHECK(!from && !to && data.size() == bytes && bytes == sizes[clears]);
                std::memcpy(data.data(), dev.bufferStorage_.at(src).data(), bytes);
                ++clears;
            } else if (dev.created && std::find(dev.counters.begin(), dev.counters.end(), src) != dev.counters.end()) {
                CHECK(canRead && reports < 3 && src == dev.counters[reports]);
                CHECK(!from && !to && dev.readbackBytes.at(dst) == bytes && dev.bufferStorage_.at(src).size() == bytes);
                ++reports;
            }
        }
        void RequireBufferState(ResourceHandle h, ResourceState state) override {
            CHECK(clears == 3 && restored < 3 && h == dev.counters[restored]);
            CHECK(state == ResourceState::UnorderedAccess);
            ++restored;
        }
        void Dispatch(u32 x, u32 y, u32 z) override {
            CHECK(ready);
            WRCUploadCommands::Dispatch(x, y, z);
            if (dispatches == 2 && dev.created) for (auto h : dev.counters) {
                auto& bytes = dev.bufferStorage_.at(h);
                CHECK(std::all_of(bytes.begin(), bytes.end(), [](u8 b) { return b == 0; }));
                std::fill(bytes.begin(), bytes.end(), 0xcd); // preceding frame's atomic writes
            }
        }
    };

    LumenWRCPass pass;
    WRCRuntimeParams params{};
    params.probe_count_x = params.probe_count_y = params.probe_count_z = 2;
    params.update_budget_probes_per_frame = 3;
    for (u32 mode : {0u, 1u, 2u, 3u}) {
        CHECK(!primaltest::SetEnv("PRIMAL_WRC_TRACE_STATS", mode & 1 ? "1" : "0"));
        CHECK(!primaltest::SetEnv("PRIMAL_WRC_BOUNDS_DUMP", mode & 2 ? "1" : "0"));
        const bool diagnostic = mode || WRCDumpEnabled();
        for (u32 fail = 0; fail <= (diagnostic ? 5u : 0u); ++fail) {
            Device device;
            device.fail = fail;
            CHECK(pass.Initialize(&device, params) == !fail);
            if (!fail) {
                CHECK(device.created == (diagnostic ? 4u : 0u));
                pass.SetOfflineSDFSource(0xF007, {}, {1, 1, 1}, 1);
                for (u32 frame : {117u, 118u, 119u}) {
                    RenderGraph graph(device);
                    Commands commands(device);
                    commands.ready = !diagnostic;
                    pass.BeginProbeReadbacks(2);
                    pass.AddPass(graph, {}, frame);
                    graph.Compile();
                    CHECK(graph.ExecuteChecked(&commands));
                    CHECK(commands.dispatches >= 3 && commands.clears == (diagnostic ? 3u : 0u));
                    const u32 requested = (mode & 2) ? 3u : (mode & 1) ? 1u : 0u;
                    CHECK(commands.reports == (frame == 118 ? requested : 0u));
                    pass.CancelProbeReadbacks();
                    CHECK(device.readbackMaps == 0);
                }
                CHECK(device.zeroMaps == (diagnostic ? 1u : 0u));
                pass.Shutdown();
            }
            device.CheckDrained();
        }
    }
    CHECK(!primaltest::SetEnv("PRIMAL_WRC_TRACE_STATS", "0"));
    CHECK(!primaltest::SetEnv("PRIMAL_WRC_BOUNDS_DUMP", "0"));
}

// CPU readback in the exact std430 layout consumed by WRCCardInject.comp.
// Each of eight probes has one uint2 header and sixteen uint2 entries.
void CheckWRCCardList() {
    CHECK(!primaltest::SetEnv("PRIMAL_WRC_CARD_INJECT", "1"));
    CHECK(!primaltest::SetEnv("PRIMAL_WRC_INJECT_CAP", "0.6"));
    LifetimeDevice device;
    LumenWRCPass pass;
    WRCRuntimeParams params{};
    params.probe_count_x = params.probe_count_y = params.probe_count_z = 2;
    params.probe_spacing = 8.0f;
    CHECK(pass.Initialize(&device, params));
    pass.SetVolumeOrigin({0, 0, 0});
    const auto initialBuffers = device.bufferStorage_.size();
    const auto lastInitialHandle = device.nextBufferHandle_;
    auto table = [&]() {
        CHECK(device.bufferStorage_.size() == initialBuffers + 1);
        for (const auto& [handle, data] : device.bufferStorage_) {
            if (handle <= lastInitialHandle) continue;
            CHECK(data.size() == 8u * 136u);
            return handle;
        }
        CHECK(false);
        return u64{};
    };

    std::array<SurfaceCacheCard, 17> cards{};
    auto place = [&](u32 probe) {
        // At the chosen probe d² is clamped to 1 and area is (i+1)/16.
        // At every other probe d² >= 64, so even the largest weight is < 0.01.
        for (u32 i = 0; i < cards.size(); ++i) {
            auto& card = cards[i];
            card.resolution = 32;
            card.axis_direction = 2;
            card.center = {float(probe & 1) * 8, float((probe >> 1) & 1) * 8,
                           float(probe >> 2) * 8, 0};
            card.extent = {float(i + 1) / 32, 0.5f, 0.125f, 0};
        }
    };
    auto verify = [&](u32 probe, u32 count) {
        // The expected byte stream is independent of the producer's stride.
        // Include every unused pair and the very last word of the buffer.
        std::array<u32, 8 * 34> expected{};
        const u32 base = probe * 34;
        expected[base] = (std::min)(count, 16u);
        for (u32 i = 0; i < expected[base]; ++i) {
            const u32 card = count - 1 - i;
            expected[base + 2 + 2 * i] = card;
            expected[base + 3 + 2 * i] = std::bit_cast<u32>(0.3f * float(card + 1) / 16);
        }
        const auto h = table();
        CHECK(!std::memcmp(device.bufferStorage_.at(h).data(), expected.data(), sizeof(expected)));
        return h;
    };

    u32 epoch = 1;
    CHECK(pass.UpdateProbeCardList(nullptr, 0, epoch));
    CHECK(device.bufferStorage_.size() == initialBuffers);
    place(7);
    for (u32 count : {1u, 8u, 9u, 16u, 17u}) {
        CHECK(pass.UpdateProbeCardList(cards.data(), count, ++epoch));
        const auto h = verify(7, count);
        const u32 creates = device.createCalls;
        device.rejectWrites = true;
        CHECK(pass.UpdateProbeCardList(cards.data(), count, epoch));
        device.rejectWrites = false;
        CHECK(device.createCalls == creates && verify(7, count) == h);
    }

    // Same cardinality, new generation. A failed candidate must never
    // overwrite the old bytes, leak a new buffer or suppress the retry.
    u32 previous = 7;
    for (bool failCreate : {true, false}) {
        const auto old = table();
        const u32 next = failCreate ? 0 : 3;
        place(next);
        const u32 creates = device.createCalls;
        device.failAt = failCreate ? creates + 1 : 0;
        device.rejectWrites = !failCreate;
        CHECK(!pass.UpdateProbeCardList(cards.data(), 17, ++epoch));
        CHECK(device.createCalls == creates + 1 && verify(previous, 17) == old);
        device.failAt = 0;
        device.rejectWrites = false;
        CHECK(pass.UpdateProbeCardList(cards.data(), 17, epoch));
        CHECK(verify(next, 17) != old && !device.bufferStorage_.count(old));
        previous = next;
    }

    const auto old = table();
    CHECK(pass.UpdateProbeCardList(nullptr, 0, ++epoch));
    CHECK(device.bufferStorage_.size() == initialBuffers && !device.bufferStorage_.count(old));
    CHECK(pass.UpdateProbeCardList(cards.data(), 17, ++epoch));
    verify(previous, 17);
    device.rejectWrites = true;
    CHECK(!pass.UpdateProbeCardList(cards.data(), 17, ++epoch));
    pass.Shutdown();
    device.CheckDrained();
}

// Diagnostic results use the recording slot, even when it differs from
// frame % 3. Each of the three destinations is mapped at most once.
void CheckWRCDiagnosticReadbacks() {
    struct Device final : LifetimeDevice {
        std::array<ResourceHandle, 3> observed{};
        void* MapBuffer(ResourceHandle h, u64 offset, u64 size) override {
            if (readbackBytes.count(h)) observed[readbackMaps % 3] = h;
            return LifetimeDevice::MapBuffer(h, offset, size);
        }
    } device;
    auto& fences = device.FrameSlotCompletions();
    WRCProbeReadbacks reads;
    reads.Initialize(device, 8, 8, false, true);
    CHECK(device.readbackBytes.size() == 9);
    constexpr auto none = handles::INVALID_RESOURCE;
    auto capture = [&](u32 slot, u32 frame) {
        CHECK(slot != frame % 3 && fences.Publish(slot));
        reads.Begin(slot, "test");
        CHECK(!reads.Record(frame - 1, false).Any());
        const auto dst = reads.Record(frame, true);
        CHECK(dst.counts == none && device.readbackBytes.at(dst.funnel) == 64 &&
              device.readbackBytes.at(dst.bins) == 8192 && device.readbackBytes.at(dst.cardFailures) == 16384);
        const std::array destinations{dst.funnel, dst.bins, dst.cardFailures};
        for (u32 i = 0; i < destinations.size(); ++i) {
            auto& bytes = device.bufferStorage_.at(destinations[i]);
            const u32 marker = frame + i;
            std::memcpy(bytes.data(), &marker, sizeof(marker));
        }
        return destinations;
    };
    for (u32 failure = 0; failure < 4; ++failure) {
        capture(2, 118);
        if (failure == 0) reads.Cancel();
        if (failure == 1) reads.Commit(2, false);
        if (failure == 2) reads.Commit(1, true);
        if (failure == 3) {
            CHECK(fences.Publish(2));
            reads.Commit(2, true);
        }
        reads.OnConfirmedIdle("test");
        CHECK(device.readbackMaps == 0);
    }
    const auto first = capture(2, 238);
    reads.Commit(2, true);
    reads.Begin(2, "test"); // same serial
    CHECK(fences.Publish(1));
    reads.Begin(1, "test"); // other slot
    CHECK(device.readbackMaps == 0);
    CHECK(fences.Publish(2));
    reads.Begin(2, "test");
    CHECK(device.readbackMaps == 3 && device.observed == first);
    reads.Begin(2, "test");
    CHECK(device.readbackMaps == 3);

    const auto next = capture(0, 358);
    reads.Commit(0, true);
    reads.CompleteAfterWait(2, "test");
    CHECK(device.readbackMaps == 3);
    device.rejectMap = next[1];
    reads.CompleteAfterWait(0, "test");
    device.rejectMap = none;
    CHECK(device.readbackMaps == 6 && device.observed == next);
    const auto last = capture(2, 478);
    reads.Commit(2, true);
    reads.OnConfirmedIdle("test");
    CHECK(device.readbackMaps == 9 && device.observed == last);
    reads.Shutdown();
    device.CheckDrained();
}

void CheckWRCProbeReadbacks() {
    LifetimeDevice device;
    auto& fences = device.FrameSlotCompletions();
    WRCProbeReadbacks reads;
    auto choose = [&]() {
        std::array<u32, 3> out{~0u, ~0u, ~0u};
        reads.FillUpdateList(out.data());
        CHECK(out[0] < 8 && out[1] < 8 && out[0] != out[1] && out[2] == ~0u);
        return std::pair{out[0], out[1]};
    };
    auto copy = [&](u32 frame, u32 first) {
        auto dst = reads.Record(frame, false);
        // Simulate the transfer only. It must remain invisible until the
        // corresponding graphics submission has actually completed.
        auto& data = device.bufferStorage_.at(dst.counts);
        CHECK(data.size() == 8 * sizeof(u32));
        std::array<u32, 8> counters{};
        counters[first] = 20;
        counters[5] = 10;
        std::memcpy(data.data(), counters.data(), data.size());
        CHECK(dst.funnel == handles::INVALID_RESOURCE && dst.bins == handles::INVALID_RESOURCE &&
              dst.cardFailures == handles::INVALID_RESOURCE);
        return dst.counts;
    };
    reads.Initialize(device, 8, 8, false);
    CHECK(device.bufferStorage_.empty());
    CHECK(reads.Record(0, false).counts == handles::INVALID_RESOURCE);
    reads.Shutdown();
    device.CheckDrained();

    // An optional ring allocation failure must leave the budget intact.
    device.failAt = device.createCalls + 2;
    reads.Initialize(device, 8, 2, false);
    CHECK(device.bufferStorage_.empty() && choose() == std::make_pair(0u, 1u));
    CHECK(choose() == std::make_pair(2u, 3u));
    reads.Shutdown();
    device.CheckDrained();

    device.failAt = 0;
    reads.Initialize(device, 8, 2, true);
    CHECK(device.bufferStorage_.size() == 6);
    CHECK(reads.Record(256, false).counts == handles::INVALID_RESOURCE);
    CHECK(fences.Publish(1));
    reads.Begin(1, {});
    const auto first = copy(256, 7);
    reads.Commit(1, true);
    reads.Begin(1, {}); // serial unchanged
    CHECK(fences.Publish(2));
    reads.Begin(2, {}); // completion of the wrong slot
    CHECK(device.readbackMaps == 0 && choose() == std::make_pair(0u, 1u));
    CHECK(fences.Publish(1));
    reads.Begin(1, {});
    CHECK(device.readbackMaps == 1 && device.lastReadback == first);
    CHECK(choose() == std::make_pair(7u, 5u));
    const auto debug = reads.Record(358, true); // original funnel source frame
    CHECK(debug.counts == handles::INVALID_RESOURCE && debug.funnel != handles::INVALID_RESOURCE &&
          debug.funnel != first && debug.bins == handles::INVALID_RESOURCE &&
          debug.cardFailures == handles::INVALID_RESOURCE);
    reads.Commit(1, true);
    CHECK(fences.Publish(1));
    reads.Begin(1, {});
    CHECK(device.readbackMaps == 2 && device.lastReadback == debug.funnel);
    CHECK(choose() == std::make_pair(7u, 5u));

    // Failed, cancelled and still-pending copies cannot suppress the last
    // good priority window. New work may complete on a different host slot.
    reads.Cancel();
    CHECK(reads.Record(512, false).counts == handles::INVALID_RESOURCE);
    CHECK(choose() == std::make_pair(7u, 5u));
    for (u32 i = 0; i < 3; ++i) {
        CHECK(fences.Publish(0));
        reads.Begin(0, {});
        copy(512 + i * 256, 6);
        if (i == 0) reads.Cancel();
        else reads.Commit(0, i == 2);
        CHECK(choose() == std::make_pair(7u, 5u) && device.readbackMaps == 2);
    }
    CHECK(fences.Publish(0));
    reads.Begin(0, {});
    CHECK(choose() == std::make_pair(6u, 5u) && device.readbackMaps == 3);

    // Neither a missing receipt, wrong submit slot, failed signal nor stale
    // publication is made readable by a subsequent successful idle wait.
    for (u32 fault = 0; fault < 4; ++fault) {
        reads.ResetAfterDrain();
        CHECK(fences.Publish(0));
        reads.Begin(0, {});
        copy(512, 7);
        if (fault == 0) reads.Cancel();
        if (fault == 1) reads.Commit(1, true);
        if (fault == 2) reads.Commit(0, false);
        if (fault == 3) {
            CHECK(fences.Publish(0));
            reads.Commit(0, true);
        }
        reads.CompleteAfterWait(0, {});
        reads.OnConfirmedIdle({});
        CHECK(device.readbackMaps == 3 && choose() == std::make_pair(0u, 1u));
    }
    // The synchronous owner does not publish frame-slot serials.
    fences.Invalidate();
    reads.Begin(0, {});
    copy(768, 7);
    reads.Commit(0, true);
    reads.CompleteAfterWait(1, {});
    CHECK(device.readbackMaps == 3);
    reads.CompleteAfterWait(0, {});
    reads.CompleteAfterWait(0, {});
    CHECK(device.readbackMaps == 4 && choose() == std::make_pair(7u, 5u));
    reads.Begin(0, {});
    copy(1024, 4);
    reads.Commit(0, true);
    CHECK(device.readbackMaps == 4);
    reads.OnConfirmedIdle({}); // submit succeeded, first command wait failed
    CHECK(device.readbackMaps == 5 && choose() == std::make_pair(4u, 5u));

    // A delayed old result cannot replace a newer request in another slot.
    reads.Begin(0, {});
    copy(1280, 7);
    reads.Commit(0, true);
    reads.Begin(1, {});
    copy(1536, 6);
    reads.Commit(1, true);
    CHECK(fences.Publish(1));
    reads.Begin(1, {});
    CHECK(fences.Publish(0));
    reads.Begin(0, {});
    CHECK(device.readbackMaps == 6 && choose() == std::make_pair(6u, 5u));

    reads.Begin(2, {});
    device.rejectMap = copy(1792, 4);
    reads.Commit(2, true);
    reads.CompleteAfterWait(2, {});
    device.rejectMap = handles::INVALID_RESOURCE;
    CHECK(device.readbackMaps == 7 && choose() == std::make_pair(2u, 3u));
    reads.Begin(0, {});
    copy(2048, 7);
    reads.Commit(0, true);
    reads.ResetAfterDrain();
    CHECK(fences.Publish(0));
    reads.Begin(0, {});
    CHECK(device.readbackMaps == 7 && choose() == std::make_pair(0u, 1u));

    // Reuse one completed priority list across a full wrap. The hot probe
    // must not also consume a round-robin entry when the cursor reaches it.
    auto publish = [&](u32 frame, const std::array<u32, 8>& samples) {
        reads.Begin(0, {});
        auto dst = reads.Record(frame, false);
        auto& data = device.bufferStorage_.at(dst.counts);
        CHECK(data.size() == sizeof(samples));
        std::memcpy(data.data(), samples.data(), data.size());
        reads.Commit(0, true);
        reads.CompleteAfterWait(0, {});
    };
    publish(2304, {0, 0, 0, 9, 0, 0, 0, 0});
    for (u32 next : {2u, 4u, 5u, 6u, 7u, 0u, 1u, 2u})
        CHECK(choose() == std::make_pair(3u, next));
    publish(2560, {0, 0, 7, 0, 8, 0, 0, 10});
    CHECK(choose() == std::make_pair(7u, 4u));
    publish(2816, {});
    CHECK(choose() == std::make_pair(3u, 4u));
    reads.Shutdown();
    device.CheckDrained();

    LumenWRCPass pass;
    WRCRuntimeParams params{};
    params.probe_count_x = params.probe_count_y = params.probe_count_z = 2;
    params.update_budget_probes_per_frame = 2;
    CHECK(pass.Initialize(&device, params));
    const auto counter = pass.GetConsumeCounterBuffer();
    auto& bytes = device.bufferStorage_.at(counter);
    std::fill(bytes.begin(), bytes.end(), 0xff);
    device.rejectMap = counter;
    CHECK(!pass.TryClearProbeField());
    device.rejectMap = handles::INVALID_RESOURCE;
    CHECK(pass.TryClearProbeField());
    CHECK(std::all_of(bytes.begin(), bytes.end(), [](u8 b) { return b == 0; }));
    pass.Shutdown();
    device.CheckDrained();
}

template<class Pass, class Params>
void CheckLifetime(const char* name, Params params) {
    LifetimeDevice device;
    Pass pass;
    params.probe_count_x = params.probe_count_y = params.probe_count_z = 2;
    CHECK(!pass.Initialize(nullptr, params));
    CHECK(pass.Initialize(&device, params));
    const u32 count = device.createCalls;
    CHECK(count && pass.Initialize(&device, params) && device.createCalls == count);
    device.rejectWrites = true;
    CHECK(!pass.TryClearProbeField());
    device.rejectWrites = false;
    CHECK(pass.TryClearProbeField());

    // Borrowed SC handles are intentionally absent from the device's live map.
    SurfaceCacheView view;
    view.card_data = 0xF001;
    view.card_lookup = 0xF002;
    view.grid_offsets = 0xF003;
    view.grid_cards = 0xF004;
    view.depth_atlas = 0xF005;
    view.lighting_atlas = 0xF006;
    view.lookup_count = 1;
    view.atlas_size = 64;
    if constexpr (std::is_same_v<Pass, LumenDDGIPass>) {
        const auto data = pass.GetSCCardDataBuffer();
        const auto offsets = pass.GetSCGridOffsetsBuffer();
        CHECK(device.bufferStorage_.count(data) && device.bufferStorage_.count(offsets));
        pass.SetSurfaceCacheResources(view);
        CHECK(pass.GetSCCardDataBuffer() == view.card_data && pass.GetSCGridOffsetsBuffer() == view.grid_offsets);
        pass.SetSurfaceCacheResources({});
        CHECK(pass.GetSCCardDataBuffer() == data && pass.GetSCGridOffsetsBuffer() == offsets);
        pass.SetSurfaceCacheResources(view);
        pass.ClearSurfaceCacheResources();
        CHECK(pass.GetSCCardDataBuffer() == data && pass.GetSCGridOffsetsBuffer() == offsets);
    }
    pass.SetSurfaceCacheResources(view);
    pass.Shutdown();
    pass.Shutdown();
    device.CheckDrained();

    device.rejectWrites = true;
    CHECK(!pass.Initialize(&device, params));
    device.CheckDrained();
    device.rejectWrites = false;

    // Optional readbacks or alternate trace pipelines may fall back. Hard
    // failures must release everything before Initialize returns to the caller.
    u32 failed = 0;
    for (u32 fail = 1; fail <= count; ++fail) {
        device.createCalls = 0;
        device.failAt = fail;
        if (pass.Initialize(&device, params)) {
            pass.Shutdown();
        } else {
            ++failed;
            CHECK(!pass.IsInitialized());
        }
        CHECK(device.createCalls >= fail);
        device.CheckDrained();
        device.createCalls = device.failAt = 0;
        CHECK(pass.Initialize(&device, params) && device.createCalls == count);
        pass.SetSurfaceCacheResources(view);
        pass.Shutdown();
        device.CheckDrained();
    }
    CHECK(failed > 0);
    {
        Pass other;
        CHECK(other.Initialize(&device, params));
        other.SetSurfaceCacheResources(view);
    }
    device.CheckDrained();
    std::fprintf(stderr, "%s CPU lifetime: %u injected failures, %u rollbacks, %u fallbacks\n",
                 name, count, failed, count - failed);
}
void CheckDynamicSurfaceCacheInPlaceAndLifetime() {
    using primal::math::m4x4;
    using primal::math::v3;
    using primal::math::v4;
    auto makeTrans = [](float tx, float ty, float tz, float s = 1.0f) {
        return primal::math::make_m4x4(
            v4{s, 0, 0, 0},
            v4{0, s, 0, 0},
            v4{0, 0, s, 0},
            v4{tx, ty, tz, 1}
        );
    };

    // 1) CardGenerator::TryUpdateInstanceTransformsInPlace:
    //    Baked static-page instance + baked dynamic instance + fallback instance.
    LifetimeDevice dev;
    CardGenerator gen;
    gen.Initialize(&dev, 1024, 64, 64);

    RHICardBakeData bake{};
    bake.geometry_digest = 0x123456789ull;
    bake.layout_digest = 0x987654321ull;
    for (u32 axis = 0; axis < 3; ++axis) {
        for (u32 dir = 0; dir < 2; ++dir) {
            RHICardBakeCard e{};
            e.center[0] = e.center[1] = e.center[2] = 0.0f;
            e.extent[0] = e.extent[1] = e.extent[2] = 1.0f;
            e.axis_direction = axis | (dir << 8);
            bake.cards.push_back(e);
        }
    }
    gen.RegisterMeshBaked(bake, makeTrans(-10.0f, 0.0f, 0.0f), /*id=*/0, /*staticSlot=*/5u);
    gen.RegisterMeshBaked(bake, makeTrans(  0.0f, 2.0f, 0.0f), /*id=*/1, /*staticSlot=*/7u);
    gen.RegisterMesh(v3{8.0f, 0.0f, -1.0f}, v3{10.0f, 2.0f, 1.0f}, /*id=*/2);
    CHECK(gen.TryRebuildCardAllocation());
    const u32 allocEpoch0 = gen.GetAllocationEpoch();
    const auto cardsBefore = gen.GetCards();
    CHECK(cardsBefore.size() == 18u);

    // Move instance 1 (baked + staticSlot) from (0,2,0) -> (+4,2,0) and instance 2 (fallback) by (+0,+1,+2)
    CardGenerator::InstanceTransformUpdate upds[2] = {
        {1u, makeTrans(4.0f, 2.0f, 0.0f), v3{3.0f, 1.0f, -1.0f}, v3{5.0f, 3.0f, 1.0f}},
        {2u, makeTrans(9.0f, 2.0f, 2.0f), v3{8.0f, 1.0f, 1.0f}, v3{10.0f, 3.0f, 3.0f}},
    };
    CHECK(gen.TryUpdateInstanceTransformsInPlace(upds));
    // Allocation epoch MUST NOT bump (static atlas preserved!)
    CHECK(gen.GetAllocationEpoch() == allocEpoch0);
    CHECK(gen.GetIncrementalUpdateEpoch() == 1u);
    CHECK(gen.GetDirtyCardIndices().size() == 12u);
    CHECK(gen.GetDirtyCardRects().size() == 12u);
    CHECK(gen.GetDirtyWorldBoxes().size() == 4u); // old+new for 2 moved instances

    const auto& cardsAfter = gen.GetCards();
    CHECK(cardsAfter.size() == cardsBefore.size());
    for (size_t i = 0; i < cardsAfter.size(); ++i) {
        // Atlas placements & resolutions MUST be bit-identical for every card!
        CHECK(cardsAfter[i].atlas_offset_x == cardsBefore[i].atlas_offset_x);
        CHECK(cardsAfter[i].atlas_offset_y == cardsBefore[i].atlas_offset_y);
        CHECK(cardsAfter[i].resolution == cardsBefore[i].resolution);
        if (cardsAfter[i].mesh_instance_id == 0u) {
            // Untouched static instance 0 is completely unchanged!
            CHECK(std::memcmp(&cardsAfter[i], &cardsBefore[i], sizeof(SurfaceCacheCard)) == 0);
        } else if (cardsAfter[i].mesh_instance_id == 1u) {
            CHECK(std::abs(cardsAfter[i].center.x - 4.0f) < 1e-4f);
            CHECK(std::abs(cardsAfter[i].center.y - 2.0f) < 1e-4f);
        } else if (cardsAfter[i].mesh_instance_id == 2u) {
            CHECK(std::abs(cardsAfter[i].center.z - 2.0f) < 1e-4f);
        }
    }

    // Fail-closed test 1: large non-uniform scale change (>25%) must return false without mutating!
    CardGenerator::InstanceTransformUpdate badScale[1] = {
        {1u, makeTrans(4.0f, 2.0f, 0.0f, 3.0f), v3{1.0f, -1.0f, -3.0f}, v3{7.0f, 5.0f, 3.0f}},
    };
    CHECK(!gen.TryUpdateInstanceTransformsInPlace(badScale));
    CHECK(gen.GetIncrementalUpdateEpoch() == 1u);

    // Fail-closed test 2: off-axis rotation on static-page mesh must return false!
    m4x4 rot45 = primal::math::make_m4x4(
        v4{0.70710678f, 0.70710678f, 0, 0},
        v4{-0.70710678f, 0.70710678f, 0, 0},
        v4{0, 0, 1, 0},
        v4{4, 2, 0, 1}
    );
    CardGenerator::InstanceTransformUpdate badRot[1] = {
        {1u, rot45, v3{2.5f, 0.5f, -1.0f}, v3{5.5f, 3.5f, 1.0f}},
    };
    CHECK(!gen.TryUpdateInstanceTransformsInPlace(badRot));

    gen.Shutdown();
    dev.CheckDrained();

    // 2) SurfaceCachePass with active-tile DispatchIndirect pipelines: zero leaked handles on Shutdown!
    LumenConfig cfg{};
    cfg.surface_cache_atlas_size = 512;
    cfg.surface_cache_page_size = 64;
    cfg.surface_cache_max_cards = 64;
    SurfaceCachePass scPass;
    CHECK(scPass.Initialize(&dev, cfg));
    CHECK(scPass.IsActiveTileIndirectReady());
    scPass.Shutdown();
    dev.CheckDrained();
    std::fprintf(stderr, "Dynamic SurfaceCache in-place & active-tile indirect lifetime: PASSED\n");
}
} // namespace

int main() {
    CheckWorldBounceMaterialIdReuse();
    CheckWRCFrameUploads();
    CheckWRCCounterClears();
    CheckWRCCardList();
    CheckWRCProbeReadbacks();
    CheckWRCDiagnosticReadbacks();
    CheckDynamicSurfaceCacheInPlaceAndLifetime();
    CheckLifetime<LumenDDGIPass>("DDGI", DDGIRuntimeParams{});
    CheckLifetime<LumenWRCPass>("WRC", WRCRuntimeParams{});
    return 0;
}

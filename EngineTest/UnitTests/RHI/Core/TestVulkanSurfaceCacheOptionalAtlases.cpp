// P1 rollback and slot reuse on a real Vulkan device. Only individual
// allocation failures are injected. All three compute kernels are production shaders.
#include "Common/CoreLogStream.h"
#include "Graphics/Lumen/SurfaceCache/LightDispatchBuffers.h"
#include "Graphics/Lumen/SurfaceCache/SurfaceCacheOptionalAtlases.h"
#include "Graphics/Lumen/SurfaceCache/SurfaceCacheTypes.h"
#include "Graphics/Lumen/WRC/WRCProbeReadbacks.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/Utils/ShaderRegistry.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>

namespace {
using namespace primal::graphics;
using namespace primal::graphics::lumen;
using namespace primal::graphics::rhi;

// A failed submit or wait gives no right to release potentially in-use objects.
// This process owns a single test device. Fail without running its destructors.
#define SC_REQUIRE(expr) do { if (!(expr)) { \
    PRIMAL_LOG_STREAM(Error, "Test") << "[SC recovery] line=" << __LINE__ << " failed " << #expr; \
    std::fflush(stderr); std::_Exit(1); } } while (false)

constexpr u32 size = 16, tile = 8, grid = size / tile;
using Pixel = std::array<u16, 4>;
using Image = std::array<Pixel, size * size>;
static_assert(sizeof(Image) == size * size * 8);
constexpr u16 one = 0x3c00, half = 0x3800, quarter = 0x3400;
constexpr Pixel poison{0x4000, 0x4000, 0x4000, one};

bool IsAtlas(RHIDeviceBase& device, ResourceHandle texture) {
    u32 w{}, h{};
    if (!device.GetTextureSize(texture, w, h)) return false;
    SC_REQUIRE(w == size && h == size && device.GetTextureFormat(texture) == DataFormat::RGBA16_Float);
    return true;
}

struct Allocator {
    RHIDeviceBase& device;
    u32 failAt, attempts{}, destroyed{};
    std::array<ResourceHandle, 2> rolledBack{};

    RHIPlatform GetPlatform() const { return device.GetPlatform(); }
    ResourceHandle CreateTexture(const TextureDesc& desc) {
        if (++attempts == failAt) return handles::INVALID_RESOURCE;
        const auto texture = device.CreateTexture(desc);
        SC_REQUIRE(IsAtlas(device, texture));
        if (attempts < failAt) rolledBack[attempts - 1] = texture;
        return texture;
    }
    void DestroyTexture(ResourceHandle texture) {
        SC_REQUIRE(IsAtlas(device, texture));
        device.DestroyTexture(texture);
        SC_REQUIRE(!IsAtlas(device, texture));
        ++destroyed;
    }
    ResourceHandle CreateBuffer(const BufferDesc& desc) { return device.CreateBuffer(desc); }
    void* MapBuffer(ResourceHandle h) { return device.MapBuffer(h); }
    void UnmapBuffer(ResourceHandle h) { device.UnmapBuffer(h); }
    void DestroyBuffer(ResourceHandle h) { device.DestroyBuffer(h); }
    DescriptorSetHandle CreateDescriptorSet(const DescriptorSetDesc& desc) { return device.CreateDescriptorSet(desc); }
    void DestroyDescriptorSet(DescriptorSetHandle h) { device.DestroyDescriptorSet(h); }
};

template<u32 N>
struct BoundKernel {
    using Types = std::array<DescriptorType, N>;
    using Resources = std::array<ResourceHandle, N>;

    Types types;
    DescriptorSetLayoutHandle setLayout;
    PipelineLayoutHandle layout;
    PipelineHandle pipeline;
    ShaderHandle shader;

    BoundKernel(RHIDeviceBase& device, const char* name, const char* entry, Types bindings,
                u32 groupX, u32 groupY) : types(bindings) {
        const auto path = utils::ShaderRegistry::GetLumenShaderPath(RHIPlatform::Vulkan, name);
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const std::streamsize bytes = file.tellg();
        SC_REQUIRE(bytes > 0 && bytes % 4 == 0);
        primal::utl::vector<u32> words(static_cast<size_t>(bytes) / 4);
        SC_REQUIRE(file.seekg(0).read(reinterpret_cast<char*>(words.data()), bytes));
        shader = device.CreateShader(words.data(), static_cast<size_t>(bytes), ShaderStage::Compute, entry);
        SC_REQUIRE(shader != handles::INVALID_SHADER);
        DescriptorSetLayoutBinding desc[N]{};
        for (u32 i = 0; i < N; ++i) desc[i] = {i, types[i], 1, ShaderStage::Compute, nullptr};
        setLayout = device.CreateDescriptorSetLayout({N, desc});
        SC_REQUIRE(setLayout != handles::INVALID_DESCRIPTOR_SET_LAYOUT);
        PipelineLayoutDesc pl{};
        pl.setLayoutCount = 1;
        pl.setLayouts = &setLayout;
        layout = device.CreatePipelineLayout(pl);
        SC_REQUIRE(layout != handles::INVALID_PIPELINE_LAYOUT);
        ComputePipelineDesc cp{};
        cp.layout = layout;
        cp.computeShader = shader;
        cp.threadGroupSize = {groupX, groupY, 1};
        pipeline = device.CreateComputePipeline(cp);
        SC_REQUIRE(pipeline != handles::INVALID_PIPELINE);
    }

    void Bind(RHIDeviceBase& device, RHICommandBuffer& cmd, DescriptorSetHandle set,
              const Resources& resources) const {
        DescriptorImageInfo image[N]{};
        DescriptorBufferInfo buffer[N]{};
        WriteDescriptorSet writes[N]{};
        for (u32 i = 0; i < N; ++i) {
            auto& w = writes[i];
            w.dstSet = set;
            w.dstBinding = i;
            w.descriptorCount = 1;
            w.descriptorType = types[i];
            if (types[i] == DescriptorType::UniformBuffer || types[i] == DescriptorType::StorageBuffer) {
                buffer[i] = {resources[i], 0, ~u64{0}};
                w.bufferInfo = &buffer[i];
            } else {
                image[i].imageView = resources[i];
                image[i].imageLayout = types[i] == DescriptorType::StorageImage
                    ? ResourceState::UnorderedAccess : ResourceState::ShaderResource;
                w.imageInfo = &image[i];
            }
        }
        device.UpdateDescriptorSets(N, writes);
        cmd.BindComputePipeline(pipeline);
        cmd.BindDescriptorSets(PipelineBindPoint::Compute, layout, 0, 1, &set, 0, nullptr);
    }

    void Destroy(RHIDeviceBase& device) const {
        device.DestroyPipeline(pipeline);
        device.DestroyPipelineLayout(layout);
        device.DestroyDescriptorSetLayout(setLayout);
        device.DestroyShader(shader);
    }
};

using Kernel = BoundKernel<7>;
using ResolveKernel = BoundKernel<18>;

struct Upload {
    Image sentinel;
    std::array<std::array<u8, 4>, size * size> albedo;
    std::array<float, size * size> depth;
    std::array<std::array<u16, 2>, size * size> normal;
    std::array<Pixel, grid * grid> incident;
    std::array<Pixel, grid * grid> aux;
};

ResourceHandle MakeBuffer(RHIDeviceBase& device, BufferType type, GPUMemoryUsage usage,
                          const void* data, u64 bytes) {
    BufferDesc desc{};
    desc.type = type;
    desc.memoryUsage = desc.usage = usage;
    desc.size = bytes;
    const auto h = device.CreateBuffer(desc);
    SC_REQUIRE(h != handles::INVALID_RESOURCE && device.UpdateBufferData(h, data, bytes));
    return h;
}

// Inject one creation failure, leaving all successful allocation, mapping and
// destruction to the real device. A released RHI handle must cease resolving
// immediately, even when the backing allocation awaits deferred destruction.
struct SlotAllocator {
    RHIDeviceBase& device;
    u32 failAt{}, attempts{}, destroyed{};
    std::array<ResourceHandle, 6> created{};
    u32 failMapAt{};

    void* MapBuffer(ResourceHandle h, u64 offset, u64 bytes) {
        if (failMapAt == attempts) return nullptr;
        return device.MapBuffer(h, offset, bytes);
    }
    void UnmapBuffer(ResourceHandle h) { device.UnmapBuffer(h); }

    ResourceHandle CreateBuffer(const BufferDesc& desc) {
        SC_REQUIRE(attempts < created.size());
        created[attempts++] = handles::INVALID_RESOURCE;
        if (attempts == failAt) return handles::INVALID_RESOURCE;
        SC_REQUIRE(desc.type == BufferType::Structured && desc.memoryUsage == GPUMemoryUsage::Dynamic);
        const auto h = device.CreateBuffer(desc);
        u64 bytes{};
        SC_REQUIRE(h != handles::INVALID_RESOURCE && device.GetBufferByteSize(h, bytes) && bytes == desc.size);
        for (u32 i = 0; i + 1 < attempts; ++i) SC_REQUIRE(h != created[i]);
        created[attempts - 1] = h;
        return h;
    }
    void DestroyBuffer(ResourceHandle h) {
        u64 bytes{};
        SC_REQUIRE(h != handles::INVALID_RESOURCE && device.GetBufferByteSize(h, bytes));
        const auto end = created.begin() + attempts;
        const auto it = std::find(created.begin(), end, h);
        SC_REQUIRE(it != end);
        *it = handles::INVALID_RESOURCE;
        device.DestroyBuffer(h);
        SC_REQUIRE(!device.GetBufferByteSize(h, bytes));
        ++destroyed;
    }
};

void RunLightSlots(RHIDeviceBase& device) {
    constexpr u32 cards = 4;
    LightDispatchBuffers buffers;
    auto empty = [&] {
        for (u32 i = 0; i < 3; ++i) {
            SC_REQUIRE(buffers.Light(i) == handles::INVALID_RESOURCE);
            SC_REQUIRE(buffers.Dispatch(i) == handles::INVALID_RESOURCE);
        }
    };
    SlotAllocator legacy{device};
    SC_REQUIRE(buffers.Initialize(legacy, cards, false) && legacy.attempts == 2);
    for (u32 i = 0; i < 3; ++i) {
        SC_REQUIRE(buffers.Light(i) == legacy.created[0]);
        SC_REQUIRE(buffers.Dispatch(i) == legacy.created[1]);
    }
    buffers.Shutdown(legacy);
    SC_REQUIRE(legacy.destroyed == 2);
    empty();

    for (const auto failAt : {1u, 3u, 4u, 6u}) {
        SlotAllocator fault{device};
        fault.failMapAt = failAt;
        SC_REQUIRE(!buffers.Initialize(fault, cards, true));
        SC_REQUIRE(fault.attempts == failAt && fault.destroyed == failAt);
        empty();
    }
    SlotAllocator full{device};
    for (u32 failAt : {2u, 3u, 5u, 6u}) {
        SlotAllocator fault{device, failAt};
        SC_REQUIRE(!buffers.Initialize(fault, cards, true));
        SC_REQUIRE(fault.attempts == failAt && fault.destroyed == failAt - 1);
        empty();
        full.attempts = full.destroyed = 0;
        SC_REQUIRE(buffers.Initialize(full, cards, true) && full.attempts == 6 && !full.destroyed);
        for (u32 i = 0; i < 3; ++i) {
            u64 bytes{};
            SC_REQUIRE(buffers.Light(i) == full.created[i] && buffers.Dispatch(i) == full.created[3 + i]);
            SC_REQUIRE(device.GetBufferByteSize(buffers.Light(i), bytes) && bytes == 4096);
            SC_REQUIRE(device.GetBufferByteSize(buffers.Dispatch(i), bytes) && bytes == cards * sizeof(CardDispatchInfo));
        }
        if (failAt != 6) {
            buffers.Shutdown(full);
            SC_REQUIRE(full.destroyed == 6);
            empty();
        }
    }

    // Only the first initialized light and card in each buffer are copied.
    // The first three submissions snapshot their own slots. The fourth
    // replaces slot 0 and snapshots all three to expose overlapping storage.
    struct Pair { std::array<u32, 12> light; std::array<u32, 8> dispatch; };
    static_assert(sizeof(Pair) == SurfaceLightUpload::kStride + sizeof(CardDispatchInfo));
    std::array<Pair, 6> expected{}, actual{};
    for (u32 i = 0; i < 4; ++i) {
        u32 tag = 0xa1000000u | (i << 16);
        for (auto& word : expected[i].light) word = ++tag;
        for (auto& word : expected[i].dispatch) word = ++tag;
    }
    expected[4] = expected[1];
    expected[5] = expected[2];
    const auto readback = MakeBuffer(device, BufferType::Raw, GPUMemoryUsage::Readback, &actual, sizeof(actual));
    LightDispatchSlots slots;
    GraphicsSubmissionTimeline timeline;
    auto& completed = device.FrameSlotCompletions();
    completed.Invalidate();
    std::array<CommandBufferHandle, 3> commands{};
    std::array<SyncHandle, 3> fences{};
    auto wait = [&](u32 slot) {
        SC_REQUIRE(device.WaitForSync(fences[slot], 10000));
        SC_REQUIRE(completed.Publish(slot));
        return timeline.Poll(completed, slot);
    };
    for (u32 frame = 0; frame < 4; ++frame) {
        const u32 slot = DDGISlotsForFrame(frame).writeIndex;
        if (frame < 3) {
            commands[slot] = device.CreateCommandBuffer(CommandQueueType::Graphics);
            fences[slot] = device.CreateSync();
            SC_REQUIRE(commands[slot] != handles::INVALID_COMMAND_BUFFER && fences[slot] != handles::INVALID_SYNC);
        }
        const auto command = commands[slot];
        const auto fence = fences[slot];
        SC_REQUIRE(!slots.Begin(completed, frame, slot, command, fence));
        // New Vulkan frame fences start signaled. Slot 0's second wait must
        // observe submission 1 before the CPU may overwrite either buffer.
        SC_REQUIRE(wait(slot) == (frame == 3));
        SC_REQUIRE(timeline.Completed() == (frame == 3 ? 1u : 0u));
        auto* cmd = GetCommandBuffer(command);
        SC_REQUIRE(cmd && cmd->Reset() && cmd->Begin());
        const u64 serial = slots.Begin(completed, frame, slot, command, fence);
        SC_REQUIRE(serial && slots.Matches(completed, slot, serial, command, fence));
        SC_REQUIRE(slots.Execute(completed, slot, serial, command));
        auto write = [&](ResourceHandle h, const auto& words) {
            auto* dst = device.MapBuffer(h, 0, sizeof(words));
            SC_REQUIRE(dst);
            std::memcpy(dst, words.data(), sizeof(words));
            device.UnmapBuffer(h);
        };
        write(buffers.Light(slot), expected[frame].light);
        write(buffers.Dispatch(slot), expected[frame].dispatch);
        cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::Transfer,
                           AccessFlag::HostWrite, AccessFlag::TransferRead | AccessFlag::TransferWrite);
        for (u32 i = 0; i < (frame == 3 ? 3u : 1u); ++i) {
            const u32 source = frame == 3 ? i : slot;
            const u64 offset = (frame + i) * sizeof(Pair);
            cmd->CopyBuffer(buffers.Light(source), readback, 0, offset, sizeof(Pair::light));
            cmd->CopyBuffer(buffers.Dispatch(source), readback, 0, offset + offsetof(Pair, dispatch), sizeof(Pair::dispatch));
        }
        cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host, AccessFlag::TransferWrite, AccessFlag::HostRead);
        QueueSubmitInfo submit{};
        submit.cmdBuffer = command;
        submit.signalFence = fence;
        SC_REQUIRE(cmd->End() && device.Submit(submit));
        SC_REQUIRE(slots.Commit(timeline, completed, slot, serial, command, fence) == frame + 1);
        SC_REQUIRE(!slots.Begin(completed, frame + 3, slot, command, fence)); // consumed serial
    }
    for (u32 i : {1u, 2u, 0u}) SC_REQUIRE(wait(i));
    SC_REQUIRE(!timeline.Pending() && timeline.Completed() == 4);
    completed.Invalidate();
    const auto* data = device.MapBuffer(readback, 0, sizeof(actual));
    SC_REQUIRE(data);
    std::memcpy(actual.data(), data, sizeof(actual));
    device.UnmapBuffer(readback);
    for (u32 i = 0; i < actual.size(); ++i) {
        SC_REQUIRE(actual[i].light == expected[i].light);
        SC_REQUIRE(actual[i].dispatch == expected[i].dispatch);
    }
    for (const auto command : commands) device.DestroyCommandBuffer(command);
    for (const auto fence : fences) device.DestroySync(fence);
    device.DestroyBuffer(readback);
    buffers.Shutdown(full);
    buffers.Shutdown(full);
    SC_REQUIRE(full.destroyed == 6);
    empty();
    PRIMAL_LOG_STREAM(Info, "Test") << "[SC slots] rollback=2,3,5,6 legacy=2 slotted=6 submitted="
        << timeline.Submitted() << " completed=" << timeline.Completed() << " verified_pairs=" << actual.size();
}

// Use a different physical slot than the local frame modulo. Neither the
// frame age nor a second Begin with the same serial may expose the new list.
void RunProbeReadbacks(RHIDeviceBase& device) {
    WRCProbeReadbacks reads;
    reads.Initialize(device, 8, 2, true);
    constexpr u32 slot = 2;
    auto& completed = device.FrameSlotCompletions();
    completed.Invalidate();
    const auto fence = device.CreateSync();
    const auto command = device.CreateCommandBuffer(CommandQueueType::Graphics);
    SC_REQUIRE(command != handles::INVALID_COMMAND_BUFFER && fence != handles::INVALID_SYNC);
    SC_REQUIRE(device.WaitForSync(fence, 10000) && completed.Publish(slot));
    reads.Begin(slot, {});
    const auto dst = reads.Record(256, true); // Deliberately exercise both writers in one command.
    SC_REQUIRE(dst.counts != handles::INVALID_RESOURCE && dst.funnel != handles::INVALID_RESOURCE &&
               dst.counts != dst.funnel);
    std::array<u32, 24> payload{};
    // Independent copies must not overwrite the ranked counters with the
    // first 64 bytes of statistics, even on an eight-probe volume.
    payload[0] = 900;
    payload[1] = 800;
    payload[16 + 7] = 13;
    payload[16 + 5] = 9;
    const auto source = MakeBuffer(device, BufferType::Raw, GPUMemoryUsage::Staging, payload.data(), sizeof(payload));
    auto* cmd = GetCommandBuffer(command);
    SC_REQUIRE(cmd && cmd->Reset() && cmd->Begin());
    cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::Transfer,
                       AccessFlag::HostWrite, AccessFlag::TransferRead);
    cmd->CopyBuffer(source, dst.counts, 64, 0, 32);
    cmd->CopyBuffer(source, dst.funnel, 0, 0, 64);
    cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                       AccessFlag::TransferWrite, AccessFlag::HostRead);
    QueueSubmitInfo info{};
    info.cmdBuffer = command;
    info.signalFence = fence;
    SC_REQUIRE(cmd->End() && device.Submit(info));
    reads.Commit(slot, true);
    auto expect = [&](u32 a, u32 b) {
        std::array<u32, 3> list{~0u, ~0u, ~0u};
        reads.FillUpdateList(list.data());
        SC_REQUIRE(list[0] == a && list[1] == b && list[2] == ~0u);
    };
    reads.Begin(slot, {});
    expect(0, 1);
    SC_REQUIRE(device.WaitForSync(fence, 10000) && completed.Publish(slot));
    reads.Begin(slot, {});
    expect(7, 5);
    reads.ResetAfterDrain();
    expect(0, 1);
    completed.Invalidate();
    reads.Shutdown();
    device.DestroyBuffer(source);
    device.DestroyCommandBuffer(command);
    device.DestroySync(fence);
    PRIMAL_LOG_STREAM(Info, "Test") << "[WRC slots] frame=256 slot=2 before=0,1 completed=7,5 reset=0,1";
}

void Transition(RHICommandBuffer& cmd, ResourceHandle texture, ResourceState before, ResourceState after) {
    ResourceBarrier barrier{};
    barrier.resource = texture;
    barrier.beforeState = before;
    barrier.afterState = after;
    cmd.InsertBarrier(&barrier, 1);
}

ResourceHandle Input(RHIDeviceBase& device, RHICommandBuffer& cmd, ResourceHandle staging,
                     DataFormat format, u32 width, u64 offset, ResourceState state) {
    TextureDesc desc{};
    desc.size = {width, width, 1};
    desc.type = TextureType::Texture2D;
    desc.format = format;
    desc.usage = TextureUsage::CopyDest | TextureUsage::ShaderResource;
    if (state == ResourceState::UnorderedAccess) desc.usage = desc.usage | TextureUsage::UnorderedAccess;
    const auto texture = device.CreateTexture(desc);
    SC_REQUIRE(texture != handles::INVALID_RESOURCE);
    BufferTextureCopyRegion copy{};
    copy.bufferOffset = offset;
    copy.imageExtent = {width, width, 1};
    cmd.CopyBufferToTexture(staging, texture, &copy, 1);
    Transition(cmd, texture, ResourceState::CopyDest, state);
    return texture;
}

// Exact binary16 comparisons. The first six images prove every atlas contained
// the sentinel, the next six prove the clear, and the final pair checks explicit
// writes to valid AND rejected receivers, including alpha.
using Readback = std::array<Image, 14>;
void Verify(const Readback& images, Pixel lit, u32 failAt) {
    for (u32 i = 0; i < images.size(); ++i) {
        for (u32 p = 0; p < size * size; ++p) {
            Pixel expected{};
            if (i < 6 || i == 12) expected = poison;
            if (i == 13 && p % size < tile) {
                expected = lit;
                if (p / size >= tile) expected[1] = 0; // lower half absorbs green
            }
            for (u32 c = 0; c < 4; ++c) {
                if (images[i][p][c] != expected[c]) {
                    PRIMAL_LOG_STREAM(Error, "Test") << "[SC recovery] failAt=" << failAt
                        << " image=" << i << " x=" << p % size << " y=" << p / size
                        << " channel=" << c << " half_bits=" << images[i][p][c] << " expected=" << expected[c];
                    SC_REQUIRE(images[i][p][c] == expected[c]);
                }
            }
        }
    }
}

void Run(RHIDeviceBase& device, const Kernel& clear, const Kernel& reconstruct, u32 failAt) {
    RHIResourceLedger ledger;
    SurfaceCacheOptionalAtlases owner;
    owner.SetLedger(&ledger);
    Allocator allocator{device, failAt};
    const auto& stats = ledger.GetOwnerStats(ResourceOwner::SurfaceCache);
    SC_REQUIRE(!owner.Sync(allocator, size, true, 1, clear.setLayout));
    SC_REQUIRE(allocator.attempts == failAt && allocator.destroyed == failAt - 1);
    SC_REQUIRE(owner.Drained() && !owner.NeedsClear() && !owner.LiveCount());
    SC_REQUIRE(owner.ClearSet() == handles::INVALID_DESCRIPTOR_SET && owner.ClearRects() == handles::INVALID_RESOURCE);
    for (u32 i = 0; i < 3; ++i)
        SC_REQUIRE(owner.NoDirect(i) == handles::INVALID_RESOURCE && owner.Indirect(i) == handles::INVALID_RESOURCE);
    SC_REQUIRE(stats.createFailureCount == 1 && !stats.liveHandles && !stats.retiringHandles);
    SC_REQUIRE(!stats.liveBytes && !stats.retiringBytes);
    for (const auto& event : ledger.GetEvents())
        SC_REQUIRE(event.kind != ResourceLedgerEventKind::Bind && event.kind != ResourceLedgerEventKind::LastUseSubmit);

    constexpr u64 frame = 2;
    SC_REQUIRE(owner.Sync(allocator, size, true, frame, clear.setLayout));
    SC_REQUIRE(owner.NeedsClear() && owner.LiveCount() == 6 && allocator.attempts == failAt + 6);
    SC_REQUIRE(stats.liveHandles == 6 && stats.liveBytes == 6 * sizeof(Image));
    SC_REQUIRE(owner.ClearSet() != handles::INVALID_DESCRIPTOR_SET && owner.ClearRects() != handles::INVALID_RESOURCE);
    for (u32 i = 0; i < failAt - 1; ++i) SC_REQUIRE(!IsAtlas(device, allocator.rolledBack[i]));
    const std::array<ResourceHandle, 6> atlas{owner.NoDirect(0), owner.NoDirect(1), owner.NoDirect(2),
        owner.Indirect(0), owner.Indirect(1), owner.Indirect(2)};
    for (u32 i = 0; i < atlas.size(); ++i) {
        SC_REQUIRE(IsAtlas(device, atlas[i]));
        for (u32 j = 0; j < i; ++j) SC_REQUIRE(atlas[i] != atlas[j]);
    }

    // The right card has only invalid taps. Its boundary must reject the
    // adjacent bright card. Switch channels on retry #3 to detect stale data.
    const Pixel lit = failAt == 2 ? Pixel{one, half, quarter, one} : Pixel{quarter, half, one, one};
    Upload data{};
    data.sentinel.fill(poison);
    data.depth.fill(0.5f);
    data.normal.fill({half, half});
    for (u32 p = 0; p < size * size; ++p)
        data.albedo[p] = {255, static_cast<u8>(p / size >= tile ? 0 : 255), 255, 255};
    for (u32 i = 0; i < grid * grid; ++i) {
        data.incident[i] = lit;
        data.aux[i] = {half, half, half, one};
        if (i % grid) {
            data.incident[i][3] = 0;
            data.aux[i][3] = 0x4000;
        }
    }
    IndirectResolveParamsGPU params{};
    params.sc_params.atlas_size = size;
    params.tile_size = tile;
    params.recon_enabled = 1;
    params.hit_band = 0.30f;
    Readback images;
    std::memset(images.data(), 0xaa, sizeof(images)); // an omitted copy must fail
    const auto readback = MakeBuffer(device, BufferType::Raw, GPUMemoryUsage::Readback, &images, sizeof(images));
    const auto staging = MakeBuffer(device, BufferType::Raw, GPUMemoryUsage::Staging, &data, sizeof(data));
    const auto ubo = MakeBuffer(device, BufferType::Constant, GPUMemoryUsage::Dynamic, &params, sizeof(params));
    const auto set = device.CreateDescriptorSet({reconstruct.setLayout});
    SC_REQUIRE(set != handles::INVALID_DESCRIPTOR_SET);
    const auto fence = device.CreateSync();
    SC_REQUIRE(fence != handles::INVALID_SYNC);
    const auto command = device.CreateCommandBuffer(CommandQueueType::Graphics);
    auto* cmd = GetCommandBuffer(command);
    SC_REQUIRE(cmd && cmd->Reset() && cmd->Begin());
    cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::Transfer,
                       AccessFlag::HostWrite, AccessFlag::TransferRead | AccessFlag::TransferWrite);
    cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::ComputeShader,
                       AccessFlag::HostWrite, AccessFlag::UniformRead | AccessFlag::ShaderRead);
    auto input = [&](DataFormat format, u32 width, u64 offset, ResourceState state) {
        return Input(device, *cmd, staging, format, width, offset, state);
    };
    const auto srv = ResourceState::ShaderResource, uav = ResourceState::UnorderedAccess;
    const auto albedo = input(DataFormat::RGBA8_UNorm, size, offsetof(Upload, albedo), uav);
    const auto depth = input(DataFormat::R32_Float, size, offsetof(Upload, depth), srv);
    const auto normal = input(DataFormat::RG16_Float, size, offsetof(Upload, normal), srv);
    const auto incident = input(DataFormat::RGBA16_Float, grid, offsetof(Upload, incident), srv);
    const auto aux = input(DataFormat::RGBA16_Float, grid, offsetof(Upload, aux), srv);
    auto snapshot = [&](ResourceHandle texture, u32 index) {
        BufferTextureCopyRegion copy{};
        copy.imageExtent = {size, size, 1};
        copy.bufferOffset = index * sizeof(Image);
        cmd->CopyTextureToBuffer(texture, readback, &copy, 1);
    };
    auto seed = [&](ResourceHandle texture, u32 index) {
        BufferTextureCopyRegion copy{};
        copy.imageExtent = {size, size, 1};
        copy.bufferOffset = offsetof(Upload, sentinel);
        cmd->CopyBufferToTexture(staging, texture, &copy, 1);
        snapshot(texture, index); // Vulkan copy restores the SRV resting layout
        Transition(*cmd, texture, srv, uav);
    };
    for (u32 i = 0; i < 6; ++i) seed(atlas[i], i);
    cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::ComputeShader,
        AccessFlag::TransferWrite | AccessFlag::TransferRead, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
    clear.Bind(device, *cmd, owner.ClearSet(),
        {atlas[0], atlas[1], atlas[2], atlas[3], atlas[4], atlas[5], owner.ClearRects()});
    for (u32 i = 0; i < 3; ++i) {
        owner.BindNoDirect(i, frame);
        owner.BindIndirect(i, frame);
    }
    cmd->Dispatch(1, 1, 1);
    owner.ClearRecorded();
    SC_REQUIRE(owner.NeedsClear());
    cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                       AccessFlag::ShaderWrite, AccessFlag::TransferRead);
    for (u32 i = 0; i < 6; ++i) snapshot(atlas[i], 6 + i);

    const u32 slot = failAt - 1;
    const auto output = owner.Indirect(slot);
    cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Transfer,
                       AccessFlag::TransferRead, AccessFlag::TransferWrite);
    seed(output, 12);
    cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::ComputeShader,
                       AccessFlag::TransferRead | AccessFlag::TransferWrite, AccessFlag::ShaderWrite);
    reconstruct.Bind(device, *cmd, set, {ubo, albedo, depth, normal, incident, aux, output});
    owner.BindIndirect(slot, frame);
    cmd->Dispatch(size / 8, size / 8, 1);
    cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                       AccessFlag::ShaderWrite, AccessFlag::TransferRead);
    snapshot(output, 13);
    cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host, AccessFlag::TransferWrite, AccessFlag::HostRead);
    SC_REQUIRE(cmd->End() && cmd->GetStats().computeDispatchCount == 2);

    QueueSubmitInfo submit{};
    submit.cmdBuffer = command;
    submit.signalFence = fence;
    SC_REQUIRE(device.Submit(submit));
    const u64 ticket = failAt - 1;
    SC_REQUIRE(owner.Submitted(frame, slot, ticket) && !owner.NeedsClear());
    SC_REQUIRE(owner.Sync(allocator, size, false, frame + 1));
    SC_REQUIRE(!owner.Present() && !owner.Shutdown(allocator, frame + 1));
    SC_REQUIRE(!stats.liveHandles && stats.retiringHandles == 6 && stats.retiringBytes == 6 * sizeof(Image));
    for (auto h : atlas) SC_REQUIRE(IsAtlas(device, h));
    SC_REQUIRE(device.WaitForSync(fence, 10000));
    const auto* mapped = device.MapBuffer(readback, 0, sizeof(images));
    SC_REQUIRE(mapped);
    std::memcpy(images.data(), mapped, sizeof(images));
    device.UnmapBuffer(readback);
    Verify(images, lit, failAt);

    device.DestroyCommandBuffer(command);
    device.DestroySync(fence);
    device.DestroyDescriptorSet(set);
    owner.Collect(allocator, ticket, frame + 1);
    SC_REQUIRE(owner.Drained() && owner.Shutdown(allocator, frame + 1));
    SC_REQUIRE(allocator.destroyed == failAt - 1 + 6 && !ledger.GetGlobalStats().duplicateReleaseCount);
    SC_REQUIRE(!stats.retiringHandles && !stats.retiringBytes && !stats.liveHandles && !stats.liveBytes);
    for (auto h : {albedo, depth, normal, incident, aux}) device.DestroyTexture(h);
    for (auto h : {staging, ubo, readback}) device.DestroyBuffer(h);
    PRIMAL_LOG_STREAM(Info, "Test") << "[SC recovery] failAt=" << failAt << " rollback=" << failAt - 1
        << " cleared=6 valid=128 rejected=128 completed=" << ticket << " retiring=0";
}
// A late start must reject both poisoned histories even if a previous
// generation left validity bits set. The second dispatch consumes the first
// dispatch's real outputs, including a deliberately different inactive image.
void RunResolve(RHIDeviceBase& device, const ResolveKernel& resolve, bool recon) {
    constexpr u32 rays = 32, guard = 0xa5000000u;
    constexpr Pixel tilePoison{quarter, quarter, quarter, one};
    Upload data{};
    data.sentinel.fill(poison);
    data.incident.fill(tilePoison); // a stale growth clamp would attenuate the fresh red channel
    data.aux.fill(poison);
    data.albedo.fill({255, 0, 255, 255});
    data.depth.fill(0.5f);
    data.normal.fill({half, half});
    struct Result {
        Image atlas;
        std::array<Pixel, grid * grid> tiles, aux;
        u32 validity, pad;
    };
    static_assert(sizeof(Result) % sizeof(Pixel) == 0);
    std::array<Result, 2> results;
    std::memset(results.data(), 0xaa, sizeof(results));
    const auto readback = MakeBuffer(device, BufferType::Raw, GPUMemoryUsage::Readback, &results, sizeof(results));
    const auto staging = MakeBuffer(device, BufferType::Raw, GPUMemoryUsage::Staging, &data, sizeof(data));
    auto upload = [&](const auto& value, BufferType type = BufferType::Raw) {
        return MakeBuffer(device, type, GPUMemoryUsage::Dynamic, &value, sizeof(value));
    };
    // ProbeRayHit is vec4 position/distance followed by uvec4 identity/padding.
    // Sky rays use the exact constant override. The bottom two probes each
    // lack one published hit and must not produce even a valid black sample.
    std::array<std::array<u32, 8>, grid * grid * rays> hits{};
    for (u32 i = 0; i < hits.size(); ++i)
        hits[i][4] = (i >= grid * rays && i % rays == 0) ? 4u : 2u;
    SurfaceCacheCard card{};
    card.resolution = size;
    const auto cards = upload(card), lookups = upload(SurfaceCacheCardLookup{});
    const auto global = upload(std::array<u32, 120>{}, BufferType::Constant);
    const auto rayHits = upload(hits), validity = upload(guard | 0xfu);
    const auto pages = upload(0u), stats = upload(std::array<u32, 16>{});
    std::array<ResourceHandle, 2> uniforms{}, aux{};
    std::array<DescriptorSetHandle, 2> sets{};
    for (u32 i = 0; i < 2; ++i) {
        IndirectResolveParamsGPU params{};
        params.sc_params.atlas_size = params.sc_params.page_size = size;
        params.sc_params.max_cards = params.card_count = 1;
        params.tile_size = tile;
        params.sc_params.indirect_rays_per_probe = params.rays_per_probe = rays;
        params.frame_index = 90 + i;
        params.refresh_stride = 2;
        params.refresh_phase = i;
        params.recon_enabled = recon ? 1u : 0u;
        params.temporal_weight = i ? 0.5f : 0.0f;
        params.tile_growth_cap = 0.5f;
        params.tile_sky_color = {1.0f, 0.5f, 0.25f, 0.0f};
        uniforms[i] = upload(params, BufferType::Constant);
        sets[i] = device.CreateDescriptorSet({resolve.setLayout});
        SC_REQUIRE(sets[i] != handles::INVALID_DESCRIPTOR_SET);
    }
    const auto fence = device.CreateSync();
    SC_REQUIRE(fence != handles::INVALID_SYNC);
    const auto command = device.CreateCommandBuffer(CommandQueueType::Graphics);
    auto* cmd = GetCommandBuffer(command);
    SC_REQUIRE(cmd && cmd->Reset() && cmd->Begin());
    cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::Transfer | PipelineStage::ComputeShader,
        AccessFlag::HostWrite, AccessFlag::TransferRead | AccessFlag::TransferWrite |
        AccessFlag::UniformRead | AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
    const auto srv = ResourceState::ShaderResource, uav = ResourceState::UnorderedAccess;
    const auto albedo = Input(device, *cmd, staging, DataFormat::RGBA8_UNorm, size, offsetof(Upload, albedo), uav);
    const auto depth = Input(device, *cmd, staging, DataFormat::R32_Float, size, offsetof(Upload, depth), srv);
    const auto normal = Input(device, *cmd, staging, DataFormat::RG16_Float, size, offsetof(Upload, normal), srv);
    std::array<ResourceHandle, 3> atlas{}, tiles{};
    for (u32 i = 0; i < 3; ++i) {
        atlas[i] = Input(device, *cmd, staging, DataFormat::RGBA16_Float, size, offsetof(Upload, sentinel), i ? uav : srv);
        tiles[i] = Input(device, *cmd, staging, DataFormat::RGBA16_Float, grid, offsetof(Upload, incident), i ? uav : srv);
        if (i) aux[i - 1] = Input(device, *cmd, staging, DataFormat::RGBA16_Float, grid, offsetof(Upload, aux), uav);
    }
    for (u32 i = 0; i < 2; ++i) {
        cmd->MemoryBarrier(PipelineStage::Transfer | PipelineStage::ComputeShader, PipelineStage::ComputeShader,
            AccessFlag::TransferWrite | AccessFlag::TransferRead | AccessFlag::ShaderWrite,
            AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
        resolve.Bind(device, *cmd, sets[i], {atlas[0], albedo, atlas[0], atlas[i + 1], global, uniforms[i],
            lookups, cards, rayHits, atlas[i], validity, depth, normal, tiles[i + 1], aux[i], tiles[i], pages, stats});
        cmd->Dispatch(1, 1, 1); // one 8x8 workgroup, bounds checked against the 2x2 grid
        cmd->MemoryBarrier(PipelineStage::Transfer | PipelineStage::ComputeShader, PipelineStage::Transfer,
            AccessFlag::TransferWrite | AccessFlag::ShaderWrite, AccessFlag::TransferRead);
        auto snapshot = [&](ResourceHandle tex, u32 width, u64 offset) {
            BufferTextureCopyRegion copy{};
            copy.bufferOffset = i * sizeof(Result) + offset;
            copy.imageExtent = {width, width, 1};
            cmd->CopyTextureToBuffer(tex, readback, &copy, 1); // restores SRV for the next dispatch
        };
        snapshot(atlas[i + 1], size, offsetof(Result, atlas));
        snapshot(tiles[i + 1], grid, offsetof(Result, tiles));
        snapshot(aux[i], grid, offsetof(Result, aux));
        cmd->CopyBuffer(validity, readback, 0, i * sizeof(Result) + offsetof(Result, validity), sizeof(u32));
    }
    cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host, AccessFlag::TransferWrite, AccessFlag::HostRead);
    SC_REQUIRE(cmd->End() && cmd->GetStats().computeDispatchCount == 2);
    QueueSubmitInfo submit{};
    submit.cmdBuffer = command;
    submit.signalFence = fence;
    SC_REQUIRE(device.Submit(submit) && device.WaitForSync(fence, 10000));
    const auto* mapped = device.MapBuffer(readback, 0, sizeof(results));
    SC_REQUIRE(mapped);
    std::memcpy(results.data(), mapped, sizeof(results));
    device.UnmapBuffer(readback);

    for (u32 i = 0; i < 2; ++i) {
        const auto& result = results[i];
        SC_REQUIRE(result.validity == (guard | (i ? 3u : 1u)));
        const Pixel expectedAux = recon ? Pixel{half, half, half, 0} : poison;
        for (u32 p = 0; p < grid * grid; ++p) {
            Pixel expected{};
            if (p == 0) expected = {one, half, quarter, one}; // cold measurement, then exact carry
            if (i && p == 1) expected = {half, quarter, 0x3000, one}; // half weight against cleared history
            SC_REQUIRE(result.tiles[p] == (recon ? expected : tilePoison));
            SC_REQUIRE(result.aux[p] == expectedAux);
            expected[1] = 0; // only direct expansion applies albedo
            for (u32 y = 0; y < tile; ++y)
                for (u32 x = 0; x < tile; ++x) {
                    const u32 index = (p / grid * tile + y) * size + p % grid * tile + x;
                    SC_REQUIRE(result.atlas[index] == (recon ? poison : expected));
                }
        }
    }
    device.DestroyCommandBuffer(command);
    device.DestroySync(fence);
    for (auto set : sets) device.DestroyDescriptorSet(set);
    for (auto h : {staging, readback, cards, lookups, global, rayHits, validity, pages, stats, uniforms[0], uniforms[1]})
        device.DestroyBuffer(h);
    for (auto h : {albedo, depth, normal, aux[0], aux[1]}) device.DestroyTexture(h);
    for (auto h : atlas) device.DestroyTexture(h);
    for (auto h : tiles) device.DestroyTexture(h);
    PRIMAL_LOG_STREAM(Info, "Test") << "[SC history] resolve=" << (recon ? "tile" : "direct")
        << " cold_mask=1 warm_mask=3 carry=1 invalid=2";
}
} // namespace

int main() {
    DeviceDesc desc{};
    desc.platform = RHIPlatform::Vulkan;
    desc.enableValidation = desc.enableDebug = true;
    std::unique_ptr<RHIDeviceBase, decltype(&DestroyRHIDevice)> device(CreateRHIDevice(desc), DestroyRHIDevice);
    SC_REQUIRE(device && device->GetPlatform() == RHIPlatform::Vulkan);
    using D = DescriptorType;
    const Kernel clear(*device, "SurfaceCachePageClear.comp", "surface_cache_page_clear",
        {D::StorageImage, D::StorageImage, D::StorageImage, D::StorageImage,
         D::StorageImage, D::StorageImage, D::StorageBuffer}, 256, 1);
    const Kernel reconstruct(*device, "SurfaceCacheIndirectReconstruct.comp", "surface_cache_indirect_reconstruct",
        {D::UniformBuffer, D::StorageImage, D::SampledImage, D::SampledImage,
         D::SampledImage, D::SampledImage, D::StorageImage}, 8, 8);
    Run(*device, clear, reconstruct, 2);
    Run(*device, clear, reconstruct, 3);
    reconstruct.Destroy(*device);
    clear.Destroy(*device);
    const ResolveKernel resolve(*device, "SurfaceCacheIndirectResolve.comp", "surface_cache_indirect_resolve",
        {D::SampledImage, D::StorageImage, D::SampledImage, D::StorageImage, D::UniformBuffer, D::UniformBuffer,
         D::StorageBuffer, D::StorageBuffer, D::StorageBuffer, D::SampledImage, D::StorageBuffer, D::SampledImage,
         D::SampledImage, D::StorageImage, D::StorageImage, D::SampledImage, D::StorageBuffer, D::StorageBuffer}, 8, 8);
    RunResolve(*device, resolve, true);
    RunResolve(*device, resolve, false);
    resolve.Destroy(*device);
    RunLightSlots(*device);
    RunProbeReadbacks(*device);
    return 0;
}

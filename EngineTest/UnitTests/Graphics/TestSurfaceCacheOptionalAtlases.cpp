#include "Graphics/Lumen/SurfaceCache/SurfaceCacheOptionalAtlases.h"
#include "Graphics/Lumen/SurfaceCache/SurfaceCacheHistory.h"
#include "Graphics/Lumen/DDGISlotMap.h"
#include <array>
#include <cstdio>
#include <cstdlib>

using primal::graphics::lumen::SurfaceCacheOptionalAtlases;
using primal::graphics::lumen::SurfaceCachePageClear;
using namespace primal::graphics::rhi;

namespace {
#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "SC check failed at %d: %s\n", __LINE__, #expr); \
    std::abort(); } } while (false)

// The production owner calls this narrow allocator in place of the driver.
// Distinct handles, including zero, catch stale references and double frees.
struct Textures {
    u32 size = 512;
    u32 attempts = 0, created = 0, destroyed = 0, failAt = 0;
    std::array<bool, 256> alive{};
    u32 clearFail{}, buffers{}, sets{}, completedDestroyCalls{};
    RHIPlatform platform = RHIPlatform::Vulkan;
    bool decline{};
    u32 attemptsAfterCompletion{};
    std::array<u32, 9> words{};

    RHIPlatform GetPlatform() const { return platform; }

    ResourceHandle CreateBuffer(const BufferDesc& desc) {
        CHECK(desc.size == sizeof(words) && desc.structured.elementCount == words.size());
        if (clearFail == 1) return handles::INVALID_RESOURCE;
        return buffers++;
    }
    void* MapBuffer(ResourceHandle) { return clearFail == 2 ? nullptr : words.data(); }
    void UnmapBuffer(ResourceHandle) {}
    DescriptorSetHandle CreateDescriptorSet(const DescriptorSetDesc& desc) {
        CHECK(desc.layout == 5);
        if (clearFail == 3) return handles::INVALID_DESCRIPTOR_SET;
        return sets++;
    }
    void DestroyDescriptorSet(DescriptorSetHandle) { CHECK(sets); --sets; }
    void DestroyBuffer(ResourceHandle) { CHECK(buffers); --buffers; }

    ResourceHandle CreateTexture(const TextureDesc& desc) {
        CHECK(desc.format == DataFormat::RGBA16_Float && desc.type == TextureType::Texture2D);
        CHECK(desc.size.x == size && desc.size.y == size && desc.size.z == 1);
        CHECK(desc.mipLevels == 1 && desc.arraySize == 1 && !desc.name.empty());
        CHECK((desc.usage & TextureUsage::UnorderedAccess) != TextureUsage::Unknown);
        CHECK((desc.usage & TextureUsage::ShaderResource) != TextureUsage::Unknown);
        CHECK(((desc.usage & TextureUsage::CopySource) != TextureUsage::Unknown) ==
              (desc.name.find("NoDirect") != desc.name.npos));
        if (++attempts == failAt) return handles::INVALID_RESOURCE;
        CHECK(created < alive.size());
        alive[created] = true;
        return created++;
    }

    void DestroyTexture(ResourceHandle texture) {
        CHECK(texture < created && alive[texture]);
        alive[texture] = false;
        ++destroyed;
    }

    bool DestroyTextureAfterCompletion(ResourceHandle texture, u64 lastUse, u64 completed) {
        ++attemptsAfterCompletion;
        if (decline || !lastUse || completed < lastUse) return false;
        DestroyTexture(texture);
        ++completedDestroyCalls;
        return true;
    }
};

void SetCompletedSCRelease(bool enabled) {
#if defined(_WIN32)
    _putenv_s("PRIMAL_P1_VULKAN_COMPLETED_SC_RELEASE", enabled ? "1" : "");
#else
    if (enabled) setenv("PRIMAL_P1_VULKAN_COMPLETED_SC_RELEASE", "1", 1);
    else unsetenv("PRIMAL_P1_VULKAN_COMPLETED_SC_RELEASE");
#endif
}

void CheckCompletedTextureRelease() {
    SetCompletedSCRelease(false);
    {
        SurfaceCacheOptionalAtlases owner;
        Textures device;
        CHECK(owner.Sync(device, device.size, true, 1));
        owner.Submitted(1, 0, 10);
        CHECK(owner.Sync(device, device.size, false, 2));
        owner.Collect(device, 10, 3);
        CHECK(device.destroyed == 6 && device.completedDestroyCalls == 0);
    }
    {
        SurfaceCacheOptionalAtlases owner;
        Textures device;
        SetCompletedSCRelease(true);
        CHECK(owner.Sync(device, device.size, true, 1));
        CHECK(owner.Sync(device, device.size, false, 2)); // never submitted
        CHECK(device.destroyed == 6 && device.completedDestroyCalls == 0);
    }
    {
        SurfaceCacheOptionalAtlases owner;
        Textures device;
        CHECK(owner.Sync(device, device.size, true, 1));
        owner.Submitted(1, 0, 20);
        CHECK(owner.Sync(device, device.size, false, 2));
        SetCompletedSCRelease(true);
        owner.Collect(device, 19, 3);
        CHECK(device.destroyed == 0 && device.completedDestroyCalls == 0);
        owner.Collect(device, 20, 4);
        CHECK(device.destroyed == 6 && device.completedDestroyCalls == 6);
    }
    for (auto api : {RHIPlatform::Metal, RHIPlatform::D3D12, RHIPlatform::Dawn}) {
        SurfaceCacheOptionalAtlases owner;
        Textures device;
        device.platform = api;
        CHECK(owner.Sync(device, device.size, true, 1));
        owner.Submitted(1, 0, 30);
        CHECK(owner.Sync(device, device.size, false, 2));
        owner.Collect(device, 30, 3);
        CHECK(device.destroyed == 6 && device.attemptsAfterCompletion == 0);
    }
    for (bool decline : {false, true}) {
        SurfaceCacheOptionalAtlases owner;
        Textures device;
        device.decline = decline;
        for (u32 i = 0; i < 3; ++i) {
            CHECK(owner.Sync(device, device.size, true, 2 * i));
            CHECK(owner.Submitted(2 * i, i, 30 + i));
            CHECK(owner.Sync(device, device.size, false, 2 * i + 1));
        }
        CHECK(device.created == 18 && device.destroyed == 0);
        for (u32 i = 0; i < 3; ++i) {
            owner.Collect(device, 30 + i, 6 + i);
            owner.Collect(device, 29 + i, 6 + i);
            CHECK(device.destroyed == 6 * (i + 1));
            CHECK(device.attemptsAfterCompletion == device.destroyed);
            CHECK(device.completedDestroyCalls == (decline ? 0 : device.destroyed));
            for (u32 j = 0; j < 18; ++j) CHECK(device.alive[j] == (j >= device.destroyed));
        }
        CHECK(owner.Shutdown(device, 10));
    }
    {
        SurfaceCacheOptionalAtlases owner;
        Textures device;
        CHECK(owner.Sync(device, device.size, true, 1));
        owner.Submitted(1, 0, 40);
        CHECK(!owner.Submitted(2, 1, 39)); // stale notification is ignored
        owner.InvalidateCompletionProof(); // successful submit lacked a trackable ticket
        CHECK(owner.Sync(device, device.size, false, 3));
        owner.Collect(device, 100, 4);
        CHECK(device.destroyed == 0 && device.completedDestroyCalls == 0);
        CHECK(!owner.Shutdown(device, 5));
        owner.OnConfirmedDeviceIdle();
        owner.Collect(device, 100, 6);
        CHECK(owner.Shutdown(device, 7));
        CHECK(device.destroyed == 6 && device.completedDestroyCalls == 0);
    }
    SetCompletedSCRelease(false);
}

void CheckSubmittedHistory() {
    using namespace primal::graphics::lumen;
    SurfaceCacheHistory h;
    auto begin = [&](u32 frame, u32 epoch = 7u) {
        h.Begin(frame, DDGISlotsForFrame(frame).writeIndex, epoch);
    };
    // Delayed warm-up cannot create indirect history from a frame number.
    for (u32 frame = 0; frame < 96; ++frame) {
        begin(frame);
        const auto slots = DDGISlotsForFrame(frame);
        const auto feedback = DDGISlotsForFrame(frame + 1u).currentIndex;
        CHECK(h.Lighting(feedback) == (frame >= 2));
        CHECK(h.Indirect(slots.writeIndex) == (frame >= 93));
        CHECK(h.Tiles(slots.previousIndex) == (frame >= 91));
        CHECK(h.TileAux() == (frame >= 91));
        h.RecordLighting();
        if (frame >= 90) h.RecordIndirect(true);
        CHECK(h.Tiles(slots.writeIndex) == (frame >= 93));
        h.Submitted();
        h.Cancel(); // start of the next graph must preserve acknowledged work
    }
    begin(96);
    h.RecordLighting();
    h.RecordIndirect(true);
    h.Cancel();
    h.Submitted(); // a late notification cannot resurrect a discarded recording
    for (u32 i = 0; i < 3; ++i)
        CHECK(!h.Lighting(i) && !h.Indirect(i) && !h.Tiles(i));
    begin(96);
    h.RecordLighting();
    h.RecordIndirect(false); // direct expansion has no tile producer
    h.Submitted();
    CHECK(h.Indirect(0) && !h.TileAux());
    begin(97);
    h.RecordLighting();
    h.Submitted(); // disabled solver or failed upload
    CHECK(!h.Indirect(0) && h.Lighting(0) && h.Lighting(1));
    begin(98);
    h.Submitted(); // barriers alone cannot seed a lighting atlas
    CHECK(!h.Lighting(0) && !h.Lighting(1) && !h.Lighting(2));
    begin(99);
    h.RecordLighting();
    h.RecordIndirect(true);
    h.Submitted();
    begin(101); // skipped graph
    CHECK(!h.Lighting(0) && !h.TileAux() && !h.Indirect(0));
    h.RecordLighting();
    h.RecordIndirect(true);
    h.Submitted();
    begin(102, 8); // same resources, reassigned pages
    CHECK(!h.Lighting(2) && !h.TileAux() && !h.Indirect(2));
    h.RecordLighting();
    h.RecordIndirect(true);
    h.InvalidateIndirect();
    h.Submitted();
    CHECK(h.Lighting(0) && !h.TileAux() && !h.Indirect(0));
    begin(103, 8);
    h.RecordLighting();
    h.RecordIndirect(true);
    begin(104, 8); // missing submission acknowledgment
    CHECK(!h.Lighting(0) && !h.Lighting(1) && !h.TileAux());
    h.RecordLighting();
    h.RecordIndirect(true);
    h.Reset(); // optional group retired before publication
    h.Submitted();
    CHECK(!h.Lighting(2) && !h.TileAux() && !h.Indirect(2));

    begin(105);
    h.RecordClear();
    CHECK(!h.CanInspectIndirect(2));
    h.Cancel();
    CHECK(!h.CanInspectIndirect(2));
    begin(105);
    h.RecordClear();
    h.Submitted();
    CHECK(h.CanInspectIndirect(0) && h.CanInspectIndirect(1) && h.CanInspectIndirect(2));
    CHECK(!h.Indirect(0) && !h.TileAux());
    begin(106);
    h.RecordLighting();
    h.RecordIndirect(true);
    h.Submitted();
    CHECK(h.Indirect(1));
    h.InvalidateIndirect();
    CHECK(!h.CanInspectIndirect(1) && h.CanInspectIndirect(0) && h.CanInspectIndirect(2));

    struct FakeDevice {
        u32 released{};
        void DestroyBuffer(ResourceHandle h) { CHECK(h < 3); released |= 1u << h; }
    } device;
    SurfaceCacheBufferSeeds seeds;
    ResourceHandle hits = 0, triangles = 1, validity = 2;
    seeds.hits = hits;
    seeds.triangles = triangles;
    seeds.validity = validity;
    seeds.Submitted();
    seeds.Discard(device, hits, triangles, validity);
    CHECK(device.released == 0 && hits == 0 && triangles == 1 && validity == 2);
    seeds.hits = hits;
    seeds.validity = validity;
    seeds.Discard(device, hits, triangles, validity);
    CHECK(device.released == 5 && triangles == 1);
    CHECK(hits == handles::INVALID_RESOURCE && validity == handles::INVALID_RESOURCE);
    seeds.triangles = triangles;
    triangles = 7; // ownership transferred, never release the replacement
    seeds.Discard(device, hits, triangles, validity);
    CHECK(device.released == 5 && triangles == 7);
}

void CheckFailures() {
    for (u32 ordinal = 1; ordinal <= 6; ++ordinal) {
        RHIResourceLedger ledger;
        SurfaceCacheOptionalAtlases owner;
        owner.SetLedger(&ledger);
        Textures device;
        device.failAt = ordinal;
        CHECK(owner.Sync(device, device.size, false, 1));
        CHECK(device.attempts == 0 && owner.Drained());
        CHECK(!owner.Sync(device, device.size, true, 2));
        CHECK(owner.Drained() && owner.LiveCount() == 0);
        CHECK(owner.NoDirect(0) == handles::INVALID_RESOURCE && owner.Indirect(2) == handles::INVALID_RESOURCE);
        CHECK(device.created == ordinal - 1 && device.created == device.destroyed);
        const auto& stats = ledger.GetOwnerStats(ResourceOwner::SurfaceCache);
        CHECK(stats.createFailureCount == 1 && stats.liveHandles == 0 && stats.retiringHandles == 0);
        CHECK(owner.Sync(device, device.size, true, 3));
        CHECK(owner.Present() && owner.LiveCount() == 6);
        CHECK(stats.liveBytes == 6ull * 512 * 512 * 8);
        CHECK(ledger.GetGlobalStats().physicalCommittedBytes == 0);
        CHECK(owner.Sync(device, device.size, true, 4));
        CHECK(device.created == ordinal - 1 + 6);
        owner.Submitted(3, 1, 21);
        owner.Collect(device, 20, 4);
        CHECK(!owner.Shutdown(device, 4) && owner.Present() && stats.liveHandles == 6);
        owner.Collect(device, 21, 5);
        CHECK(owner.Shutdown(device, 5) && owner.Shutdown(device, 5));
        CHECK(owner.Drained() && device.destroyed == device.created);
    }
}

void CheckRecovery() {
    const auto main = SurfaceCacheOptionalAtlases::FullClearRects(2048, true);
    CHECK(main[0] == 2 && main[3] == 0 && main[4] == 0 && main[7] == 2048 && main[8] == 2048);
    for (u32 reason = 1; reason <= 3; ++reason) {
        RHIResourceLedger ledger;
        SurfaceCacheOptionalAtlases owner;
        owner.SetLedger(&ledger);
        Textures device;
        device.clearFail = reason;
        CHECK(!owner.Sync(device, device.size, true, 4, 5));
        CHECK(owner.Drained() && device.created == device.destroyed && !device.sets && !device.buffers);
        CHECK(ledger.GetOwnerStats(ResourceOwner::SurfaceCache).createFailureCount == 1);
        device.clearFail = 0;
        CHECK(owner.Sync(device, device.size, true, 5, 5));
        CHECK(owner.NeedsClear() && device.words[0] == 1 && device.words[3] == device.size);
        owner.ClearRecorded(); // the host drops this command without submitting it
        CHECK(owner.Sync(device, device.size, true, 6, 5));
        owner.Submitted(6, 0, 40); // RG culled the pass
        CHECK(owner.NeedsClear());
        owner.ClearRecorded();
        owner.Submitted(7, 1, 43);
        CHECK(!owner.NeedsClear());
        ResourceHandle validity = device.buffers++;
        CHECK(owner.Sync(device, device.size, false, 8, 5, &validity));
        CHECK(validity == handles::INVALID_RESOURCE);
        owner.Collect(device, 42, 8);
        CHECK(device.sets == 1 && device.buffers == 2);
        owner.Collect(device, 43, 8);
        CHECK(owner.Drained() && device.created == device.destroyed && !device.sets && !device.buffers);
    }
}

// Two physical buffers let us catch a second mode or retry overwriting an
// in-flight payload. Zero is a valid handle and failed maps must be released.
struct ClearUploads {
    std::array<std::array<u32, 9>, 2> words{};
    std::array<bool, 2> live{};
    u32 creates{}, maps{}, unmaps{}, destroys{};
    bool failCreate{}, failMap{};
    ResourceHandle CreateBuffer(const BufferDesc& desc) {
        ++creates;
        CHECK(desc.size == sizeof(words[0]) && desc.type == BufferType::Structured);
        CHECK(desc.structured.elementCount == 9 && desc.structured.elementStride == sizeof(u32));
        if (failCreate) return handles::INVALID_RESOURCE;
        const auto slot = live[0] ? 1u : 0u;
        CHECK(!live[slot]);
        live[slot] = true;
        return slot;
    }
    void* MapBuffer(ResourceHandle handle) {
        CHECK(handle < live.size() && live[handle]);
        ++maps;
        return failMap ? nullptr : words[handle].data();
    }
    void UnmapBuffer(ResourceHandle handle) {
        CHECK(handle < live.size() && live[handle]);
        ++unmaps;
    }
    void DestroyBuffer(ResourceHandle handle) {
        CHECK(handle < live.size() && live[handle]);
        live[handle] = false;
        ++destroys;
    }
};

void CheckPageClearPreflight() {
    for (bool mainOnly : {false, true}) {
        SurfaceCachePageClear pages;
        ClearUploads device;
        device.failCreate = true;
        CHECK(pages.Prepare(device, 512, mainOnly) == handles::INVALID_RESOURCE);
        CHECK(device.maps == 0 && device.destroys == 0 && pages.NeedsClear(7));
        device.failCreate = false;
        device.failMap = true;
        CHECK(pages.Prepare(device, 512, mainOnly) == handles::INVALID_RESOURCE);
        CHECK(device.maps == 1 && device.unmaps == 0 && device.destroys == 1);
        pages.OnRecordingSubmitted(); // unrelated work in this graph succeeded
        CHECK(pages.NeedsClear(7));

        device.failMap = false;
        const auto first = pages.Prepare(device, 512, mainOnly);
        CHECK(first == 0 && device.words[first] == SurfaceCacheOptionalAtlases::FullClearRects(512, mainOnly));
        const auto original = device.words[first];
        device.failMap = true;
        CHECK(pages.Prepare(device, 512, !mainOnly) == handles::INVALID_RESOURCE);
        CHECK(device.live[first] && device.words[first] == original && device.destroys == 2);
        device.failMap = false;
        const auto second = pages.Prepare(device, 512, !mainOnly);
        CHECK(second == 1 && device.words[second] == SurfaceCacheOptionalAtlases::FullClearRects(512, !mainOnly));
        device.failCreate = device.failMap = true;
        for (u32 i = 0; i < 20; ++i) {
            CHECK(pages.Prepare(device, 512, mainOnly) == first);
            CHECK(pages.Prepare(device, 512, !mainOnly) == second);
        }
        CHECK(device.words[first] == original && device.creates == 5 && device.maps == 4 && device.unmaps == 2);
        pages.Shutdown(device);
        pages.Shutdown(device);
        CHECK(device.destroys == 4 && !device.live[0] && !device.live[1]);
    }
}

void CheckPageClearSubmission() {
    SurfaceCachePageClear pages;
    SurfaceCacheOptionalAtlases owner;
    Textures device;
    // Main-only is a real submission even with no optional generation.
    CHECK(owner.Sync(device, device.size, false, 0));
    pages.Recorded(7);
    CHECK(pages.NeedsClear(7));
    pages.CancelRecording();
    CHECK(owner.Submitted(0, 0, 17));
    pages.OnRecordingSubmitted(); // culled / discarded clear, followed by another submission
    CHECK(pages.NeedsClear(7));
    pages.Recorded(7);
    CHECK(!owner.Submitted(1, 1, 0) && !owner.Submitted(1, 1, 17));
    CHECK(pages.NeedsClear(7));
    CHECK(owner.Submitted(1, 1, 18));
    pages.OnRecordingSubmitted();
    CHECK(!pages.NeedsClear(7) && pages.NeedsClear(8));

    CHECK(owner.Sync(device, device.size, true, 2, 5));
    pages.Recorded(8);
    owner.ClearRecorded();
    CHECK(pages.HasRecordedClear() && owner.HasRecordedClear());
    pages.CancelRecording();
    owner.CancelRecording();
    CHECK(!pages.HasRecordedClear() && !owner.HasRecordedClear());
    CHECK(!pages.NeedsClear(7) && pages.NeedsClear(8) && owner.NeedsClear());
    // Untracked hosts also require an actual recording before acknowledgement.
    pages.OnRecordingSubmitted();
    owner.OnRecordingSubmitted();
    CHECK(pages.NeedsClear(8) && owner.NeedsClear());
    pages.Recorded(8);
    owner.ClearRecorded();
    pages.OnRecordingSubmitted();
    owner.OnRecordingSubmitted();
    CHECK(!pages.NeedsClear(8) && !owner.NeedsClear());
    CHECK(!pages.NeedsClear(8, true));
    pages.RecordLighting();
    pages.CancelRecording();
    CHECK(!pages.NeedsClear(8, true));
    pages.RecordLighting();
    pages.OnRecordingSubmitted();
    CHECK(!pages.NeedsClear(8) && pages.NeedsClear(8, true));
    pages.Recorded(8);
    pages.CancelRecording();
    CHECK(pages.NeedsClear(8, true)); // discarded transition is retried
    pages.Recorded(8);
    pages.OnRecordingSubmitted();
    CHECK(!pages.NeedsClear(8, true)); // no repeated clear in steady state
    pages.Recorded(8);
    pages.RecordLighting();
    pages.OnRecordingSubmitted();
    CHECK(pages.NeedsClear(8, true)); // LightEval follows the clear
    pages.Recorded(9);
    pages.Invalidate();
    pages.OnRecordingSubmitted();
    CHECK(pages.NeedsClear(9) && pages.NeedsClear(UINT32_MAX));
    pages.Recorded(UINT32_MAX);
    pages.OnRecordingSubmitted();
    CHECK(!pages.NeedsClear(UINT32_MAX));

    // One submitted clear and one write leave the other two slots zero.
    pages.Recorded(10, 20, 2);
    pages.RecordLighting();
    pages.OnRecordingSubmitted();
    CHECK(pages.ClearSlot(11, 21) == 2);
    CHECK(pages.ClearSlot(12, 21) == 3 && pages.ClearSlot(11, 22) == 3);
    pages.RecordLighting(); // another write without a clear
    pages.OnRecordingSubmitted();
    CHECK(pages.ClearSlot(11, 21) == 3);
    pages.Recorded(11, 21, 0);
    pages.RecordLighting();
    pages.CancelRecording();
    CHECK(pages.ClearSlot(12, 22) == 3);
    pages.Shutdown(device);
    CHECK(pages.NeedsClear(UINT32_MAX));
    CHECK(owner.Shutdown(device, 3) && !device.buffers && !device.sets);
}

void CheckRetryWhilePending() {
    Textures device;
    RHIResourceLedger ledger;
    SurfaceCacheOptionalAtlases owner;
    owner.SetLedger(&ledger);
    CHECK(!owner.Sync(device, 0, true, 0) && !owner.Sync(device, UINT32_MAX, true, 0));
    CHECK(!device.attempts);
    CHECK(owner.Sync(device, device.size, true, 0));
    const auto previous = owner.Indirect(1);
    owner.Submitted(0, 0, 91);
    CHECK(owner.Sync(device, device.size, false, 1));
    device.failAt = device.attempts + 3;
    CHECK(!owner.Sync(device, device.size, true, 2, 5));
    const auto& stats = ledger.GetOwnerStats(ResourceOwner::SurfaceCache);
    CHECK(device.alive[previous] && !owner.Present() && device.destroyed == 2);
    CHECK(stats.liveHandles == 0 && stats.retiringHandles == 6);
    CHECK(owner.Sync(device, device.size, true, 3, 5));
    CHECK(owner.Indirect(1) != previous && owner.NeedsClear());
    owner.ClearRecorded();
    owner.Submitted(3, 1, 99);
    owner.Collect(device, 90, 4);
    CHECK(device.alive[previous] && !owner.Shutdown(device, 4));
    owner.Collect(device, 91, 5);
    CHECK(!device.alive[previous] && stats.liveHandles == 6 && stats.retiringHandles == 0);
    owner.Collect(device, 99, 6);
    CHECK(owner.Shutdown(device, 6) && device.created == device.destroyed);

    // Hosts without a telemetry ledger use the same ownership and waits.
    owner.SetLedger(nullptr);
    CHECK(owner.Sync(device, device.size, true, 7) && owner.Present() && !owner.LiveCount());
    owner.Submitted(7, 1, 1);
    CHECK(!owner.Shutdown(device, 7));
    owner.Collect(device, 1, 8);
    CHECK(owner.Shutdown(device, 8) && device.created == device.destroyed);
}

void CheckRetirement(bool trace) {
    RHIResourceLedger ledger(trace);
    SurfaceCacheOptionalAtlases owner;
    owner.SetLedger(&ledger);
    Textures device;
    const u64 other = ledger.OnCreateSucceeded(ResourceOwner::Nanite, 1, 1000, 0,
        ResourceBindingKind::Primary, 0, 0);
    ledger.OnLogicalRelease(other, 0, 0, 1);
    const auto& stats = ledger.GetOwnerStats(ResourceOwner::SurfaceCache);
    for (u64 cycle = 0; cycle < 20; ++cycle) {
        const u64 frame = cycle * 6, first = cycle * 100 + 42;
        device.size = cycle % 2 ? 2048 : 1024;
        const u64 bytes = 6ull * device.size * device.size * 8u;
        CHECK(owner.Sync(device, device.size, true, frame));
        const auto prior = owner.NoDirect(2);
        owner.BindNoDirect(2, frame);
        owner.BindIndirect(0, frame);
        owner.Submitted(frame, 0, first - 3);
        owner.Submitted(frame + 1, 1, first);  // history read extends lifetime
        owner.Submitted(frame + 1, 1, first - 1); // stale notification
        CHECK(owner.Sync(device, device.size, false, frame + 2));
        CHECK(!owner.Present() && stats.retiringBytes == bytes);
        owner.Collect(device, first - 1, frame + 2);
        CHECK(device.alive[prior] && !owner.Drained());

        CHECK(owner.Sync(device, device.size, true, frame + 3));
        const auto next = owner.Indirect(0);
        CHECK(owner.NoDirect(2) != prior);
        CHECK(stats.liveBytes == bytes && stats.retiringBytes == bytes);
        owner.Submitted(frame + 3, 2, first + 7);
        owner.Retire(frame + 4);
        owner.Retire(frame + 4);
        CHECK(stats.liveHandles == 0 && stats.retiringHandles == 12);
        owner.Collect(device, first, frame + 5);
        CHECK(!device.alive[prior] && device.alive[next] && stats.retiringHandles == 6);
        owner.Collect(device, first + 7, frame + 5);
        CHECK(owner.Drained() && stats.retiringHandles == 0 && !device.alive[next]);
    }
    CHECK(ledger.GetGlobalStats().duplicateReleaseCount == 0);
    CHECK(ledger.GetOwnerStats(ResourceOwner::Nanite).retiringHandles == 1);
    CHECK(ledger.OnHandleRetireCompleted(other, 1, 120));
    CHECK(device.created == 240 && device.destroyed == device.created);
    CHECK(stats.peakInFlightBytes == 2ull * 6 * 2048 * 2048 * 8);
    u32 bindings = 0, generations = 0;
    for (const auto& event : ledger.GetEvents()) {
        CHECK(event.kind != ResourceLedgerEventKind::PhysicalBlockReturned);
        if (event.kind == ResourceLedgerEventKind::Bind) ++bindings;
        if (event.kind == ResourceLedgerEventKind::CreateSucceeded &&
            ledger.GetHandleLogicalKey(event.handleId) == kP1LogicalKeySCNoDirect0) {
            CHECK(event.generation == ++generations);
        }
    }
    CHECK(bindings == (trace ? 40u : 0u) && generations == (trace ? 40u : 0u));
}
} // namespace

int main() {
    SetCompletedSCRelease(false);
    CheckCompletedTextureRelease();
    CheckSubmittedHistory();
    CheckFailures();
    CheckRecovery();
    CheckPageClearPreflight();
    CheckPageClearSubmission();
    CheckRetryWhilePending();
    CheckRetirement(true);
    CheckRetirement(false);
    std::puts("Surface Cache optional atlas allocation and retirement passed");
}

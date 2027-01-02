#include "EngineTest/UnitTests/Graphics/MockStreamingDevice.h"
#include "EngineTest/Utils/TestEnv.h"
#include "Graphics/Lumen/SurfaceCache/CardGenerator.h"
#include "Graphics/Lumen/SurfaceCache/OwnerCardRanges.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/RenderPipeline/Modules/SCProbeBatchGroup.h"
#include "Common/CoreLogStream.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
using namespace prism::graphics;
using namespace prism::graphics::lumen;
using rhi::ResourceHandle;
using rhi::handles::INVALID_RESOURCE;

#define REQUIRE(expr) do { if (!(expr)) { \
    PRIMAL_LOG_STREAM(Error, "Test") << "[CardUpload] line " << __LINE__ << " " << #expr; \
    return false; \
} } while (false)

bool TestProbeWriters() {
    // Only one helper made it into the queue before submission failed.
    // Finish must take the remaining ranges and invalidate late claims.
    {
        std::array<std::atomic<u32>, 9> hits{};
        auto group = std::make_shared<SCProbeBatchGroup>(hits.size(), [&](u32 i) { ++hits[i]; });
        REQUIRE(group->DrainOne());
        std::thread late([group] { group->DrainOne(); });
        const bool done = group->Finish();
        late.join();
        REQUIRE(done && !group->DrainOne());
        for (const auto& hit : hits) REQUIRE(hit.load() == 1);
    }
    // A starved helper must never be required to release the mapping. Force an
    // entirely late wave, then exercise overlapping writers and an odd tail.
    for (u32 helpers : {0u, 4u}) {
        std::array<std::atomic<u32>, 257> hits{};
        auto lifetime = std::make_shared<int>(0);
        std::weak_ptr<int> frame = lifetime;
        auto group = std::make_shared<SCProbeBatchGroup>(hits.size(), [&, lifetime](u32 index) {
            ++hits[index];
        });
        lifetime.reset();
        std::vector<std::thread> running;
        for (u32 i = 0; i < helpers; ++i)
            running.emplace_back([group] { group->Drain(); });
        const bool finished = group->Finish();
        const bool released = frame.expired();
        group->Drain(); // Simulate a queued helper waking after unmap.
        for (auto& thread : running) thread.join();
        REQUIRE(finished && released);
        for (const auto& hit : hits) REQUIRE(hit.load() == 1);
    }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    u32 writes = 0;
    SCProbeBatchGroup failed(3, [&](u32 i) {
        if (i == 1) throw i;
        ++writes;
    });
    REQUIRE(!failed.Finish() && writes == 2);
#endif
    return true;
}

struct GuardedDevice final : MockRHIDeviceForStreaming {
    static constexpr u8 guard = 0xa5;
    std::unordered_map<u64, size_t> capacities;
    u32 maps{}, unmaps{}, failMap{};
    bool badRange{}, corrupt{};
    rhi::RHIPlatform platform = rhi::RHIPlatform::Vulkan;
    rhi::RHIPlatform GetPlatform() const override { return platform; }

    ResourceHandle CreateBuffer(const rhi::BufferDesc& desc) override {
        const auto h = MockRHIDeviceForStreaming::CreateBuffer(desc);
        if (h == INVALID_RESOURCE) return h;
        if (desc.size != u64(desc.structured.elementCount) * desc.structured.elementStride)
            badRange = true;
        // The original 4097th mesh overwrote 48 bytes after a 4096-entry table.
        capacities[h] = desc.size;
        auto& bytes = bufferStorage_.at(h);
        bytes.resize(desc.size + 128);
        std::fill(bytes.begin(), bytes.end(), guard);
        return h;
    }
    void* MapBuffer(ResourceHandle h, u64 offset, u64 size) override {
        ++maps;
        if (!capacities.count(h) || !size || offset > capacities.at(h) || size > capacities.at(h) - offset) {
            badRange = true;
            return nullptr;
        }
        return maps == failMap ? nullptr : MockRHIDeviceForStreaming::MapBuffer(h, offset, size);
    }
    void UnmapBuffer(ResourceHandle h) override {
        ++unmaps;
        const auto& bytes = bufferStorage_.at(h);
        if (!std::all_of(bytes.begin() + capacities.at(h), bytes.end(), [](u8 b) { return b == guard; }))
            corrupt = true;
    }
    void DestroyBuffer(ResourceHandle h) override {
        capacities.erase(h);
        MockRHIDeviceForStreaming::DestroyBuffer(h);
    }
    template<class T> bool Same(ResourceHandle h, const std::vector<T>& values) const {
        const size_t size = values.size() * sizeof(T);
        return size && capacities.count(h) && size <= capacities.at(h) &&
               !std::memcmp(bufferStorage_.at(h).data(), values.data(), size);
    }
    bool Clean() const {
        return !badRange && !corrupt && !doubleDestroy && bufferStorage_.empty() &&
               capacities.empty() && maps == unmaps + (failMap && maps >= failMap ? 1u : 0u);
    }
};

void Register(CardGenerator& gen, u32 count) {
    for (u32 i = 0; i < count; ++i)
        gen.RegisterMesh({-1, -1, -1}, {1, 1, 1}, i);
}

bool Unpublished(const CardGenerator& gen) {
    return !gen.HasValidUpload() && !gen.HasOwnerCardDirectory() &&
           !gen.GetCardCount() && !gen.GetLookupCount() &&
           gen.GetCardDataBuffer() == INVALID_RESOURCE && gen.GetCardLookupBuffer() == INVALID_RESOURCE &&
           gen.GetGridOffsetsBuffer() == INVALID_RESOURCE && gen.GetGridCardsBuffer() == INVALID_RESOURCE &&
           gen.GetPageTableBuffer() == INVALID_RESOURCE;
}

bool CheckTables(const CardGenerator& gen, const GuardedDevice& d, bool owner) {
    REQUIRE(gen.HasValidUpload() && gen.HasOwnerCardDirectory() == owner);
    REQUIRE(gen.GetCardCount() && gen.GetCardCount() == gen.GetCards().size());
    REQUIRE(gen.GetLookupCount() == gen.GetLookups().size());
    REQUIRE(d.Same(gen.GetCardDataBuffer(), gen.GetCards()));
    std::vector<SurfaceCacheCardLookup> directory;
    if (owner) REQUIRE(BuildOwnerCardDirectory(gen.GetCards(), gen.GetLookups(), directory));
    REQUIRE(d.Same(gen.GetCardLookupBuffer(), owner ? directory : gen.GetLookups()));
    if (gen.IsPageTableEnabled()) REQUIRE(d.Same(gen.GetPageTableBuffer(), gen.GetPageTable()));
    REQUIRE(d.capacities.count(gen.GetGridOffsetsBuffer()) && d.capacities.count(gen.GetGridCardsBuffer()));
    SurfaceCacheCardGridHeader header{};
    const auto h = gen.GetGridOffsetsBuffer();
    REQUIRE(d.capacities.at(h) >= sizeof(header));
    std::memcpy(&header, d.bufferStorage_.at(h).data(), sizeof(header));
    REQUIRE(header.card_count == gen.GetCardCount() && header.header_words == 16);
    REQUIRE(!d.corrupt && !d.badRange);
    return true;
}

bool TestCapacity(u32 limit, bool owner) {
    GuardedDevice d;
    CardGenerator gen;
    gen.Initialize(&d, 2048, 32, limit);
    REQUIRE(gen.HasValidUpload() && !gen.GetCardCount() && !gen.GetLookupCount());
    Register(gen, limit + 1);
    REQUIRE(gen.TryRebuildCardAllocation());
    const auto lookup = gen.GetCardLookupBuffer();
    REQUIRE(gen.GetLookupCount() == limit + 1 && gen.GetCardCount() <= limit);
    REQUIRE(d.capacities.at(lookup) == (limit + 1) * sizeof(SurfaceCacheCardLookup));
    REQUIRE(CheckTables(gen, d, owner));
    // An unsubmitted transform only requests the next rebuild.
    REQUIRE(gen.RebuildInstance(0, {-2, -2, -2}, {2, 2, 2}));
    REQUIRE(gen.HasValidUpload() && gen.GetAllocationEpoch() == 1);
    REQUIRE(gen.TryRebuildCardAllocation() && gen.GetAllocationEpoch() == 2);
    REQUIRE(CheckTables(gen, d, owner) && gen.GetCardLookupBuffer() == lookup);
    gen.Shutdown();
    REQUIRE(d.Clean());
    return true;
}

bool TestFailure(u32 failCreate, u32 failMap, bool warm) {
    GuardedDevice d;
    CardGenerator gen;
    gen.Initialize(&d, 2048, 32, 1);
    if (warm) {
        Register(gen, 1);
        REQUIRE(gen.TryRebuildCardAllocation() && CheckTables(gen, d, true));
        gen.ResetRegistrations();
    }
    const auto epoch = gen.GetAllocationEpoch();
    const auto before = d.capacities;
    d.failAt = failCreate ? d.createCalls + failCreate : 0;
    d.failMap = failMap ? d.maps + failMap : 0;
    gen.EnablePageTable();
    Register(gen, 2);
    REQUIRE(!gen.TryRebuildCardAllocation());
    REQUIRE(Unpublished(gen) && gen.GetAllocationEpoch() == epoch);
    REQUIRE(d.capacities == before && !d.doubleDestroy && !d.badRange && !d.corrupt);
    // No second registration required. A successful retry publishes exactly once.
    REQUIRE(gen.TryRebuildCardAllocation() && gen.GetAllocationEpoch() == epoch + 1);
    REQUIRE(CheckTables(gen, d, true) && d.capacities.size() == 5);
    const auto maps = d.maps, creates = d.createCalls;
    REQUIRE(gen.TryRebuildCardAllocation() && d.maps == maps && d.createCalls == creates);
    REQUIRE(gen.GetAllocationEpoch() == epoch + 1);
    gen.ResetRegistrations();
    REQUIRE(gen.TryRebuildCardAllocation() && gen.HasValidUpload());
    REQUIRE(gen.GetAllocationEpoch() == epoch + 2 && !gen.HasOwnerCardDirectory());
    REQUIRE(!gen.GetCardCount() && !gen.GetLookupCount() && d.maps == maps);
    REQUIRE(gen.GetGridOffsetsBuffer() == INVALID_RESOURCE && gen.GetGridCardsBuffer() == INVALID_RESOURCE);
    REQUIRE(gen.GetPageTableBuffer() == INVALID_RESOURCE && d.capacities.size() == 2);
    gen.Shutdown();
    REQUIRE(d.Clean());
    return true;
}

bool TestReusedBuffers() {
    GuardedDevice d;
    CardGenerator gen;
    gen.Initialize(&d, 2048, 32, 16);
    gen.EnablePageTable();
    Register(gen, 2);
    gen.RebuildCardAllocation();
    REQUIRE(CheckTables(gen, d, true));
    const auto oldLookup = gen.GetCardLookupBuffer(), oldPages = gen.GetPageTableBuffer();
    for (u32 i = 1; i <= 5; ++i) {
        REQUIRE(gen.RebuildInstance(1, {-3, -3, -3}, {3, 3, 3}));
        d.failMap = d.maps + i;
        REQUIRE(!gen.TryRebuildCardAllocation() && gen.GetAllocationEpoch() == i && Unpublished(gen));
        REQUIRE(gen.TryRebuildCardAllocation() && gen.GetAllocationEpoch() == i + 1 && CheckTables(gen, d, true));
        REQUIRE(gen.GetPageTableBuffer() == oldPages && gen.GetCardLookupBuffer() == oldLookup);
    }
    REQUIRE(d.maps == d.unmaps + 5);
    gen.Shutdown();
    REQUIRE(!d.doubleDestroy && !d.badRange && !d.corrupt && d.bufferStorage_.empty());
    return true;
}

bool TestFallbackCoverage() {
    GuardedDevice d;
    CardGenerator gen;
    gen.Initialize(&d, 128, 32, 32);
    // Refit only a moving box. Its six new faces would overflow the atlas.
    Register(gen, 2);
    gen.RegisterMesh({0, 0, 0}, {0, 0, 0}, 2);
    REQUIRE(gen.TryRebuildCardAllocation() && gen.GetCardCount() == 12);
    REQUIRE(gen.RebuildInstance(2, {-1, -1, -1}, {1, 1, 1}));
    REQUIRE(!gen.TryRebuildCardAllocation() && Unpublished(gen) && gen.GetCards().empty());
    gen.Shutdown();
    gen.Initialize(&d, 128, 32, 32);
    gen.EnablePageTable();
    Register(gen, 3); // 18 faces cannot fit in 16 pages.
    REQUIRE(!gen.TryRebuildCardAllocation() && Unpublished(gen) && !gen.GetAllocationEpoch());
    gen.ResetRegistrations();
    Register(gen, 2);
    REQUIRE(gen.TryRebuildCardAllocation() && CheckTables(gen, d, true));
    REQUIRE(gen.GetCardCount() == 12 && gen.GetLookupCount() == 2);
    bool used[4][4]{};
    u32 counts[2]{};
    for (const auto& c : gen.GetCards()) {
        REQUIRE(c.mesh_instance_id < 2 && c.resolution >= 32 && c.resolution % 32 == 0);
        ++counts[c.mesh_instance_id];
        REQUIRE(c.atlas_offset_x % 32 == 0 && c.atlas_offset_y % 32 == 0);
        REQUIRE(c.atlas_offset_x + c.resolution <= 128 && c.atlas_offset_y + c.resolution <= 128);
        for (u32 y = c.atlas_offset_y; y < c.atlas_offset_y + c.resolution; y += 32)
            for (u32 x = c.atlas_offset_x; x < c.atlas_offset_x + c.resolution; x += 32) {
                REQUIRE(!used[y / 32][x / 32]);
                used[y / 32][x / 32] = true;
            }
    }
    REQUIRE(counts[0] == 6 && counts[1] == 6);
    // Both cubes span the same 2x2x2 grid. All twelve faces overlap
    // every cell, which must retain the first eight in emission order.
    std::vector<u32> grid;
    for (u32 cell = 0; cell < 8; ++cell)
        for (u32 i = 0; i < kMaxCardsPerGridCell; ++i) grid.push_back(i);
    REQUIRE(d.Same(gen.GetGridCardsBuffer(), grid));
    REQUIRE(gen.GetCards().front().mesh_instance_id == 0);
    REQUIRE(gen.RebuildInstance(1, {-2, -2, -2}, {2, 2, 2}) && gen.TryRebuildCardAllocation());
    REQUIRE(CheckTables(gen, d, true) && gen.GetCards().front().mesh_instance_id == 1);
    REQUIRE(gen.GetLookups()[1].card_start == 6 && gen.GetCards()[6].mesh_instance_id == 0);
    REQUIRE(gen.BindGeometryIdentity(1, 47) && !gen.BindGeometryIdentity(1, 48));
    REQUIRE(!gen.BindGeometryIdentity(2, 99));
    gen.ResetRegistrations();
    gen.RegisterMesh({-1, -1, -1}, {1, 1, 1}, 1);
    REQUIRE(gen.BindGeometryIdentity(1, 49));
    gen.RegisterMesh({-1, -1, -1}, {1, 1, 1}, 1);
    REQUIRE(!gen.BindGeometryIdentity(1, 50));
    gen.Shutdown();
    // A zero-area baked face has no placement. Emitting the larger cube
    // first fills the buffer exactly, without truncating the baked mesh.
    gen.Initialize(&d, 128, 32, 6);
    rhi::RHICardBakeData bake{};
    bake.cards.push_back(rhi::RHICardBakeCard{{}, 0, {1, 1, 0}, 32});
    gen.RegisterMeshBaked(bake, rhi::math::MatrixIdentity(), 0);
    gen.RegisterMesh({-1, -1, -1}, {1, 1, 1}, 1);
    REQUIRE(gen.TryRebuildCardAllocation() && gen.GetCardCount() == 6 && gen.GetLookupCount() == 2);
    REQUIRE(gen.GetCapacityTruncatedMeshCount() == 0);
    gen.Shutdown();
    REQUIRE(d.Clean());
    return true;
}

bool TestInitAndEmpty() {
    for (u32 failure : {1u, 2u}) {
        GuardedDevice d;
        d.failAt = failure;
        CardGenerator gen;
        gen.Initialize(&d, 2048, 32, 1);
        REQUIRE(Unpublished(gen) && d.capacities.empty());
        REQUIRE(gen.TryRebuildCardAllocation() && !gen.GetCardCount() && !d.maps);
        // A degenerate instance has a real zero-count lookup, even with no cards.
        gen.RegisterMesh({0, 0, 0}, {0, 0, 0}, 0);
        REQUIRE(gen.TryRebuildCardAllocation() && !gen.GetCardCount() && gen.GetLookupCount() == 1);
        REQUIRE(d.Same(gen.GetCardLookupBuffer(), gen.GetLookups()) && !gen.HasOwnerCardDirectory());
        gen.Shutdown();
        REQUIRE(d.Clean());
    }
    return true;
}

bool TestDawnGridCleanup() {
    // A failed capture initialization has no published handles. Shutdown
    // must still reach the underlying buffers, without a successful retry.
    for (u32 fault = 1; fault <= 4; ++fault) {
        GuardedDevice device;
        device.platform = rhi::RHIPlatform::Dawn;
        CardGenerator gen;
        gen.Initialize(&device, 2048, 32, 16);
        Register(gen, 2);
        device.failMap = fault;
        REQUIRE(!gen.TryRebuildCardAllocation() && Unpublished(gen));
        gen.Shutdown();
        gen.Shutdown();
        REQUIRE(device.Clean());
    }
    return true;
}

bool TestDawnCPUView() {
    GuardedDevice d;
    d.platform = rhi::RHIPlatform::Dawn;
    CardGenerator gen;
    gen.Initialize(&d, 2048, 32, 16);
    Register(gen, 2);
    d.failMap = 1;
    REQUIRE(!gen.TryRebuildCardAllocation() && Unpublished(gen));
    std::vector<SurfaceCacheCardLookup> directory;
    REQUIRE(!gen.GetCards().empty() && BuildOwnerCardDirectory(gen.GetCards(), gen.GetLookups(), directory));
    REQUIRE(gen.TryRebuildCardAllocation() && CheckTables(gen, d, false));
    gen.Shutdown();
    REQUIRE(d.Clean());
    return true;
}
} // namespace

int main() {
    if (!TestProbeWriters()) return 1;
    if (prism::test::SetEnv("PRIMAL_SC_INCLUDE_FALLBACK_CARDS", "0")) return 1;
    for (const bool owner : {false, true}) {
        if (prism::test::SetEnv("PRIMAL_SC_OWNER_CARD_DIRECTORY", owner ? "1" : "0") ||
            !TestCapacity(1, owner) || !TestCapacity(4096, owner)) return 1;
    }
    for (const bool warm : {false, true}) {
        for (u32 i = 1; i <= 5; ++i) if (!TestFailure(0, i, warm)) return 1;
        for (u32 i = 1; i <= 4; ++i) if (!TestFailure(i, 0, warm)) return 1;
    }
    if (!TestReusedBuffers() || !TestInitAndEmpty() || !TestDawnGridCleanup() || !TestDawnCPUView()) return 1;
    if (prism::test::SetEnv("PRIMAL_SC_INCLUDE_FALLBACK_CARDS", "1") || !TestFallbackCoverage()) return 1;
    PRIMAL_LOG_STREAM(Info, "Test") << "[CardUpload] lookup growth, empty, recovery, Dawn CPU layout passed";
    return 0;
}

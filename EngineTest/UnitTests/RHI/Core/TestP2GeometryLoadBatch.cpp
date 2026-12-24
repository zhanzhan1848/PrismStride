#ifdef NDEBUG
#undef NDEBUG
#endif

#include "Engine/Graphics/RHI/Core/P2GeometryLoadBatch.h"
#include "Engine/Graphics/RHI/Core/P2StreamDraw.h"

#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>

using namespace primal::graphics::rhi::p2_geometry;
using namespace primal::graphics::rhi::p2_upload;

namespace {

struct HookState {
    int calls = 0;
    bool fail = false;
    bool zeroTicket = false;
    std::vector<u8> bytes;
};

bool SubmitHook(void* ctx, const GeometryGpuCopy* copies, u32 count, u64* outTicket) {
    auto* state = static_cast<HookState*>(ctx);
    ++state->calls;
    if (!outTicket) return false;
    if (state->fail) {
        *outTicket = 0;
        return false;
    }
    for (u32 i = 0; i < count; ++i) {
        assert(copies[i].src);
        assert(copies[i].size > 0);
        const auto* bytes = static_cast<const u8*>(copies[i].src);
        state->bytes.insert(state->bytes.end(), bytes, bytes + copies[i].size);
    }
    *outTicket = state->zeroTicket ? 0 : 41;
    return !state->zeroTicket;
}

GeometryBatchItem MakeItem(u64 id, const std::vector<u8>& bytes, u64 capacity) {
    GeometryBatchItem item{};
    item.resourceId = id;
    item.generation = 1;
    item.buffer = 1;
    item.dstOffset = 0;
    item.dstCapacity = capacity;
    item.src = bytes.data();
    item.srcBytes = bytes.size();
    item.payloadBytes = bytes.size();
    return item;
}

std::vector<u8> Pattern(u8 tag, u32 bytes) {
    std::vector<u8> data(bytes);
    for (u32 i = 0; i < bytes; ++i) data[i] = static_cast<u8>(tag + i);
    return data;
}

void TestPublish() {
    auto a = Pattern(1, 32);
    auto b = Pattern(40, 32);
    GeometryBatchItem items[] = {MakeItem(10, a, 256), MakeItem(11, b, 256)};
    HookState state{};
    GeometryBatchHooks hooks{};
    hooks.submit = SubmitHook;
    hooks.ctx = &state;
    const auto report = RunGeometryLoadBatch(nullptr, items, 2, P2GeometryPagePool::ConfigDesktop(), &hooks);
    assert(report.ok);
    assert(report.batched == 2);
    assert(report.fallback == 0);
    assert(report.submitCount == 1);
    assert(report.ticket == 41);
    assert(report.poolTicket != 0);
    assert(report.pageId != 0);
    assert(state.calls == 1);
    assert(state.bytes.size() == 64);
    assert(std::memcmp(state.bytes.data(), a.data(), 32) == 0);
    assert(std::memcmp(state.bytes.data() + 32, b.data(), 32) == 0);
}

void TestRollbackOnSubmitFailure() {
    auto a = Pattern(3, 32);
    GeometryBatchItem items[] = {MakeItem(1, a, 256)};
    HookState state{};
    state.fail = true;
    GeometryBatchHooks hooks{};
    hooks.submit = SubmitHook;
    hooks.ctx = &state;
    const auto report = RunGeometryLoadBatch(nullptr, items, 1, P2GeometryPagePool::ConfigDesktop(), &hooks);
    assert(!report.ok);
    assert(report.batched == 0);
    assert(state.calls == 1);
}

void TestZeroTicketIsFailure() {
    auto a = Pattern(4, 32);
    GeometryBatchItem items[] = {MakeItem(1, a, 256)};
    HookState state{};
    state.zeroTicket = true;
    GeometryBatchHooks hooks{};
    hooks.submit = SubmitHook;
    hooks.ctx = &state;
    const auto report = RunGeometryLoadBatch(nullptr, items, 1, P2GeometryPagePool::ConfigDesktop(), &hooks);
    assert(!report.ok);
    assert(state.calls == 1);
}

void TestBudgetFallback() {
    auto a = Pattern(5, 16);
    auto b = Pattern(6, 16);
    GeometryBatchItem items[] = {MakeItem(1, a, 256), MakeItem(2, b, 256)};
    PoolConfig config{};
    config.totalBudgetBytes = 128;
    config.logicalPageSizeBytes = 256;
    config.copyAlignmentBytes = 16;
    config.tailPaddingBytes = 16;
    HookState state{};
    GeometryBatchHooks hooks{};
    hooks.submit = SubmitHook;
    hooks.ctx = &state;
    const auto report = RunGeometryLoadBatch(nullptr, items, 2, config, &hooks);
    assert(report.ok);
    assert(report.batched == 0);
    assert(report.fallback == 2);
    assert(report.submitCount == 0);
    assert(state.calls == 0);
    assert(report.fallbackIndices.size() == 2);
}

void TestBoundsFailure() {
    auto a = Pattern(7, 32);
    GeometryBatchItem items[] = {MakeItem(1, a, 8)};
    HookState state{};
    GeometryBatchHooks hooks{};
    hooks.submit = SubmitHook;
    hooks.ctx = &state;
    const auto report = RunGeometryLoadBatch(nullptr, items, 1, P2GeometryPagePool::ConfigDesktop(), &hooks);
    assert(!report.ok);
    assert(state.calls == 0);
}

void TestSubmitCapFallsBack() {
    auto a = Pattern(8, 32);
    auto b = Pattern(9, 32);
    auto c = Pattern(10, 32);
    GeometryBatchItem items[] = {MakeItem(1, a, 256), MakeItem(2, b, 256), MakeItem(3, c, 256)};
    HookState state{};
    GeometryBatchHooks hooks{};
    hooks.submit = SubmitHook;
    hooks.ctx = &state;
    GeometryBatchLimits limits{};
    limits.maxSubmits = 1;
    limits.maxBytesPerSubmit = 32;
    const auto report = RunGeometryLoadBatch(nullptr, items, 3, P2GeometryPagePool::ConfigDesktop(), &hooks, limits);
    assert(report.ok);
    assert(report.submitCount == 1);
    assert(report.batched == 1);
    assert(report.fallback == 2);
    assert(state.calls == 1);
    assert(state.bytes.size() == 32);
    assert(std::memcmp(state.bytes.data(), a.data(), 32) == 0);
}

void TestStreamMarkers() {
    assert(CountDenseStreamTriggers(45, 600) == 13);
    assert(CountDenseStreamTriggers(45, 600) >= 12);
    assert(IsDenseStreamTrigger(45, 45, 600));
    assert(IsDenseStreamTrigger(585, 45, 600));
    assert(!IsDenseStreamTrigger(0, 45, 600));
    assert(!IsDenseStreamTrigger(44, 45, 600));
    assert(!IsDenseStreamTrigger(600, 45, 600));
    assert(CountDenseStreamTriggers(0, 600) == 0);

    StreamDrawProof proof{};
    proof.ticket = 9;
    proof.generation = 3;
    proof.offset = 0;
    proof.sentinel = 109;
    proof.frame = 45;
    proof.firstUse = 1;
    proof.pageId = 1;
    proof.pageGeneration = 1;
    proof.poolTicket = 2;
    proof.camera = "v5";
    char line[512];
    FormatStreamDrawLine(proof, line, sizeof(line));
    assert(std::strstr(line, "consumer=RenderMesh::Draw"));
    assert(std::strstr(line, "DrawIndirect") == nullptr);
    assert(std::strstr(line, "first_use=1"));
    assert(std::strstr(line, "ticket=9"));
    assert(std::strstr(line, "generation=3"));
    assert(std::strstr(line, "sentinel=109"));
    assert(std::strstr(line, "frame=45"));
    assert(std::strstr(line, "camera=v5"));
    assert(std::strstr(line, "guard=0xA5"));
}

} // namespace

int main() {
    TestPublish();
    TestRollbackOnSubmitFailure();
    TestZeroTicketIsFailure();
    TestBudgetFallback();
    TestBoundsFailure();
    TestSubmitCapFallsBack();
    TestStreamMarkers();
    std::cout << "UnitP2GeometryLoadBatch passed\n";
    return 0;
}

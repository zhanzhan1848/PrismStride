#pragma once

// P2.3 single dynamic-UBO pilot.
//
// Stage 3 keeps the original 3-slot camera constants path unless
// PRIMAL_P2_DYNAMIC_UBO=1 and adopt succeeds. Slices live in Uniform-capable
// mappable buffers (not TRANSFER_SRC staging), resident <= 1 MiB.
//
// Descriptor base offset stays 0. The dynamic offset is applied once at bind.
// Stride is align_up(sizeof(Stage3DrawConstants), minUniformBufferOffsetAlignment)
// (368 -> 512 when alignment is 256). A cross-page switch must bind a descriptor
// snapshot that is not recording or in flight. The 13 non-UBO bindings use a
// separate dirty-hash cache so a page switch is not counted as a binding miss.

#include "Engine/Common/CommonHeaders.h"
#include "Engine/Graphics/RHI/Core/RHITypes.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace prism::graphics::rhi {
class RHIDeviceBase;
}

namespace prism::graphics::rhi::p2_ubo {

constexpr u32 kStage3DrawConstantsBytes = 368;
constexpr u64 kDynamicUboBudgetBytes = 1ull * 1024ull * 1024ull;

// Canonical Stage 3 constant block. Field order matches
// GPUDrivenDrawPipeline::Stage3_GPUDrawCalls. 5*mat4 (320) + 4*u32 (16)
// + 4*u32 (16) + 4*f32 (16) = 368. tail_sentinel is the historical padding2[1].
struct Stage3DrawConstants {
    float view_matrix[16];
    float proj_matrix[16];
    float world_matrix[16];
    std::uint32_t view_width;
    std::uint32_t view_height;
    std::uint32_t meshlet_count;
    std::uint32_t padding0;
    float prev_view_matrix[16];
    float prev_proj_matrix[16];
    std::uint32_t has_prev_frame;
    std::uint32_t debug_mode;
    std::uint32_t padding2_0;
    std::uint32_t tail_sentinel;
    float jitter_x;
    float jitter_y;
    float prev_jitter_x;
    float prev_jitter_y;
};

static_assert(sizeof(Stage3DrawConstants) == kStage3DrawConstantsBytes,
              "Stage3 DrawConstants must stay 368 bytes");
static_assert(offsetof(Stage3DrawConstants, view_width) == 192, "std140/C++ prefix");
static_assert(offsetof(Stage3DrawConstants, prev_view_matrix) == 208, "prev view");
static_assert(offsetof(Stage3DrawConstants, has_prev_frame) == 336, "flag block");
static_assert(offsetof(Stage3DrawConstants, tail_sentinel) == 348, "tail sentinel");
static_assert(offsetof(Stage3DrawConstants, jitter_x) == 352, "jitter");
static_assert(offsetof(Stage3DrawConstants, prev_jitter_y) == 364, "tail float");

inline u32 AlignUpU32(u32 value, u32 alignment) {
    if (alignment <= 1u) return value;
    const u32 rem = value % alignment;
    return rem == 0u ? value : value + (alignment - rem);
}

struct UboPoolConfig {
    u64 budgetBytes = kDynamicUboBudgetBytes;
    u64 pageBytes = 64ull * 1024ull;
    u32 alignment = 256;
    u32 payloadBytes = kStage3DrawConstantsBytes;
    u32 snapshotCount = 4;
};

struct UboPoolStats {
    u64 residentBytes = 0;
    u64 peakResidentBytes = 0;
    u64 sliceReservations = 0;
    u64 pageAllocations = 0;
    u64 descriptorCacheHits = 0;
    u64 descriptorCacheMisses = 0;
    u64 uboPageSwitches = 0;
    u64 descriptorUpdates = 0;
    u64 dynamicOffsetBinds = 0;
};

enum class ReserveStatus : u8 {
    Ok = 0,
    RejectedBudget,
    RejectedConfig,
    RejectedInFlightSnapshot,
    RejectedRange,
};

struct ReserveDesc {
    u64 bindingHash = 0;
    u32 preferredSnapshot = 0;
    bool lockSnapshot = false;
    bool avoidInFlightPages = false;
};

struct Slice {
    u32 pageId = 0;
    u32 generation = 1;
    u32 slotIndex = 0;
    u32 dynamicOffset = 0;
    u32 descriptorBase = 0;
    u32 logicalBytes = 0;
    u32 stride = 0;
    u32 snapshotId = 0;
    bool crossPage = false;
    bool descriptorWrite = false;
    bool cacheHit = false;
    bool bindingMiss = false;
    bool valid = false;
};

inline u32 EffectiveUniformOffset(const Slice& slice) {
    return slice.descriptorBase + slice.dynamicOffset;
}

inline bool SliceRangeValid(const Slice& slice, u64 pageBytes) {
    if (!slice.valid || slice.descriptorBase != 0u) return false;
    const u64 end = static_cast<u64>(slice.descriptorBase) + slice.dynamicOffset + slice.logicalBytes;
    return end <= pageBytes && slice.dynamicOffset % (slice.stride ? slice.stride : 1u) == 0u;
}

struct RasterJitterState {
    float prevX = 0.f;
    float prevY = 0.f;
    float lastX = 0.f;
    float lastY = 0.f;
    u32 lastFrame = ~u32(0);
};

// Advances prev/last jitter only when both the constants write and the bind succeed.
bool CommitRasterJitter(RasterJitterState& state, float x, float y, u32 frame, bool writeOk, bool bindOk);

// Non-zero dynamic offsets are Vulkan-only this round. D3D12 keeps offset 0 / 3-slot.
bool DynamicUboNonZeroOffsetAllowed(RHIPlatform platform);

u32 QueryMinUniformBufferOffsetAlignment(RHIDeviceBase* device);

class P2DynamicUboPool {
public:
    explicit P2DynamicUboPool(UboPoolConfig config);

    bool ConfigOk() const { return configOk_; }
    u32 Stride() const { return stride_; }
    u32 MaxLegalOffset() const { return maxLegalOffset_; }
    u64 PageBytes() const { return pageBytes_; }
    u64 ResidentBytes() const { return residentBytes_; }
    u32 SnapshotCount() const { return snapshotCount_; }
    u32 PageCount() const { return static_cast<u32>(pages_.size()); }
    UboPoolStats Stats() const { return stats_; }

    ReserveStatus Reserve(const ReserveDesc& desc, Slice& out);
    bool Abort(const Slice& slice);
    bool Commit(const Slice& slice, u64 ticket);
    // A legacy constants write replaces the same descriptor set.
    void InvalidateSnapshot(u32 snapshotId);
    // A slot fence covers only that physical snapshot. CompleteThrough is
    // for callers with a single, ordered submission timeline.
    void CompleteSnapshot(u32 snapshotId);
    bool CompleteThrough(u64 ticket);

    bool WriteBytes(const Slice& slice, const void* data, u32 size);
    bool ReadBytes(const Slice& slice, void* dst, u32 size) const;
    bool ReadPageByte(u32 pageId, u32 offset, u8& out) const;
    bool SnapshotBusy(u32 snapshotId) const;

private:
    struct Slot {
        bool held = false;
        bool committed = false;
        u64 ticket = 0;
        u32 snapshotId = ~u32(0);
    };
    struct Page {
        u32 generation = 1;
        std::vector<Slot> slots;
        std::vector<u8> bytes;
    };
    struct Snapshot {
        u32 pageId = ~u32(0);
        u32 generation = 0;
        u64 hash = 0;
        bool bound = false;
    };

    bool FindFreeSlot(bool avoidInFlightPages, int& pageIndex, int& slotIndex) const;
    bool PageHasInFlight(const Page& page) const;
    bool AddPage();
    bool SnapshotHasHolders(u32 snapshotId) const;
    int FindCacheSnapshot(const Slice& slice, const ReserveDesc& desc) const;
    int FindWritableSnapshot(const ReserveDesc& desc) const;

    bool configOk_ = false;
    u64 budgetBytes_ = kDynamicUboBudgetBytes;
    u64 pageBytes_ = 0;
    u64 residentBytes_ = 0;
    u32 alignment_ = 256;
    u32 payloadBytes_ = kStage3DrawConstantsBytes;
    u32 stride_ = 512;
    u32 slotCount_ = 0;
    u32 maxLegalOffset_ = 0;
    u32 snapshotCount_ = 0;
    u64 completedTicket_ = 0;
    bool lastPageValid_ = false;
    u32 lastPage_ = 0;
    UboPoolStats stats_{};
    std::vector<Page> pages_;
    std::vector<Snapshot> snapshots_;
};

void LogDynamicUboStatus(const char* status, const char* reason, u32 stride, u32 offset,
                         u32 page, u32 snapshot, const UboPoolStats& stats);

} // namespace prism::graphics::rhi::p2_ubo

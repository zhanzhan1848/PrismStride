#include "P2DynamicUbo.h"

#include "Engine/Common/CoreLogStream.h"
#include "Engine/Graphics/RHI/Core/P2UploadFeatures.h"
#include "Engine/Graphics/RHI/Core/RHIDevice.h"

#include <cstring>

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "Engine/Graphics/RHI/Platforms/Vulkan/VulkanDevice.h"
#include <vulkan/vulkan.h>
#endif

namespace prism::graphics::rhi::p2_upload {

bool DynamicUboImplemented() {
    return true;
}

} // namespace prism::graphics::rhi::p2_upload

namespace prism::graphics::rhi::p2_ubo {

bool CommitRasterJitter(RasterJitterState& state, float x, float y, u32 frame, bool writeOk, bool bindOk) {
    if (!writeOk || !bindOk) return false;
    state.prevX = x;
    state.prevY = y;
    state.lastX = x;
    state.lastY = y;
    state.lastFrame = frame;
    return true;
}

bool DynamicUboNonZeroOffsetAllowed(RHIPlatform platform) {
    return platform == RHIPlatform::Vulkan;
}

u32 QueryMinUniformBufferOffsetAlignment(RHIDeviceBase* device) {
    if (!device || device->GetPlatform() != RHIPlatform::Vulkan) return 256u;
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    auto* vk = static_cast<VulkanDevice*>(device);
    if (!vk->GetNativePhysicalDevice()) return 256u;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(vk->GetNativePhysicalDevice(), &props);
    const auto align = static_cast<u32>(props.limits.minUniformBufferOffsetAlignment);
    return align == 0u ? 1u : align;
#else
    return 256u;
#endif
}

P2DynamicUboPool::P2DynamicUboPool(UboPoolConfig config) {
    if (config.alignment == 0u) config.alignment = 1u;
    if (config.payloadBytes == 0u || config.pageBytes < config.payloadBytes ||
        config.budgetBytes < config.pageBytes || config.snapshotCount == 0u) {
        configOk_ = false;
        return;
    }
    alignment_ = config.alignment;
    payloadBytes_ = config.payloadBytes;
    stride_ = AlignUpU32(payloadBytes_, alignment_);
    if (stride_ == 0u) {
        configOk_ = false;
        return;
    }
    const u32 maxIndex = static_cast<u32>((config.pageBytes - payloadBytes_) / stride_);
    slotCount_ = maxIndex + 1u;
    maxLegalOffset_ = maxIndex * stride_;
    if (static_cast<u64>(maxLegalOffset_) + payloadBytes_ > config.pageBytes) {
        configOk_ = false;
        return;
    }
    pageBytes_ = config.pageBytes;
    budgetBytes_ = config.budgetBytes;
    snapshotCount_ = config.snapshotCount;
    snapshots_.resize(snapshotCount_);
    configOk_ = true;
}

bool P2DynamicUboPool::PageHasInFlight(const Page& page) const {
    for (const Slot& slot : page.slots) {
        if (slot.held && slot.committed && slot.ticket > completedTicket_) return true;
    }
    return false;
}

bool P2DynamicUboPool::FindFreeSlot(bool avoidInFlightPages, int& pageIndex, int& slotIndex) const {
    for (u32 p = 0; p < pages_.size(); ++p) {
        if (avoidInFlightPages && PageHasInFlight(pages_[p])) continue;
        for (u32 s = 0; s < pages_[p].slots.size(); ++s) {
            if (!pages_[p].slots[s].held) {
                pageIndex = static_cast<int>(p);
                slotIndex = static_cast<int>(s);
                return true;
            }
        }
    }
    return false;
}

bool P2DynamicUboPool::AddPage() {
    if (!configOk_) return false;
    if (residentBytes_ + pageBytes_ > budgetBytes_) return false;
    Page page;
    page.generation = 1;
    page.slots.resize(slotCount_);
    page.bytes.assign(static_cast<size_t>(pageBytes_), static_cast<u8>(0xA5));
    pages_.push_back(std::move(page));
    residentBytes_ += pageBytes_;
    if (residentBytes_ > stats_.peakResidentBytes) stats_.peakResidentBytes = residentBytes_;
    stats_.residentBytes = residentBytes_;
    ++stats_.pageAllocations;
    return true;
}

bool P2DynamicUboPool::SnapshotHasHolders(u32 snapshotId) const {
    for (const Page& page : pages_) {
        for (const Slot& slot : page.slots) {
            if (slot.held && slot.snapshotId == snapshotId) return true;
        }
    }
    return false;
}

int P2DynamicUboPool::FindCacheSnapshot(const Slice& slice, const ReserveDesc& desc) const {
    const auto matches = [&](u32 index) {
        if (index >= snapshots_.size()) return false;
        const Snapshot& snap = snapshots_[index];
        return snap.bound && snap.pageId == slice.pageId && snap.generation == slice.generation &&
               snap.hash == desc.bindingHash;
    };
    if (desc.lockSnapshot) {
        return matches(desc.preferredSnapshot) ? static_cast<int>(desc.preferredSnapshot) : -1;
    }
    for (u32 i = 0; i < snapshots_.size(); ++i) {
        if (matches(i)) return static_cast<int>(i);
    }
    return -1;
}

int P2DynamicUboPool::FindWritableSnapshot(const ReserveDesc& desc) const {
    const auto writable = [&](u32 index) {
        return index < snapshots_.size() && !SnapshotHasHolders(index);
    };
    if (desc.preferredSnapshot < snapshotCount_ && writable(desc.preferredSnapshot)) {
        return static_cast<int>(desc.preferredSnapshot);
    }
    if (desc.lockSnapshot) return -1;
    for (u32 i = 0; i < snapshotCount_; ++i) {
        if (writable(i)) return static_cast<int>(i);
    }
    return -1;
}

ReserveStatus P2DynamicUboPool::Reserve(const ReserveDesc& desc, Slice& out) {
    out = {};
    if (!configOk_) return ReserveStatus::RejectedConfig;
    if (desc.lockSnapshot && desc.preferredSnapshot >= snapshotCount_) return ReserveStatus::RejectedConfig;

    int pageIndex = -1;
    int slotIndex = -1;
    if (!FindFreeSlot(desc.avoidInFlightPages, pageIndex, slotIndex)) {
        if (!AddPage() || !FindFreeSlot(desc.avoidInFlightPages, pageIndex, slotIndex)) {
            return ReserveStatus::RejectedBudget;
        }
    }

    Page& page = pages_[static_cast<u32>(pageIndex)];
    Slot& slot = page.slots[static_cast<u32>(slotIndex)];
    slot.held = true;
    slot.committed = false;
    slot.ticket = 0;
    slot.snapshotId = ~u32(0);

    Slice slice{};
    slice.pageId = static_cast<u32>(pageIndex);
    slice.generation = page.generation;
    slice.slotIndex = static_cast<u32>(slotIndex);
    slice.dynamicOffset = slice.slotIndex * stride_;
    slice.descriptorBase = 0;
    slice.logicalBytes = payloadBytes_;
    slice.stride = stride_;
    slice.crossPage = lastPageValid_ && slice.pageId != lastPage_;
    if (static_cast<u64>(slice.dynamicOffset) + slice.logicalBytes > pageBytes_ ||
        (alignment_ > 1u && (slice.dynamicOffset % alignment_) != 0u)) {
        slot.held = false;
        return ReserveStatus::RejectedRange;
    }

    const int cache = FindCacheSnapshot(slice, desc);
    if (cache >= 0) {
        slice.cacheHit = true;
        slice.descriptorWrite = false;
        slice.snapshotId = static_cast<u32>(cache);
        ++stats_.descriptorCacheHits;
    } else {
        const int writable = FindWritableSnapshot(desc);
        if (writable < 0) {
            slot.held = false;
            return ReserveStatus::RejectedInFlightSnapshot;
        }
        Snapshot& snap = snapshots_[static_cast<u32>(writable)];
        const bool pageChanged = !snap.bound || snap.pageId != slice.pageId || snap.generation != slice.generation;
        const bool bindingChanged = snap.bound && !pageChanged && snap.hash != desc.bindingHash;
        if (pageChanged) ++stats_.uboPageSwitches;
        else if (bindingChanged) {
            ++stats_.descriptorCacheMisses;
            slice.bindingMiss = true;
        }
        // Reserve owns the set, but the caller still has to map the page
        // and write the descriptor. An aborted reservation stays unbound.
        snap.bound = false;
        snap.pageId = slice.pageId;
        snap.generation = slice.generation;
        snap.hash = desc.bindingHash;
        slice.descriptorWrite = true;
        slice.snapshotId = static_cast<u32>(writable);
    }

    slot.snapshotId = slice.snapshotId;
    lastPage_ = slice.pageId;
    lastPageValid_ = true;
    ++stats_.sliceReservations;
    slice.valid = true;
    out = slice;
    return ReserveStatus::Ok;
}

bool P2DynamicUboPool::Abort(const Slice& slice) {
    if (!slice.valid || slice.pageId >= pages_.size()) return false;
    Page& page = pages_[slice.pageId];
    if (slice.slotIndex >= page.slots.size()) return false;
    Slot& slot = page.slots[slice.slotIndex];
    if (!slot.held || slot.committed || slot.snapshotId != slice.snapshotId) return false;
    slot.held = false;
    slot.snapshotId = ~u32(0);
    return true;
}

bool P2DynamicUboPool::Commit(const Slice& slice, u64 ticket) {
    if (!slice.valid || ticket == 0 || slice.pageId >= pages_.size()) return false;
    Page& page = pages_[slice.pageId];
    if (slice.slotIndex >= page.slots.size()) return false;
    Slot& slot = page.slots[slice.slotIndex];
    if (!slot.held || slot.committed || slot.snapshotId != slice.snapshotId) return false;
    slot.committed = true;
    slot.ticket = ticket;
    if (slice.descriptorWrite) {
        snapshots_[slot.snapshotId].bound = true;
        ++stats_.descriptorUpdates;
    }
    ++stats_.dynamicOffsetBinds;
    return true;
}

void P2DynamicUboPool::InvalidateSnapshot(u32 snapshotId) {
    snapshots_[snapshotId].bound = false;
}

void P2DynamicUboPool::CompleteSnapshot(u32 snapshotId) {
    for (Page& page : pages_) {
        for (Slot& slot : page.slots) {
            if (slot.committed && slot.snapshotId == snapshotId) slot = {};
        }
    }
}

bool P2DynamicUboPool::CompleteThrough(u64 ticket) {
    if (ticket < completedTicket_) return true;
    completedTicket_ = ticket;
    for (Page& page : pages_) {
        for (Slot& slot : page.slots) {
            if (slot.held && slot.committed && slot.ticket <= completedTicket_) {
                slot.held = false;
                slot.committed = false;
                slot.ticket = 0;
                slot.snapshotId = ~u32(0);
            }
        }
    }
    return true;
}

bool P2DynamicUboPool::WriteBytes(const Slice& slice, const void* data, u32 size) {
    if (!slice.valid || !data || size > slice.logicalBytes || slice.pageId >= pages_.size()) return false;
    Page& page = pages_[slice.pageId];
    const u64 end = static_cast<u64>(slice.dynamicOffset) + size;
    if (end > page.bytes.size()) return false;
    std::memcpy(page.bytes.data() + slice.dynamicOffset, data, size);
    return true;
}

bool P2DynamicUboPool::ReadBytes(const Slice& slice, void* dst, u32 size) const {
    if (!slice.valid || !dst || size > slice.logicalBytes || slice.pageId >= pages_.size()) return false;
    const Page& page = pages_[slice.pageId];
    const u64 end = static_cast<u64>(slice.dynamicOffset) + size;
    if (end > page.bytes.size()) return false;
    std::memcpy(dst, page.bytes.data() + slice.dynamicOffset, size);
    return true;
}

bool P2DynamicUboPool::ReadPageByte(u32 pageId, u32 offset, u8& out) const {
    if (pageId >= pages_.size()) return false;
    const Page& page = pages_[pageId];
    if (offset >= page.bytes.size()) return false;
    out = page.bytes[offset];
    return true;
}

bool P2DynamicUboPool::SnapshotBusy(u32 snapshotId) const {
    return SnapshotHasHolders(snapshotId);
}

void LogDynamicUboStatus(const char* status, const char* reason, u32 stride, u32 offset,
                         u32 page, u32 snapshot, const UboPoolStats& stats) {
    PRIMAL_LOG_STREAM(Info, "RHI")
        << "[P2DynamicUbo] status=" << (status ? status : "empty")
        << " reason=" << (reason ? reason : "none")
        << " stride=" << stride
        << " offset=" << offset
        << " page=" << page
        << " snapshot=" << snapshot
        << " cache_hits=" << stats.descriptorCacheHits
        << " page_switches=" << stats.uboPageSwitches
        << " descriptor_updates=" << stats.descriptorUpdates
        << " binding_misses=" << stats.descriptorCacheMisses
        << " budget=" << kDynamicUboBudgetBytes
        << std::endl;
}

} // namespace prism::graphics::rhi::p2_ubo

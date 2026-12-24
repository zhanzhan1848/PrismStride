#pragma once

#include "Engine/Common/CommonHeaders.h"
#include "Engine/Graphics/RHI/Core/FrameSlotCompletion.h"

#include <array>
#include <cstdint>

namespace prism::graphics::rhi {

enum class ResourceOwner : u32 {
    SurfaceCache = 0,
    Nanite = 1,
    RenderGraph = 2,
    Upload = 3,
    History = 4,
    Other = 5,
    Count = 6
};

enum class ResourceBindingKind : u8 {
    Primary = 0,
    View = 1,
    Import = 2,
    Alias = 3
};

enum class ResourceLedgerEventKind : u8 {
    CreateSucceeded = 0,
    CreateFailed = 1,
    Bind = 2,
    LastUseSubmit = 3,
    LogicalRelease = 4,
    RetireCompleted = 5,
    PhysicalBlockReturned = 6,
    HeapSample = 7
};

struct ResourceLedgerEvent {
    ResourceLedgerEventKind kind = ResourceLedgerEventKind::CreateSucceeded;
    ResourceOwner owner = ResourceOwner::Other;
    u64 handleId = 0;
    u32 generation = 0;
    u64 backingId = 0;
    u64 frame = 0;
    u32 frameSlot = 0;
    u64 completionTicket = 0;
    u64 bytes = 0;
};

struct OwnerLedgerStats {
    u64 liveHandles = 0;
    u64 liveBytes = 0;
    u64 retiringHandles = 0;
    u64 retiringBytes = 0;
    u64 peakLiveBytes = 0;
    u64 peakInFlightBytes = 0;
    u64 createFailureCount = 0;
};

struct GlobalLedgerStats {
    u64 liveHandles = 0;
    u64 liveLogicalBytes = 0;
    u64 retiringHandles = 0;
    u64 retiringLogicalBytes = 0;
    u64 physicalCommittedBytes = 0;
    u64 physicalFreeBytes = 0;
    u64 peakLiveLogicalBytes = 0;
    u64 peakPhysicalCommittedBytes = 0;
    u64 deduplicatedAliasCount = 0;
    u64 duplicateReleaseCount = 0;
    u64 createFailureCount = 0;
};

struct HeapSampleStats {
    double lastIntervalMs = 0.0;
    u64 lastDriverUsageBytes = 0;
    u64 lastDriverBudgetBytes = 0;
    u64 lastProcessRssBytes = 0;
    u64 observedMaxDriverUsageBytes = 0;
    u64 observedMaxProcessRssBytes = 0;
    bool budgetAvailable = false;
    u64 missingBudgetSampleCount = 0;
};

/// P0 RHI resource ledger tracking ownership, backing deduplication, deferred retirement,
/// per-event high watermarks, and heap polling samples. Reuses primal::utl::vector.
class RHIResourceLedger {
public:
    // Full traces are for captures and tests. A production pipeline keeps only
    // current handles and counters so a frame-by-frame bind cannot grow memory.
    explicit RHIResourceLedger(bool captureEvents = true) : captureEvents_(captureEvents) {}

    // Optional synchronous observer. The native capture can identify a VMA
    // allocation while its RHI object is live, without storing a frame history.
    using EventSink = void (*)(void*, const ResourceLedgerEvent&);
    void SetEventSink(void* context, EventSink sink) { sinkContext_ = context; sink_ = sink; }

    /// logicalKey != 0: same logical resource rebuild bumps generation so old/new gens are distinct.
    u64 OnCreateSucceeded(ResourceOwner owner,
                          u64 backingId,
                          u64 logicalBytes,
                          u64 physicalBytes,
                          ResourceBindingKind kind,
                          u64 frame,
                          u64 completionTicket,
                          u64 logicalKey = 0) {
        const u64 handleId = ++nextHandleId_;
        u32 generation = 1;
        if (logicalKey != 0) {
            bool found = false;
            for (u64 i = 0; i < logicalKeys_.size(); ++i) {
                if (logicalKeys_[i].key == logicalKey) {
                    generation = ++logicalKeys_[i].nextGeneration;
                    found = true;
                    break;
                }
            }
            if (!found) {
                LogicalKeyEntry lk{};
                lk.key = logicalKey;
                lk.nextGeneration = 1;
                logicalKeys_.push_back(lk);
                generation = 1;
            }
        }

        HandleEntry entry{};
        entry.handleId = handleId;
        entry.generation = generation;
        entry.logicalKey = logicalKey;
        entry.owner = owner;
        entry.backingId = backingId;
        entry.logicalBytes = logicalBytes;
        entry.kind = kind;
        entry.state = HandleState::Live;
        handles_.push_back(entry);

        bool backingFound = false;
        for (u64 i = 0; i < backings_.size(); ++i) {
            if (backings_[i].backingId == backingId && backings_[i].committed) {
                backings_[i].refCount++;
                backingFound = true;
                break;
            }
        }
        if (!backingFound) {
            BackingEntry b{};
            b.backingId = backingId;
            b.physicalBytes = physicalBytes;
            b.refCount = 1;
            b.committed = true;
            backings_.push_back(b);
            global_.physicalCommittedBytes += physicalBytes;
            if (global_.physicalCommittedBytes > global_.peakPhysicalCommittedBytes) {
                global_.peakPhysicalCommittedBytes = global_.physicalCommittedBytes;
            }
        } else if (kind != ResourceBindingKind::Primary) {
            global_.deduplicatedAliasCount++;
        }

        global_.liveHandles++;
        global_.liveLogicalBytes += logicalBytes;
        if (global_.liveLogicalBytes > global_.peakLiveLogicalBytes) {
            global_.peakLiveLogicalBytes = global_.liveLogicalBytes;
        }

        auto& os = ownerStats_[static_cast<u32>(owner)];
        os.liveHandles++;
        os.liveBytes += logicalBytes;
        if (os.liveBytes > os.peakLiveBytes) {
            os.peakLiveBytes = os.liveBytes;
        }
        const u64 inFlight = os.liveBytes + os.retiringBytes;
        if (inFlight > os.peakInFlightBytes) {
            os.peakInFlightBytes = inFlight;
        }

        RecordEvent({ResourceLedgerEventKind::CreateSucceeded, owner, handleId, generation,
                     backingId, frame, 0, completionTicket, logicalBytes});
        return handleId;
    }

    void OnCreateFailed(ResourceOwner owner, u64 requestedBytes, u64 frame) {
        global_.createFailureCount++;
        ownerStats_[static_cast<u32>(owner)].createFailureCount++;
        RecordEvent({ResourceLedgerEventKind::CreateFailed, owner, 0, 0, 0, frame, 0, 0, requestedBytes});
    }

    void OnBind(u64 handleId, u64 frame) {
        if (auto* h = FindHandle(handleId); h && h->state == HandleState::Live) {
            RecordEvent({ResourceLedgerEventKind::Bind, h->owner, h->handleId, h->generation,
                         h->backingId, frame, 0, 0, h->logicalBytes});
        }
    }

    void OnLastUseSubmit(u64 handleId, u64 frame, u32 frameSlot, u64 completionTicket) {
        if (auto* h = FindHandle(handleId); h && h->state == HandleState::Live &&
            completionTicket >= h->lastUseTicket) {
            h->lastUseTicket = completionTicket;
            RecordEvent({ResourceLedgerEventKind::LastUseSubmit, h->owner, h->handleId, h->generation,
                         h->backingId, frame, frameSlot, completionTicket, h->logicalBytes});
        }
    }

    bool OnLogicalRelease(u64 handleId, u64 frame, u32 frameSlot, u64 retireTicket) {
        auto* h = FindHandle(handleId);
        if (!h || h->state != HandleState::Live) {
            global_.duplicateReleaseCount++;
            return false;
        }
        h->state = HandleState::Retiring;
        h->retireTicket = retireTicket < h->lastUseTicket ? h->lastUseTicket : retireTicket;

        global_.liveHandles--;
        global_.liveLogicalBytes -= h->logicalBytes;
        global_.retiringHandles++;
        global_.retiringLogicalBytes += h->logicalBytes;

        auto& os = ownerStats_[static_cast<u32>(h->owner)];
        os.liveHandles--;
        os.liveBytes -= h->logicalBytes;
        os.retiringHandles++;
        os.retiringBytes += h->logicalBytes;

        RecordEvent({ResourceLedgerEventKind::LogicalRelease, h->owner, h->handleId, h->generation,
                     h->backingId, frame, frameSlot, h->retireTicket, h->logicalBytes});
        return true;
    }

    /// Only the owner can attest completion for an individual resource.
    /// Tickets from unrelated queues or owners are not comparable.
    bool OnHandleRetireCompleted(u64 handleId, u64 completedTicket, u64 frame) {
        auto* h = FindHandle(handleId);
        if (!h || h->state != HandleState::Retiring || h->retireTicket > completedTicket) return false;
        Retire(*h, completedTicket, frame);
        return true;
    }

    /// For callers sharing one completion timeline (including the P0 model).
    void OnRetireCompleted(u64 completedTicket, u64 frame) {
        for (u64 i = handles_.size(); i > 0; --i) {
            auto& h = handles_[i - 1];
            if (h.state == HandleState::Retiring && h.retireTicket <= completedTicket)
                Retire(h, completedTicket, frame);
        }
    }

    void OnPhysicalBlockReturned(u64 backingId, u64 returnedBytes, u64 frame) {
        for (u64 b = 0; b < backings_.size(); ++b) {
            if (backings_[b].backingId == backingId && backings_[b].committed && backings_[b].refCount == 0) {
                if (!returnedBytes || backings_[b].physicalBytes != returnedBytes) return;
                backings_[b].committed = false;
                if (global_.physicalCommittedBytes >= returnedBytes) {
                    global_.physicalCommittedBytes -= returnedBytes;
                } else {
                    global_.physicalCommittedBytes = 0;
                }
                global_.physicalFreeBytes += returnedBytes;
                RecordEvent({ResourceLedgerEventKind::PhysicalBlockReturned, ResourceOwner::Other,
                             0, 0, backingId, frame, 0, 0, returnedBytes});
                backings_.erase_unordered(b);
                break;
            }
        }
    }

    void OnHeapSample(double intervalMs,
                      u64 driverUsageBytes,
                      u64 driverBudgetBytes,
                      bool budgetAvailable,
                      u64 processRssBytes,
                      u64 frame) {
        heap_.lastIntervalMs = intervalMs;
        heap_.lastDriverUsageBytes = driverUsageBytes;
        heap_.lastDriverBudgetBytes = driverBudgetBytes;
        heap_.lastProcessRssBytes = processRssBytes;
        heap_.budgetAvailable = budgetAvailable;
        if (!budgetAvailable) {
            heap_.missingBudgetSampleCount++;
        }
        if (driverUsageBytes > heap_.observedMaxDriverUsageBytes) {
            heap_.observedMaxDriverUsageBytes = driverUsageBytes;
        }
        if (processRssBytes > heap_.observedMaxProcessRssBytes) {
            heap_.observedMaxProcessRssBytes = processRssBytes;
        }
        RecordEvent({ResourceLedgerEventKind::HeapSample, ResourceOwner::Other,
                     0, 0, 0, frame, 0, 0, driverUsageBytes});
    }

    const GlobalLedgerStats& GetGlobalStats() const { return global_; }
    const OwnerLedgerStats& GetOwnerStats(ResourceOwner owner) const {
        return ownerStats_[static_cast<u32>(owner)];
    }
    const HeapSampleStats& GetHeapStats() const { return heap_; }
    const primal::utl::vector<ResourceLedgerEvent>& GetEvents() const { return events_; }

    u32 GetHandleGeneration(u64 handleId) const {
        for (u64 i = 0; i < handles_.size(); ++i) {
            if (handles_[i].handleId == handleId) return handles_[i].generation;
        }
        return 0;
    }

    u64 GetHandleLogicalKey(u64 handleId) const {
        for (u64 i = 0; i < handles_.size(); ++i) {
            if (handles_[i].handleId == handleId) return handles_[i].logicalKey;
        }
        return 0;
    }

    u64 GetHandleBackingId(u64 handleId) const {
        for (u64 i = 0; i < handles_.size(); ++i) {
            if (handles_[i].handleId == handleId) return handles_[i].backingId;
        }
        return 0;
    }

    u64 GetBackingPhysicalBytes(u64 backingId) const {
        for (u64 i = 0; i < backings_.size(); ++i) {
            if (backings_[i].backingId == backingId) return backings_[i].physicalBytes;
        }
        return 0;
    }

    u32 GetBackingRefCount(u64 backingId) const {
        for (u64 i = 0; i < backings_.size(); ++i) {
            if (backings_[i].backingId == backingId) return backings_[i].refCount;
        }
        return 0;
    }

private:
    enum class HandleState : u8 { Live = 0, Retiring = 1, Retired = 2 };

    struct HandleEntry {
        u64 handleId = 0;
        u32 generation = 0;
        u64 logicalKey = 0;
        ResourceOwner owner = ResourceOwner::Other;
        u64 backingId = 0;
        u64 logicalBytes = 0;
        ResourceBindingKind kind = ResourceBindingKind::Primary;
        HandleState state = HandleState::Live;
        u64 lastUseTicket = 0;
        u64 retireTicket = 0;
    };

    struct BackingEntry {
        u64 backingId = 0;
        u64 physicalBytes = 0;
        u32 refCount = 0;
        bool committed = false;
    };

    struct LogicalKeyEntry {
        u64 key = 0;
        u32 nextGeneration = 0;
    };

    HandleEntry* FindHandle(u64 handleId) {
        for (u64 i = 0; i < handles_.size(); ++i) {
            if (handles_[i].handleId == handleId) return &handles_[i];
        }
        return nullptr;
    }

    void Retire(HandleEntry& h, u64 completedTicket, u64 frame) {
        h.state = HandleState::Retired;
        --global_.retiringHandles;
        global_.retiringLogicalBytes -= h.logicalBytes;
        auto& os = ownerStats_[static_cast<u32>(h.owner)];
        --os.retiringHandles;
        os.retiringBytes -= h.logicalBytes;
        for (u64 b = 0; b < backings_.size(); ++b) {
            auto& backing = backings_[b];
            if (backing.backingId != h.backingId || !backing.refCount) continue;
            // A logical-only allocation carries no claim about physical release.
            if (--backing.refCount == 0 && !backing.physicalBytes)
                backings_.erase_unordered(b);
            break;
        }
        RecordEvent({ResourceLedgerEventKind::RetireCompleted, h.owner, h.handleId, h.generation,
                     h.backingId, frame, 0, completedTicket, h.logicalBytes});
        if (!captureEvents_) handles_.erase_unordered(&h);
    }

    EventSink sink_{};
    void* sinkContext_{};
    bool captureEvents_;
    void RecordEvent(const ResourceLedgerEvent& ev) {
        if (sink_) sink_(sinkContext_, ev);
        if (captureEvents_) events_.push_back(ev);
    }

    u64 nextHandleId_ = 0;
    GlobalLedgerStats global_{};
    std::array<OwnerLedgerStats, static_cast<size_t>(ResourceOwner::Count)> ownerStats_{};
    HeapSampleStats heap_{};
    primal::utl::vector<HandleEntry> handles_;
    primal::utl::vector<BackingEntry> backings_;
    primal::utl::vector<LogicalKeyEntry> logicalKeys_;
    primal::utl::vector<ResourceLedgerEvent> events_;
};

} // namespace prism::graphics::rhi

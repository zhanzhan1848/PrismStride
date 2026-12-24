#pragma once

#include "Engine/Common/CommonHeaders.h"
#include "Engine/Graphics/RHI/Core/RHIResourceLedger.h"
#include "Engine/Graphics/RHI/Core/FrameSlotCompletion.h"

#include <array>
#include <cstdint>

namespace prism::graphics::rhi {

struct P1LifecycleConfig {
    bool onDemandSurfaceCache = false;
    bool onDemandNanite = false;
};

/// Receipt records the requested candidate switches vs what actually took effect.
struct P1CandidateSwitchReceipt {
    bool requestedOnDemandSurfaceCache = false;
    bool requestedOnDemandNanite = false;
    bool effectiveOnDemandSurfaceCache = false;
    bool effectiveOnDemandNanite = false;
};

struct P1SurfaceCacheConsumers {
    bool needsLightingNoDirect = false;
    bool needsIndirectOut = false;
};

struct P1OwnerObservation {
    u64 liveHandles = 0;
    u64 liveBytes = 0;
    u64 retiringHandles = 0;
    u64 retiringBytes = 0;
    u64 physicalCommittedBytes = 0;
    u64 requestCount = 0;
    u64 logicalAllocCount = 0;
};

/// Stable logical keys so same-named SC atlases bump generation across rebuilds.
inline constexpr u64 kP1LogicalKeySCNoDirect0 = 0x53434E443000ull; // "SCND0"
inline constexpr u64 kP1LogicalKeySCNoDirect1 = 0x53434E443001ull;
inline constexpr u64 kP1LogicalKeySCNoDirect2 = 0x53434E443002ull;
inline constexpr u64 kP1LogicalKeySCIndirect0 = 0x5343494F0000ull; // "SCIO0"
inline constexpr u64 kP1LogicalKeySCIndirect1 = 0x5343494F0001ull;
inline constexpr u64 kP1LogicalKeySCIndirect2 = 0x5343494F0002ull;
inline constexpr u64 kP1LogicalKeyNanitePool = 0x4E504F4F4C00ull; // "NPOOL"

inline P1CandidateSwitchReceipt MakeP1SwitchReceipt(const P1LifecycleConfig& requested,
                                                    const P1LifecycleConfig& effective) {
    P1CandidateSwitchReceipt r{};
    r.requestedOnDemandSurfaceCache = requested.onDemandSurfaceCache;
    r.requestedOnDemandNanite = requested.onDemandNanite;
    r.effectiveOnDemandSurfaceCache = effective.onDemandSurfaceCache;
    r.effectiveOnDemandNanite = effective.onDemandNanite;
    return r;
}

/// P1 SurfaceCache on-demand & legacy lifecycle controller wired to RHIResourceLedger.
/// Manages the 6 optional 2048x2048 RGBA16F atlases (3x lighting_nodirect + 3x indirect_out = 192 MiB)
/// with atomic rollback on partial creation failure and fence-protected retirement.
class P1SurfaceCacheLifecycle {
public:
    static constexpr u64 kAtlasBytes = 2048ull * 2048ull * 8ull; // 32 MiB

    explicit P1SurfaceCacheLifecycle(RHIResourceLedger* ledger) : ledger_(ledger) {}

    bool Initialize(const P1LifecycleConfig& cfg, u64 frame, u64 ticket) {
        cfg_ = cfg;
        if (!cfg_.onDemandSurfaceCache) {
            P1SurfaceCacheConsumers all{true, true};
            return SyncConsumers(all, frame, 0, ticket);
        }
        return true;
    }

    bool Reconfigure(const P1LifecycleConfig& cfg, u64 frame, u64 ticket) {
        cfg_ = cfg;
        if (!cfg_.onDemandSurfaceCache) {
            P1SurfaceCacheConsumers all{true, true};
            return SyncConsumers(all, frame, 0, ticket);
        }
        return true;
    }

    void SetInjectCreateFailureAt(int index) { injectFailIndex_ = index; }

    bool IsPublishedReady() const {
        const bool ndOk = !activeConsumers_.needsLightingNoDirect || hasNoDirect_;
        const bool ioOk = !activeConsumers_.needsIndirectOut || hasIndirectOut_;
        return ndOk && ioOk;
    }

    bool SyncConsumers(const P1SurfaceCacheConsumers& desired, u64 frame, u32 frameSlot, u64 ticket) {
        if (!cfg_.onDemandSurfaceCache) {
            P1SurfaceCacheConsumers all{true, true};
            return ApplyTargetState(all, frame, frameSlot, ticket);
        }
        return ApplyTargetState(desired, frame, frameSlot, ticket);
    }

    void RecordLastUseSubmit(u64 frame, u32 frameSlot, u64 ticket) {
        if (!ledger_) return;
        for (u64 h : noDirectHandles_) {
            if (h != 0) ledger_->OnLastUseSubmit(h, frame, frameSlot, ticket);
        }
        for (u64 h : indirectOutHandles_) {
            if (h != 0) ledger_->OnLastUseSubmit(h, frame, frameSlot, ticket);
        }
    }

    void Shutdown(u64 frame, u32 frameSlot, u64 retireTicket) {
        ReleaseGroup(noDirectHandles_, hasNoDirect_, frame, frameSlot, retireTicket);
        ReleaseGroup(indirectOutHandles_, hasIndirectOut_, frame, frameSlot, retireTicket);
        activeConsumers_ = {};
    }

    void OnFenceCompleted(u64 completedTicket, u64 frame) {
        if (!ledger_) return;
        ledger_->OnRetireCompleted(completedTicket, frame);
        ReclaimReleasedBackings(frame);
    }

    u32 GetNoDirectGeneration(u32 slot) const {
        if (!ledger_ || slot >= 3 || noDirectHandles_[slot] == 0) return 0;
        return ledger_->GetHandleGeneration(noDirectHandles_[slot]);
    }

    u32 GetIndirectOutGeneration(u32 slot) const {
        if (!ledger_ || slot >= 3 || indirectOutHandles_[slot] == 0) return 0;
        return ledger_->GetHandleGeneration(indirectOutHandles_[slot]);
    }

    const std::array<u64, 3>& NoDirectHandles() const { return noDirectHandles_; }
    const std::array<u64, 3>& IndirectOutHandles() const { return indirectOutHandles_; }

private:
    bool ApplyTargetState(const P1SurfaceCacheConsumers& target, u64 frame, u32 frameSlot, u64 ticket) {
        if (!target.needsLightingNoDirect && hasNoDirect_) {
            ReleaseGroup(noDirectHandles_, hasNoDirect_, frame, frameSlot, ticket);
        }
        if (!target.needsIndirectOut && hasIndirectOut_) {
            ReleaseGroup(indirectOutHandles_, hasIndirectOut_, frame, frameSlot, ticket);
        }

        int createOrdinal = 0;
        std::array<u64, 3> pendingNoDirect{};
        std::array<u64, 3> pendingIndirect{};
        bool createdND = false;
        bool createdIO = false;

        static constexpr u64 kNoDirectKeys[3] = {
            kP1LogicalKeySCNoDirect0, kP1LogicalKeySCNoDirect1, kP1LogicalKeySCNoDirect2};
        static constexpr u64 kIndirectKeys[3] = {
            kP1LogicalKeySCIndirect0, kP1LogicalKeySCIndirect1, kP1LogicalKeySCIndirect2};

        auto rollback = [&]() {
            if (ledger_) {
                for (u64 h : pendingNoDirect) {
                    if (h != 0) {
                        const u64 backing = ledger_->GetHandleBackingId(h);
                        const u64 bytes = ledger_->GetBackingPhysicalBytes(backing);
                        ledger_->OnLogicalRelease(h, frame, frameSlot, ticket);
                        ledger_->OnRetireCompleted(ticket, frame);
                        if (backing != 0) ledger_->OnPhysicalBlockReturned(backing, bytes, frame);
                    }
                }
                for (u64 h : pendingIndirect) {
                    if (h != 0) {
                        const u64 backing = ledger_->GetHandleBackingId(h);
                        const u64 bytes = ledger_->GetBackingPhysicalBytes(backing);
                        ledger_->OnLogicalRelease(h, frame, frameSlot, ticket);
                        ledger_->OnRetireCompleted(ticket, frame);
                        if (backing != 0) ledger_->OnPhysicalBlockReturned(backing, bytes, frame);
                    }
                }
            }
        };

        if (target.needsLightingNoDirect && !hasNoDirect_) {
            for (u32 i = 0; i < 3; ++i) {
                if (injectFailIndex_ == createOrdinal++) {
                    if (ledger_) ledger_->OnCreateFailed(ResourceOwner::SurfaceCache, kAtlasBytes, frame);
                    rollback();
                    activeConsumers_ = target;
                    return false;
                }
                if (ledger_) {
                    const u64 backingId = ++nextBackingId_;
                    pendingNoDirect[i] = ledger_->OnCreateSucceeded(
                        ResourceOwner::SurfaceCache, backingId, kAtlasBytes, kAtlasBytes,
                        ResourceBindingKind::Primary, frame, ticket, kNoDirectKeys[i]);
                }
            }
            createdND = true;
        }

        if (target.needsIndirectOut && !hasIndirectOut_) {
            for (u32 i = 0; i < 3; ++i) {
                if (injectFailIndex_ == createOrdinal++) {
                    if (ledger_) ledger_->OnCreateFailed(ResourceOwner::SurfaceCache, kAtlasBytes, frame);
                    rollback();
                    activeConsumers_ = target;
                    return false;
                }
                if (ledger_) {
                    const u64 backingId = ++nextBackingId_;
                    pendingIndirect[i] = ledger_->OnCreateSucceeded(
                        ResourceOwner::SurfaceCache, backingId, kAtlasBytes, kAtlasBytes,
                        ResourceBindingKind::Primary, frame, ticket, kIndirectKeys[i]);
                }
            }
            createdIO = true;
        }

        if (createdND) {
            noDirectHandles_ = pendingNoDirect;
            hasNoDirect_ = true;
        }
        if (createdIO) {
            indirectOutHandles_ = pendingIndirect;
            hasIndirectOut_ = true;
        }
        activeConsumers_ = target;
        return true;
    }

    void ReleaseGroup(std::array<u64, 3>& group, bool& flag, u64 frame, u32 frameSlot, u64 retireTicket) {
        if (!flag) return;
        if (ledger_) {
            for (u64& h : group) {
                if (h != 0) {
                    pendingReclaimBackings_.push_back(ledger_->GetHandleBackingId(h));
                    ledger_->OnLogicalRelease(h, frame, frameSlot, retireTicket);
                    h = 0;
                }
            }
        }
        flag = false;
    }

    void ReclaimReleasedBackings(u64 frame) {
        if (!ledger_) return;
        for (u64 i = 0; i < pendingReclaimBackings_.size();) {
            const u64 backing = pendingReclaimBackings_[i];
            if (backing != 0 && ledger_->GetBackingRefCount(backing) == 0) {
                const u64 bytes = ledger_->GetBackingPhysicalBytes(backing);
                if (bytes != 0) {
                    ledger_->OnPhysicalBlockReturned(backing, bytes, frame);
                }
                pendingReclaimBackings_.erase_unordered(i);
            } else {
                ++i;
            }
        }
    }

    RHIResourceLedger* ledger_ = nullptr;
    P1LifecycleConfig cfg_{};
    P1SurfaceCacheConsumers activeConsumers_{};
    std::array<u64, 3> noDirectHandles_{};
    std::array<u64, 3> indirectOutHandles_{};
    bool hasNoDirect_ = false;
    bool hasIndirectOut_ = false;
    int injectFailIndex_ = -1;
    u64 nextBackingId_ = 1000;
    primal::utl::vector<u64> pendingReclaimBackings_;
};

struct NanitePagePayloadRecord {
    u32 pageId = 0;
    u32 generation = 0;
    u64 payloadChecksum = 0;
    u64 uploadTicket = 0;
};

struct NaniteRetiringPool {
    u64 handle = 0;
    u64 backingId = 0;
    u64 bytes = 0;
    u64 retireTicket = 0;
    u32 generation = 0;
};

/// P1 Nanite page-pool on-demand & legacy lifecycle controller wired to RHIResourceLedger.
class P1NaniteLifecycle {
public:
    explicit P1NaniteLifecycle(RHIResourceLedger* ledger) : ledger_(ledger) {}

    bool Initialize(const P1LifecycleConfig& cfg, u64 poolBytes, u64 frame, u64 ticket) {
        cfg_ = cfg;
        poolBytes_ = poolBytes;
        if (!cfg_.onDemandNanite) {
            return EnsurePoolAllocated(frame, ticket);
        }
        return true;
    }

    bool Reconfigure(const P1LifecycleConfig& cfg, u64 poolBytes, u64 frame, u64 ticket) {
        cfg_ = cfg;
        poolBytes_ = poolBytes;
        if (!cfg_.onDemandNanite) {
            return EnsurePoolAllocated(frame, ticket);
        }
        return true;
    }

    bool RequestAndUploadPage(u32 pageId, u64 payloadChecksum, u64 frame, u64 uploadTicket) {
        ++requestCount_;
        if (!EnsurePoolAllocated(frame, uploadTicket)) return false;
        ++logicalAllocAttempts_;

        for (u64 i = 0; i < residentPages_.size(); ++i) {
            if (residentPages_[i].pageId == pageId && residentPages_[i].generation == poolGeneration_) {
                return true; // Duplicate request: no duplicate allocation
            }
        }
        NanitePagePayloadRecord rec{};
        rec.pageId = pageId;
        rec.generation = poolGeneration_;
        rec.payloadChecksum = payloadChecksum;
        rec.uploadTicket = uploadTicket;
        residentPages_.push_back(rec);
        return true;
    }

    bool VerifyDrawRead(u32 pageId, u64 expectedChecksum, u64 completedTicket) const {
        if (poolHandle_ == 0) return false;
        for (u64 i = 0; i < residentPages_.size(); ++i) {
            const auto& rec = residentPages_[i];
            if (rec.pageId == pageId && rec.generation == poolGeneration_) {
                // Payload must match — residency flag alone is not enough.
                return rec.payloadChecksum == expectedChecksum && rec.uploadTicket <= completedTicket;
            }
        }
        return false;
    }

    void RecordLastUseSubmit(u64 frame, u32 frameSlot, u64 ticket) {
        if (ledger_ && poolHandle_ != 0) {
            ledger_->OnLastUseSubmit(poolHandle_, frame, frameSlot, ticket);
        }
    }

    void BeginSceneUnload(u64 frame, u32 frameSlot, u64 retireTicket) {
        residentPages_.clear();
        if (ledger_ && poolHandle_ != 0) {
            NaniteRetiringPool retiring{};
            retiring.handle = poolHandle_;
            retiring.backingId = ledger_->GetHandleBackingId(poolHandle_);
            retiring.bytes = poolBytes_;
            retiring.retireTicket = retireTicket;
            retiring.generation = poolGeneration_;
            ledger_->OnLogicalRelease(poolHandle_, frame, frameSlot, retireTicket);
            retiringPools_.push_back(retiring);
            poolHandle_ = 0;
        }
    }

    void Shutdown(u64 frame, u32 frameSlot, u64 retireTicket) {
        BeginSceneUnload(frame, frameSlot, retireTicket);
    }

    void OnFenceCompleted(u64 completedTicket, u64 frame) {
        if (!ledger_) return;
        ledger_->OnRetireCompleted(completedTicket, frame);
        for (u64 i = 0; i < retiringPools_.size();) {
            auto& r = retiringPools_[i];
            if (r.retireTicket <= completedTicket) {
                if (r.backingId != 0 && ledger_->GetBackingRefCount(r.backingId) == 0) {
                    ledger_->OnPhysicalBlockReturned(r.backingId, r.bytes, frame);
                }
                retiringPools_.erase_unordered(i);
            } else {
                ++i;
            }
        }
    }

    u32 PoolGeneration() const { return poolGeneration_; }
    u64 PoolHandle() const { return poolHandle_; }
    u64 RequestCount() const { return requestCount_; }
    u64 LogicalAllocAttempts() const { return logicalAllocAttempts_; }
    u64 RetiringPoolCount() const { return retiringPools_.size(); }
    const primal::utl::vector<NaniteRetiringPool>& RetiringPools() const { return retiringPools_; }

private:
    bool EnsurePoolAllocated(u64 frame, u64 ticket) {
        if (poolHandle_ != 0) return true;
        if (!ledger_) return false;
        const u64 backingId = ++nextBackingId_;
        poolHandle_ = ledger_->OnCreateSucceeded(
            ResourceOwner::Nanite, backingId, poolBytes_, poolBytes_,
            ResourceBindingKind::Primary, frame, ticket, kP1LogicalKeyNanitePool);
        ++poolGeneration_;
        return poolHandle_ != 0;
    }

    RHIResourceLedger* ledger_ = nullptr;
    P1LifecycleConfig cfg_{};
    u64 poolBytes_ = 0;
    u64 poolHandle_ = 0;
    u32 poolGeneration_ = 0;
    u64 nextBackingId_ = 2000;
    u64 requestCount_ = 0;
    u64 logicalAllocAttempts_ = 0;
    primal::utl::vector<NanitePagePayloadRecord> residentPages_;
    primal::utl::vector<NaniteRetiringPool> retiringPools_;
};

inline P1OwnerObservation ObserveOwner(const RHIResourceLedger& ledger, ResourceOwner owner) {
    P1OwnerObservation o{};
    const auto& s = ledger.GetOwnerStats(owner);
    o.liveHandles = s.liveHandles;
    o.liveBytes = s.liveBytes;
    o.retiringHandles = s.retiringHandles;
    o.retiringBytes = s.retiringBytes;
    o.physicalCommittedBytes = ledger.GetGlobalStats().physicalCommittedBytes;
    return o;
}

} // namespace prism::graphics::rhi

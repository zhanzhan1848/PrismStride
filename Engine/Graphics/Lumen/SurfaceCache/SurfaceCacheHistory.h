#pragma once

#include "Graphics/RHI/Core/RHITypes.h"

namespace prism::graphics::lumen {

// Submission is enough to order the next consumer on the same graphics
// queue. This says nothing about completion, freeing or reusing resources.
// Each bit describes one of the three DDGI slots, within one generation.
class SurfaceCacheHistory {
public:
    void Begin(u32 frame, u32 writeSlot, u32 allocationEpoch) {
        if (pending_ || (lighting_ && (frame != nextFrame_ || epoch_ != allocationEpoch))) Reset();
        epoch_ = allocationEpoch;
        pending_ = 1u << writeSlot;
        nextFrame_ = frame + 1u;
    }
    bool Recording() const { return pending_ != 0; }
    void RecordClear() { clearRecorded_ = true; }
    void RecordLighting() { lightWritten_ = true; }
    void RecordIndirect(bool tiles) {
        indirectWritten_ = true;
        tilesWritten_ = tiles;
    }
    void Submitted() {
        if (!pending_) return;
        // A skipped producer breaks continuity, even if its ring slot
        // still contains a sample from the previous trip around the ring.
        // A historic clear is no longer evidence once a slot is overwritten.
        if (clearRecorded_) pristine_ = 0x7u;
        if (indirectWritten_) pristine_ &= ~pending_;
        clearRecorded_ = false;
        lighting_ = lightWritten_ ? lighting_ | pending_ : 0;
        indirect_ = lighting_ && indirectWritten_ ? indirect_ | pending_ : 0;
        tiles_ = indirect_ && tilesWritten_ ? tiles_ | pending_ : 0;
        pending_ = 0;
        lightWritten_ = indirectWritten_ = tilesWritten_ = false;
    }
    void Cancel() { if (pending_) Reset(); }
    void Reset() { *this = {}; }
    void InvalidateIndirect() {
        indirect_ = tiles_ = 0;
        indirectWritten_ = tilesWritten_ = false;
    }
    bool Lighting(u32 slot) const { return (lighting_ & (1u << slot)) != 0; }
    bool Indirect(u32 slot) const { return (indirect_ & (1u << slot)) != 0; }
    bool CanInspectIndirect(u32 slot) const {
        return ((indirect_ | pristine_) & (1u << slot)) != 0;
    }
    bool Tiles(u32 slot) const { return (tiles_ & (1u << slot)) != 0; }
    bool TileAux() const { return tiles_ != 0; }

private:
    u32 lighting_{}, indirect_{}, tiles_{}, pristine_{}, pending_{}, nextFrame_{}, epoch_{};
    bool lightWritten_{}, indirectWritten_{}, tilesWritten_{}, clearRecorded_{};
};

// D3D12 DEFAULT buffers receive their first contents through copies
// recorded on the consuming list. Keep only the newly allocated handles.
// On a discarded list, drop those still owned here so retry will reseed.
struct SurfaceCacheBufferSeeds {
    static constexpr auto invalid = rhi::handles::INVALID_RESOURCE;
    rhi::ResourceHandle hits{invalid}, triangles{invalid}, validity{invalid};

    void Submitted() { *this = {}; }

    template<class Device>
    void Discard(Device& device, rhi::ResourceHandle& hitBuffer, rhi::ResourceHandle& triangleBuffer,
                 rhi::ResourceHandle& validityBuffer) {
        const auto release = [&](rhi::ResourceHandle recorded, rhi::ResourceHandle& current) {
            if (recorded == invalid || recorded != current) return;
            device.DestroyBuffer(current);
            current = invalid;
        };
        release(hits, hitBuffer);
        release(triangles, triangleBuffer);
        release(validity, validityBuffer);
        *this = {};
    }
};

} // namespace prism::graphics::lumen

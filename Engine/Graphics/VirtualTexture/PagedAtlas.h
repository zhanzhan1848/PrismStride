#pragma once

#include "../RHI/Core/RHIDevice.h"
#include <array>
#include <functional>
#include <vector>

namespace primal::graphics::vt {

// Optional single-layer SVT consumer. Virtual IDs are dense, mip-major,
// including the final pinned root. Four ordinary 2D bindings, no bindless
// or sparse residency requirement. The legacy VT system is independent.
class PagedAtlas {
public:
    static constexpr u32 block_count = 4, tiles_per_side = 4;
    static constexpr u32 slots_per_block = tiles_per_side * tiles_per_side;
    using Bindings = std::array<rhi::ResourceHandle, block_count>;
    // Provider returns a tightly packed RGBA8 tile including both borders.
    using Source = std::function<const u32*(u32 page)>;
    struct Counts {
        u32 hits{}, uploads{}, evictions{}, migrations{}, reloads{}, allocated{}, returned{};
    };

    PagedAtlas(rhi::RHIDeviceBase& device, u32 pages, u32 tileExtent, Source source);
    ~PagedAtlas();
    PagedAtlas(const PagedAtlas&) = delete;
    PagedAtlas& operator=(const PagedAtlas&) = delete;

    // Use between frames on the graphics queue. keepFrames=0 keeps all
    // physical blocks at their fixed capacity. Bootstrap the root separately.
    // Select tiled backing only after the device, queue and format checks.
    bool initialize(u32 keepFrames, bool tiled = false);
    // The optional pressure cap withdraws whole trailing blocks. Existing
    // snapshots keep their last-read tickets until collect confirms release.
    bool update(const std::vector<u32>& demand, u32 uploadLimit, u32 blockLimit = block_count);
    void unmap(u32 page);
    // Copy table and bindings into an immutable per-submit snapshot.
    // Register successful reads in queue order. Completion is a fence-proven
    // contiguous prefix, never a frame number inferred from buffering depth.
    const std::vector<u32>& table() const { return table_; } // pairs: slot+1 (zero = absent), generation
    Bindings bindings() const;
    void submitted(u64 ticket);
    u32 collect(u64 completed);
    const Counts& counts() const { return counts_; }
    u32 blockMask() const;
    u64 lastReadBeyond(u32 limit) const;
    u32 resident() const;

private:
    struct Block {
        rhi::ResourceHandle texture = rhi::handles::INVALID_RESOURCE;
        u64 lastRead = 0;
        u32 used = 0;
    };
    struct Page { u64 touched = 0; u32 publishes = 0; };
    bool grow(u32 index);
    bool upload(u32 page, u32 slot);
    u32 available(u32 limit) const;
    bool compact(u32 budget);
    rhi::RHIDeviceBase& device_;
    std::array<Block, block_count> blocks_{};
    std::vector<u32> table_;
    std::vector<Page> pages_;
    u32 root_, extent_, keep_ = 0, generation_ = 0;
    u64 tick_ = 0, completed_ = 0;
    Source source_;
    bool tiled_ = false;
    u32 limit_ = block_count;
    Counts counts_{};
};

} // namespace primal::graphics::vt

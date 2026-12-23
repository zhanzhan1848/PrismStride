#include "PagedAtlas.h"
#include "../RHI/Core/RHICommand.h"
#include <algorithm>
#include <bit>
#include <utility>

namespace primal::graphics::vt {
using namespace rhi;

PagedAtlas::PagedAtlas(RHIDeviceBase& device, u32 pages, u32 tileExtent, Source source)
    : device_(device), table_(2 * pages), pages_(pages), root_(pages - 1),
      extent_(tileExtent), source_(std::move(source)) {}

PagedAtlas::~PagedAtlas() {
    for (auto& b : blocks_)
        if (b.texture != handles::INVALID_RESOURCE) device_.DestroyTexture(b.texture);
}

bool PagedAtlas::grow(u32 index) {
    TextureDesc desc{};
    desc.name = "VT.PageBlock";
    desc.type = TextureType::Texture2D;
    desc.format = DataFormat::RGBA8_UNorm;
    desc.size = {extent_ * tiles_per_side, extent_ * tiles_per_side, 1};
    desc.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
    desc.dedicatedAllocation = true;
    desc.tiledBacking = tiled_;
    blocks_[index].texture = device_.CreateTexture(desc);
    if (blocks_[index].texture == handles::INVALID_RESOURCE) return false;
    ++counts_.allocated;
    return true;
}

bool PagedAtlas::initialize(u32 keepFrames, bool tiled) {
    tiled_ = tiled;
    keep_ = keepFrames;
    if (pages_.empty() || !extent_ || !grow(0) || !upload(root_, 0)) return false;
    if (!keep_) {
        for (u32 i = 1; i < block_count; ++i)
            if (!grow(i)) return false;
    }
    return true;
}

PagedAtlas::Bindings PagedAtlas::bindings() const {
    Bindings result{};
    for (u32 i = 0; i < block_count; ++i)
        result[i] = blocks_[i].used ? blocks_[i].texture : blocks_[0].texture;
    return result;
}

u32 PagedAtlas::blockMask() const {
    u32 mask = 0;
    for (u32 i = 0; i < block_count; ++i)
        if (blocks_[i].texture != handles::INVALID_RESOURCE) mask |= 1u << i;
    return mask;
}

u64 PagedAtlas::lastReadBeyond(u32 limit) const {
    u64 last = 0;
    for (u32 i = limit; i < block_count; ++i)
        last = std::max(last, blocks_[i].lastRead);
    return last;
}

u32 PagedAtlas::resident() const {
    u32 count = 0;
    for (const auto& b : blocks_) count += std::popcount(b.used);
    return count;
}

void PagedAtlas::submitted(u64 ticket) {
    for (u32 i = 0; i < block_count; ++i) {
        auto& b = blocks_[i];
        // A cold, preallocated block has no reader. Bound its retirement
        // by the first real submission after withdrawal, never by ticket 0.
        const bool cold = i >= limit_ && !b.lastRead && b.texture != handles::INVALID_RESOURCE;
        if (b.used || cold) b.lastRead = ticket;
    }
}

void PagedAtlas::unmap(u32 page) {
    if (page >= root_ || !table_[2 * page]) return;
    const u32 slot = table_[2 * page] - 1;
    table_[2 * page] = 0;
    blocks_[slot / slots_per_block].used &= ~(1u << (slot % slots_per_block));
}

u32 PagedAtlas::collect(u64 completed) {
    completed_ = completed;
    u32 released = 0;
    for (u32 i = 1; i < block_count; ++i) {
        auto& b = blocks_[i];
        if ((!keep_ && i < limit_) || b.used || !b.lastRead || b.lastRead > completed_) continue;
        if (device_.DestroyTextureAfterCompletion(b.texture, b.lastRead, completed_)) {
            b = {};
            ++counts_.returned;
            released |= 1u << i;
        }
    }
    return released;
}

// A reader can still access an old immutable table after unmap(). Lock
// the entire image until its last ticket completes, including empty slots.
u32 PagedAtlas::available(u32 limit) const {
    constexpr u32 all = (1u << slots_per_block) - 1u;
    for (u32 i = 0; i < limit; ++i) {
        const auto& b = blocks_[i];
        if (b.lastRead <= completed_ && b.used != all)
            return i * slots_per_block + std::countr_zero(~b.used);
    }
    return ~0u;
}

bool PagedAtlas::upload(u32 page, u32 slot) {
    const u32 index = slot / slots_per_block;
    auto& b = blocks_[index];
    const u32* texels = source_(page);
    if (!texels || b.lastRead > completed_) return false;
    if (b.texture == handles::INVALID_RESOURCE && !grow(index)) return false;

    TextureRegionUpdate r{};
    r.offsetX = (slot % tiles_per_side) * extent_;
    r.offsetY = ((slot % slots_per_block) / tiles_per_side) * extent_;
    r.width = r.height = extent_;
    if (!device_.UpdateTextureRegion(b.texture, texels, u64(extent_) * extent_ * 4, r)) return false;
    // Off-frame Vulkan and D3D12 finish the region synchronously. Private
    // Metal images enqueue a staging blit consumed at the next Begin.
    if (device_.GetPlatform() == RHIPlatform::Metal) {
        const auto cmd = device_.CreateCommandBuffer(CommandQueueType::Graphics);
        auto* cb = rhi::GetCommandBuffer(cmd);
        const bool ready = cb && cb->Reset() && cb->Begin() && cb->End() &&
                           cb->Submit(0) && cb->WaitForCompletion();
        device_.DestroyCommandBuffer(cmd);
        if (!ready) return false;
    }
    if (table_[2 * page]) {
        unmap(page); // migration: leave old mapping intact until copy completes
        ++counts_.migrations;
    } else if (pages_[page].publishes) {
        ++counts_.reloads;
    }
    b.used |= 1u << (slot % slots_per_block);
    table_[2 * page] = slot + 1;
    table_[2 * page + 1] = ++generation_;
    ++pages_[page].publishes;
    ++counts_.uploads;
    return true;
}

bool PagedAtlas::compact(u32 budget) {
    // Re-read immutable source tiles into existing holes only. No scratch
    // atlas, no additional allocation. Count migration against upload budget.
    const u32 needed = (resident() + slots_per_block - 1) / slots_per_block;
    for (u32 page = 0; page < root_ && counts_.uploads < budget; ++page) {
        if (table_[2 * page] <= needed * slots_per_block) continue;
        const u32 dst = available(needed);
        if (dst == ~0u) break;
        if (blocks_[dst / slots_per_block].texture == handles::INVALID_RESOURCE) break;
        if (!upload(page, dst)) return false;
    }
    return true;
}

bool PagedAtlas::update(const std::vector<u32>& demand, u32 uploadLimit, u32 blockLimit) {
    ++tick_;
    counts_ = {};
    if (!blockLimit || blockLimit > block_count) return false;
    if (blockLimit < limit_) {
        for (u32 p = 0; p < root_; ++p) {
            if (table_[2*p] > blockLimit * slots_per_block) {
                unmap(p);
                ++counts_.evictions;
            }
        }
    }
    limit_ = blockLimit;
    for (u32 p : demand) {
        if (p > root_) return false;
        pages_[p].touched = tick_;
        if (table_[2 * p]) ++counts_.hits;
    }
    if (keep_) {
        for (u32 p = 0; p < root_; ++p) {
            if (table_[2 * p] && tick_ - pages_[p].touched >= keep_) {
                unmap(p);
                ++counts_.evictions;
            }
        }
    }
    for (u32 p : demand) {
        if (counts_.uploads == uploadLimit) break;
        if (table_[2 * p]) continue;
        u32 slot = available(limit_);
        if (slot == ~0u) {
            u32 victim = root_;
            u64 oldest = tick_;
            for (u32 q = 0; q < root_; ++q) {
                const u32 at = table_[2 * q];
                if (at && pages_[q].touched < oldest &&
                    blocks_[(at - 1) / slots_per_block].lastRead <= completed_) {
                    victim = q;
                    oldest = pages_[q].touched;
                }
            }
            if (victim == root_) break; // pinned or in flight: sample a coarser mip
            slot = table_[2 * victim] - 1;
            unmap(victim);
            ++counts_.evictions;
        }
        if (!upload(p, slot)) return false;
    }
    return !keep_ || compact(uploadLimit);
}

} // namespace primal::graphics::vt

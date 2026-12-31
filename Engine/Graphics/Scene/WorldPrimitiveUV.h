#pragma once

#include "Common/PrimitiveTypes.h"
#include <cstring>
#include <memory>
#include <vector>

namespace prism::graphics {
namespace rhi { struct RHIMeshAsset; }

// Only the UV interval of a WorldSurfaceGeometry table survives a pose update.
// The TLAS header and world-space emitter suffix are always produced anew.
class WorldPrimitiveUV {
    struct Range {
        // Asset publication is immutable. A weak reference distinguishes a
        // recycled geometry ID/address without keeping an unloaded mesh alive.
        std::weak_ptr<const rhi::RHIMeshAsset> mesh;
        u32 first{}, count{};
    };
    std::vector<Range> ranges_;
    u64 generation_{};
    bool valid_{}, changed_{};

public:
    std::vector<u32> words;
    u32 hits{}, misses{};
    size_t reused_bytes{}, rebuilt_bytes{};

    void Begin(size_t instances) {
        // A failed build may already have overwritten part of the table.
        if (!valid_) ranges_.clear();
        changed_ = !valid_ || ranges_.size() != instances;
        valid_ = false;
        ranges_.resize(instances);
        hits = misses = 0;
        reused_bytes = rebuilt_bytes = 0;
    }

    void Skip(u32 index) {
        auto& r = ranges_[index];
        if (r.first) {
            changed_ = true;
            r = {};
        }
    }

    bool Reuse(u32 index, const std::shared_ptr<const rhi::RHIMeshAsset>& mesh, u32 first, u32 count) {
        auto& r = ranges_[index];
        const size_t bytes = size_t(count) * sizeof(u32);
        if (r.first == first && r.count == count && r.mesh.lock() == mesh) {
            ++hits;
            reused_bytes += bytes;
            return true;
        }
        r = {mesh, first, count};
        changed_ = true;
        ++misses;
        rebuilt_bytes += bytes;
        return false;
    }

    void Publish() {
        if (changed_) ++generation_;
        valid_ = true;
    }

    void Invalidate() {
        hits = misses = 0;
        reused_bytes = rebuilt_bytes = 0;
        ranges_.clear();
        valid_ = false;
    }

    // A revision belongs to a particular slot allocation. Never infer
    // residency from byte size, material handle or scene epoch alone.
    size_t Upload(void* dst, u64& resident) const {
        const size_t size = words.size() * sizeof(u32);
        if (!valid_ || resident != generation_) {
            std::memcpy(dst, words.data(), size);
            resident = valid_ ? generation_ : 0;
            return size;
        }
        const size_t header = 4 + 4ull * words[1], end = words[3];
        std::memcpy(dst, words.data(), header * sizeof(u32));
        if (end < words.size())
            std::memcpy(static_cast<u32*>(dst) + end, words.data() + end, (words.size() - end) * sizeof(u32));
        return (header + words.size() - end) * sizeof(u32);
    }
};
} // namespace prism::graphics

#pragma once

#include "GlobalSDFMotion.h"
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace prism::graphics::nanite::sdf_motion {

// CPU-only cache for the existing parallel moving-bound dispatch. This
// format is consumed unchanged by both bounds generation and voxelization.
struct MotionGrid {
    float origin[3], voxel;
    Word axis;
    bool operator==(const MotionGrid&) const = default;
};

struct MotionBox {
    // Half-open, clipped to [0,axis). One cascade contains at most 32^3 tiles.
    std::uint8_t lo[3]{}, hi[3]{};
    bool operator==(const MotionBox&) const = default;
    bool Empty() const { return lo[0] >= hi[0] || lo[1] >= hi[1] || lo[2] >= hi[2]; }
    template<class F> void Visit(Word axis, F f, const MotionBox* exclude = nullptr) const {
        for (Word z = lo[2]; z < hi[2]; ++z)
        for (Word y = lo[1]; y < hi[1]; ++y) {
            const Word base = axis * (y + axis * z);
            if (exclude && exclude->lo[1] <= y && y < exclude->hi[1] &&
                exclude->lo[2] <= z && z < exclude->hi[2]) {
                for (Word x = lo[0]; x < std::min(hi[0], exclude->lo[0]); ++x) f(base + x);
                for (Word x = std::max(lo[0], exclude->hi[0]); x < hi[0]; ++x) f(base + x);
            } else {
                for (Word x = lo[0]; x < hi[0]; ++x) f(base + x);
            }
        }
    }
};

struct MotionTransform {
    float columns[4][3];
    bool operator==(const MotionTransform&) const = default;
    float Scale() const {
        float maxSq = 0;
        for (Word c = 0; c < 3; ++c) {
            float sq = 0;
            for (float value : columns[c]) sq += value * value;
            maxSq = std::max(maxSq, sq);
        }
        return std::sqrt(maxSq);
    }
};

struct MotionSphere {
    float center[3], radius;
    bool operator==(const MotionSphere&) const = default;

    // Layout changes invalidate old meshlet IDs. Both versions of the
    // world-space instance sphere cover the shader's four-voxel test.
    bool ProjectInstance(const MotionGrid& grid, MotionBox& box) const {
        if (!grid.axis || grid.axis > 32 || !(grid.voxel > 0.f) || radius < 0.f) return false;
        const float side = grid.voxel * 4.f;
        const float r = radius + side;
        for (Word k = 0; k < 3; ++k) {
            const float d = center[k] - grid.origin[k];
            const float magnitude = std::abs(center[k]) + std::abs(grid.origin[k]) + r + grid.axis * side;
            const float expanded = r + 32.f * std::numeric_limits<float>::epsilon() * magnitude;
            if (!std::isfinite(d) || !std::isfinite(expanded)) return false;
            box.lo[k] = std::uint8_t(std::clamp(std::floor((d - expanded) / side), 0.f, float(grid.axis)));
            box.hi[k] = std::uint8_t(std::clamp(std::floor((d + expanded) / side) + 1.f, 0.f, float(grid.axis)));
        }
        return true;
    }
};

struct WorldBound {
    // Preserve the original magnitude accumulation order. Its error padding
    // depends on the projected grid and cannot be folded into the radius.
    float center[3], radius, terms[3][3];

    void Set(const MotionSphere& local, const MotionTransform& transform, float scale) {
        radius = local.radius * scale;
        for (Word row = 0; row < 3; ++row) {
            center[row] = transform.columns[3][row];
            for (Word col = 0; col < 3; ++col) {
                const float term = transform.columns[col][row] * local.center[col];
                center[row] += term;
                terms[row][col] = std::abs(term);
            }
        }
    }

    bool Project(const MotionTransform& transform, const MotionGrid& grid, MotionBox& box) const {
        const float side = grid.voxel * 4.f;
        const float r = radius + 2.f * grid.voxel;
        for (Word k = 0; k < 3; ++k) {
            float m = std::abs(transform.columns[3][k]) + std::abs(grid.origin[k]) + r + grid.axis * side;
            for (float t : terms[k]) m += t;
            const float expanded = r + 32.f * std::numeric_limits<float>::epsilon() * m;
            const float d = center[k] - grid.origin[k];
            if (!std::isfinite(d) || !std::isfinite(expanded)) return false;
            box.lo[k] = std::uint8_t(std::clamp(std::floor((d - expanded) / side), 0.f, float(grid.axis)));
            box.hi[k] = std::uint8_t(std::clamp(std::floor((d + expanded) / side) + 1.f, 0.f, float(grid.axis)));
        }
        return true;
    }
};

struct MotionStats {
    Word transforms{}, projections{}, changed{}, rebuilt{}, reused{};
};

// No pointers into a snapshot or into mutable meshlet storage survive.
// A pose change can enlarge a skinned radius without a mesh revision bump.
struct MotionBounds {
    struct Owner {
        Word index, first, count;
        MotionTransform previous, current;
        bool changed{true};
    };
    struct Entry {
        MotionSphere local;
        Word id;
        WorldBound previous, current;
        std::uint64_t version{}, priorVersion{};
    };
    std::vector<Owner> owners;
    std::vector<Entry> entries;
    std::uint64_t sequence{};

    // All callers supply owners in increasing snapshot ordinal. Old and new
    // transforms always operate on the *current* local sphere, even on growth.
    template<class Read>
    void Update(std::span<const Owner> next, Word count, Read read, MotionStats& stats) {
        entries.resize(count);
        const auto stamp = ++sequence;
        for (Word i = 0; i < next.size(); ++i) {
            const Owner& row = next[i];
            const bool samePose = i < owners.size() && row.first == owners[i].first &&
                row.count == owners[i].count && row.previous == owners[i].previous &&
                row.current == owners[i].current;
            const bool shared = row.previous == row.current;
            const bool priorPose = i < owners.size() && row.first == owners[i].first &&
                row.count == owners[i].count && row.previous == owners[i].current;
            const float prevScale = row.previous.Scale(), curScale = row.current.Scale();
            for (Word j = 0; j < row.count; ++j) {
                Entry& item = entries[row.first + j];
                MotionSphere local;
                item.id = read(row.index, j, local);
                if (samePose && item.version && item.local == local) continue;
                item.priorVersion = priorPose && item.version && item.local == local ? item.version : 0;
                if (!shared) {
                    if (item.priorVersion) item.previous = item.current;
                    else item.previous.Set(local, row.previous, prevScale);
                }
                item.local = local;
                item.current.Set(local, row.current, curScale);
                item.version = stamp;
                stats.transforms += 1u + (!shared && !item.priorVersion);
            }
        }
        owners.assign(next.begin(), next.end());
    }
};

struct DynamicTiles {
    using Words = std::vector<Word>;
    static constexpr Word maxWords = 4u * 1024u * 1024u;
    static constexpr Word maxBounds = 65536;
    struct Interval {
        MotionBox previous, current;
        std::uint64_t version{};
        bool changed{};
    };
    struct Tile {
        Words words;
        // Set bits identify dense bound ranks. Updating the symmetric
        // difference avoids rewalking all mover lists for a single change.
        std::vector<std::uint64_t> members;
        Word population{}, changedPopulation{};
        bool dirty{}, rebuild{};
    };

    // Dense ranks require every current cluster to touch a dirty cell
    // and no consecutive duplicate IDs. A settled mover can remain in
    // Multi: its geometry still contributes but never expands the dirty set.
    bool Build(const MotionGrid& grid, const MotionBounds& input, std::span<const Word> movedMask,
               MotionStats& stats, std::span<const MotionSphere> layoutSpheres = {}) {
        if (!grid.axis || grid.axis > 32 || !(grid.voxel > 0) || input.entries.empty() ||
            input.entries.size() > maxBounds) return Fail();
        const Word cells = grid.axis * grid.axis * grid.axis;
        const Word count = Word(input.entries.size());
        const Word blocks = (count + 63u) / 64u;
        // Bound even the case where every cell needs a bitset.
        if (blocks * cells > maxWords / 2) return Fail();
        // An appended owner can use the zero tail of the last membership
        // word. Shrinking would leave stale ranks, and changing the stride
        // would require resizing every populated tile's bitset.
        const Word priorCount = Word(intervals_.size());
        const bool reset = grid_ != grid || count < priorCount || (priorCount + 63u) / 64u != blocks;
        if (reset) {
            tiles_.clear();
            tiles_.resize(cells);
            intervals_.assign(count, {});
            grid_ = grid;
        } else if (count != priorCount) intervals_.resize(count);
        // Layout repair uses an explicit dirty set. Its table cannot serve
        // a subsequent pose update even if all meshlet intervals match.
        const bool rebind = !layoutSpheres.empty();
        bool same = !reset && !rebind && !layoutTable_ && count == priorCount && !table.empty() &&
            std::equal(mask_.begin(), mask_.end(), movedMask.begin(), movedMask.end());
        layoutTable_ = rebind;
        Word cursor = 0;
        for (const auto& owner : input.owners) {
            if (owner.first != cursor || owner.count > count - cursor) return Fail();
            cursor += owner.count;
            const bool shared = owner.previous == owner.current;
            for (Word i = owner.first; i < owner.first + owner.count; ++i) {
                const auto& item = input.entries[i];
                if (!item.version) return Fail();
                auto& span = intervals_[i];
                const bool retained = !reset && i < priorCount;
                const bool newOwner = retained && (bounds_[2*i] != owner.index || span.changed != owner.changed);
                if (retained && (newOwner || bounds_[2*i+1] != item.id)) same = false;
                if (span.version == item.version && !newOwner) continue;
                MotionBox now, old;
                if (!item.current.Project(owner.current, grid, now) || now.Empty()) return Fail();
                const bool previousCached = item.priorVersion && span.version == item.priorVersion;
                if (shared) old = now;
                else if (previousCached) old = span.current;
                else if (!item.previous.Project(owner.previous, grid, old)) return Fail();
                stats.projections += 1u + (!shared && !previousCached);
                if (newOwner || now != span.current) {
                    // Keep only the affected cell lists invalid. Bound ranks
                    // stay dense and stable when only sphere membership changes.
                    const auto bit = std::uint64_t(1) << (i % 64);
                    span.current.Visit(grid.axis, [&](Word t) {
                        auto& tile = tiles_[t];
                        tile.members[i / 64] &= ~bit;
                        --tile.population;
                        tile.changedPopulation -= span.changed;
                        tile.rebuild = true;
                    }, newOwner ? nullptr : &now);
                    now.Visit(grid.axis, [&](Word t) {
                        auto& tile = tiles_[t];
                        if (tile.members.empty()) tile.members.resize(blocks);
                        tile.members[i / 64] |= bit;
                        ++tile.population;
                        tile.changedPopulation += owner.changed;
                        tile.rebuild = true;
                    }, newOwner ? nullptr : &span.current);
                    ++stats.changed;
                    same = false;
                }
                if (old != span.previous) same = false;
                span = {old, now, item.version, owner.changed};
            }
        }
        if (cursor != count) return Fail();
        if (same) {
            stats.reused = tileCount;
            return true;
        }

        bounds_.resize(count * 2u);
        for (const auto& owner : input.owners) {
            for (Word i = owner.first; i < owner.first + owner.count; ++i) {
                bounds_[2*i] = owner.index;
                bounds_[2*i+1] = input.entries[i].id;
            }
        }
        mask_.assign(movedMask.begin(), movedMask.end());
        if (rebind) {
            if (movedMask.empty()) return Fail();
            // The reference emits a rank only when the meshlet actually
            // intersects a dirty tile. Prove the dense order by unioning
            // membership bits, including retained owners and deleted cells.
            std::vector<std::uint64_t> covered(blocks);
            for (const auto& sphere : layoutSpheres) {
                MotionBox box;
                if (!sphere.ProjectInstance(grid, box)) return Fail();
                box.Visit(grid.axis, [&](Word t) {
                    auto& tile = tiles_[t];
                    if (tile.dirty) return;
                    tile.dirty = true;
                    for (Word i = 0; i < tile.members.size(); ++i) covered[i] |= tile.members[i];
                });
            }
            Word ranks = 0;
            for (auto bits : covered) ranks += std::popcount(bits);
            if (ranks != count) return Fail();
        } else {
            // Restore old-only cells that lost their last contributor.
            for (const auto& span : intervals_)
                if (span.changed && span.previous != span.current)
                    span.previous.Visit(grid.axis, [&](Word t) { tiles_[t].dirty = true; }, &span.current);
            for (const auto& row : input.owners) {
                if (row.changed) continue;
                for (Word i = row.first; i < row.first + row.count; ++i) {
                    bool hit = false;
                    intervals_[i].current.Visit(grid.axis, [&](Word t) {
                        hit |= tiles_[t].dirty || tiles_[t].changedPopulation != 0;
                    });
                    if (!hit) return Fail(); // clipped ranks require the general builder
                }
            }
        }
        tileCount = 0;
        Word size = cells + 1u + Word(bounds_.size()) + Word(mask_.size());
        for (auto& tile : tiles_) {
            if (!rebind) tile.dirty |= tile.changedPopulation != 0;
            if (tile.rebuild) {
                if (!tile.population) {
                    const bool dirty = tile.dirty;
                    tile = {};
                    tile.dirty = dirty;
                } else {
                    if (size + tile.population > maxWords) return Fail();
                    tile.words.clear();
                    tile.words.reserve(tile.population + 2);
                    Word owner = ~0u, countIndex = 0;
                    for (Word block = 0; block < blocks; ++block) {
                        auto bits = tile.members[block];
                        while (bits) {
                            const Word rank = 64u * block + std::countr_zero(bits);
                            bits &= bits - 1;
                            const Word ordinal = bounds_[2*rank];
                            if (ordinal != owner) {
                                owner = ordinal;
                                tile.words.push_back(owner);
                                countIndex = Word(tile.words.size());
                                tile.words.push_back(0);
                            }
                            tile.words.push_back(rank);
                            ++tile.words[countIndex];
                        }
                    }
                }
                ++stats.rebuilt;
            } else if (tile.dirty) ++stats.reused;
            if (!tile.dirty) continue;
            ++tileCount;
            size += 1u + !mask_.empty() + Word(tile.words.size());
            if (size > maxWords) return Fail();
        }
        table.clear();
        table.reserve(size);
        table.resize(cells + 1u);
        table.insert(table.end(), bounds_.begin(), bounds_.end());
        for (Word i = 0; i < cells; ++i) {
            auto& tile = tiles_[i];
            table[i] = Word(table.size());
            if (!tile.dirty) continue;
            if (!mask_.empty()) table.push_back(table[i] + 1u + Word(tile.words.size()));
            table.insert(table.end(), tile.words.begin(), tile.words.end());
        }
        table[cells] = tileOffset = Word(table.size());
        for (Word i = 0; i < cells; ++i) {
            if (tiles_[i].dirty) table.push_back(i);
            tiles_[i].dirty = tiles_[i].rebuild = false;
        }
        table.insert(table.end(), mask_.begin(), mask_.end());
        return true;
    }

    Words table;
    Word tileOffset{}, tileCount{};
private:
    bool Fail() { *this = {}; return false; }
    Words bounds_, mask_;
    std::vector<Interval> intervals_;
    std::vector<Tile> tiles_;
    MotionGrid grid_{};
    bool layoutTable_{};
};

} // namespace prism::graphics::nanite::sdf_motion

#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <vector>

namespace prism::graphics::nanite::sdf_motion {

using Word = std::uint32_t;

struct Movers {
    Word count{};
    Word first{~0u};
};

// A bit above the inspected domain may denote an inserted or deleted row.
// Dropping it from this count does not remove it from this dispatch's mask.
inline Movers Count(std::span<const Word> mask, Word domain) {
    Movers result;
    for (Word i = 0; i < mask.size() && i * 32u < domain; ++i) {
        const Word remaining = domain - i * 32u;
        const Word bits = remaining >= 32 ? mask[i] : mask[i] & ((1u << remaining) - 1u);
        if (!bits) continue;
        if (!result.count) result.first = i * 32u + std::countr_zero(bits);
        result.count += std::popcount(bits);
    }
    return result;
}

// Query only on shrink. A lost original owner is indistinguishable
// from the shader's empty sentinel. Multiple stale live ordinals also
// require a fresh baseline before switching back to single-owner reuse.
inline bool CanRetireTail(std::span<const Word> mask, Word pairDomain, Word liveRows) {
    return pairDomain && liveRows >= pairDomain &&
           mask.size() >= (liveRows + 31u) / 32u && Count(mask, liveRows).count <= 1;
}

// Each of the three saved distances is from a distinct instance, or is
// the empty sentinel. Inserted rows stay in the moving prefix and cannot
// enter the saved list, even when Multi repairs a voxel. At most two stale
// owners therefore imply an exact static minimum without a suffix scan.
inline bool NeedsStaticRuns(std::span<const Word> mask, Word pairDomain) {
    return !pairDomain || Count(mask, pairDomain).count >= 3;
}

// One generation of ordered static runs per cascade. A changed footprint
// can reuse any subset of the cached tiles. On a miss replace the working
// set rather than retaining every tile visited over a long camera path.
struct StaticRuns {
    struct Range {
        Word begin{~0u}, count{};
    };
    std::vector<Word> mask;
    std::vector<Range> ranges;
    std::vector<Word> words;

    template<class Dirty>
    bool Covers(std::span<const Word> movers, Word tiles, Dirty dirty) const {
        if (ranges.size() != tiles || !std::equal(mask.begin(), mask.end(), movers.begin(), movers.end()))
            return false;
        for (Word i = 0; i < tiles; ++i)
            if (dirty(i) && ranges[i].begin == ~0u) return false;
        return true;
    }

    void Reset(std::span<const Word> movers, Word tiles, Word wordCount) {
        mask.assign(movers.begin(), movers.end());
        ranges.assign(tiles, Range{});
        words.clear();
        words.reserve(wordCount);
    }

    void Store(Word tile, std::span<const Word> run) {
        ranges[tile] = {static_cast<Word>(words.size()), static_cast<Word>(run.size())};
        words.insert(words.end(), run.begin(), run.end());
    }

    std::span<const Word> Read(Word tile) const {
        const Range r = ranges[tile];
        return std::span<const Word>(words).subspan(r.begin, r.count);
    }
};

} // namespace prism::graphics::nanite::sdf_motion

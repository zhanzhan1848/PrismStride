// Standalone C++20 CPU checks. No graphics device or assets needed.
#include "../../Engine/Graphics/Nanite/GlobalSDFMotion.h"
#include <array>
#include <cstdio>

using namespace prism::graphics::nanite::sdf_motion;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    // The ball occupies appended ordinal 133. Its old footprint must still
    // be repaired as Multi before the post-dispatch transition below.
    std::array<Word, 5> mask{0, 0, 0, 0, 0b110000};
    CHECK(Count(mask, 134).count == 2);
    CHECK(Count(mask, 133).count == 1 && Count(mask, 133).first == 132);
    CHECK(CanRetireTail(mask, 133, 133));
    CHECK(!NeedsStaticRuns(mask, 133));
    CHECK(!CanRetireTail(mask, 133, 132));   // dropped original owner
    CHECK(!CanRetireTail(mask, 0, 133));     // no valid baseline
    CHECK(!CanRetireTail({}, 133, 133));     // incomplete mask
    mask[0] = 1u << 31;
    CHECK(!CanRetireTail(mask, 133, 133));   // reordered surviving slot
    CHECK(!NeedsStaticRuns(mask, 133));      // only two original owners
    mask[1] = 1;
    CHECK(Count(mask, 32).count == 1 && Count(mask, 33).count == 2);
    CHECK(NeedsStaticRuns(mask, 133));       // static repair may be required
    CHECK(NeedsStaticRuns(mask, 0));
    mask = {0, 0, 0, 0, 0b100000};
    CHECK(Count(mask, 133).first == ~0u && CanRetireTail(mask, 133, 133));

    // Exhaustively compare the first unchanged saved owner with the full
    // static minimum for tied distances, empty voxels and arbitrary masks.
    for (Word pattern = 0; pattern < 1024; ++pattern) {
        std::array<Word, 5> dist{};
        std::array<Word, 5> order{0, 1, 2, 3, 4};
        for (Word i = 0; i < 5; ++i) dist[i] = (pattern >> (2 * i)) & 3;
        std::stable_sort(order.begin(), order.end(), [&](Word a, Word b) { return dist[a] < dist[b]; });
        for (Word bits = 0; bits < 32; ++bits) {
            const std::array<Word, 1> moved{bits | (1u << 5)};
            if (NeedsStaticRuns(moved, 5)) continue;
            Word expected = 3, saved = 3;
            for (Word i = 0; i < 5; ++i)
                if (!(bits & (1u << i))) expected = std::min(expected, dist[i]);
            for (Word i = 0; i < 3; ++i) {
                if (bits & (1u << order[i])) continue;
                saved = dist[order[i]];
                break;
            }
            CHECK(saved == expected);
        }
    }

    StaticRuns cache;
    mask = {7};
    std::array<Word, 7> words{3, 2, 100, 101, 4, 1, 92};
    cache.Reset(mask, 4, words.size());
    cache.Store(0, words);
    cache.Store(2, {}); // a known empty tile differs from an unvisited tile
    CHECK(cache.Covers(mask, 4, [](Word i) { return i == 0 || i == 2; }));
    CHECK(cache.Covers(mask, 4, [](Word i) { return i == 2; }));
    CHECK(!cache.Covers(mask, 4, [](Word i) { return i == 3; }));
    CHECK(!cache.Covers(mask, 8, [](Word) { return true; }));
    CHECK(std::equal(words.begin(), words.end(), cache.Read(0).begin(), cache.Read(0).end()));
    CHECK(cache.Read(2).empty());
    mask[1] = 1;
    CHECK(!cache.Covers(mask, 4, [](Word i) { return i == 0; }));
    cache = {};
    mask[1] = 0;
    CHECK(!cache.Covers(mask, 4, [](Word i) { return i == 0; }));
    std::puts("GlobalSDF motion owner and static-run tests passed.");
}

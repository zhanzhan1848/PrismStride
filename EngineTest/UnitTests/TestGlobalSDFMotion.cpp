// Standalone C++20 CPU checks. No graphics device or assets needed.
#include "../../Engine/Graphics/Nanite/GlobalSDFDynamicTiles.h"
#include <array>
#include <cstdio>

using namespace prism::graphics::nanite::sdf_motion;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {
// Dense, uncached reference: project old and new geometry separately, then
// walk every current meshlet in owner order for every touched tile.
bool CheckTable(const MotionGrid& grid, const MotionBounds& source, std::span<const Word> mask,
                const DynamicTiles& cache, std::span<const MotionBox> layout = {}) {
    const Word n = grid.axis * grid.axis * grid.axis;
    std::vector<Word> expected(n + 1);
    std::vector<std::vector<Word>> cells(n);
    std::vector<bool> dirty(n);
    const auto project = [&](const MotionTransform& m, const MotionSphere& s, auto emit) {
        Word lo[3], hi[3];
        const float side = grid.voxel * 4;
        const float radius = s.radius * m.Scale() + grid.voxel * 2;
        for (Word k = 0; k < 3; ++k) {
            float center = m.columns[3][k];
            float magnitude = std::abs(center) + std::abs(grid.origin[k]) + radius + grid.axis * side;
            for (Word i = 0; i < 3; ++i) {
                const float term = m.columns[i][k] * s.center[i];
                center += term;
                magnitude += std::abs(term);
            }
            const float r = radius + 32.f * std::numeric_limits<float>::epsilon() * magnitude;
            const float d = center - grid.origin[k];
            lo[k] = Word(std::clamp(std::floor((d-r)/side), 0.f, float(grid.axis)));
            hi[k] = Word(std::clamp(std::floor((d+r)/side)+1, 0.f, float(grid.axis)));
        }
        for (Word z = lo[2]; z < hi[2]; ++z)
        for (Word y = lo[1]; y < hi[1]; ++y)
        for (Word x = lo[0]; x < hi[0]; ++x) emit(x + grid.axis * (y + grid.axis * z));
    };
    for (const auto& box : layout)
        box.Visit(grid.axis, [&](Word index) { dirty[index] = true; });
    for (const auto& row : source.owners) {
        if (!layout.empty() || !row.changed) continue;
        for (Word i = row.first; i < row.first + row.count; ++i) {
            auto mark = [&](Word index) { dirty[index] = true; };
            project(row.previous, source.entries[i].local, mark);
            project(row.current, source.entries[i].local, mark);
        }
    }
    for (const auto& row : source.owners) {
        std::vector<Word> counter(n);
        for (Word i = row.first; i < row.first + row.count; ++i) {
            const auto& entry = source.entries[i];
            expected.push_back(row.index);
            expected.push_back(entry.id);
            project(row.current, entry.local, [&](Word index) {
                if (!dirty[index]) return;
                auto& words = cells[index];
                if (!counter[index]) {
                    words.push_back(row.index);
                    counter[index] = Word(words.size());
                    words.push_back(0);
                }
                ++words[counter[index]];
                words.push_back(i);
            });
        }
    }
    for (Word i = 0; i < n; ++i) {
        expected[i] = Word(expected.size());
        if (!dirty[i]) continue;
        if (!mask.empty()) expected.push_back(expected[i] + 1u + Word(cells[i].size()));
        expected.insert(expected.end(), cells[i].begin(), cells[i].end());
    }
    expected[n] = Word(expected.size());
    for (Word i = 0; i < n; ++i) if (dirty[i]) expected.push_back(i);
    if (expected[n] != cache.tileOffset || expected.size() - expected[n] != cache.tileCount) return false;
    expected.insert(expected.end(), mask.begin(), mask.end());
    return expected == cache.table;
}

int CheckAppendedRanks() {
    MotionBounds source;
    DynamicTiles cache;
    const MotionGrid grid{{-4,-4,-4}, .25f, 10};
    const MotionTransform pose{{{1,0,0}, {0,1,0}, {0,0,1}, {0,0,0}}};
    std::vector<MotionBounds::Owner> owners{{1,0,63,pose,pose}};
    std::vector<Word> mask;
    const auto verify = [&](Word count, Word projections) {
        MotionStats stats;
        source.Update(owners, count, [](Word owner, Word j, MotionSphere& sphere) {
            sphere = {{float(j % 3),0,0},.1f};
            return owner * 100 + j;
        }, stats);
        return cache.Build(grid, source, mask, stats) && stats.projections == projections &&
               CheckTable(grid, source, mask, cache);
    };
    CHECK(verify(63, 63));
    owners.push_back({33,63,1,pose,pose});
    mask = {2,2};
    CHECK(verify(64, 1)); // bit 63 in an existing word
    CHECK(verify(64, 0));
    owners.push_back({34,64,1,pose,pose});
    mask.back() = 6;
    CHECK(verify(65, 65)); // first bit of a second word requires fresh bitsets
    owners.back().index = 35;
    owners[1].changed = false;
    owners.push_back({36,65,1,pose,pose});
    mask.back() = 26;
    CHECK(verify(66, 3)); // retained ordinal and changed flags must still be checked
    owners.pop_back();
    mask.back() = 10;
    CHECK(verify(65, 65)); // shrink within the same word
    owners.push_back({36,65,1,pose,pose});
    mask.back() = 26;
    CHECK(verify(66, 1));
    MotionStats stats;
    source.owners.back().count = 2;
    CHECK(!cache.Build(grid, source, mask, stats)); // reject invalid rank ranges before access
    CHECK(cache.table.empty());
    CHECK(verify(66, 66));
    return 0;
}

int CheckLayoutRepair() {
    MotionBounds source;
    DynamicTiles cache;
    const MotionGrid grid{{0,0,0}, .25f, 12};
    const MotionTransform pose{{{1,0,0}, {0,1,0}, {0,0,1}, {0,0,0}}};
    std::vector<MotionBounds::Owner> owners{{1,0,65,pose,pose}};
    const auto read = [](Word owner, Word j, MotionSphere& sphere) {
        // One loose meshlet crosses the instance footprint boundary. Its
        // rank survives, but its cells outside the dirty set must not run.
        sphere = {{owner == 1 ? 3.5f : 6.5f, 3.5f, 3.5f}, j ? .1f : 1.55f};
        return owner * 100 + j;
    };
    MotionStats prior;
    source.Update(owners, 65, read, prior);
    CHECK(cache.Build(grid, source, {}, prior));
    owners.push_back({33,65,6,pose,pose});
    const std::array<Word,2> mask{2,2};
    const MotionSphere spheres[] = {
        {{3.5f,3.5f,3.5f},.1f}, {{6.5f,3.5f,3.5f},.1f}, {{10.5f,3.5f,3.5f},.1f}
    };
    // Four voxels are exactly one cell. The last footprint has no current
    // contributors and must emit empty Multi records to erase the old pose.
    const MotionBox expected[] = {
        {{2,2,2},{5,5,5}}, {{5,2,2},{8,5,5}}, {{9,2,2},{12,5,5}}
    };
    MotionStats append;
    source.Update(owners, 71, read, append);
    CHECK(cache.Build(grid, source, mask, append, spheres));
    CHECK(append.projections == 6 && cache.tileCount == 81);
    CHECK(CheckTable(grid, source, mask, cache, expected));
    MotionStats stats;
    CHECK(cache.Build(grid, source, mask, stats, std::span{spheres}.first(2)));
    CHECK(CheckTable(grid, source, mask, cache, std::span{expected}.first(2)));
    CHECK(cache.Build(grid, source, mask, stats)); // identical bounds, ordinary dirty set
    CHECK(CheckTable(grid, source, mask, cache));
    CHECK(!cache.Build(grid, source, mask, stats, std::span{spheres}.first(1))); // clipped orb ranks
    CHECK(cache.table.empty());
    CHECK(cache.Build(grid, source, mask, stats, spheres));
    CHECK(CheckTable(grid, source, mask, cache, expected));
    const MotionSphere invalid[] = {{{0,0,0},-1.f}};
    CHECK(!cache.Build(grid, source, mask, stats, invalid));
    CHECK(!cache.Build(grid, source, {}, stats, spheres));
    CHECK(cache.Build(grid, source, mask, stats));
    CHECK(CheckTable(grid, source, mask, cache));
    return 0;
}

int CheckDynamicTiles() {
    MotionBounds source;
    std::array<DynamicTiles, 3> cascades;
    MotionTransform pose{{{1,0,0}, {0,1,0}, {0,0,1}, {0,0,0}}};
    std::vector<MotionBounds::Owner> owners{{1, 0, 79, pose, pose}};
    std::vector<Word> mask;
    std::vector<MotionSphere> local;
    for (Word i=0; i<85; ++i)
        local.push_back({{float(i%7)/4.f, -float(i%3)/5.f, float(i%5)/3.f}, .125f * float(i%9)});
    Word idBase = 100;
    auto read = [&](Word owner, Word j, MotionSphere& s) {
        Word index = j + (owner == 33 ? 79u : 0u);
        s = local[index];
        return idBase + index;
    };
    Word partial = 0;
    for (Word frame=0; frame<130; ++frame) {
        if (frame == 41) {
            owners.push_back({33,79,6,pose,pose}); // appended orb
            mask = {2,2};
        }
        if (frame == 87) { owners.resize(1); mask.clear(); }
        if (frame == 3) local[23].radius += 1.5f; // enlarged skin bounds on unchanged pose
        if (frame == 4) ++idBase;                   // rebound IDs, identical projection
        if (frame > 4) {
            for (auto& row : owners) {
                row.previous = row.current;
                row.current.columns[3][0] = frame % 13 * .13f;
                row.current.columns[3][1] = frame % 19 * -.07f;
                row.current.columns[1][2] = frame % 5 * .01f;
            }
        }
        for (Word level=0; level<3; ++level) {
            auto& cache = cascades[level];
            MotionGrid grid{{frame < 80 ? -4.f : -3.f, -4, -4}, float(1u << level) * .25f, 10};
            MotionStats stats;
            source.Update(owners, owners.size() == 1 ? 79 : 85, read, stats);
            if (level) CHECK(stats.transforms == 0);
            CHECK(cache.Build(grid, source, mask, stats));
            CHECK(CheckTable(grid, source, mask, cache));
            if (frame == 1) CHECK(!stats.rebuilt && !stats.projections && stats.reused == cache.tileCount);
            if (frame == 3) CHECK(stats.projections == 1);
            if (stats.reused && stats.rebuilt) ++partial;
        }
    }
    CHECK(partial > 0);
    MotionStats stats;
    MotionGrid grid{{-4,-4,-4}, .25f, 10};
    owners[0].current.columns[3][0] = 100.f;
    source.Update(owners, 79, read, stats);
    CHECK(!cascades.front().Build(grid, source, mask, stats)); // no dense ranks outside grid
    owners[0].previous = owners[0].current;
    owners[0].current = pose;
    source.Update(owners, 79, read, stats);
    CHECK(cascades.front().Build(grid, source, mask, stats));
    CHECK(CheckTable(grid, source, mask, cascades.front()));

    // A new ordinal with the same matrix and bounds still needs new run headers.
    owners[0].index = 2;
    source.Update(owners, 79, read, stats);
    CHECK(cascades.front().Build(grid, source, mask, stats));
    CHECK(CheckTable(grid, source, mask, cascades.front()));
    // The second owner has landed. Retain its dirty-tile contributions,
    // including ranks that touch the first owner's old footprint only.
    owners = {{1,0,1,pose,pose},{33,1,1,pose,pose,false}};
    local[0] = {{0,0,0},.1f};
    local[79] = {{1,0,0},.1f};
    mask = {2,2};
    source.Update(owners, 2, read, stats);
    CHECK(cascades.front().Build(grid, source, mask, stats));
    CHECK(CheckTable(grid, source, mask, cascades.front()));
    owners[0].current.columns[3][0] = -2.5f;
    source.Update(owners, 2, read, stats);
    CHECK(cascades.front().Build(grid, source, mask, stats));
    CHECK(CheckTable(grid, source, mask, cascades.front()));
    owners[0].previous = owners[0].current;
    source.Update(owners, 2, read, stats);
    CHECK(!cascades.front().Build(grid, source, mask, stats)); // rank clipped
    owners[1].changed = true;
    source.Update(owners, 2, read, stats);
    CHECK(cascades.front().Build(grid, source, mask, stats));
    CHECK(CheckTable(grid, source, mask, cascades.front()));
    owners[1].changed = false;
    source.Update(owners, 2, read, stats);
    CHECK(!cascades.front().Build(grid, source, mask, stats));
    return 0;
}
} // namespace

int main() {
    CHECK(CheckAppendedRanks() == 0);
    CHECK(CheckLayoutRepair() == 0);
    CHECK(CheckDynamicTiles() == 0);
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

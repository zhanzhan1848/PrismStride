#include "Graphics/Scene/WorldSunBounds.h"
#include "../RHI/Core/WorldSunBoundsFixture.h"
#include "Graphics/Utilities/GeometryFirstHit.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace prism;
using namespace prism::graphics;

using Point = std::array<float, 3>;
using Triangle = std::array<Point, 3>;
using Record = WorldSunBounds::value_type;

constexpr size_t headerSize = 5;
static_assert(CanPublishWorldSun(false, 0)); // Explicit cascade mode.
static_assert(!CanPublishWorldSun(true, 0)); // Pending or rejected build.
static_assert(!CanPublishWorldSun(true, headerSize));
static_assert(!CanPublishWorldSun(true, kWorldSunGridRecords - 1));
static_assert(CanPublishWorldSun(true, kWorldSunGridRecords)); // No optional triangle list.

enum Result { BoundsClear, BoundsBlocked, TriangleClear, TriangleBlocked, Ambiguous, Dense, Outside };

struct Coverage {
    std::array<unsigned, Outside + 1> samples{};
    unsigned largestList{};
    unsigned mismatches{};
};

float weightedDepth(const Record& depths, const Record& weights) {
    float depth = 0;
    for (size_t i = 0; i < weights.size(); ++i) depth += depths[i] * weights[i];
    return depth;
}

// Evaluate the packed float records with the shader's comparisons. Trace() below
// independently checks every certified result against the original 3D triangles.
Result classify(const WorldSunBounds& grid, const Point& receiver, unsigned& largestList) {
    Point projected{};
    for (size_t axis = 0; axis < 3; ++axis) {
        for (size_t k = 0; k < 3; ++k) {
            projected[axis] += grid[axis][k] * (receiver[k] - grid[4][k]);
        }
    }
    const auto& params = grid[3];
    const float x = (projected[0] - grid[0][3]) / params[0];
    const float y = (projected[1] - grid[1][3]) / params[1];
    const float z = projected[2], epsilon = params[3];
    if (!std::isfinite(x) || !std::isfinite(y) || x < 0 || y < 0 || x >= params[2] || y >= params[2])
        return Outside;

    const auto side = static_cast<size_t>(params[2]);
    const size_t cell = static_cast<size_t>(y) * side + static_cast<size_t>(x);
    const size_t firstBound = headerSize + 2 * cell;
    const float fx = x - std::floor(x), fy = y - std::floor(y);
    const Record weights{(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
    if (z > weightedDepth(grid.at(firstBound), weights) + epsilon) return BoundsClear;
    if (z < weightedDepth(grid.at(firstBound + 1), weights) - epsilon) return BoundsBlocked;

    const size_t firstRange = headerSize + 2 * side * side;
    const size_t firstTriangle = firstRange + side * side;
    const auto firstPackedIndex = std::bit_cast<u32>(grid[4][3]);
    if (firstPackedIndex == 0 || firstTriangle >= grid.size()) return Ambiguous;
    const auto& range = grid.at(firstRange + cell);
    if (range[0] < 0) return Dense;

    const auto start = std::bit_cast<u32>(range[0]);
    const auto count = static_cast<u32>(range[1]);
    largestList = std::max(largestList, count);
    const float uvError = epsilon / std::min(params[0], params[1]);
    bool uncertain = false;
    for (u32 i = 0; i < count; ++i) {
        const u32 offset = start + i;
        const u32 id = std::bit_cast<u32>(grid.at(firstPackedIndex + offset / 4)[offset % 4]);
        const size_t first = firstTriangle + 3 * size_t(id);
        const auto& a = grid.at(first);
        if (a[3] + epsilon < z) break; // Ranges are sorted by descending maximum depth.
        const auto& ab = grid.at(first + 1);
        const auto& ac = grid.at(first + 2);
        const float bcx = ac[0] - ab[0], bcy = ac[1] - ab[1];
        const float longestSquared = std::max({ab[0]*ab[0] + ab[1]*ab[1],
                                                ac[0]*ac[0] + ac[1]*ac[1], bcx*bcx + bcy*bcy});
        if (ac[3] <= std::max(1e-12f, longestSquared * .001f)) {
            uncertain = true;
            continue;
        }
        const float dx = x - a[0], dy = y - a[1];
        const float zHit = a[2] + (dx * ab[2] + dy * ac[2]);
        const float slack = ab[3] + epsilon;
        if (zHit + slack < z) continue;

        const float fromBx = dx - ab[0], fromBy = dy - ab[1];
        const float sideAB = ab[0] * dy - ab[1] * dx;
        const float sideCA = dx * ac[1] - dy * ac[0];
        const float sideBC = bcx * fromBy - bcy * fromBx;
        const float rounding = 16 * std::numeric_limits<float>::epsilon()
            * (std::max(std::hypot(dx, dy), std::hypot(fromBx, fromBy)) + std::sqrt(longestSquared) + 1);
        const float error = uvError + rounding;
        const float errorAB = error * (std::abs(ab[0]) + std::abs(ab[1]));
        const float errorCA = error * (std::abs(ac[0]) + std::abs(ac[1]));
        const float errorBC = error * (std::abs(bcx) + std::abs(bcy));
        if (sideAB < -errorAB || sideCA < -errorCA || sideBC < -errorBC) continue;
        if (sideAB > errorAB && sideCA > errorCA && sideBC > errorBC && zHit - slack > z)
            return TriangleBlocked;
        uncertain = true;
    }
    return uncertain ? Ambiguous : TriangleClear;
}

math::m4x4 pose(float yaw, Point translation, Point scale) {
    const float c = std::cos(yaw), s = std::sin(yaw);
    math::m4x4 world{};
    math::set_column(world, 0, math::v4{c * scale[0], 0, -s * scale[0], 0});
    math::set_column(world, 1, math::v4{0, scale[1], 0, 0});
    math::set_column(world, 2, math::v4{s * scale[2], 0, c * scale[2], 0});
    math::set_column(world, 3, math::v4{translation[0], translation[1], translation[2], 1});
    return world;
}

Point transformPoint(const math::m4x4& world, const Point& point) {
    Point result{};
    for (int row = 0; row < 3; ++row) {
        result[row] = math::elem(world, 3, row);
        for (int col = 0; col < 3; ++col) result[row] += math::elem(world, col, row) * point[col];
    }
    return result;
}

std::shared_ptr<ray_geometry::MeshBLAS> makeMesh(const std::vector<Triangle>& triangles) {
    auto mesh = std::make_shared<ray_geometry::MeshBLAS>();
    mesh->geometry_digest = 912;
    ray_geometry::Node leaf{};
    for (int k = 0; k < 3; ++k) {
        leaf.lo[k] = std::numeric_limits<float>::max();
        leaf.hi[k] = std::numeric_limits<float>::lowest();
    }
    for (const auto& vertices : triangles) {
        ray_geometry::Triangle triangle{};
        for (int k = 0; k < 3; ++k) {
            triangle.a[k] = vertices[0][k];
            triangle.e1[k] = vertices[1][k] - vertices[0][k];
            triangle.e2[k] = vertices[2][k] - vertices[0][k];
            for (const auto& vertex : vertices) {
                leaf.lo[k] = std::min(leaf.lo[k], vertex[k] - .0001f);
                leaf.hi[k] = std::max(leaf.hi[k], vertex[k] + .0001f);
            }
        }
        triangle.a[3] = std::bit_cast<float>(static_cast<u32>(mesh->triangles.size()));
        mesh->triangles.push_back(triangle);
    }
    leaf.links[3] = static_cast<u32>(mesh->triangles.size());
    mesh->nodes.push_back(leaf);
    return mesh;
}

ray_geometry::SceneBVH makeScene(const std::vector<Triangle>& triangles,
                                 const std::vector<math::m4x4>& transforms) {
    const auto mesh = makeMesh(triangles);
    std::vector<ray_geometry::InstanceInput> instances;
    for (const auto& world : transforms)
        instances.push_back({mesh, world, static_cast<u32>(instances.size())});
    ray_geometry::SceneBVH scene;
    if (!scene.Build(instances)) throw std::runtime_error("Could not build test scene");
    return scene;
}

void checkReceiver(std::string_view name, const WorldSunBounds& grid, const ray_geometry::SceneBVH& scene,
                   const Point& receiver, Coverage& coverage) {
    const Result result = classify(grid, receiver, coverage.largestList);
    ++coverage.samples[result];
    if (result == Outside || result == Dense || result == Ambiguous) return;
    const int certifiedHit = result == BoundsBlocked || result == TriangleBlocked;
    ray_geometry::Hit hit{};
    const int actualHit = ray_geometry::Trace(scene, receiver.data(), grid[2].data(), .00001f, 1000.f, hit);
    if (certifiedHit == actualHit) return;
    if (++coverage.mismatches <= 2) {
        std::cerr << name << " at (" << receiver[0] << ", " << receiver[1] << ", " << receiver[2]
                  << ") classified hit=" << certifiedHit << " trace=" << actualHit << '\n';
    }
}

// Keep the GPU fixture tied to real CPU packing, including the exact ray
// outcome when a projected edge or a needle needs its original triangle.
bool checkShaderProbes(const math::m4x4& identity) {
    const auto scene = test_sun::buildScene(identity);
    const auto grid = BuildWorldSunBounds(scene, {&identity, 1}, math::v3{0, 0, 1});
    if (grid.size() <= kWorldSunGridRecords) return false;
    constexpr Result paths[] = {
        BoundsBlocked, BoundsClear, Ambiguous, Outside, TriangleBlocked, TriangleClear,
        TriangleClear, Ambiguous, Ambiguous, Ambiguous, Ambiguous
    };
    static_assert(std::size(paths) == std::size(test_sun::valid));
    unsigned largestList = 0;
    for (size_t i = 0; i < std::size(paths); ++i) {
        const auto& p = test_sun::valid[i];
        if (classify(grid, {p[0], p[1], p[2]}, largestList) != paths[i]) return false;
        if (p[3] < 0) continue;
        ray_geometry::Hit hit{};
        if (ray_geometry::Trace(scene, p.data(), grid[2].data(), .00001f, 1000.f, hit) != 1 - int(p[3]))
            return false;
    }
    return largestList == 2;
}

bool checkBoundsOnly(const std::vector<Triangle>& triangles, const math::m4x4& identity) {
    auto scene = makeScene(triangles, {identity});
    for (int k = 0; k < 3; ++k) {
        scene.top.front().lo[k] = scene.bottom.front().lo[k] = -2.f;
        scene.top.front().hi[k] = scene.bottom.front().hi[k] = 2.f;
    }
    for (const auto direction : {math::v3{0, -.5f, 0}, math::v3{1e30f, .95f, 0}}) {
        const auto grid = BuildWorldSunBounds(scene, {&identity, 1}, direction);
        if (grid.size() < headerSize || !std::isfinite(grid[0][0]) || !std::isfinite(grid[3][0])) {
            std::cerr << "Invalid projection for scaled axial direction\n";
            return false;
        }
    }
    auto grid = BuildWorldSunBounds(scene, {&identity, 1}, math::v3{.12f, .97f, -.22f});
    if (grid.size() < headerSize) return false;
    // A bounds-only upload has no optional triangle records.
    grid[4][3] = 0;
    const auto width = static_cast<size_t>(grid[3][2]);
    grid.resize(headerSize + 2 * width * width);
    if (!CanPublishWorldSun(true, grid.size()) || CanPublishWorldSun(true, grid.size() - 1)) return false;
    Coverage coverage{};
    std::mt19937 random(723923);
    std::uniform_real_distribution<float> uniform(-1.6f, 1.6f);
    for (int i = 0; i < 25000; ++i) {
        checkReceiver("bounds-only", grid, scene, {uniform(random), uniform(random), uniform(random)}, coverage);
    }
    const auto& samples = coverage.samples;
    std::cout << "bounds-only clear=" << samples[BoundsClear] << " blocked=" << samples[BoundsBlocked]
              << " fallback=" << samples[Ambiguous] << " wrong=" << coverage.mismatches << '\n';
    return coverage.mismatches == 0 && samples[BoundsClear] > 1000 &&
           samples[BoundsBlocked] > 1000 && samples[Ambiguous] > 0;
}

bool checkInvalidGeometry(const std::vector<Triangle>& triangles, const math::m4x4& identity) {
    const auto valid = makeScene(triangles, {identity});
    const auto rejects = [&](const ray_geometry::SceneBVH& scene, std::string_view name) {
        if (BuildWorldSunBounds(scene, {&identity, 1}, math::v3{0, 1, 0}).empty()) return true;
        std::cerr << "Unexpected bounds for " << name << " lo/hi bits";
        for (int k = 0; k < 3; ++k)
            std::cerr << ' ' << std::hex << std::bit_cast<u32>(scene.top.front().lo[k]) << '/'
                      << std::bit_cast<u32>(scene.top.front().hi[k]);
        std::cerr << std::dec << '\n';
        return false;
    };
    bool passed = true;
    for (int k = 0; k < 3; ++k) {
        for (u32 bits : {0x7fc00000u, 0x7f800000u, 0xff800000u}) {
            auto bad = valid;
            bad.top.front().lo[k] = std::bit_cast<float>(bits);
            passed &= rejects(bad, "nonfinite root minimum");
            bad = valid;
            bad.top.front().hi[k] = std::bit_cast<float>(bits);
            passed &= rejects(bad, "nonfinite root maximum");
        }
        auto reversed = valid;
        std::swap(reversed.top.front().lo[k], reversed.top.front().hi[k]);
        passed &= rejects(reversed, "reversed root bounds");
    }
    auto bad = valid;
    const auto leaf = valid.bottom.front();
    bad.bottom.assign(8, leaf); // Unrelated nodes must not mask a repeated child.
    bad.bottom[0].links[3] = 0;
    bad.bottom[0].links[0] = 1;
    bad.bottom[0].links[1] = 1;
    passed &= rejects(bad, "duplicate child");
    bad.bottom[0].links[1] = 2;
    bad.bottom[2].links[3] = 0;
    bad.bottom[2].links[0] = 1;
    bad.bottom[2].links[1] = 0;
    passed &= rejects(bad, "indirect cycle");
    return passed;
}

bool checkExpandedTableBudget(const math::m4x4& identity) {
    // A small shared BLAS expands beyond the projected-record budget while
    // visiting only a few cells per triangle and storing few references.
    const Triangle tiny{Point{.43f, .4f, .43f}, Point{.4301f, .4f, .43f}, Point{.43f, .4f, .4301f}};
    const std::vector<math::m4x4> transforms(129, identity);
    auto scene = makeScene(std::vector<Triangle>(4096, tiny), transforms);
    for (int k = 0; k < 3; ++k) {
        scene.top.front().lo[k] = -2.f;
        scene.top.front().hi[k] = 2.f;
    }
    if (BuildWorldSunBounds(scene, transforms, math::v3{0, 1, 0}).empty()) return true;
    std::cerr << "Projected scratch budget failed to reject instance expansion\n";
    return false;
}

// One cell sees all four leaves, its neighbor only the first pair. A
// vertical sun also exercises both parallel slab axes.
bool checkStaticSiblings(const math::m4x4& identity) {
    const Triangle left{Point{-.5f, 1, 0}, Point{.1f, 1, 0}, Point{0, 1, .5f}};
    const Triangle right{Point{-.1f, 2, 0}, Point{.5f, 2, 0}, Point{0, 2, .5f}};
    const Triangle front{Point{.01f, 3, 0}, Point{.05f, 3, 0}, Point{.02f, 3, .05f}};
    const Triangle back{Point{.01f, 4, 0}, Point{.05f, 4, 0}, Point{.02f, 4, .05f}};
    auto scene = makeScene({left, right, front, back}, {identity});
    scene.bottom.push_back(makeScene({left, right}, {identity}).bottom.front());
    scene.bottom.push_back(makeScene({front, back}, {identity}).bottom.front());
    for (u32 i = 0; i < 3; ++i) {
        auto& node = scene.bottom[i];
        node.links[0] = 2*i + 1;
        node.links[1] = 2*i + 2;
        node.links[3] = 0;
    }
    for (const auto& t : {left, right, front, back}) {
        scene.bottom.push_back(makeScene({t}, {identity}).bottom.front());
        scene.bottom.back().links[2] = u32(scene.bottom.size()) - 4;
    }
    const u32 slots[]{0};
    const auto cells = BuildWorldSunCells(scene, slots, math::v3{0,1,0}, math::v3{0,0,0});
    auto one = [&](int row, u32 node, float depth) {
        const u32 span = cells.at(16 + 2 * (row * 512 + 256));
        const u32 first = span >> 6;
        return (span & 63u) == 1 && cells.at(first + 1) == node &&
               std::bit_cast<float>(cells.at(first)) >= depth;
    };
    // The two small leaves also share a point-light cone. Its nearest
    // entry must reference their parent, not just one of the blockers.
    const auto point = BuildWorldPointCells(scene, slots, math::v3{.03f,10,.025f}, 12.f);
    const u32 down = point.at(2 * ((3 * 128 + 64) * 128 + 64));
    return (down & 31u) != 0 && point.at(down >> 5) == 2 &&
           one(252, 3, 1) && one(255, 1, 2) && one(256, 0, 4) && one(260, 4, 2);
}

// A single vertical stack exercises both limits without allocating a grid
// per boundary case. For +Y sunlight the projected columns follow +Z and
// rows follow +X. Higher layers arrive last, forcing sorted-list eviction.
bool checkSunCellContinuation(const math::m4x4& identity) {
    constexpr u32 layers = 128;
    constexpr u32 counts[]{128, 127, 126, 64, 63, 62};
    const auto height = [](u32 owner) { return float(owner + 1) / 16.f; };
    std::vector<ray_geometry::InstanceInput> instances;
    for (u32 owner = 0; owner < layers; ++owner) {
        u32 width = 0;
        while (width < std::size(counts) && owner >= layers - counts[width]) ++width;
        const float z = (float(width) - .5f) / 16.f, y = height(owner);
        // Only the 64th and 127th entries cover the two probe rays below.
        const float left = owner == 64 ? -.125f : -.025f;
        const float right = owner == 1 ? .125f : .025f;
        Triangle triangle{Point{left, y, z}, Point{right, y, z}, Point{0, y, -.125f}};
        if (owner & 1u) std::swap(triangle[0], triangle[1]); // Two-sided blockers.
        auto mesh = makeMesh({triangle});
        mesh->geometry_digest += owner;
        instances.push_back({mesh, identity, owner});
    }
    ray_geometry::SceneBVH scene;
    if (!scene.Build(instances)) return false;
    u32 slots[layers];
    for (u32 i = 0; i < layers; ++i) slots[scene.instances[i].instance_id] = i;
    const auto sun = BuildWorldSunCells(scene, slots, math::v3{0,1,0}, math::v3{0,0,0});
    if (sun.size() < 16 || sun[15] != 1) return false;
    auto cell = [](u32 row, u32 column) { return 16 + 2 * (512 * row + column); };
    auto depth = [&](u32 word) { return std::bit_cast<float>(sun.at(word)); };
    auto upper = [&](u32 word, u32 rank) {
        const float h = height(layers - rank);
        return depth(word) >= h && depth(word) < h + .03125f;
    };
    auto check = [&](u32 index, u32 count) {
        const u32 span = sun.at(index), first = span >> 6;
        if ((span & 63u) != std::min(count, 63u)) return false;
        // An old reader must still fall back at or below the 64th layer.
        if (count > 63 ? !upper(index + 1, 64) : depth(index + 1) >= 0) return false;
        if (count >= 63) {
            if (sun.at(first - 2) != std::min(count - 63, 63u)) return false;
            if (count > 126 ? !upper(first - 1, 127) : depth(first - 1) >= 0) return false;
        }
        u32 at = first;
        for (u32 k = 0; k < std::min(count, 126u); ++k) {
            // The continuation starts its own group even though 63 % 8 != 0.
            if ((k % 63) % 8 == 0 && !upper(at++, k + 1)) return false;
            const u32 owner = layers - 1 - k;
            const u32 node = scene.instances[slots[owner]].root;
            if (sun.at(at++) != ((owner << 24) | node)) return false;
        }
        return true;
    };
    for (u32 column = 0; column < std::size(counts); ++column)
        if (!check(cell(256, 256 + column), counts[column])) return false;
    // The apex touches this cell at a single corner. The other cell is
    // inside a leaf box, but separated from the projected triangle.
    if (!check(cell(256, 253), layers) || (sun.at(cell(257, 254)) & 63u) != 0) return false;
    const Point up{0,1,0};
    auto blocker = [&](Point receiver, u32 owner) {
        ray_geometry::Hit hit{};
        return ray_geometry::Trace(scene, receiver.data(), up.data(), .00001f, 10.f, hit) == 1 &&
               hit.instance_id == owner;
    };
    return check(cell(255, 259), 64) && blocker({-.05f,0,.2f}, 64) && blocker({.05f,0,.08f}, 1);
}

// Sample known points on the original faces. The first two straddle the
// near/middle and middle/far seams for this oblique sun and offset anchor.
bool checkSlopedSunCells(const math::m4x4& identity) {
    const auto slope = [](float x) {
        return Triangle{Point{x - 1, .25f, 2.6f}, Point{x + 1, 1, 3.3f}, Point{x - .2f, -.8f, 3.5f}};
    };
    const Triangle faces[]{
        slope(22.f), slope(55.333f),
        {Point{-3, 3, -1}, Point{-1, 2, 1}, Point{-1, 2, 1.000005f}},
        {Point{4, 1, 11}, Point{5, 2, 11}, Point{4, 1, 12}}
    };
    std::vector<ray_geometry::InstanceInput> instances;
    for (u32 owner = 0; owner < std::size(faces); ++owner) {
        std::vector<Triangle> leaf{faces[owner]};
        if (owner == 3) leaf.push_back({Point{10, 1, 10}, Point{10, 2, 10}, Point{10, 1, 10}});
        instances.push_back({makeMesh(leaf), identity, owner});
    }
    ray_geometry::SceneBVH scene;
    if (!scene.Build(instances)) return false;
    u32 slots[std::size(faces)];
    for (u32 i = 0; i < scene.instances.size(); ++i) slots[scene.instances[i].instance_id] = i;
    const auto sun = BuildWorldSunCells(scene, slots, math::v3{.36f,.8f,-.48f}, math::v3{2,-1,3});
    const auto read = [&](u32 word) { return std::bit_cast<float>(sun.at(word)); };
    u32 levels[std::size(faces)]{};
    auto retained = [&](u32 owner, const Point& point) {
        Point projected{};
        for (u32 axis = 0; axis < 3; ++axis)
            for (u32 k = 0; k < 3; ++k)
                projected[axis] += (point[k] - read(k)) * read(3 + 3 * axis + k);
        u32 base = 0;
        for (u32 level = 0; level < 3; ++level) {
            const u32 side = level == 0 ? 512 : 256;
            const float x = projected[0] * read(base + 13) + side / 2;
            const float y = projected[1] * read(base + 13) + side / 2;
            if (x >= 0 && y >= 0 && x < side && y < side) {
                const u32 span = sun.at(base + 16 + 2 * (u32(y) * side + u32(x)));
                const u32 first = base + (span >> 6);
                const u32 root = scene.instances[slots[owner]].root;
                levels[owner] |= 1u << level;
                // The fixtures have disjoint projections and one leaf apiece.
                return (span & 63u) == 1 && sun.at(first + 1) == ((owner << 24) | root) &&
                       read(first) >= projected[2];
            }
            if (!sun.at(base + 14)) return false;
            base += sun.at(base + 14);
        }
        return false;
    };
    for (u32 owner = 0; owner < std::size(faces); ++owner) {
        const auto& t = faces[owner];
        // Include all three vertices, each edge and the interior.
        for (int i = 0; i <= 16; ++i) for (int j = 0; j <= 16 - i; ++j) {
            Point point{};
            for (u32 k = 0; k < 3; ++k)
                point[k] = (t[0][k] * (16 - i - j) + t[1][k] * i + t[2][k] * j) / 16.f;
            if (!retained(owner, point)) return false;
        }
    }
    // Inside each box but off both faces. A needle or one degenerate
    // sibling disables the projected-plane shortcut for the whole leaf.
    return levels[0] == 0b011 && levels[1] == 0b110 &&
           retained(2, {-2.9f, 2.1f, .9f}) && retained(3, {7, 1.5f, 10.5f});
}

bool checkPointCellOverflow(const std::vector<Triangle>& triangles, const math::m4x4& identity) {
    u32 slots[64];
    const auto scene = makeScene({triangles.back()}, std::vector<math::m4x4>(std::size(slots), identity));
    for (u32 i = 0; i < scene.instances.size(); ++i) slots[scene.instances[i].instance_id] = i;
    auto point = BuildWorldPointCells(scene, slots, math::v3{0,1,0}, 2.f);
    const u32 downward = 2 * ((3 * 128 + 64) * 128 + 64);
    if (point.size() <= downward + 1) return false;
    if ((point[downward] & 31u) != 31u) return false;
    const u32 extra = point.at((point[downward] >> 5) - 1);
    if ((extra & 255u) != 54u || (extra >> 24) >= 128u || (point[downward+1] >> 24) >= 128u)
        return false;

    // Inside every box, all six faces overflow. The compact table must
    // keep the first 30 candidates and flag possible blockers from depth 0.
    const auto compact = BuildWorldPointCells(scene, slots, math::v3{0,.58f,0}, 2.f);
    const auto reused = BuildWorldPointCells(scene, slots, math::v3{0,.58f,0}, 2.f, nullptr, std::move(point));
    constexpr u32 cells = 6 * 128 * 128;
    return reused == compact && compact.size() == cells * 32 && (compact[downward] & 31u) == 30u &&
           (compact[downward+1] >> 24) == 0 && (compact[2*cells-2] >> 5) + 30 == compact.size();
}

bool checkTriangleLists(std::string_view name, const std::vector<Triangle>& triangles,
                        const std::vector<math::m4x4>& transforms, math::v3 direction,
                        int edgeSamples, bool requireDense = false) {
    const auto scene = makeScene(triangles, transforms);
    const auto grid = BuildWorldSunBounds(scene, transforms, direction);
    if (grid.size() < headerSize) throw std::runtime_error("Could not build projected bounds");
    const auto& box = scene.top.front();
    Coverage coverage{};
    std::mt19937 random(921738);
    std::uniform_real_distribution<float> uniform(0, 1);
    for (int i = 0; i < 40000; ++i) {
        Point receiver{};
        for (int j = 0; j < 3; ++j)
            receiver[j] = box.lo[j] - .25f + uniform(random) * (.5f + box.hi[j] - box.lo[j]);
        checkReceiver(name, grid, scene, receiver, coverage);
    }

    // Sample both sides of BC by perturbing the opposite barycentric weight.
    // Every fourth ray spans a larger region, including the other two edges.
    for (int i = 0; i < edgeSamples; ++i) {
        const auto& t = triangles[random() % triangles.size()];
        const float v = uniform(random);
        const float radius = i % 4 == 0 ? 1.f : .0001f;
        const float u = (2 * uniform(random) - 1) * radius;
        Point p{};
        for (int j = 0; j < 3; ++j) p[j] = u * t[0][j] + v * t[1][j] + (1 - v - u) * t[2][j];
        p = transformPoint(transforms[random() % transforms.size()], p);
        const float distance = uniform(random) * 1.9f + .1f;
        for (int j = 0; j < 3; ++j) p[j] -= grid[2][j] * distance;
        checkReceiver(name, grid, scene, p, coverage);
    }
    const auto& samples = coverage.samples;
    std::cout << name << " bounds-clear=" << samples[BoundsClear] << " bounds-blocked=" << samples[BoundsBlocked]
              << " triangle-clear=" << samples[TriangleClear] << " triangle-blocked=" << samples[TriangleBlocked]
              << " ambiguous=" << samples[Ambiguous] << " dense=" << samples[Dense] << " outside=" << samples[Outside]
              << " largest-list=" << coverage.largestList << " wrong=" << coverage.mismatches << '\n';
    return coverage.mismatches == 0 && samples[TriangleClear] > 0 && samples[TriangleBlocked] > 0 &&
           samples[Ambiguous] > 0 && (!requireDense || samples[Dense] > 0);
}
} // namespace

int main() {
    std::vector<Triangle> triangles{
        {Point{-1, .1f, -1}, Point{1, .7f, -1}, Point{1, .8f, 1}},
        {Point{-1, .1f, -1}, Point{1, .8f, 1}, Point{-1, .2f, 1}},
        {Point{-.013f, .95f, -1.5f}, Point{.003f, 1.05f, 1.6f}, Point{.008f, 1.15f, 1.59f}},
    };
    const auto identity = pose(0, {0, 0, 0}, {1, 1, 1});
    const auto rotated = pose(.431f, {-1, .3f, 1.2f}, {1.4f, .7f, 1.2f});
    bool passed = checkShaderProbes(identity);
    if (!passed) std::cerr << "Sun shader CPU probe mismatch\n";
    passed &= checkBoundsOnly(triangles, identity);
    passed &= checkInvalidGeometry(triangles, identity);
    passed &= checkExpandedTableBudget(identity);
    for (const math::v3 direction : {math::v3{0, -.5f, 0}, math::v3{.12f, .97f, -.22f}, math::v3{1, .02f, .001f}}) {
        passed &= checkTriangleLists("overlap-two-instances", triangles, {identity, rotated}, direction, 50000);
    }

    for (int i = 0; i < 132; ++i) {
        const float layer = i * .002f;
        triangles.push_back({Point{-.034f, .31f + layer, -.03f}, Point{.038f, .32f + layer, -.017f},
                             Point{.016f, .33f + layer, .043f}});
    }
    passed &= checkStaticSiblings(identity);
    if (!checkSunCellContinuation(identity)) {
        std::cerr << "Static sun projection or continuation mismatch\n";
        passed = false;
    }
    if (!checkSlopedSunCells(identity)) {
        std::cerr << "Static sun cell lost a sloped or grazing blocker\n";
        passed = false;
    }
    passed &= checkPointCellOverflow(triangles, identity);
    passed &= checkTriangleLists("dense", triangles, {identity}, math::v3{0, 1, 0}, 50000, true);

    for (float width : {.000002f, .00001f, .00007f, .0003f}) {
        const std::vector<Triangle> needles{
            {Point{-1, .01f, -1}, Point{1, .1f, .84f}, Point{1 - width, .1f, .84f + width}},
            {Point{-1.1f, -.4f, -1.2f}, Point{-1.f, -.4f, -1.1f}, Point{-.95f, -.3f, -1.15f}},
        };
        std::cout << "width=" << width << ' ';
        passed &= checkTriangleLists("needle", needles, {identity}, math::v3{0, 1, 0}, 170000);
    }
    return passed ? 0 : 1;
}

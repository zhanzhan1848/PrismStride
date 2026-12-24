#pragma once
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/Scene/WorldSunBounds.h"
#include "Graphics/Utilities/GeometryFirstHit.h"
#include <array>
#include <bit>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace prism::graphics::test_sun {
using Probe = std::array<float, 4>; // xyz = receiver, w = expected visibility (CPU only)
static_assert(sizeof(Probe) == 16);

// Two overlapping faces one half-cell apart in projection and two needles.
// The higher face misses some receivers whose rays hit the second candidate.
// Each needle requires testing the original triangle in its instance.
inline ray_geometry::SceneBVH buildScene(const math::m4x4& world) {
    constexpr float vertices[][3] = {
        {-1,-1,1}, {1,-1,1}, {-1,1,1},
        {-1,-1,2}, {.99609375f,-1,2}, {-1,.99609375f,2},
        {.75f,.125f,1.5f}, {.750244140625f,.125f,1.5f}, {.75f,.75f,1.5f},
        {.5f,.125f,1.5f}, {.500244140625f,.125f,1.5f}, {.5f,.75f,1.5f}
    };
    constexpr u32 indices[] = {0,1,2, 3,4,5, 6,7,8, 9,10,11};
    rhi::RHIMeshAsset mesh{};
    mesh.num_vertices = std::size(vertices);
    mesh.num_indices = std::size(indices);
    mesh.index_size = sizeof(u32);
    mesh.position_buffer.resize(sizeof(vertices));
    mesh.index_buffer.resize(sizeof(indices));
    std::memcpy(mesh.position_buffer.data(), vertices, sizeof(vertices));
    std::memcpy(mesh.index_buffer.data(), indices, sizeof(indices));
    const ray_geometry::InstanceInput instances[] = {{ray_geometry::BuildMeshBLAS(mesh), world, 0}};
    ray_geometry::SceneBVH scene;
    if (!scene.Build(instances)) throw std::runtime_error("Sun grid fixture BVH");
    return scene;
}

inline constexpr Probe valid[] = {
    {-.5f,-.125f,0,0}, {-.5f,-.125f,3,1}, // both depth certificates
    {-.5f,-.125f,2,-1}, {2,0,0,-1},       // endpoint and outside the grid
    {.128f,-.129f,0,0}, {.128f,-.129f,1.5f,1}, {.128f,-.127f,0,1},
    {.128f,-.128f,0,0},                   // exactly on the lower edge
    {.75006f,.25f,0,0}, {.7505f,.25f,0,1}, {.50006f,.25f,0,0}
};

template<class Dispatch, class Shader>
void verify(Dispatch dispatch, const Shader& shader) {
    const auto world = rhi::math::MatrixIdentity();
    const auto scene = buildScene(world);
    auto grid = BuildWorldSunBounds(scene, {&world, 1}, math::v3{0,0,1});
    if (grid.size() <= kWorldSunGridRecords) throw std::runtime_error("Missing sun candidate table");

    auto run = [&](const char* name, std::span<const Probe> probes) {
        // Same prefix as StandardRenderPipeline::SunInfo, followed by CPU records.
        constexpr size_t prefix = sizeof(u32) * 4 + sizeof(math::m4x4) * 4;
        static_assert(prefix == 272);
        std::vector<u8> upload(prefix + grid.size() * sizeof(grid[0]));
        std::memcpy(upload.data() + prefix, grid.data(), upload.size() - prefix);
        const auto raw = dispatch(scene, probes.data(), probes.size_bytes(), probes.size() * sizeof(s32),
                                  static_cast<u32>(probes.size()), shader, upload);
        if (raw.size() != probes.size() * sizeof(s32)) throw std::runtime_error("Sun grid readback size");
        for (size_t i = 0; i < probes.size(); ++i) {
            s32 value;
            std::memcpy(&value, raw.data() + i * sizeof(value), sizeof(value));
            const auto expected = static_cast<s32>(probes[i][3]);
            if (value != expected) throw std::runtime_error(
                std::string("Sun grid ") + name + " probe " + std::to_string(i) +
                " expected " + std::to_string(expected) + " got " + std::to_string(value));
        }
    };
    run("full", valid);

    // Corrupt independent cells in one upload. Each would otherwise block.
    const u32 indices = std::bit_cast<u32>(grid[4][3]);
    const u32 originals = std::bit_cast<u32>(grid[2][3]);
    auto range = [&](const Probe& p, float count) -> WorldSunBounds::value_type& {
        // For +Z the two projection axes are exactly +X and +Y.
        const u32 x = u32((p[0] - grid[4][0] - grid[0][3]) / grid[3][0]);
        const u32 y = u32((p[1] - grid[4][1] - grid[1][3]) / grid[3][1]);
        auto& r = grid.at(kWorldSunGridRecords + x + y * kWorldSunGridSide);
        if (r[1] != count) throw std::runtime_error("Unexpected sun cell coverage");
        return r;
    };
    auto firstId = [&](const Probe& p, float count) -> float& {
        const u32 start = std::bit_cast<u32>(range(p, count)[0]);
        return grid.at(indices + start / 4)[start % 4];
    };
    Probe bad[] = {
        {.032f,-.033f,0,-1}, {.064f,-.065f,0,-1}, {.096f,-.097f,0,-1},
        {.128f,-.129f,0,-1}, {.160f,-.161f,0,-1}, {.192f,-.193f,0,-1},
        {.75006f,.25f,0,-1}, {.50006f,.25f,0,-1}
    };
    range(bad[0], 2)[0] = -1.f; // dense cell sentinel
    range(bad[1], 2)[1] = 129.f;
    range(bad[2], 2)[1] = 1.5f;
    range(bad[3], 2)[0] = std::bit_cast<float>((originals - indices) * 4u - 1u);
    range(bad[4], 2)[0] = std::bit_cast<float>(0x40000000u);
    firstId(bad[5], 2) = std::bit_cast<float>(~0u);
    for (u32 lane = 0; lane < 2; ++lane) {
        const u32 id = std::bit_cast<u32>(firstId(bad[6 + lane], 1));
        grid.at(originals + id / 2)[(id % 2) * 2 + lane] = std::bit_cast<float>(~0u);
    }
    run("invalid ranges, indices and original IDs", bad);

    grid.resize(kWorldSunGridRecords);
    grid[2][3] = grid[4][3] = 0.f;
    const Probe depths[] = {valid[0], valid[1], bad[3], bad[6]};
    run("depth only", depths);
    grid.pop_back();
    const Probe truncated[] = {{-.5f,-.125f,0,-1}, {-.5f,-.125f,3,-1}, bad[3], bad[6]};
    run("truncated depth grid", truncated);
}
} // namespace prism::graphics::test_sun

#include "Graphics/Nanite/MeshletSynthesis.h"

#include <cstdio>
#include <cstring>

using namespace primal::graphics::nanite;
using primal::graphics::rhi::RHIMeshAsset;

namespace {
int failures = 0;

void check(bool ok, const char* test, u32 width) {
    if (!ok) {
        std::fprintf(stderr, "[MeshletSynthesis] FAIL %s (index bytes=%u)\n", test, width);
        ++failures;
    }
}

template<class Index>
RHIMeshAsset makeMesh(u32 triangles) {
    // The centroid is exactly zero and the radius is five. Local IDs differ from global IDs.
    constexpr float positions[] = {3, 4, 0, -3, 0, 0, 0, -4, 0};
    constexpr Index indices[] = {2, 0, 1};
    RHIMeshAsset asset{};
    asset.num_vertices = 3;
    asset.num_indices = triangles * 3;
    asset.index_size = sizeof(Index);
    asset.position_buffer.resize(sizeof(positions));
    std::memcpy(asset.position_buffer.data(), positions, sizeof(positions));
    asset.index_buffer.resize(triangles * sizeof(indices));
    for (u32 i = 0; i < triangles; ++i)
        std::memcpy(asset.index_buffer.data() + i * sizeof(indices), indices, sizeof(indices));
    return asset;
}

template<class Index>
void runCases() {
    constexpr u32 width = sizeof(Index);
    SynthesizedMeshlets out;
    const auto reject = [&](const RHIMeshAsset& asset, const char* test) {
        // A failed retry must clear all three outputs from the previous asset.
        out.meshlets.emplace_back();
        out.meshlet_vertices.push_back(17);
        out.meshlet_triangles.push_back(9);
        SynthesizeMeshlets(asset, out);
        check(out.meshlets.empty() && out.meshlet_vertices.empty() && out.meshlet_triangles.empty(), test, width);
    };

    reject({}, "empty asset");
    auto asset = makeMesh<Index>(1);
    asset.num_indices = 0;
    reject(asset, "empty index list");
    asset.num_indices = 3;
    asset.num_vertices = 0;
    reject(asset, "empty vertex list");
    asset.num_vertices = 3;
    asset.index_size = 3;
    reject(asset, "unsupported index size");
    asset.index_size = width;
    asset.index_buffer.resize(4 * width);
    asset.num_indices = 4;
    reject(asset, "incomplete triangle");
    asset.num_indices = width == 2 ? 0x80000001u : 0x40000002u;
    reject(asset, "declared index byte count exceeds 32 bits");
    asset.num_indices = 3;
    asset.index_buffer.resize(3 * width - 1);
    reject(asset, "truncated index buffer");
    asset = makeMesh<Index>(1);
    asset.position_buffer.resize(asset.position_buffer.size() - 1);
    reject(asset, "truncated position buffer");

    // The first meshlet has already been finalized before the invalid last triangle.
    asset = makeMesh<Index>(kMeshletMaxTriangles + 2);
    const Index invalid = 3;
    auto* last = asset.index_buffer.data() + asset.index_buffer.size() - width;
    std::memcpy(last, &invalid, width);
    reject(asset, "out-of-range vertex after a complete meshlet");

    const Index restored = 1;
    std::memcpy(last, &restored, width);
    SynthesizeMeshlets(asset, out);
    check(out.meshlets.size() == 2 && out.meshlet_vertices.size() == 6 &&
          out.meshlet_triangles.size() == asset.num_indices, "valid retry sizes", width);
    if (out.meshlets.size() != 2) return;
    for (u32 i = 0; i < 2; ++i) {
        const auto& m = out.meshlets[i];
        check(m.vertex_offset == i * 3 && m.vertex_count == 3 &&
              m.triangle_offset == i * kMeshletMaxTriangles * 3 &&
              m.triangle_count == (i ? 2u : kMeshletMaxTriangles), "meshlet split and offsets", width);
        check(m.center[0] == 0.f && m.center[1] == 0.f && m.center[2] == 0.f &&
              m.radius == 5.f && m.cone_cutoff == 1.f, "bounds and conservative cone", width);
    }
    for (u32 i = 0; i < out.meshlet_vertices.size(); ++i)
        check(out.meshlet_vertices[i] == (i + 2) % 3, "global vertex order", width);
    for (u32 i = 0; i < out.meshlet_triangles.size(); ++i)
        check(out.meshlet_triangles[i] == i % 3, "local triangle order", width);
}
} // namespace

int main() {
    runCases<u16>();
    runCases<u32>();
    if (failures) return 1;
    std::puts("[MeshletSynthesis] PASS uint16 uint32");
    return 0;
}

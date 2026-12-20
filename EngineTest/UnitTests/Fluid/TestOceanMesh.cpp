#ifdef NDEBUG
#undef NDEBUG
#endif

#include "Engine/Graphics/Fluid/OceanMesh.h"
#include <cassert>
#include <cmath>
#include <limits>

int main() {
    using namespace prism::graphics::fluid;
    OceanGridDesc desc{};
    desc.minX = -10.f;
    desc.maxX = 10.f;
    desc.minZ = -8.f;
    desc.maxZ = 8.f;
    desc.depthMeters = 25.f;
    desc.flowX = 1.25f;
    desc.resolution = 8;
    desc.waves.push_back({12.f, 0.5f, 1.f, 0.f, 0.2f, 0.1f});
    desc.waves.push_back({7.f, 0.2f, 0.3f, 1.f, 0.15f, 1.2f});

    OceanGridData first{};
    assert(BuildOceanGrid(desc, 2.5, first));
    assert(first.vertices.size() == 81);
    assert(first.indices.size() == 8u * 8u * 6u);
    assert(first.vertices.front().uv[0] == 0.f && first.vertices.front().uv[1] == 0.f);
    assert(first.vertices.back().uv[0] == 1.f && first.vertices.back().uv[1] == 1.f);
    for (const auto& vertex : first.vertices) {
        const float normal_length = std::sqrt(vertex.normal[0] * vertex.normal[0] +
            vertex.normal[1] * vertex.normal[1] + vertex.normal[2] * vertex.normal[2]);
        assert(std::isfinite(normal_length) && std::abs(normal_length - 1.f) < 1e-4f);
        assert(vertex.normal[1] > 0.f);
    }
    // First triangle is ordered to face +Y on the XZ plane.
    assert(first.indices[0] == 0 && first.indices[1] == 9 && first.indices[2] == 1);

    OceanGridData second{};
    assert(BuildOceanGrid(desc, 2.5, second));
    assert(first.indices == second.indices);
    for (size_t i = 0; i < first.vertices.size(); ++i) {
        assert(first.vertices[i].position == second.vertices[i].position);
        assert(first.vertices[i].normal == second.vertices[i].normal);
    }
    OceanGridData moved{};
    assert(BuildOceanGrid(desc, 4.0, moved));
    assert(first.vertices[40].position[1] != moved.vertices[40].position[1]);
    desc.baseY = 2.0f;
    OceanGridData elevated{};
    assert(BuildOceanGrid(desc, 2.5, elevated));
    assert(std::abs((elevated.vertices[40].position[1] - first.vertices[40].position[1]) - 2.f) < 1e-5f);
    OceanGridDesc calm = desc;
    calm.waves.clear();
    OceanGridData calmData{};
    assert(BuildOceanGrid(calm, 7.0, calmData));
    for (const auto& vertex : calmData.vertices) assert(vertex.position[1] == 2.f);
    OceanGridData preserved = first;
    assert(!BuildOceanGrid(desc, std::numeric_limits<double>::infinity(), first));
    assert(first.vertices.size() == preserved.vertices.size());
    assert(first.vertices[17].position == preserved.vertices[17].position);
    desc.resolution = 1;
    assert(!BuildOceanGrid(desc, 0.0, first));
    return 0;
}

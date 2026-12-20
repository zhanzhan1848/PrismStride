#include "EngineTest/IntegrationTests/DawnDeformedGeometry.h"
#include <iostream>

using namespace primal;
using namespace primal::tests::dawn_sponza;
namespace ray = primal::graphics::ray_geometry;

struct Vertex { float x, y, z; u32 color; };

static auto Build(std::span<const Vertex> vertices, std::span<const u32> indices) {
    graphics::rhi::RHIMeshAsset mesh{};
    mesh.num_vertices = u32(vertices.size());
    mesh.num_indices = u32(indices.size());
    mesh.index_size = 4;
    mesh.position_buffer.resize(12 * vertices.size());
    mesh.index_buffer.resize(indices.size_bytes());
    for (size_t i = 0; i < vertices.size(); ++i)
        std::memcpy(mesh.position_buffer.data() + i * 12, &vertices[i], 12);
    std::memcpy(mesh.index_buffer.data(), indices.data(), indices.size_bytes());
    return ray::BuildMeshBLAS(mesh);
}

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* name) {
        if (!ok) { ++failures; std::cerr << "FAIL " << name << '\n'; }
    };
    math::m4x4 identity{};
    for (u32 i = 0; i < 4; ++i) math::set_elem(identity, i, i, 1);
    auto translated = identity;
    math::set_elem(translated, 3, 0, 4);
    math::set_elem(translated, 3, 2, 7);
    Vertex orb[]{{-1,-1,1,0}, {1,-1,1,0}, {0,1,1,0}};
    const u32 one[]{0,1,2};
    // Deliberately reverse the spatial order so the builder permutes primitives.
    std::vector<Vertex> cloth;
    std::vector<u32> indices;
    for (float x : {8.f, 4.f, 0.f, -4.f}) for (auto v : orb) {
        indices.push_back(u32(cloth.size()));
        cloth.push_back({v.x + x, v.y, 3, ~0u});
    }
    ray::InstanceInput inputs[]{
        {Build(orb, one), translated, 7}, {Build(cloth, indices), identity, 19}, {Build(orb, one), identity, 3}
    };
    ray::SceneBVH scene;
    DeformedMesh meshes[]{
        {19, indices, std::as_bytes(std::span(cloth)), sizeof(Vertex), 0xff112233u},
        {3, one, {}, sizeof(Vertex)}
    };
    DeformedGeometry refit;
    if (!scene.Build(inputs) || !refit.Initialize(scene, meshes)) return 1;
    check(refit.FirstNode() == 1 && refit.FirstTriangle() == 1, "upload skips static mesh");
    const auto staticNode = scene.bottom.front();
    const auto staticTriangle = scene.triangles.front();
    auto trace = [&](float x, u32 owner, u32 primitive, float distance) {
        const float origin[]{x,0,0}, dir[]{0,0,1};
        ray::Hit hit;
        const int result = ray::Trace(scene, origin, dir, .001f, 20, hit);
        if (!owner) return result == 0;
        return result == 1 && hit.instance_id == owner && hit.triangle_id == primitive && hit.t == distance;
    };
    check(trace(0,3,0,1), "initial orb in built scene");
    scene.triangles[1].e1[3] = 17;
    scene.triangles[1].e2[3] = 23;
    check(refit.Refit(scene, meshes) && trace(0,19,2,3) && trace(4,19,1,3), "cloth with inactive orb");
    for (auto& v : cloth) { v.x += 20; v.z = 5; }
    meshes[1].vertices = std::as_bytes(std::span(orb));
    check(refit.Refit(scene, meshes) && trace(0,3,0,1) && trace(4,7,0,8), "activate orb and uncover translated static mesh");
    check(trace(28,19,0,5) && trace(16,19,3,5) && trace(8,0,0,0), "moved BLAS and TLAS with original IDs");
    check(scene.triangles[1].e1[3] == float(0x112234) && scene.triangles[1].e2[3] == 23 &&
          scene.triangles.back().e1[3] == 1, "dynamic rgb encoding and retained metadata");
    meshes[0].albedo = 0xffffff;
    meshes[1].vertices = {};
    check(refit.Refit(scene, meshes) && trace(0,0,0,0) && scene.triangles[1].e1[3] == 16777216.f,
          "reset removes orb and white stays representable");
    check(!std::memcmp(&staticNode, &scene.bottom.front(), sizeof(staticNode)) &&
          !std::memcmp(&staticTriangle, &scene.triangles.front(), sizeof(staticTriangle)), "static BLAS untouched");

    const u32 nanBits = 0x7fc00000u;
    std::memcpy(&cloth[0].x, &nanBits, sizeof(nanBits));
    check(!refit.Refit(scene, meshes), "reject nonfinite positions");
    cloth[0].x = 27;
    indices[0] = u32(cloth.size());
    check(!refit.Refit(scene, meshes), "reject invalid vertex index");
    indices[0] = 0;
    std::swap(meshes[0], meshes[1]);
    check(!refit.Refit(scene, meshes), "reject owner order change");
    std::swap(meshes[0], meshes[1]);
    check(refit.Refit(scene, meshes) && trace(28,19,0,5), "recover after bad input");
    const auto child = scene.top[0].links[0];
    scene.top[0].links[0] = ~0u;
    check(!refit.Initialize(scene, meshes) && !refit.Refit(scene, meshes), "reject invalid TLAS and clear prior state");
    scene.top[0].links[0] = child;
    scene.triangles[1].a[3] = std::bit_cast<float>(77u);
    check(!refit.Initialize(scene, meshes), "reject invalid original primitive");
    inputs[2].mesh = inputs[0].mesh;
    check(scene.Build(inputs) && !refit.Initialize(scene, meshes), "reject shared dynamic BLAS");
    return failures ? 1 : 0;
}

// CPU-only. No GPU, browser or published scene assets are required.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "EngineTest/IntegrationTests/DawnPlayWorld.h"
#include "EngineTest/IntegrationTests/DawnPlayCloth.h"
#include "Engine/Graphics/Utilities/GeometryFirstHit.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>

namespace sim = prism::simulation;
using World = prism::tests::dawn_sponza::DawnPlayWorld;
using prism::math::v3;
using prism::utl::vector;
using prism::graphics::ray_geometry::MeshBLAS;
constexpr float frame = 1.f / 60;
// Jolt allows a small penetration slop and CharacterVirtual uses skin padding.
constexpr float margin = .03f;

static void Add(World& world, const vector<v3>& points, const vector<u32>& indices,
                std::string_view diffusePath = {}) {
    prism::graphics::utl::BVH bvh;
    auto mesh = std::make_shared<MeshBLAS>();
    bvh.Build(points, indices);
    bvh.Export(mesh->nodes, mesh->triangles);
    world.AddMesh(mesh, diffusePath);
}

static void Quad(World& world, v3 origin, v3 a, v3 b, std::string_view diffusePath = {}) {
    const v3 points[]{origin, origin + a, origin + b, origin + a + b};
    const u32 indices[]{0, 2, 1, 2, 3, 1};
    Add(world, vector<v3>(points, points + 4), vector<u32>(indices, indices + 6), diffusePath);
}

static void Run(World& world, int frames, World::Input input = {}) {
    for (int i = 0; i < frames; ++i) assert(world.Update(frame, input));
}

static void Controls() {
    World world;
    assert(!world.Start(0));
    Quad(world, v3{-8, 0, -8}, v3{16, 0, 0}, v3{0, 0, 16});
    assert(world.Start(11));
    const auto& s = world.GetState();
    assert(sim::is_initialized() && sim::running());
    assert(s.feet.x == 0 && s.feet.z == 0 && s.grounded);
    assert(s.camera.x < -2 && s.camera.z > 0 && s.camera.y > 1.5f);
    assert(s.lamp == 1 && s.health == 100 && s.mana == 100);
    for (int level : {2, 0, 1}) {
        assert(world.Update(.1f, {.light = true}));
        assert(s.lamp == level);
    }
    const auto elapsed = sim::completed_fixed_steps();
    Run(world, 60, {.forward = 1, .right = 1});
    assert(sim::completed_fixed_steps() == elapsed + 60);
    assert(std::abs(std::hypot(s.feet.x, s.feet.z) - 2.4f) < .01f);
    assert(std::abs(s.feet.x - s.feet.z) < .001f);
    assert(world.Start(11));
    assert(world.Update(0, {.yawDelta = -prism::math::half_pi}));
    Run(world, 60, {.forward = 1});
    assert(std::abs(s.feet.x) < .01f && std::abs(s.feet.z - 2.4f) < .01f);
    assert(world.Update(frame, {.jump = true}));
    assert(!s.grounded && s.feet.y > 0);
    Run(world, 24);
    assert(s.feet.y > .9f);
    assert(world.Update(frame, {.jump = true})); // no mid-air extra jump
    Run(world, 34);
    assert(s.grounded && std::abs(s.feet.y) < margin);
    Run(world, 220, {.forward = 1});
    assert(std::abs(s.feet.z - (8 - World::kRadius)) < margin);
    Run(world, 450, {.forward = -1});
    assert(s.camera.y > World::kHeight && s.camera.z > -8);
    assert(std::cos(s.pitch) > 0);
    assert(std::abs(s.camera.y + (s.feet.z - s.camera.z) * std::tan(s.pitch) - s.feet.y - 1.22f) < .001f);
    Run(world, 100, {.forward = 1});
    assert(std::abs(s.pitch + .16f) < .001f); // collision lift releases without changing aim
}

static void ProjectileContacts() {
    World world;
    Quad(world, v3{-10, 0, -5}, v3{20, 0, 0}, v3{0, 0, 10});
    assert(world.Start(82));
    const auto& s = world.GetState();
    assert(world.Update(frame, {.throwOrb = true}));
    assert(world.Update(frame, {.throwOrb = true}));
    Run(world, 15);
    const auto gap = s.orbs[0].position - s.orbs[1].position;
    assert(std::hypot(gap.x, gap.y, gap.z) >= 2 * World::kOrbRadius - margin);
    assert(world.Start(82));
    assert(world.Update(frame, {.throwOrb = true}));
    bool falling = false, bounced = false;
    for (int i = 0; i < 480; ++i) {
        assert(world.Update(frame, {}));
        const auto& orb = s.orbs[0];
        assert(orb.position.y >= World::kOrbRadius - margin);
        assert(orb.position.x < 10 - World::kOrbRadius + margin);
        falling |= orb.velocity.y < -1;
        bounced |= falling && orb.velocity.y > 1;
    }
    assert(bounced && s.orbs[0].position.y < World::kOrbRadius + margin);
}

static void ObstaclesAndOrbs() {
    World world;
    using namespace sim::layers;
    assert(can_collide(kStatic, kSoftBody) && !can_collide(kStaticDetail, kSoftBody));
    assert(can_collide(kDynamic, kStaticDetail) && can_collide(kStaticDetail, kDynamic));
    Quad(world, v3{-5, 0, -5}, v3{10, 0, 0}, v3{0, 0, 10}, "models/Sponza/Sponza_Floor_diffuse.png");
    // Opposing inward-facing walls, behind the camera and ahead of the robot.
    // Both are detail meshes. Camera sweeps, the capsule and orbs must hit them.
    Quad(world, v3{-1, 0, -5}, v3{0, 0, 10}, v3{0, 4, 0}, "Sponza_Arch_diffuse.png");
    Quad(world, v3{2, 0, -5}, v3{0, 4, 0}, v3{0, 0, 10}, "Sponza_FlagPole_diffuse.png");
    assert(world.Start(117));
    const auto& s = world.GetState();
    assert(s.camera.x > -1 && s.camera.x < -.6f);
    assert(std::cos(s.pitch) > 0);
    assert(std::abs(s.camera.y + (s.feet.x - s.camera.x) * std::tan(s.pitch) - s.feet.y - 1.22f) < .001f);
    for (int i = 0; i < 6; ++i) {
        assert(world.Update(frame, {.throwOrb = true}));
        Run(world, 9);
        assert(s.orbCount == std::min(i + 1, 5) && s.mana == 100 - 20 * s.orbCount);
    }
    assert(s.orbs[0].color.x != s.orbs[1].color.x || s.orbs[0].color.y != s.orbs[1].color.y ||
           s.orbs[0].color.z != s.orbs[1].color.z);
    bool bounced = false;
    for (int f = 0; f < 360; ++f) {
        assert(world.Update(frame, {}));
        for (auto& orb : s.orbs) {
            assert(orb.position.y >= World::kOrbRadius - margin);
            assert(orb.position.x <= 2 - World::kOrbRadius + margin);
            assert(orb.position.x >= -1 + World::kOrbRadius - margin);
            assert(std::abs(orb.position.z) < 5);
            bounced |= orb.velocity.y > .5f;
        }
    }
    assert(bounced);
    assert(world.Update(frame, {.light = true}));
    const auto elapsed = sim::completed_fixed_steps();
    assert(world.Start(117)); // R resets the actor and all orbs in the same world.
    assert(s.orbCount == 0 && s.mana == 100 && s.lamp == 1);
    assert(sim::completed_fixed_steps() == elapsed && s.grounded);
    assert(std::abs(s.feet.x) < .001f && std::abs(s.feet.z) < .001f);
    Run(world, 120, {.forward = 1});
    assert(std::abs(s.feet.x - (2 - World::kRadius)) < margin);
    assert(world.Update(frame, {.throwOrb = true})); // wall closer than arm's length
    assert(s.orbs[0].position.x <= 2 - World::kOrbRadius + margin);
    Run(world, 60, {.forward = 1, .right = 1});
    assert(s.feet.x < 1.601f && s.feet.z > 1.5f);
}

// Optional local test. play_world_sponza.py streams the verified model, with
// the original vertex elements for meshes attached to the soft-body solver.
static void Sponza() {
    World world;
    std::vector<prism::tests::dawn_sponza::DawnPlayCloth> drapes;
    u32 counts[5];
    while (std::fread(counts, sizeof(u32), 5, stdin) == 5) {
        assert(counts[2] == 2 || counts[2] == 4);
        std::string diffusePath(counts[4], ' ');
        assert(std::fread(diffusePath.data(), 1, counts[4], stdin) == counts[4]);
        if (counts[3]) {
            prism::graphics::rhi::RHIMeshAsset m{};
            m.num_vertices = counts[0];
            m.num_indices = counts[1];
            m.index_size = counts[2];
            m.position_buffer.resize(m.num_vertices * 12);
            m.element_buffer.resize(m.num_vertices * counts[3]);
            m.index_buffer.resize(m.num_indices * m.index_size);
            for (auto* b : {&m.position_buffer, &m.element_buffer, &m.index_buffer})
                assert(std::fread(b->data(), 1, b->size(), stdin) == b->size());
            assert(drapes.emplace_back().Initialize(m));
            continue;
        }
        vector<v3> points(counts[0]);
        vector<u32> indices(counts[1]);
        for (auto& point : points) assert(std::fread(&point, sizeof(float), 3, stdin) == 3);
        for (auto& index : indices) assert(std::fread(&index, counts[2], 1, stdin) == 1);
        Add(world, points, indices, diffusePath);
    }
    const auto& s = world.GetState();
    for (float direction : {1.f, -1.f}) {
        assert(world.Start(7));
        assert(std::abs(s.feet.y + .025062f) < .0001f);
        Run(world, direction > 0 ? 50 : 70, {.right = direction});
        std::printf("Curtain reachable at (%.3f, %.3f, %.3f)\n", s.feet.x, s.feet.y, s.feet.z);
        assert(std::abs(s.feet.z - (direction > 0 ? 2.f : -2.8f)) < .05f);
        Run(world, 180, {.right = direction});
        assert(s.feet.z < 5.35f && s.feet.z > -6.05f && s.feet.y > -.026f);
        assert(world.Start(7));
        Run(world, 450, {.forward = direction});
        assert(std::abs(s.feet.x) > 10 && s.feet.x > -13.9f && s.feet.x < 12.63f);
    }
    assert(world.Start(7));
    Run(world, 30, {.forward = 1});
    Run(world, 90, {.right = 1});
    assert(s.feet.z < 1.4f); // first vase and stone column

    assert(drapes.size() == 18 && world.Start(7));
    for (auto& cloth : drapes) assert(cloth.Start());
    assert(world.Update(frame, {.yawDelta = -prism::math::half_pi, .throwOrb = true}));
    bool orbContact = false;
    for (int i = 0; i < 20; ++i) {
        assert(world.Update(frame, {}));
        sim::soft_contact_event contacts[128];
        while (const u32 count = sim::soft_drain_contacts(contacts, 128)) {
            for (u32 j = 0; j < count && !orbContact; ++j) {
                sim::body_transform pose{};
                if (!sim::body_get_transform(contacts[j].rigid_body, pose)) continue;
                const v3 d = pose.position - s.orbs[0].position;
                orbContact = std::hypot(d.x, d.y, d.z) < .001f;
            }
        }
    }
    assert(orbContact);
    assert(world.Start(7)); // keep the registered cloth bodies
    Run(world, 52, {.right = 1});
    float peak = 0;
    for (auto& cloth : drapes) {
        assert(cloth.Update());
        for (const auto& v : cloth.Vertices()) {
            if (std::abs(v.x) < .25f && v.y < 1.5f && v.z > 1 && v.z < 3.5f)
                peak = std::max(peak, v.z);
        }
    }
    std::printf("Jolt orb contact, 18 active drapes, curtain at robot Z=%.3f m\n", peak);
    assert(peak > 2.35f); // +Z curtain has a rest maximum of 2.135 m
}

int main(int argc, char**) {
    Controls();
    ProjectileContacts();
    assert(!sim::is_initialized());
    ObstaclesAndOrbs();
    if (argc > 1) Sponza();
    std::puts("DawnPlayWorld passed");
}

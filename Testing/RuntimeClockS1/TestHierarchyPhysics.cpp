#include "Components/Entity.h"
#include "Components/Transform.h"
#include "EngineAPI/GameEntity_impl.h"
#include "Simulation/SimulationAPI.h"

#include <cmath>
#include <cstdio>

using namespace prism;
namespace sim = prism::simulation;

namespace {
game_entity::entity make_entity(math::v3 p)
{
    transform::init_info t{};
    t.position[0] = p.x; t.position[1] = p.y; t.position[2] = p.z;
    t.rotation[3] = 1;
    game_entity::entity_info info{};
    info.transform = &t;
    return game_entity::create(info);
}

u64 make_body(game_entity::entity owner, sim::body_desc::mode mode)
{
    sim::body_desc body{};
    body.owner = owner;
    body.position = owner.position();
    body.m = mode;
    body.half_extents = {0.4f, 0.08f, 0.06f};
    body.layer = mode == sim::body_desc::mode::static_body ? sim::layers::kStatic : sim::layers::kDynamic;
    return sim::body_create(body);
}

bool near(math::v3 a, math::v3 b)
{
    return std::abs(a.x - b.x) < 2e-4f && std::abs(a.y - b.y) < 2e-4f && std::abs(a.z - b.z) < 2e-4f;
}

// Probe the off-center tip of this long, narrow box along its rotated X axis.
// An unrotated or stale broadphase proxy cannot satisfy both the hit and miss.
bool box_at(math::v3 p, float angle)
{
    const float c = std::cos(angle), s = std::sin(angle);
    math::v3 hit{}, normal{};
    math::v3 tip{p.x + 0.30f * c, p.y + 0.30f * s, p.z + 0.5f};
    if (!sim::raycast(tip, math::v3{0, 0, -1}, 0.6f, hit, normal) ||
        !near(hit, math::v3{tip.x, tip.y, p.z + 0.06f}) || !near(normal, math::v3{0, 0, 1})) return false;
    math::v3 outside{p.x - 0.30f * s, p.y + 0.30f * c, p.z + 0.5f};
    return !sim::raycast(outside, math::v3{0, 0, -1}, 0.6f, hit, normal);
}

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (false)
}

int main()
{
    sim::settings settings{};
    settings.gravity = {0, 0, 0};
    CHECK(sim::initialize(settings));
    sim::set_running(true);
    const auto door = make_entity(math::v3{3, 0, 0});
    const auto handle = make_entity(math::v3{2, 0, 0});
    const auto actuator = make_entity(math::v3{-2, 0, 2});
    const auto loose = make_entity(math::v3{1, 4, 5});
    CHECK(transform::set_parent(handle.get_id(), door.get_id(), false));
    CHECK(transform::set_parent(actuator.get_id(), door.get_id(), false));
    CHECK(transform::set_parent(loose.get_id(), door.get_id(), false));
    using Mode = sim::body_desc::mode;
    const auto handleBody = make_body(handle, Mode::static_body);
    const auto actuatorBody = make_body(actuator, Mode::kinematic);
    const auto looseBody = make_body(loose, Mode::dynamic);
    CHECK(handleBody && actuatorBody && looseBody && make_body(door, Mode::static_body));
    CHECK(sim::body_set_linear_velocity(looseBody, math::v3{0, 0, 1}));
    CHECK(box_at(handle.position(), 0) && box_at(actuator.position(), 0));

    for (int index = 1; index <= 4; ++index) {
        const float angle = index * 0.7853981634f;
        transform::component_cache change{};
        change.id = transform::transform_id{door.get_id()};
        change.rotation = {0, 0, std::sin(angle / 2), std::cos(angle / 2)};
        change.flags = transform::component_flags::rotation;
        transform::update(&change, 1);
        if (index % 2 == 0) sim::step_once();
        else sim::step(settings.fixed_dt);
        math::v3 h{3 + 2 * std::cos(angle), 2 * std::sin(angle), 0};
        math::v3 k{3 - 2 * std::cos(angle), -2 * std::sin(angle), 2};
        CHECK(box_at(h, angle) && box_at(k, angle));
        CHECK(near(handle.position(), h) && near(actuator.position(), k));
        sim::body_transform body{};
        CHECK(sim::body_get_transform(looseBody, body));
        CHECK(near(loose.position(), body.position));
        CHECK(std::abs(body.position.x - 4) < 1e-4f && body.position.z > 5);
        std::printf("step %d Jolt hit/miss + world poses: static %.5f %.5f, kinematic %.5f %.5f, dynamic z %.5f\n",
                    index, h.x, h.y, k.x, k.y, body.position.z);
    }

    // Explicit teleports update the child's local pose under its rotated parent.
    // Persistent kinematic velocity must still integrate across multiple substeps.
    CHECK(sim::body_set_transform(actuatorBody, math::v3{9, 7, 2}, math::v3{0, 0, 1.5707963268f}));
    CHECK(sim::body_set_linear_velocity(actuatorBody, math::v3{0, 1.2f, 0}));
    sim::step(2 * settings.fixed_dt);
    const math::v3 teleported{9, 7 + 2 * settings.fixed_dt * 1.2f, 2};
    CHECK(near(actuator.position(), teleported) && box_at(teleported, 1.5707963268f));

    // A moving dynamic parent's solved pose must also carry its nested collider,
    // including the final substep of a single host update.
    const auto latch = make_entity(math::v3{-1, 0, 0});
    CHECK(transform::set_parent(latch.get_id(), loose.get_id(), false));
    CHECK(make_body(latch, Mode::static_body));
    sim::step(2 * settings.fixed_dt);
    const auto parent = loose.position();
    const math::v3 expectedLatch{parent.x - 1, parent.y, parent.z};
    CHECK(near(latch.position(), expectedLatch) && box_at(expectedLatch, 0));

    sim::shutdown();
    for (auto entity : {latch, loose, actuator, handle, door}) game_entity::remove(entity.get_id());
    return 0;
}

#include "Components/Entity.h"
#include "Components/Transform.h"
#include "Simulation/SimulationAPI.h"
#include "EngineAPI/GameEntity_impl.h"
#include <cmath>
#include <cstdio>

using namespace prism;
namespace {
game_entity::entity make(math::v3 p)
{
    transform::init_info t{};
    t.position[0] = p.x; t.position[1] = p.y; t.position[2] = p.z;
    t.rotation[3] = 1.f;
    game_entity::entity_info info{};
    info.transform = &t;
    return game_entity::create(info);
}
bool near(math::v3 a, math::v3 b)
{
    return std::abs(a.x-b.x)<1e-4f && std::abs(a.y-b.y)<1e-4f && std::abs(a.z-b.z)<1e-4f;
}
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr,"%d: %s\n",__LINE__,#expr); return 1; } } while(false)
}
int main()
{
    const auto door = make(math::v3{3,0,0}), handle = make(math::v3{1,0,0}), tip = make(math::v3{0,1,0});
    CHECK(transform::set_parent(handle.get_id(),door.get_id(),false));
    CHECK(transform::set_parent(tip.get_id(),handle.get_id(),false));
    CHECK(!transform::set_parent(door.get_id(),tip.get_id(),true));
    transform::component_cache change{};
    change.id = transform::transform_id{door.get_id()};
    constexpr float half = 0.70710678118f;
    change.rotation = {0,0,half,half};
    change.scale = {2,1,1};
    change.flags = transform::component_flags::rotation | transform::component_flags::scale;
    transform::update(&change,1);
    CHECK(near(handle.position(),math::v3{3,2,0}));
    CHECK(near(tip.position(),math::v3{2,2,0}));

    change.id = transform::transform_id{handle.get_id()};
    change.flags = transform::component_flags::rotation;
    transform::update_local(change);
    CHECK(near(handle.scale(),math::v3{1,2,1}));
    change.flags = transform::component_flags::scale;
    change.scale = handle.scale();
    transform::update(&change,1);
    CHECK(near(handle.scale(),math::v3{1,2,1}));
    change.flags = transform::component_flags::position;
    change.position = {5,8,4};
    transform::update(&change,1);
    CHECK(near(handle.position(),change.position));
    auto before_tip = tip.position();
    const auto other = make(math::v3{77,9,-3});
    CHECK(transform::set_parent(handle.get_id(),other.get_id(),true));
    CHECK(near(tip.position(),before_tip));
    game_entity::remove(other.get_id());
    CHECK(near(tip.position(),before_tip));
    CHECK(near(handle.position(),change.position));
    CHECK(!transform::set_parent(handle.get_id(),other.get_id(),false));

    // Allocate the child's body first to force world-pose writes out of graph order.
    CHECK(transform::set_parent(handle.get_id(),door.get_id(),true));
    simulation::settings settings{};
    settings.gravity = math::v3{0,0,0};
    CHECK(simulation::initialize(settings));
    simulation::body_desc body{};
    body.owner = handle;
    body.position = math::v3{-5,3,0};
    body.orientation_euler = math::v3{0,0,1.57079633f};
    CHECK(simulation::body_create(body));
    body.owner = door;
    body.position = math::v3{11,9,6};
    body.orientation_euler = math::v3{0,0,0};
    CHECK(simulation::body_create(body));
    simulation::step_once();
    CHECK(near(handle.position(),math::v3{-5,3,0}));
    CHECK(near(door.position(),math::v3{11,9,6}));
    CHECK(std::abs(handle.rotation().z-half)<1e-4f);
    simulation::shutdown();
    game_entity::remove(tip.get_id());
    game_entity::remove(handle.get_id());
    game_entity::remove(door.get_id());
    return 0;
}

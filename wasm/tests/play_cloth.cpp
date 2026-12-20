// Standalone CPU integration test. Link against Engine with PRIMAL_ENABLE_SOFT_BODY.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "EngineTest/IntegrationTests/DawnPlayCloth.h"
#include <cassert>
#include <cmath>
#include <cstdio>

using prism::graphics::rhi::RHIMeshAsset;
using prism::tests::dawn_sponza::DawnPlayCloth;

namespace {
constexpr u32 columns = 27, rows = 29;
namespace sim = prism::simulation;
constexpr float dt = 1.f / 60;

// Both engine vertex-element layouts. Use the same height, spacing, fold
// thickness and winding as a ground-level Sponza curtain.
RHIMeshAsset Sheet(u32 stride, u32 indexSize, float offset = 0) {
    RHIMeshAsset m{};
    m.num_vertices = columns * rows;
    m.num_indices = (columns-1)*(rows-1)*6;
    m.index_size = indexSize;
    m.position_buffer.resize(12*m.num_vertices);
    m.element_buffer.resize(stride*m.num_vertices);
    m.index_buffer.resize(indexSize*m.num_indices);
    u32 cursor = 0;
    for (u32 i = 0; i < m.num_vertices; ++i) {
        const u32 x = i % columns, y = i / columns;
        const float xyz[]{.1f*x - 1.3f + offset, .1f*y, 2.f + .09f*std::sin(1.f*x)};
        const float uv[]{float(x)/(columns-1), float(y)/(rows-1)};
        const u32 colorSigns = 0x03112233;
        std::memcpy(m.position_buffer.data()+12*i, xyz, sizeof(xyz));
        std::memcpy(m.element_buffer.data()+i*stride, &colorSigns, 4);
        std::memcpy(m.element_buffer.data()+(i+1)*stride-8, uv, 8);
        if (x && y) {
            for (auto j : {i-columns-1, i-columns, i, i-columns-1, i, i-1}) {
                std::memcpy(m.index_buffer.data()+cursor*indexSize, &j, indexSize);
                ++cursor;
            }
        }
    }
    return m;
}

float MeanOffset(const DawnPlayCloth& cloth) {
    float sum = 0;
    for (auto& p : cloth.Vertices()) sum += p.z - (2.f + .09f*std::sin(p.u*(columns-1)));
    return sum / cloth.Vertices().size();
}

void InitializeWorld() {
    sim::settings config;
    config.fixed_dt = dt;
    assert(sim::initialize(config));
    sim::body_desc floor;
    floor.m = sim::body_desc::mode::static_body;
    floor.position = {0,-.13f,0};
    floor.half_extents = {10,.1f,10};
    floor.layer = sim::layers::kStatic;
    assert(sim::body_create(floor));
    sim::set_running(true);
}

void CheckBinding(const DawnPlayCloth& cloth) {
    const auto v = cloth.Vertices();
    assert(v.size() == rows*columns);
    for (u32 i = 0; i < v.size(); ++i) {
        const auto& p = v[i];
        assert(std::isfinite(p.x+p.y+p.z));
        assert(p.u == float(i%columns)/(columns-1) && p.v == float(i/columns)/(rows-1));
        assert((p.colorSigns & 0x01ffffff) == 0x01112233);
        if (i/columns == rows-1) {
            assert(std::abs(p.z - (2.f + .09f*std::sin(float(i%columns)))) < 1e-4f);
            assert(std::abs(p.y - 2.8f) < 1e-4f);
        }
    }
}

// The second sheet is driven only by the same wind and floor. Compare the
// deflections to separate rigid/soft interaction from ambient movement.
void Exercise(DawnPlayCloth& cloth, bool throwOrb) {
    DawnPlayCloth control;
    assert(control.Initialize(Sheet(20,4,4.f)));
    InitializeWorld();
    assert(cloth.Start() && control.Start());
    assert(std::abs(MeanOffset(cloth)) < .001f);
    for (int i = 0; i < 60; ++i) sim::step(dt);
    assert(cloth.Update() && control.Update());
    const float wind = MeanOffset(cloth);
    assert(wind > .01f && wind < .4f);
    CheckBinding(cloth);

    u64 player = 0, ball = 0;
    if (throwOrb) {
        sim::body_desc sphere;
        sphere.s = sim::body_desc::shape::sphere;
        sphere.half_extents = {.12f,.12f,.12f};
        sphere.position = {-.2f,1.25f,.58f};
        sphere.mass = .25f;
        sphere.friction = .55f;
        sphere.restitution = .56f;
        ball = sim::body_create(sphere);
        assert(ball && sim::body_set_linear_velocity(ball, {0,8.f*std::sin(.29f),8.f*std::cos(.29f)}));
    } else {
        sim::character_desc desc;
        desc.walk_speed = 2.4f;
        desc.create_inner_body = true;
        assert(sim::character_create_on_floor(desc, player) == sim::character_spawn_result::ready);
    }
    float peak = 0;
    bool ballHit = false;
    for (int i = 0; i < 75; ++i) {
        if (player) assert(sim::character_step(player, dt, 0, 1, false));
        sim::step(dt);
        sim::soft_contact_event events[64];
        const u32 count = sim::soft_drain_contacts(events, 64);
        for (u32 e = 0; e < count; ++e) ballHit |= ball && events[e].rigid_body == ball;
        if (i%2) continue;
        assert(cloth.Update() && control.Update());
        CheckBinding(cloth);
        for (u32 j = 0; j < rows*columns; ++j)
            peak = std::max(peak, cloth.Vertices()[j].z - control.Vertices()[j].z);
    }
    std::printf("Jolt Play cloth %s: wind=%.3fm, peak relative displacement=%.3fm\n",
        throwOrb ? "sphere" : "character", wind, peak);
    if (player) {
        assert(peak > .3f);
        assert(sim::character_remove(player));
    } else {
        assert(ballHit && peak > .01f);
        assert(sim::body_remove(ball));
    }
    control.Stop();
    cloth.Stop();
    assert(!cloth.Update());
    sim::shutdown();
}
} // namespace

int main() {
    assert(DawnPlayCloth::IsCloth("models/Sponza/Sponza_Curtain_Blue_diffuse.png"));
    assert(DawnPlayCloth::IsCloth("Sponza_Fabric_Red_diffuse.png"));
    assert(!DawnPlayCloth::IsCloth("Sponza_FlagPole_diffuse.png"));
    assert(!DawnPlayCloth::IsCloth("Sponza_Floor_diffuse.png"));
    DawnPlayCloth cloth;
    auto bad = Sheet(24, 2);
    bad.index_buffer[0] = bad.index_buffer[1] = 0xff;
    assert(!cloth.Initialize(bad));
    const auto caps = sim::soft_capabilities();
    assert(caps.backend == 1 && (caps.modes & 1) && caps.max_instances >= 18);
    assert(cloth.Initialize(Sheet(24,2)));
    assert(!cloth.Start()); // no simulation world
    Exercise(cloth, false);
    Exercise(cloth, true); // same cooked asset, fresh world
}

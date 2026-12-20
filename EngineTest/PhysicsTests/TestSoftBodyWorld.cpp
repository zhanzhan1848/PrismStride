// SB1: cloth create/step/snapshot — F0 freefall (K02 formal) + F1 anchors (K03 formal static).
#include "Simulation/SimulationAPI.h"
#include "Simulation/SoftBodyCook.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace prism;
using namespace prism::simulation;

static int g_fails = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fails; \
    } \
} while (0)

#if !defined(PRIMAL_ENABLE_SOFT_BODY) || !PRIMAL_ENABLE_SOFT_BODY
int main()
{
    std::printf("TestSoftBodyWorld skipped (PRIMAL_ENABLE_SOFT_BODY=0)\n");
    return 0;
}
#else

static f32 centroid_y(soft_id id)
{
    u32 n = 0;
    CHECK(soft_copy_positions(id, nullptr, 0, &n) == soft_result::ok);
    std::vector<f32> xyz(n * 3u);
    CHECK(soft_copy_positions(id, xyz.data(), n, &n) == soft_result::ok);
    f32 y = 0.f;
    for (u32 i = 0; i < n; ++i) y += xyz[i * 3 + 1];
    return y / f32(n);
}

static void test_f0_freefall()
{
    soft_cloth_cook_desc cook{};
    cook.nx = 3; cook.ny = 3;
    cook.width_m = 0.2f; cook.height_m = 0.2f;
    cook.area_density_kg_m2 = 0.3f;
    cook.rest_plane = 1;
    cook.origin_x = -0.1f; cook.origin_y = 8.f; cook.origin_z = -0.1f;

    soft_cooked_cloth mesh{};
    CHECK(soft_cook_cloth(cook, mesh) == soft_cook_error::ok);

    soft_cloth_create_desc create{};
    create.cooked = &mesh;
    create.damping_per_s = 0.f;
    create.iterations = 5;
    create.update_com_position = true;
    soft_id id{};
    CHECK(soft_create_cloth(create, id) == soft_result::ok);
    CHECK(id.value != 0);

    u32 nv = 0;
    CHECK(soft_copy_positions(id, nullptr, 0, &nv) == soft_result::ok);
    std::vector<f32> xyz0(nv * 3u), xyz60(nv * 3u);
    CHECK(soft_copy_positions(id, xyz0.data(), nv, &nv) == soft_result::ok);
    const f32 y0 = centroid_y(id);
    set_running(true);
    for (int i = 0; i < 60; ++i) step_once();
    CHECK(soft_copy_positions(id, xyz60.data(), nv, &nv) == soft_result::ok);
    const f32 y60 = centroid_y(id);

    // Independent semi-implicit: δ=h/iter, n=steps*iter, y=8-9.81 δ² n(n+1)/2
    constexpr f32 h = 1.f / 60.f;
    constexpr f32 delta = h / 5.f;
    constexpr int n = 60 * 5;
    const f32 y_ref = 8.f - 9.81f * delta * delta * f32(n) * f32(n + 1) / 2.f;
    // K02 formal freeze (calibrated ~0.3 mm on XPBD/Jolt 5.6 CPU path).
    CHECK(std::fabs(y60 - y_ref) <= 0.002f);
    CHECK(y60 < y0 - 0.1f);

    f32 cx0 = 0.f, cz0 = 0.f, cx60 = 0.f, cz60 = 0.f;
    for (u32 i = 0; i < nv; ++i) {
        cx0 += xyz0[i * 3 + 0]; cz0 += xyz0[i * 3 + 2];
        cx60 += xyz60[i * 3 + 0]; cz60 += xyz60[i * 3 + 2];
    }
    cx0 /= f32(nv); cz0 /= f32(nv); cx60 /= f32(nv); cz60 /= f32(nv);
    const f32 lat = std::sqrt((cx60 - cx0) * (cx60 - cx0) + (cz60 - cz0) * (cz60 - cz0));
    CHECK(lat <= 0.001f); // no lateral drift >1 mm

    auto edge_len = [](const std::vector<f32>& p, u32 i, u32 j) {
        const f32 dx = p[i * 3 + 0] - p[j * 3 + 0];
        const f32 dy = p[i * 3 + 1] - p[j * 3 + 1];
        const f32 dz = p[i * 3 + 2] - p[j * 3 + 2];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };
    const f32 L0 = edge_len(xyz0, 0, 1);
    const f32 L60 = edge_len(xyz60, 0, 1);
    CHECK(L0 > 1e-6f);
    CHECK(std::fabs(L60 - L0) / L0 <= 0.001f); // edge relative ≤0.1%
    std::printf("SoftBody K02 formal err_mm=%.3f lat_mm=%.3f edge_rel=%.6f\n",
                std::fabs(y60 - y_ref) * 1000.f, lat * 1000.f, std::fabs(L60 - L0) / L0);

    soft_state st{};
    CHECK(soft_get_state(id, st) == soft_result::ok);
    CHECK(st.completed_step == 60u);
    CHECK(soft_remove(id) == soft_result::ok);
    CHECK(soft_remove(id) == soft_result::stale_handle);
}

static void test_f1_anchors()
{
    soft_cloth_cook_desc cook{};
    cook.nx = 33; cook.ny = 25;
    cook.width_m = 1.6f; cook.height_m = 1.2f;
    cook.area_density_kg_m2 = 0.3f;
    cook.rest_plane = 0;
    cook.origin_x = -0.8f; cook.origin_y = 0.8f; cook.origin_z = 0.f;

    std::vector<u32> fixed;
    for (u32 x = 0; x < 33; ++x) fixed.push_back((25 - 1) * 33 + x); // top row
    cook.fixed_vertices = fixed.data();
    cook.fixed_count = u32(fixed.size());

    soft_cooked_cloth mesh{};
    CHECK(soft_cook_cloth(cook, mesh) == soft_cook_error::ok);

    soft_cloth_create_desc create{};
    create.cooked = &mesh;
    create.damping_per_s = 0.1f;
    create.iterations = 5;
    create.vertex_radius_m = 0.005f;
    create.update_com_position = false;
    soft_id id{};
    CHECK(soft_create_cloth(create, id) == soft_result::ok);

    u32 n = 0;
    soft_copy_positions(id, nullptr, 0, &n);
    std::vector<f32> xyz0(n * 3u), xyz1(n * 3u);
    soft_copy_positions(id, xyz0.data(), n, &n);

    set_running(true);
    for (int i = 0; i < 60; ++i) step_once();
    soft_copy_positions(id, xyz1.data(), n, &n);

    f32 max_anchor_err = 0.f;
    for (u32 x = 0; x < 33; ++x) {
        const u32 vi = (25 - 1) * 33 + x;
        const f32 dx = xyz1[vi * 3 + 0] - xyz0[vi * 3 + 0];
        const f32 dy = xyz1[vi * 3 + 1] - xyz0[vi * 3 + 1];
        const f32 dz = xyz1[vi * 3 + 2] - xyz0[vi * 3 + 2];
        max_anchor_err = std::max(max_anchor_err, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    CHECK(max_anchor_err <= 0.0001f); // K03 formal freeze: static anchors ≤0.1 mm
    std::printf("SoftBody K03 formal max_anchor_err_mm=%.4f\n", max_anchor_err * 1000.f);

    // Free hem should drop under gravity.
    f32 hem0 = 0.f, hem1 = 0.f;
    for (u32 x = 0; x < 33; ++x) {
        hem0 += xyz0[x * 3 + 1];
        hem1 += xyz1[x * 3 + 1];
    }
    hem0 /= 33.f; hem1 /= 33.f;
    CHECK(hem1 < hem0 - 0.01f);

    CHECK(soft_set_wind_world_mps(id, math::v3{ 0.f, 0.f, 3.f }) == soft_result::ok);
    for (int i = 0; i < 60; ++i) step_once();
    soft_copy_positions(id, xyz1.data(), n, &n);
    f32 hem_z = 0.f;
    for (u32 x = 0; x < 33; ++x) hem_z += xyz1[x * 3 + 2];
    hem_z /= 33.f;
    CHECK(hem_z > 0.01f); // wind +Z displaces hem

    soft_remove(id);
}

static soft_cooked_cloth cook_f1_hanging()
{
    soft_cloth_cook_desc cook{};
    cook.nx = 33; cook.ny = 25;
    cook.width_m = 1.6f; cook.height_m = 1.2f;
    cook.area_density_kg_m2 = 0.3f;
    cook.rest_plane = 0;
    cook.origin_x = -0.8f; cook.origin_y = 0.8f; cook.origin_z = 0.f;
    std::vector<u32> fixed;
    for (u32 x = 0; x < 33; ++x) fixed.push_back((25 - 1) * 33 + x);
    cook.fixed_vertices = fixed.data();
    cook.fixed_count = u32(fixed.size());
    soft_cooked_cloth mesh{};
    CHECK(soft_cook_cloth(cook, mesh) == soft_cook_error::ok);
    return mesh;
}

static f32 hem_mean_z(soft_id id, u32 n, std::vector<f32>& xyz)
{
    soft_copy_positions(id, xyz.data(), n, &n);
    f32 z = 0.f;
    for (u32 x = 0; x < 33; ++x) z += xyz[x * 3 + 2];
    return z / 33.f;
}

// K04 lite: +Z / −Z wind displace hem ≥20 mm vs calm; wind off settles motion.
static void test_k04_wind_polarity()
{
    soft_cooked_cloth mesh = cook_f1_hanging();
    soft_cloth_create_desc create{};
    create.cooked = &mesh;
    create.damping_per_s = 0.1f;
    create.iterations = 5;
    create.vertex_radius_m = 0.005f;
    create.update_com_position = false;

    auto run_wind = [&](math::v3 wind) -> f32 {
        soft_id id{};
        CHECK(soft_create_cloth(create, id) == soft_result::ok);
        set_running(true);
        for (int i = 0; i < 60; ++i) step_once(); // settle under gravity
        CHECK(soft_set_wind_world_mps(id, wind) == soft_result::ok);
        for (int i = 0; i < 120; ++i) step_once();
        u32 n = 0;
        soft_copy_positions(id, nullptr, 0, &n);
        std::vector<f32> xyz(n * 3u);
        const f32 z = hem_mean_z(id, n, xyz);
        soft_remove(id);
        return z;
    };

    const f32 z_calm = run_wind(math::v3{ 0.f, 0.f, 0.f });
    const f32 z_pos = run_wind(math::v3{ 0.f, 0.f, 3.f });
    const f32 z_neg = run_wind(math::v3{ 0.f, 0.f, -3.f });
    CHECK(z_pos - z_calm >= 0.02f);
    CHECK(z_calm - z_neg >= 0.02f);

    // Wind off: hem motion magnitude drops in second half vs first half.
    soft_id id{};
    CHECK(soft_create_cloth(create, id) == soft_result::ok);
    set_running(true);
    for (int i = 0; i < 60; ++i) step_once();
    CHECK(soft_set_wind_world_mps(id, math::v3{ 0.f, 0.f, 3.f }) == soft_result::ok);
    for (int i = 0; i < 120; ++i) step_once();
    CHECK(soft_set_wind_world_mps(id, math::v3{ 0.f, 0.f, 0.f }) == soft_result::ok);

    u32 n = 0;
    soft_copy_positions(id, nullptr, 0, &n);
    std::vector<f32> xyz(n * 3u);
    f32 prev = hem_mean_z(id, n, xyz);
    f32 energy_first = 0.f, energy_second = 0.f;
    for (int i = 0; i < 120; ++i) {
        step_once();
        const f32 z = hem_mean_z(id, n, xyz);
        const f32 dz = z - prev;
        prev = z;
        const f32 e = dz * dz;
        if (i < 60) energy_first += e;
        else energy_second += e;
    }
    CHECK(energy_second < energy_first);
    soft_remove(id);
}

static soft_cooked_cloth cook_f2_net()
{
    soft_cloth_cook_desc cook{};
    cook.nx = 33; cook.ny = 33;
    cook.width_m = 1.6f; cook.height_m = 1.6f;
    cook.area_density_kg_m2 = 0.3f;
    cook.rest_plane = 1; // XZ horizontal
    cook.origin_x = -0.8f; cook.origin_y = 1.f; cook.origin_z = -0.8f;
    std::vector<u32> fixed;
    for (u32 x = 0; x < 33; ++x) {
        fixed.push_back(x);                 // z=0 edge
        fixed.push_back(32 * 33 + x);       // z=max edge
    }
    for (u32 z = 1; z < 32; ++z) {
        fixed.push_back(z * 33 + 0);        // x=0
        fixed.push_back(z * 33 + 32);       // x=max
    }
    cook.fixed_vertices = fixed.data();
    cook.fixed_count = u32(fixed.size());
    soft_cooked_cloth mesh{};
    CHECK(soft_cook_cloth(cook, mesh) == soft_cook_error::ok);
    CHECK(mesh.vertex_count == 1089u);
    return mesh;
}

// K05 lite: ball dropped onto F2 net slows vs freefall control before floor hit.
static void test_k05_net_catches_ball()
{
    body_desc floor{};
    floor.s = body_desc::shape::box;
    floor.m = body_desc::mode::static_body;
    floor.half_extents = math::v3{ 5.f, 0.05f, 5.f };
    floor.position = math::v3{ 0.f, -0.05f, 0.f };
    floor.layer = layers::kStatic;
    const u64 floor_id = body_create(floor);
    CHECK(floor_id != 0);

    soft_cooked_cloth mesh = cook_f2_net();
    soft_cloth_create_desc create{};
    create.cooked = &mesh;
    create.damping_per_s = 0.05f;
    create.iterations = 10;
    create.vertex_radius_m = 0.01f;
    create.friction = 0.4f;
    create.update_com_position = false;
    soft_id net{};
    CHECK(soft_create_cloth(create, net) == soft_result::ok);

    auto make_ball = []() -> u64 {
        body_desc ball{};
        ball.s = body_desc::shape::sphere;
        ball.m = body_desc::mode::dynamic;
        ball.half_extents = math::v3{ 0.20f, 0.f, 0.f };
        ball.position = math::v3{ 0.f, 1.8f, 0.f };
        ball.mass = 0.5f;
        ball.restitution = 0.05f;
        ball.friction = 0.4f;
        ball.layer = layers::kDynamic;
        return body_create(ball);
    };

    const u64 ball_net = make_ball();
    CHECK(ball_net != 0);

    set_running(true);
    f32 min_vy_net = 0.f;
    bool saw_contact_window = false;
    for (int i = 0; i < 90; ++i) {
        step_once();
        body_transform t{};
        CHECK(body_get_transform(ball_net, t));
        if (t.position.y < 1.4f && t.position.y > 0.25f) {
            saw_contact_window = true;
            min_vy_net = std::min(min_vy_net, t.linear_velocity.y);
        }
        // Ball must not pass through net to floor while net exists.
        if (i > 20) CHECK(t.position.y > 0.35f);
    }
    CHECK(saw_contact_window);

    soft_remove(net);
    body_remove(ball_net);

    // Control: no net → ball falls freely / hits floor, reaches more negative vy.
    const u64 ball_free = make_ball();
    CHECK(ball_free != 0);
    f32 min_vy_free = 0.f;
    for (int i = 0; i < 90; ++i) {
        step_once();
        body_transform t{};
        CHECK(body_get_transform(ball_free, t));
        if (t.position.y < 1.4f && t.position.y > 0.25f) {
            min_vy_free = std::min(min_vy_free, t.linear_velocity.y);
        }
    }
    CHECK(min_vy_net > min_vy_free + 0.1f); // net ball less downward (larger algebraically)
    body_remove(ball_free);
    body_remove(floor_id);
}

static void flush_soft_contacts()
{
    soft_contact_event buf[64];
    while (soft_drain_contacts(buf, 64) > 0) {}
    contact_event rigid[64];
    while (drain_contacts(rigid, 64) > 0) {}
}

// K06 lite: real soft↔rigid events traceable; AABB miss produces zero soft contacts;
// rigid drain_contacts stays free of soft ids.
static void test_k06_contacts()
{
    flush_soft_contacts();

    soft_cooked_cloth mesh = cook_f2_net();
    soft_cloth_create_desc create{};
    create.cooked = &mesh;
    create.damping_per_s = 0.05f;
    create.iterations = 10;
    create.vertex_radius_m = 0.01f;
    create.update_com_position = false;
    soft_id net{};
    CHECK(soft_create_cloth(create, net) == soft_result::ok);

    // Miss: ball flies beside net (x=3) — AABB may overlap broadphase but no cloth hit.
    body_desc miss{};
    miss.s = body_desc::shape::sphere;
    miss.m = body_desc::mode::dynamic;
    miss.half_extents = math::v3{ 0.15f, 0.f, 0.f };
    miss.position = math::v3{ 3.f, 1.8f, 0.f };
    miss.mass = 0.5f;
    miss.layer = layers::kDynamic;
    const u64 miss_id = body_create(miss);
    CHECK(miss_id != 0);
    body_set_linear_velocity(miss_id, math::v3{ 0.f, -1.f, 0.f });
    set_running(true);
    for (int i = 0; i < 40; ++i) step_once();
    soft_contact_event soft_buf[128];
    const u32 miss_n = soft_drain_contacts(soft_buf, 128);
    CHECK(miss_n == 0);
    body_remove(miss_id);
    flush_soft_contacts();

    // Hit: ball onto net center.
    body_desc ball{};
    ball.s = body_desc::shape::sphere;
    ball.m = body_desc::mode::dynamic;
    ball.half_extents = math::v3{ 0.20f, 0.f, 0.f };
    ball.position = math::v3{ 0.f, 1.8f, 0.f };
    ball.mass = 0.5f;
    ball.layer = layers::kDynamic;
    const u64 ball_id = body_create(ball);
    CHECK(ball_id != 0);

    u32 hit_added = 0;
    bool traced = false;
    for (int i = 0; i < 90; ++i) {
        step_once();
        const u32 n = soft_drain_contacts(soft_buf, 128);
        for (u32 k = 0; k < n; ++k) {
            if (soft_buf[k].soft.value == net.value && soft_buf[k].rigid_body == ball_id) {
                traced = true;
                if (soft_buf[k].added) ++hit_added;
            }
        }
        contact_event rigid[64];
        const u32 rn = drain_contacts(rigid, 64);
        for (u32 k = 0; k < rn; ++k) {
            CHECK(rigid[k].body_a != net.value);
            CHECK(rigid[k].body_b != net.value);
        }
    }
    CHECK(traced);
    CHECK(hit_added >= 1u);

    soft_remove(net);
    body_remove(ball_id);
    flush_soft_contacts();
}

int main()
{
    settings s{};
    s.max_worker_threads = 0;
    s.fixed_dt = 1.f / 60.f;
    CHECK(initialize(s));
    CHECK(soft_capabilities().flags & 1u);

    test_f0_freefall();
    test_f1_anchors();
    test_k04_wind_polarity();
    test_k05_net_catches_ball();
    test_k06_contacts();

    shutdown();
    if (g_fails) {
        std::printf("TestSoftBodyWorld FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodyWorld PASSED\n");
    return 0;
}
#endif

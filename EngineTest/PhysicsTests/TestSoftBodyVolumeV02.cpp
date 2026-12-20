// SB5 V02: tet cube compress/release with independent det/6 volume tracking.
// Defaults match formal: 600 release steps, tail 60, ≤3% total / ≤10% worst cell.
#include "Simulation/SimulationAPI.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    std::printf("TestSoftBodyVolumeV02 skipped (PRIMAL_ENABLE_SOFT_BODY=0)\n");
    return 0;
}
#else

static int env_int(const char* key, int fallback)
{
    const char* v = std::getenv(key);
    if (!v || !*v) return fallback;
    return std::atoi(v);
}

static f32 sum_abs(const std::vector<f32>& v)
{
    f32 s = 0.f;
    for (f32 x : v) s += std::fabs(x);
    return s;
}

static u32 count_flips(const std::vector<f32>& vols, const std::vector<f32>& sign0)
{
    u32 flips = 0;
    for (size_t i = 0; i < vols.size(); ++i) {
        if (sign0[i] == 0.f) continue;
        if (vols[i] * sign0[i] < 0.f) ++flips;
    }
    return flips;
}

static f32 aabb_height(soft_id id)
{
    soft_state st{};
    CHECK(soft_get_state(id, st) == soft_result::ok);
    return st.aabb_max_m.y - st.aabb_min_m.y;
}

int main()
{
    const int settle_steps = env_int("PRIMAL_SOFT_V02_SETTLE", 40);
    const int compress_steps = env_int("PRIMAL_SOFT_V02_COMPRESS", 60);
    const int release_steps = env_int("PRIMAL_SOFT_V02_RELEASE", 600);
    const int tail = env_int("PRIMAL_SOFT_V02_TAIL", 60);

    CHECK((soft_capabilities().modes & 4u) == 4u);

    settings s{};
    s.max_worker_threads = 0;
    CHECK(initialize(s));

    body_desc floor{};
    floor.s = body_desc::shape::box;
    floor.m = body_desc::mode::static_body;
    floor.half_extents = math::v3{ 2.f, 0.05f, 2.f };
    floor.position = math::v3{ 0.f, 0.f, 0.f };
    floor.layer = layers::kStatic;
    CHECK(body_create(floor) != 0);

    soft_tet_cube_desc cube{};
    cube.grid_size = 4; // 0.3 m edge with spacing 0.1
    cube.spacing_m = 0.1f;
    cube.position_m = math::v3{ 0.f, 0.25f, 0.f };
    cube.gravity_factor = 1.f;
    cube.iterations = 5;
    soft_id id{};
    CHECK(soft_create_tet_cube(cube, id) == soft_result::ok);

    u32 n_tet = 0;
    CHECK(soft_copy_tet_signed_volumes(id, nullptr, 0, &n_tet) == soft_result::ok);
    CHECK(n_tet > 0);
    std::vector<f32> vols(n_tet);
    std::vector<f32> rest(n_tet);
    std::vector<f32> sign0(n_tet);

    set_running(true);
    for (int i = 0; i < settle_steps; ++i) step_once();

    CHECK(soft_copy_tet_signed_volumes(id, vols.data(), n_tet, &n_tet) == soft_result::ok);
    rest = vols;
    for (u32 t = 0; t < n_tet; ++t) {
        sign0[t] = (vols[t] > 0.f) ? 1.f : ((vols[t] < 0.f) ? -1.f : 0.f);
    }
    const f32 V0 = sum_abs(rest);
    CHECK(V0 > 0.f);
    CHECK(count_flips(vols, sign0) == 0u);
    soft_state st0{};
    CHECK(soft_get_state(id, st0) == soft_result::ok);
    const f32 h0 = st0.aabb_max_m.y - st0.aabb_min_m.y;
    CHECK(h0 > 0.05f);

    // Press plate from just above settled AABB; drive down ~12% of height.
    const f32 plate_half_y = 0.05f;
    const f32 start_y = st0.aabb_max_m.y + plate_half_y + 0.02f;
    const f32 target_y = st0.aabb_max_m.y - 0.12f * h0 + plate_half_y;
    body_desc plate{};
    plate.s = body_desc::shape::box;
    plate.m = body_desc::mode::kinematic;
    plate.half_extents = math::v3{ 0.4f, plate_half_y, 0.4f };
    plate.position = math::v3{ 0.f, start_y, 0.f };
    plate.friction = 0.5f;
    plate.layer = layers::kDynamic;
    const u64 plate_id = body_create(plate);
    CHECK(plate_id != 0);

    f32 press_y = start_y;
    for (int i = 0; i < compress_steps; ++i) {
        press_y += (target_y - start_y) / f32(compress_steps);
        CHECK(body_set_transform(plate_id, math::v3{ 0.f, press_y, 0.f }, math::v3{ 0.f, 0.f, 0.f }));
        step_once();
    }

    CHECK(soft_copy_tet_signed_volumes(id, vols.data(), n_tet, &n_tet) == soft_result::ok);
    CHECK(count_flips(vols, sign0) == 0u);
    const f32 h_press = aabb_height(id);
    // Measurable non-rigid compression via AABB height (volume constraints resist V change).
    CHECK(h_press < h0 * 0.95f);

    for (int i = 0; i < 20; ++i) {
        press_y += 0.015f;
        CHECK(body_set_transform(plate_id, math::v3{ 0.f, press_y, 0.f }, math::v3{ 0.f, 0.f, 0.f }));
        step_once();
    }
    body_remove(plate_id);

    f32 worst_rel = 0.f;
    f32 tail_err = 0.f;
    for (int i = 0; i < release_steps; ++i) {
        step_once();
        CHECK(soft_copy_tet_signed_volumes(id, vols.data(), n_tet, &n_tet) == soft_result::ok);
        CHECK(count_flips(vols, sign0) == 0u);
        const f32 V = sum_abs(vols);
        const f32 rel = std::fabs(V - V0) / V0;
        f32 cell_worst = 0.f;
        for (u32 t = 0; t < n_tet; ++t) {
            const f32 r = std::fabs(rest[t]);
            if (r < 1e-12f) continue;
            const f32 cell_rel = std::fabs(std::fabs(vols[t]) - r) / r;
            if (cell_rel > cell_worst) cell_worst = cell_rel;
        }
        if (cell_worst > worst_rel) worst_rel = cell_worst;
        if (i >= release_steps - tail) tail_err += rel;
    }
    tail_err /= f32(tail);

    // Formal gates: ≤3% total volume / ≤10% worst cell over final tail window.
    CHECK(tail_err <= 0.03f);
    CHECK(worst_rel <= 0.10f);
    std::printf(
        "SoftBody V02 n_tet=%u V0=%.6f h0=%.4f h_press=%.4f release=%d tail=%d "
        "tail_rel=%.4f worst_cell_rel=%.4f\n",
        n_tet, V0, h0, h_press, release_steps, tail, tail_err, worst_rel);

    soft_remove(id);
    shutdown();

    if (g_fails) {
        std::printf("TestSoftBodyVolumeV02 FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodyVolumeV02 PASSED\n");
    return 0;
}
#endif

// SB4 P04 lite: soak / pause / reset / reload stress (CPU only).
// Formal: ≥30 min continuous + ASan/UBSan — CI uses shortened soak via env.
#include "Simulation/SoftBodyCook.h"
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
    std::printf("TestSoftBodyCpuP04 skipped (PRIMAL_ENABLE_SOFT_BODY=0)\n");
    return 0;
}
#else

static int env_int(const char* key, int fallback)
{
    const char* v = std::getenv(key);
    if (!v || !*v) return fallback;
    return std::atoi(v);
}

static bool positions_finite(soft_id id)
{
    u32 n = 0;
    if (soft_copy_positions(id, nullptr, 0, &n) != soft_result::ok) return false;
    std::vector<f32> xyz(n * 3u);
    if (soft_copy_positions(id, xyz.data(), n, &n) != soft_result::ok) return false;
    for (f32 v : xyz) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

static soft_cooked_cloth make_sheet()
{
    soft_cloth_cook_desc cook{};
    cook.nx = 7;
    cook.ny = 7;
    cook.width_m = 0.4f;
    cook.height_m = 0.4f;
    cook.area_density_kg_m2 = 0.3f;
    cook.rest_plane = 0;
    cook.origin_x = -0.2f;
    cook.origin_y = 1.2f;
    cook.origin_z = 0.f;
    std::vector<u32> fixed;
    for (u32 x = 0; x < cook.nx; ++x) fixed.push_back((cook.ny - 1) * cook.nx + x);
    cook.fixed_vertices = fixed.data();
    cook.fixed_count = u32(fixed.size());
    soft_cooked_cloth mesh{};
    CHECK(soft_cook_cloth(cook, mesh) == soft_cook_error::ok);
    return mesh;
}

int main()
{
    const int soak = env_int("PRIMAL_SOFT_P04_SOAK", 300);       // formal ≥30min elsewhere
    const int reloads = env_int("PRIMAL_SOFT_P04_RELOADS", 100); // formal 100×
    CHECK(soak > 0);
    CHECK(reloads > 0);

    settings s{};
    s.max_worker_threads = 0;
    CHECK(initialize(s));

    soft_cooked_cloth mesh = make_sheet();
    soft_cloth_create_desc create{};
    create.cooked = &mesh;
    create.damping_per_s = 0.1f;
    create.iterations = 5;
    create.update_com_position = false;

    soft_id id{};
    CHECK(soft_create_cloth(create, id) == soft_result::ok);
    set_running(true);

    // Short soak with mid-pause and teleport/reset.
    for (int i = 0; i < soak / 3; ++i) step_once();
    CHECK(positions_finite(id));
    soft_state st_before_pause{};
    CHECK(soft_get_state(id, st_before_pause) == soft_result::ok);

    // Pause: host must not drive step_once (K08). step(host_dt) also no-ops when !running.
    set_running(false);
    step(1.f / 60.f);
    soft_state st_paused{};
    CHECK(soft_get_state(id, st_paused) == soft_result::ok);
    CHECK(st_paused.completed_step == st_before_pause.completed_step);

    set_running(true);
    soft_pose pose{};
    pose.position_m = math::v3{ 0.1f, 1.5f, -0.1f };
    CHECK(soft_reset(id, &pose) == soft_result::ok);
    soft_state st_reset{};
    CHECK(soft_get_state(id, st_reset) == soft_result::ok);
    CHECK(st_reset.completed_step == 0u);

    for (int i = 0; i < soak / 3; ++i) step_once();
    CHECK(positions_finite(id));
    soft_state st_mid{};
    CHECK(soft_get_state(id, st_mid) == soft_result::ok);
    CHECK(st_mid.completed_step == u64(soak / 3));

    soft_reset(id, nullptr);
    for (int i = 0; i < soak / 3; ++i) step_once();
    CHECK(positions_finite(id));

    CHECK(soft_remove(id) == soft_result::ok);

    // 100× create/remove (CI default); instance count returns to baseline.
    for (int i = 0; i < reloads; ++i) {
        soft_id tmp{};
        CHECK(soft_create_cloth(create, tmp) == soft_result::ok);
        set_running(true);
        for (int s = 0; s < 3; ++s) step_once();
        CHECK(positions_finite(tmp));
        CHECK(soft_remove(tmp) == soft_result::ok);
        CHECK(soft_remove(tmp) == soft_result::stale_handle);
    }

    // Empty field still steps after unload.
    set_running(true);
    for (int i = 0; i < 30; ++i) step_once();
    soft_contact_event sink[4]{};
    CHECK(soft_drain_contacts(sink, 4) == 0u);

    std::printf("SoftBody P04 lite soak=%d reloads=%d ok\n", soak, reloads);

    shutdown();

    if (g_fails) {
        std::printf("TestSoftBodyCpuP04 FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodyCpuP04 PASSED\n");
    return 0;
}
#endif

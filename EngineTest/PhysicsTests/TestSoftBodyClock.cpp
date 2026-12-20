// SB1 K08 lite: RuntimeClock host stepping vs step_once; pause/reset; 1s hitch catch-up.
#include "Simulation/SimulationAPI.h"
#include "Simulation/SoftBodyCook.h"
#include "Simulation/RuntimeClock.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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
    std::printf("TestSoftBodyClock skipped (PRIMAL_ENABLE_SOFT_BODY=0)\n");
    return 0;
}
#else

static soft_cooked_cloth make_f1()
{
    soft_cloth_cook_desc cook{};
    cook.nx = 17; cook.ny = 13;
    cook.width_m = 0.8f; cook.height_m = 0.6f;
    cook.area_density_kg_m2 = 0.3f;
    cook.rest_plane = 0;
    cook.origin_x = -0.4f; cook.origin_y = 0.8f; cook.origin_z = 0.f;
    std::vector<u32> fixed;
    for (u32 x = 0; x < 17; ++x) fixed.push_back((13 - 1) * 17 + x);
    cook.fixed_vertices = fixed.data();
    cook.fixed_count = u32(fixed.size());
    soft_cooked_cloth mesh{};
    CHECK(soft_cook_cloth(cook, mesh) == soft_cook_error::ok);
    return mesh;
}

static u64 pose_hash(soft_id id)
{
    u32 n = 0;
    soft_copy_positions(id, nullptr, 0, &n);
    std::vector<f32> xyz(n * 3u);
    soft_copy_positions(id, xyz.data(), n, &n);
    u64 h = 14695981039346656037ull;
    for (f32 v : xyz) {
        u32 bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        h ^= bits;
        h *= 1099511628211ull;
    }
    return h;
}

static void test_k08_clock()
{
    soft_cooked_cloth mesh = make_f1();
    soft_cloth_create_desc create{};
    create.cooked = &mesh;
    create.damping_per_s = 0.1f;
    create.iterations = 5;
    create.update_com_position = false;

    // Direct step_once baseline: 240 fixed steps.
    soft_id a{};
    CHECK(soft_create_cloth(create, a) == soft_result::ok);
    set_running(true);
    for (int i = 0; i < 240; ++i) step_once();
    soft_state st{};
    CHECK(soft_get_state(a, st) == soft_result::ok);
    CHECK(st.completed_step == 240u);
    const u64 hash_a = pose_hash(a);
    soft_remove(a);

    // RuntimeClock at 60 Hz presentation for 4 s → 240 steps.
    // Integer clock needs ceil(1e9/60)=16666667 ns so each frame yields one due step.
    soft_id b{};
    CHECK(soft_create_cloth(create, b) == soft_result::ok);
    set_running(true);
    RuntimeClock clock;
    const auto frame = std::chrono::nanoseconds{16'666'667};
    u64 driven = 0;
    for (int i = 0; i < 240; ++i) {
        const u32 n = clock.Advance(frame);
        CHECK(n == 1u);
        for (u32 s = 0; s < n; ++s) step_once();
        driven += n;
    }
    CHECK(driven == 240u);
    CHECK(soft_get_state(b, st) == soft_result::ok);
    CHECK(st.completed_step == 240u);
    CHECK(pose_hash(b) == hash_a);

    // Pause 2 s of wall time: no steps while not running.
    set_running(false);
    for (int i = 0; i < 120; ++i) {
        const u32 n = clock.Advance(frame);
        CHECK(n == 1u); // clock still advances; host must not step while paused
        (void)n;
    }
    CHECK(soft_get_state(b, st) == soft_result::ok);
    CHECK(st.completed_step == 240u);

    // Single step while paused.
    step_once();
    CHECK(soft_get_state(b, st) == soft_result::ok);
    CHECK(st.completed_step == 241u);

    CHECK(soft_reset(b, nullptr) == soft_result::ok);
    CHECK(soft_get_state(b, st) == soft_result::ok);
    CHECK(st.completed_step == 0u);

    // Hitch: 1 s from a step boundary → MaxCatchUpSteps=5, drop 55.
    set_running(true);
    clock.Reset();
    const u32 n_hitch = clock.Advance(std::chrono::seconds{1});
    CHECK(n_hitch == RuntimeClock::MaxCatchUpSteps);
    CHECK(clock.DroppedSteps() == 55u);
    for (u32 s = 0; s < n_hitch; ++s) step_once();
    CHECK(soft_get_state(b, st) == soft_result::ok);
    CHECK(st.completed_step == 5u);

    soft_remove(b);
}

int main()
{
    settings s{};
    s.max_worker_threads = 0;
    s.fixed_dt = 1.f / 60.f;
    s.max_sub_steps = 5;
    CHECK(initialize(s));
    test_k08_clock();
    shutdown();
    if (g_fails) {
        std::printf("TestSoftBodyClock FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodyClock PASSED\n");
    return 0;
}
#endif

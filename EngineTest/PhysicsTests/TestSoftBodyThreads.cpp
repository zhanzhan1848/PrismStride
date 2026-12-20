// SB1 K09 lite: single-thread pose stability vs multi-thread workers (3 repeats).
#include "Simulation/SimulationAPI.h"
#include "Simulation/SoftBodyCook.h"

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
    std::printf("TestSoftBodyThreads skipped (PRIMAL_ENABLE_SOFT_BODY=0)\n");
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

static std::vector<f32> run_case(u32 workers)
{
    settings s{};
    s.max_worker_threads = workers;
    s.fixed_dt = 1.f / 60.f;
    CHECK(initialize(s));

    soft_cooked_cloth mesh = make_f1();
    soft_cloth_create_desc create{};
    create.cooked = &mesh;
    create.damping_per_s = 0.1f;
    create.iterations = 5;
    create.update_com_position = false;
    soft_id id{};
    CHECK(soft_create_cloth(create, id) == soft_result::ok);

    set_running(true);
    for (int i = 0; i < 30; ++i) step_once();
    CHECK(soft_set_wind_world_mps(id, math::v3{ 0.f, 0.f, 2.f }) == soft_result::ok);
    for (int i = 0; i < 30; ++i) step_once();

    u32 n = 0;
    soft_copy_positions(id, nullptr, 0, &n);
    std::vector<f32> xyz(n * 3u);
    CHECK(soft_copy_positions(id, xyz.data(), n, &n) == soft_result::ok);

    soft_remove(id);
    shutdown();
    return xyz;
}

static f32 rms_delta(const std::vector<f32>& a, const std::vector<f32>& b)
{
    CHECK(a.size() == b.size());
    double acc = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        acc += d * d;
    }
    return f32(std::sqrt(acc / double(a.size())));
}

static void test_k09_threads()
{
    std::vector<f32> single[3];
    for (int r = 0; r < 3; ++r) single[r] = run_case(0);
    CHECK(rms_delta(single[0], single[1]) < 1e-5f);
    CHECK(rms_delta(single[0], single[2]) < 1e-5f);

    std::vector<f32> multi[3];
    for (int r = 0; r < 3; ++r) multi[r] = run_case(2);

    // Multi-thread may differ from single; plan §10 allows RMS ≤1 mm candidate for short F1.
    for (int r = 0; r < 3; ++r) {
        CHECK(rms_delta(single[0], multi[r]) < 0.001f);
    }
}

int main()
{
    test_k09_threads();
    if (g_fails) {
        std::printf("TestSoftBodyThreads FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodyThreads PASSED\n");
    return 0;
}
#endif

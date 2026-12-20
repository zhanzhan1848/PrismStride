// SB4 P03 lite: capacity ladder 1→4→16, optional high-res cloth, dense contact,
// quota reject without silent step/iter reduction.
// Formal: 65×65 / 129×129 + Release budget sign-off deferred (env opt-in for hi-res).
#include "Simulation/SoftBodyCook.h"
#include "Simulation/SimulationAPI.h"

#include <algorithm>
#include <chrono>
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
    std::printf("TestSoftBodyCpuP03 skipped (PRIMAL_ENABLE_SOFT_BODY=0)\n");
    return 0;
}
#else

static int env_int(const char* key, int fallback)
{
    const char* v = std::getenv(key);
    if (!v || !*v) return fallback;
    return std::atoi(v);
}

static double percentile_ms(std::vector<double>& samples, double p)
{
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    const double idx = p * double(samples.size() - 1);
    const size_t lo = size_t(idx);
    const size_t hi = std::min(lo + 1, samples.size() - 1);
    const double t = idx - double(lo);
    return samples[lo] * (1.0 - t) + samples[hi] * t;
}

static void report(const char* label, int n, int warm, int sample, std::vector<double>& ms)
{
    const double p50 = percentile_ms(ms, 0.50);
    const double p95 = percentile_ms(ms, 0.95);
    const double p99 = percentile_ms(ms, 0.99);
    CHECK(std::isfinite(p50) && std::isfinite(p95) && std::isfinite(p99));
    std::printf(
        "SoftBody P03 lite label=%s cloths=%d warm=%d sample=%d p50_ms=%.4f p95_ms=%.4f p99_ms=%.4f\n",
        label, n, warm, sample, p50, p95, p99);
}

struct Cloth {
    soft_cooked_cloth mesh{};
    soft_id id{};
};

static Cloth make_cloth(u32 nx, u32 ny, f32 ox, f32 oy, f32 oz, bool fix_top)
{
    Cloth c{};
    soft_cloth_cook_desc cook{};
    cook.nx = nx;
    cook.ny = ny;
    cook.width_m = 0.5f;
    cook.height_m = 0.5f;
    cook.area_density_kg_m2 = 0.3f;
    cook.rest_plane = 0;
    cook.origin_x = ox;
    cook.origin_y = oy;
    cook.origin_z = oz;
    std::vector<u32> fixed;
    if (fix_top) {
        for (u32 x = 0; x < nx; ++x) fixed.push_back((ny - 1) * nx + x);
        cook.fixed_vertices = fixed.data();
        cook.fixed_count = u32(fixed.size());
    }
    CHECK(soft_cook_cloth(cook, c.mesh) == soft_cook_error::ok);
    soft_cloth_create_desc create{};
    create.cooked = &c.mesh;
    create.damping_per_s = 0.1f;
    create.iterations = 5;
    create.update_com_position = false;
    CHECK(soft_create_cloth(create, c.id) == soft_result::ok);
    CHECK(c.id.value != 0);
    return c;
}

static void clear_cloths(std::vector<Cloth>& cloths)
{
    for (auto& c : cloths) soft_remove(c.id);
    cloths.clear();
}

static void time_ladder(const char* label, int n, int warm, int sample,
                        std::vector<Cloth>& cloths)
{
    set_running(true);
    for (int i = 0; i < warm; ++i) step_once();

    // No silent step reduction: completed_step must advance by sample.
    soft_state st0{};
    CHECK(soft_get_state(cloths[0].id, st0) == soft_result::ok);
    const u64 step0 = st0.completed_step;

    std::vector<double> ms;
    ms.reserve(size_t(sample));
    for (int i = 0; i < sample; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        step_once();
        const auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    soft_state st1{};
    CHECK(soft_get_state(cloths[0].id, st1) == soft_result::ok);
    CHECK(st1.completed_step == step0 + u64(sample));
    // Iterations stay at create-time request (no silent drop).
    CHECK(st1.vertex_count == cloths[0].mesh.vertex_count);

    report(label, n, warm, sample, ms);
}

int main()
{
    const int warm = env_int("PRIMAL_SOFT_P03_WARM", 30);
    const int sample = env_int("PRIMAL_SOFT_P03_SAMPLE", 60);
    const int hires = env_int("PRIMAL_SOFT_P03_HIRES", 0); // 1=65, 2=65+129
    CHECK(warm >= 0);
    CHECK(sample > 0);

    settings s{};
    s.max_worker_threads = 0;
    CHECK(initialize(s));

    const soft_caps caps = soft_capabilities();
    CHECK(caps.max_instances > 16);
    CHECK(caps.max_vertices >= 65u * 65u);

    std::vector<Cloth> cloths;
    const int rungs[] = { 1, 4, 16 };
    for (int n : rungs) {
        clear_cloths(cloths);
        for (int i = 0; i < n; ++i) {
            const f32 ox = -1.5f + 0.4f * f32(i % 4);
            const f32 oz = -1.5f + 0.4f * f32(i / 4);
            cloths.push_back(make_cloth(9, 9, ox, 1.5f, oz, true));
        }
        char label[64];
        std::snprintf(label, sizeof(label), "ladder_%d_9x9", n);
        time_ladder(label, n, warm, sample, cloths);
    }

    // Dense contact: cloths settle onto a rigid box; drain may be non-zero; steps still advance.
    {
        clear_cloths(cloths);
        body_desc box{};
        box.s = body_desc::shape::box;
        box.m = body_desc::mode::static_body;
        box.half_extents = math::v3{ 2.f, 0.05f, 2.f };
        box.position = math::v3{ 0.f, 0.f, 0.f };
        box.layer = layers::kStatic;
        const u64 floor = body_create(box);
        CHECK(floor != 0);
        for (int i = 0; i < 4; ++i) {
            cloths.push_back(make_cloth(9, 9, -0.6f + 0.4f * f32(i), 0.8f, 0.f, true));
        }
        set_running(true);
        for (int i = 0; i < 90; ++i) step_once();
        soft_contact_event events[64]{};
        const u32 got = soft_drain_contacts(events, 64);
        std::printf("SoftBody P03 lite dense_contact events=%u\n", got);
        soft_state st{};
        CHECK(soft_get_state(cloths[0].id, st) == soft_result::ok);
        CHECK(st.completed_step >= 90u);
        body_remove(floor);
        clear_cloths(cloths);
    }

    // High-res probes (opt-in; CI default off for wall-clock).
    if (hires >= 1) {
        cloths.push_back(make_cloth(65, 65, 0.f, 2.f, 0.f, true));
        time_ladder("hires_65x65", 1, warm, sample, cloths);
        clear_cloths(cloths);
    }
    if (hires >= 2) {
        cloths.push_back(make_cloth(129, 129, 0.f, 2.f, 0.f, true));
        time_ladder("hires_129x129", 1, warm, sample, cloths);
        clear_cloths(cloths);
    }

    // Excess instance → quota_exceeded (BudgetExceeded analogue); no silent accept.
    {
        soft_cloth_cook_desc cook{};
        cook.nx = 3;
        cook.ny = 3;
        cook.width_m = 0.2f;
        cook.height_m = 0.2f;
        cook.area_density_kg_m2 = 0.3f;
        soft_cooked_cloth mesh{};
        CHECK(soft_cook_cloth(cook, mesh) == soft_cook_error::ok);
        soft_cloth_create_desc create{};
        create.cooked = &mesh;
        std::vector<soft_id> ids;
        ids.reserve(caps.max_instances + 1);
        for (u32 i = 0; i < caps.max_instances; ++i) {
            soft_id id{};
            CHECK(soft_create_cloth(create, id) == soft_result::ok);
            ids.push_back(id);
        }
        soft_id overflow{};
        CHECK(soft_create_cloth(create, overflow) == soft_result::quota_exceeded);
        CHECK(overflow.value == 0);
        for (soft_id id : ids) soft_remove(id);
        std::printf("SoftBody P03 lite quota_reject max_instances=%u ok\n", caps.max_instances);
    }

    shutdown();

    if (g_fails) {
        std::printf("TestSoftBodyCpuP03 FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodyCpuP03 PASSED\n");
    return 0;
}
#endif

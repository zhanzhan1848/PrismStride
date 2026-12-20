// SB4 P02 lite: 4-cloth CPU modes without render — static / replay / solve / full.
// Formal: physics Δ p95 ≤2 ms/step; expand+pack ≤1 ms/display frame (Release).
// CI lite: warm/sample env overrides; assert finite timings + instances alive.
#include "Simulation/SoftBodyCook.h"
#include "Simulation/SoftBodyDeformFrame.h"
#include "Simulation/SimulationAPI.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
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
    std::printf("TestSoftBodyCpuP02 skipped (PRIMAL_ENABLE_SOFT_BODY=0)\n");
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

static void report(const char* mode, int warm, int sample, std::vector<double>& ms)
{
    const double p50 = percentile_ms(ms, 0.50);
    const double p95 = percentile_ms(ms, 0.95);
    const double p99 = percentile_ms(ms, 0.99);
    CHECK(std::isfinite(p50) && std::isfinite(p95) && std::isfinite(p99));
    CHECK(p95 >= 0.0);
    std::printf("SoftBody P02 lite mode=%s warm=%d sample=%d p50_ms=%.4f p95_ms=%.4f p99_ms=%.4f\n",
                mode, warm, sample, p50, p95, p99);
}

struct ClothBundle {
    soft_cooked_cloth mesh{};
    soft_id id{};
};

static ClothBundle make_hanging(f32 ox, f32 oz)
{
    ClothBundle b{};
    soft_cloth_cook_desc cook{};
    cook.nx = 9;
    cook.ny = 9;
    cook.width_m = 0.6f;
    cook.height_m = 0.6f;
    cook.area_density_kg_m2 = 0.3f;
    cook.rest_plane = 0;
    cook.origin_x = ox;
    cook.origin_y = 1.2f;
    cook.origin_z = oz;
    std::vector<u32> fixed;
    for (u32 x = 0; x < cook.nx; ++x) fixed.push_back((cook.ny - 1) * cook.nx + x);
    cook.fixed_vertices = fixed.data();
    cook.fixed_count = u32(fixed.size());
    CHECK(soft_cook_cloth(cook, b.mesh) == soft_cook_error::ok);

    soft_cloth_create_desc create{};
    create.cooked = &b.mesh;
    create.damping_per_s = 0.1f;
    create.iterations = 5;
    create.update_com_position = false;
    CHECK(soft_create_cloth(create, b.id) == soft_result::ok);
    CHECK(b.id.value != 0);
    return b;
}

int main()
{
    const int warm = env_int("PRIMAL_SOFT_P02_WARM", 60);
    const int sample = env_int("PRIMAL_SOFT_P02_SAMPLE", 120);
    CHECK(warm >= 0);
    CHECK(sample > 0);

    settings s{};
    s.max_worker_threads = 0;
    CHECK(initialize(s));
    set_running(true);

    std::vector<ClothBundle> cloths;
    cloths.push_back(make_hanging(-1.0f, -1.0f));
    cloths.push_back(make_hanging(1.0f, -1.0f));
    cloths.push_back(make_hanging(-1.0f, 1.0f));
    cloths.push_back(make_hanging(1.0f, 1.0f));
    CHECK(cloths.size() == 4);

    for (int i = 0; i < warm; ++i) step_once();

    // static: no step — capture/pack only from settled poses
    {
        std::vector<double> ms;
        ms.reserve(size_t(sample));
        for (int i = 0; i < sample; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            for (auto& c : cloths) {
                soft_deform_frame frame{};
                CHECK(soft_deform_capture_cloth(c.id, c.mesh.triangles.data(),
                                                c.mesh.triangle_count, nullptr,
                                                frame) == soft_deform_error::ok);
            }
            const auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        report("static_capture", warm, sample, ms);
    }

    // replay: encode once, then decode+unpack loop
    {
        std::vector<std::vector<u8>> blobs;
        for (auto& c : cloths) {
            soft_deform_frame frame{};
            CHECK(soft_deform_capture_cloth(c.id, c.mesh.triangles.data(),
                                            c.mesh.triangle_count, nullptr,
                                            frame) == soft_deform_error::ok);
            std::vector<u8> blob;
            CHECK(soft_deform_encode_replay(frame, blob) == soft_deform_error::ok);
            blobs.push_back(std::move(blob));
        }
        std::vector<double> ms;
        ms.reserve(size_t(sample));
        for (int i = 0; i < sample; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            for (auto& blob : blobs) {
                soft_deform_frame back{};
                CHECK(soft_deform_decode_replay(blob.data(), u32(blob.size()), back)
                      == soft_deform_error::ok);
            }
            const auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        report("replay_only", warm, sample, ms);
    }

    // solve: physics step only (4 cloths)
    {
        std::vector<double> ms;
        ms.reserve(size_t(sample));
        for (int i = 0; i < sample; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            step_once();
            const auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        report("solve_only", warm, sample, ms);
    }

    // full_cpu: step + capture/pack for display (no GPU)
    {
        std::vector<double> ms;
        ms.reserve(size_t(sample));
        for (int i = 0; i < sample; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            step_once();
            for (auto& c : cloths) {
                soft_deform_frame frame{};
                CHECK(soft_deform_capture_cloth(c.id, c.mesh.triangles.data(),
                                                c.mesh.triangle_count, nullptr,
                                                frame) == soft_deform_error::ok);
            }
            const auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        report("full_cpu", warm, sample, ms);
    }

    for (auto& c : cloths) {
        soft_state st{};
        CHECK(soft_get_state(c.id, st) == soft_result::ok);
        CHECK(st.vertex_count == c.mesh.vertex_count);
        CHECK(soft_remove(c.id) == soft_result::ok);
    }

    shutdown();

    if (g_fails) {
        std::printf("TestSoftBodyCpuP02 FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodyCpuP02 PASSED\n");
    return 0;
}
#endif

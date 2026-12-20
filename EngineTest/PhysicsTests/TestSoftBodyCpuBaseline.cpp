// SB4 P01 lite: empty-field soft overhead probe (CPU only, no render).
// Formal plan: soft OFF vs soft ON no-instances, warm 120 / sample 1200, A–B–B–A ×3.
// This harness records one variant per build (OFF or ON-empty) with CI-lite defaults
// (warm 120 / sample 300) and asserts soft_drain idle + finite p95. Cross-build
// A–B delta ≤0.1 ms is signed offline / in Soft body artifacts, not asserted here.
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

int main()
{
    const int warm = env_int("PRIMAL_SOFT_P01_WARM", 120);
    const int sample = env_int("PRIMAL_SOFT_P01_SAMPLE", 300);
    CHECK(warm >= 0);
    CHECK(sample > 0);

    const soft_caps caps = soft_capabilities();
#if defined(PRIMAL_ENABLE_SOFT_BODY) && PRIMAL_ENABLE_SOFT_BODY
    const char* variant = "soft_on_empty";
    CHECK((caps.flags & 1u) == 1u);
#else
    const char* variant = "soft_off";
    CHECK((caps.flags & 1u) == 0u);
#endif

    settings s{};
    s.max_worker_threads = 0;
    CHECK(initialize(s));
    set_running(true);

    for (int i = 0; i < warm; ++i) step_once();

#if defined(PRIMAL_ENABLE_SOFT_BODY) && PRIMAL_ENABLE_SOFT_BODY
    soft_contact_event sink[8]{};
    CHECK(soft_drain_contacts(sink, 8) == 0u);
#endif

    std::vector<double> ms;
    ms.reserve(size_t(sample));
    for (int i = 0; i < sample; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        step_once();
        const auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

#if defined(PRIMAL_ENABLE_SOFT_BODY) && PRIMAL_ENABLE_SOFT_BODY
    // Empty soft field: drain stays idle (no soft contacts / no instances).
    CHECK(soft_drain_contacts(sink, 8) == 0u);
#endif

    const double p50 = percentile_ms(ms, 0.50);
    const double p95 = percentile_ms(ms, 0.95);
    const double p99 = percentile_ms(ms, 0.99);
    CHECK(std::isfinite(p50) && std::isfinite(p95) && std::isfinite(p99));
    CHECK(p95 >= 0.0);

    std::printf(
        "SoftBody P01 lite variant=%s warm=%d sample=%d p50_ms=%.4f p95_ms=%.4f p99_ms=%.4f\n",
        variant, warm, sample, p50, p95, p99);

    shutdown();

    if (g_fails) {
        std::printf("TestSoftBodyCpuBaseline FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodyCpuBaseline PASSED\n");
    return 0;
}

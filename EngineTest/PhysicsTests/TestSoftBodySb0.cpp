// SB0: soft-body compile gate + capability query without creating instances.
#include "Simulation/SimulationAPI.h"

#include <cstdio>

using namespace prism;

static int g_fails = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fails; \
    } \
} while (0)

int main()
{
    const simulation::soft_caps caps = simulation::soft_capabilities();

#if defined(PRIMAL_ENABLE_SOFT_BODY) && PRIMAL_ENABLE_SOFT_BODY
    CHECK((caps.flags & 1u) == 1u);
    std::printf("SoftBody SB0: compile gate ON (flags=%u)\n", caps.flags);
#else
    CHECK((caps.flags & 1u) == 0u);
    CHECK(caps.backend == 0u);
    CHECK(caps.modes == 0u);
    CHECK(caps.max_instances == 0u);
    std::printf("SoftBody SB0: compile gate OFF (default baseline)\n");
#endif

    // Capability query must not require a physics world.
    CHECK(!simulation::is_initialized());

    if (g_fails != 0) {
        std::printf("TestSoftBodySb0 FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodySb0 PASSED\n");
    return 0;
}

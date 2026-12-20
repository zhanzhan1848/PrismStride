// SB1 K01 (cook subset): F1/F2 counts/mass + reject bad inputs with no leftover state.
#include "Simulation/SoftBodyCook.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace prism;

static int g_fails = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fails; \
    } \
} while (0)

static void check_f1_f2()
{
    simulation::soft_cloth_cook_desc d{};
    d.nx = 33; d.ny = 25;
    d.width_m = 1.6f; d.height_m = 1.2f;
    d.area_density_kg_m2 = 0.3f;
    d.rest_plane = 0;
    d.origin_x = -0.8f; d.origin_y = 0.8f; d.origin_z = 0.f;

    simulation::soft_cooked_cloth out{};
    simulation::soft_cook_issue issue{};
    CHECK(simulation::soft_cook_cloth(d, out, &issue) == simulation::soft_cook_error::ok);
    CHECK(out.vertex_count == 825u);
    CHECK(out.triangle_count == 1536u);
    CHECK(std::fabs(out.rest_mass_kg - 0.576f) < 1e-4f);

    d.nx = 33; d.ny = 33;
    d.width_m = 1.6f; d.height_m = 1.6f;
    d.rest_plane = 1;
    d.origin_x = -0.8f; d.origin_y = 1.f; d.origin_z = -0.8f;
    out = {};
    CHECK(simulation::soft_cook_cloth(d, out, &issue) == simulation::soft_cook_error::ok);
    CHECK(out.vertex_count == 1089u);
    CHECK(out.triangle_count == 2048u);
    CHECK(std::fabs(out.rest_mass_kg - 0.768f) < 1e-4f);
}

static void check_rejects()
{
    simulation::soft_cloth_cook_desc d{};
    d.nx = 3; d.ny = 3;
    d.width_m = 0.2f; d.height_m = 0.2f;
    d.area_density_kg_m2 = 0.3f;

    simulation::soft_cooked_cloth out{};
    simulation::soft_cook_issue issue{};

    d.area_density_kg_m2 = 0.f;
    CHECK(simulation::soft_cook_cloth(d, out, &issue) == simulation::soft_cook_error::zero_density);
    CHECK(out.vertex_count == 0u);

    d.area_density_kg_m2 = 0.3f;
    d.uniform_scale = -1.f;
    CHECK(simulation::soft_cook_cloth(d, out, &issue) == simulation::soft_cook_error::illegal_scale);

    d.uniform_scale = 1.f;
    d.width_m = 0.f;
    CHECK(simulation::soft_cook_cloth(d, out, &issue) == simulation::soft_cook_error::zero_area);

    d.width_m = 0.2f;
    const u32 all_fixed[9] = { 0,1,2,3,4,5,6,7,8 };
    d.fixed_vertices = all_fixed;
    d.fixed_count = 9;
    CHECK(simulation::soft_cook_cloth(d, out, &issue) == simulation::soft_cook_error::all_fixed);
    CHECK(out.vertex_count == 0u);

    const u32 bad_idx[1] = { 99 };
    d.fixed_vertices = bad_idx;
    d.fixed_count = 1;
    CHECK(simulation::soft_cook_cloth(d, out, &issue) == simulation::soft_cook_error::bad_index);
    CHECK(issue.source_vertex == 99u);
}

int main()
{
#if !defined(PRIMAL_ENABLE_SOFT_BODY) || !PRIMAL_ENABLE_SOFT_BODY
    std::printf("TestSoftBodyCook skipped (PRIMAL_ENABLE_SOFT_BODY=0)\n");
    return 0;
#else
    check_f1_f2();
    check_rejects();
    if (g_fails) {
        std::printf("TestSoftBodyCook FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodyCook PASSED\n");
    return 0;
#endif
}

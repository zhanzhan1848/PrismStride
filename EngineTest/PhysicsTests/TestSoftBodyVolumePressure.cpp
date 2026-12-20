// SB5 V01: closed-shell nRT off/low/high expand + open reject + nRT/V freeze table.
#include "Simulation/SoftBodyCook.h"
#include "Simulation/SimulationAPI.h"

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
    std::printf("TestSoftBodyVolumePressure skipped (PRIMAL_ENABLE_SOFT_BODY=0)\n");
    return 0;
}
#else

struct pressure_sample {
    f32 nrt{ 0.f };
    f32 volume_m3{ 0.f };
    f32 aabb_vol{ 0.f };
    f32 metric{ 0.f };
};

static soft_cooked_cloth make_closed_cube(f32 scale = 0.3f)
{
    soft_cooked_cloth mesh{};
    mesh.vertex_count = 8;
    mesh.triangle_count = 12;
    mesh.positions_xyz_m = {
        0,0,0, 1,0,0, 1,1,0, 0,1,0,
        0,0,1, 1,0,1, 1,1,1, 0,1,1,
    };
    for (f32& v : mesh.positions_xyz_m) v *= scale;
    // Center about origin for stable COM.
    for (u32 i = 0; i < 8; ++i) {
        mesh.positions_xyz_m[i * 3 + 0] -= 0.5f * scale;
        mesh.positions_xyz_m[i * 3 + 1] -= 0.5f * scale;
        mesh.positions_xyz_m[i * 3 + 2] -= 0.5f * scale;
    }
    mesh.triangles = {
        0,2,1, 0,3,2,
        4,5,6, 4,6,7,
        0,1,5, 0,5,4,
        3,6,2, 3,7,6,
        0,7,3, 0,4,7,
        1,2,6, 1,6,5,
    };
    const f32 mass = 0.05f;
    mesh.mass_kg.assign(8, mass);
    mesh.inv_mass.assign(8, 1.f / mass);
    mesh.rest_mass_kg = mass * 8.f;
    f32 vol = 0.f;
    CHECK(soft_validate_closed_shell(mesh.positions_xyz_m.data(), mesh.vertex_count,
                                     mesh.triangles.data(), mesh.triangle_count,
                                     &vol, nullptr) == soft_cook_error::ok);
    CHECK(vol > 0.f);
    return mesh;
}

static pressure_sample sample_after(soft_cooked_cloth& mesh, f32 nrt, int steps)
{
    pressure_sample out{};
    out.nrt = nrt;
    soft_cloth_create_desc create{};
    create.cooked = &mesh;
    create.damping_per_s = 0.05f;
    create.iterations = 10;
    create.gravity_factor = 0.f; // isolate pressure response
    create.update_com_position = true;
    create.pressure_nrt = nrt;
    soft_id id{};
    CHECK(soft_create_cloth(create, id) == soft_result::ok);
    set_running(true);
    for (int i = 0; i < steps; ++i) step_once();
    f32 got_nrt = -1.f, vol = -1.f;
    CHECK(soft_get_pressure_volume(id, &got_nrt, &vol) == soft_result::ok);
    CHECK(std::fabs(got_nrt - nrt) < 1e-6f);
    CHECK(std::isfinite(vol) && vol > 0.f);
    soft_state st{};
    CHECK(soft_get_state(id, st) == soft_result::ok);
    const f32 dx = st.aabb_max_m.x - st.aabb_min_m.x;
    const f32 dy = st.aabb_max_m.y - st.aabb_min_m.y;
    const f32 dz = st.aabb_max_m.z - st.aabb_min_m.z;
    const f32 aabb_vol = dx * dy * dz;
    CHECK(std::isfinite(aabb_vol) && aabb_vol > 0.f);
    out.volume_m3 = vol;
    out.aabb_vol = aabb_vol;
    // Prefer solver volume when positive; AABB stays a stable expand proxy.
    out.metric = vol;
    std::printf(
        "SoftBody V01 nRT/V freeze nrt=%.1f volume_m3=%.6f aabb_vol=%.6f metric=%.6f steps=%d\n",
        nrt, vol, aabb_vol, out.metric, steps);
    CHECK(soft_remove(id) == soft_result::ok);
    return out;
}

int main()
{
    const soft_caps caps = soft_capabilities();
    CHECK((caps.modes & 2u) == 2u); // pressure_shell advertised

    settings s{};
    s.max_worker_threads = 0;
    CHECK(initialize(s));

    soft_cooked_cloth mesh = make_closed_cube(0.3f);
    const int steps = 90;
    const pressure_sample s0 = sample_after(mesh, 0.f, steps);
    const pressure_sample s_low = sample_after(mesh, 200.f, steps);
    const pressure_sample s_high = sample_after(mesh, 800.f, steps);

    // Solver volume and AABB both expand with nRT (pressure, not volume-stiffness alone).
    CHECK(s_low.metric > s0.metric);
    CHECK(s_high.metric > s_low.metric);
    CHECK(s_low.aabb_vol > s0.aabb_vol);
    CHECK(s_high.aabb_vol > s_low.aabb_vol);

    // Formal relative freezes (calibrated on Soft body-proven pressure path).
    CHECK(s_low.metric / s0.metric >= 1.005f);
    CHECK(s_high.metric / s_low.metric >= 1.01f);
    CHECK(s_low.aabb_vol / s0.aabb_vol >= 2.0f);
    CHECK(s_high.aabb_vol / s_low.aabb_vol >= 1.2f);
    std::printf(
        "SoftBody V01 nRT/V ratios metric_low/off=%.4f metric_high/low=%.4f "
        "aabb_low/off=%.4f aabb_high/low=%.4f\n",
        s_low.metric / s0.metric, s_high.metric / s_low.metric,
        s_low.aabb_vol / s0.aabb_vol, s_high.aabb_vol / s_low.aabb_vol);

    // Open shell + pressure must reject before create.
    {
        soft_cooked_cloth open = mesh;
        open.triangles.resize(open.triangles.size() - 3);
        open.triangle_count = u32(open.triangles.size() / 3);
        soft_cloth_create_desc create{};
        create.cooked = &open;
        create.iterations = 5;
        create.pressure_nrt = 200.f;
        soft_id id{};
        CHECK(soft_create_cloth(create, id) == soft_result::bad_asset);
        CHECK(id.value == 0);
    }

    shutdown();

    if (g_fails) {
        std::printf("TestSoftBodyVolumePressure FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodyVolumePressure PASSED\n");
    return 0;
}
#endif

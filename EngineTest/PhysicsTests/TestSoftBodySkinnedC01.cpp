// SB6 C01 lite: skinned cape — attach verts track skeleton ≤2 mm; hem lags (no hard skin).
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
    std::printf("TestSoftBodySkinnedC01 skipped (PRIMAL_ENABLE_SOFT_BODY=0)\n");
    return 0;
}
#else

static void identity_at(f32* m16, f32 x, f32 y, f32 z)
{
    for (int i = 0; i < 16; ++i) m16[i] = 0.f;
    m16[0] = m16[5] = m16[10] = m16[15] = 1.f;
    m16[12] = x;
    m16[13] = y;
    m16[14] = z;
}

static void rot_x_at(f32* m16, f32 x, f32 y, f32 z, f32 rad)
{
    const f32 c = std::cos(rad);
    const f32 s = std::sin(rad);
    for (int i = 0; i < 16; ++i) m16[i] = 0.f;
    // column-major Rx
    m16[0] = 1.f;
    m16[5] = c;
    m16[6] = s;
    m16[9] = -s;
    m16[10] = c;
    m16[15] = 1.f;
    m16[12] = x;
    m16[13] = y;
    m16[14] = z;
}

static soft_cooked_cloth make_cape(u32 nx, u32 nz, f32 spacing, f32 y)
{
    soft_cooked_cloth mesh{};
    mesh.vertex_count = nx * nz;
    mesh.positions_xyz_m.resize(mesh.vertex_count * 3u);
    mesh.mass_kg.resize(mesh.vertex_count);
    mesh.inv_mass.resize(mesh.vertex_count);
    const f32 mass = 0.02f;
    for (u32 z = 0; z < nz; ++z) {
        for (u32 x = 0; x < nx; ++x) {
            const u32 i = x + z * nx;
            mesh.positions_xyz_m[i * 3 + 0] = (f32(x) - 0.5f * f32(nx - 1)) * spacing;
            mesh.positions_xyz_m[i * 3 + 1] = y;
            mesh.positions_xyz_m[i * 3 + 2] = f32(z) * spacing;
            // Top row (z=0) kinematic attach; rest free hem.
            if (z == 0) {
                mesh.mass_kg[i] = 0.f;
                mesh.inv_mass[i] = 0.f;
            } else {
                mesh.mass_kg[i] = mass;
                mesh.inv_mass[i] = 1.f / mass;
            }
        }
    }
    mesh.rest_mass_kg = mass * f32((nz - 1) * nx);
    // Quads → tris along Z then X.
    for (u32 z = 0; z + 1 < nz; ++z) {
        for (u32 x = 0; x + 1 < nx; ++x) {
            const u32 i00 = x + z * nx;
            const u32 i10 = (x + 1) + z * nx;
            const u32 i01 = x + (z + 1) * nx;
            const u32 i11 = (x + 1) + (z + 1) * nx;
            mesh.triangles.push_back(i00);
            mesh.triangles.push_back(i01);
            mesh.triangles.push_back(i10);
            mesh.triangles.push_back(i10);
            mesh.triangles.push_back(i01);
            mesh.triangles.push_back(i11);
        }
    }
    mesh.triangle_count = u32(mesh.triangles.size() / 3);
    return mesh;
}

static f32 dist3(const f32* a, const f32* b)
{
    const f32 dx = a[0] - b[0];
    const f32 dy = a[1] - b[1];
    const f32 dz = a[2] - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

int main()
{
    CHECK((soft_capabilities().modes & 8u) == 8u);

    settings s{};
    s.max_worker_threads = 0;
    CHECK(initialize(s));

    constexpr u32 nx = 5;
    constexpr u32 nz = 7;
    constexpr f32 spacing = 0.1f;
    constexpr f32 y0 = 1.5f;
    soft_cooked_cloth mesh = make_cape(nx, nz, spacing, y0);

    constexpr u32 n_joints = 2;
    f32 bind[n_joints * 16];
    identity_at(bind + 0, 0.f, y0, 0.f);
    identity_at(bind + 16, 0.f, y0, spacing * f32(nz - 1) * 0.5f);

    soft_skinned_cloth_desc desc{};
    desc.cooked = &mesh;
    desc.position_m = math::v3{ 0.f, 0.f, 0.f };
    desc.joint_count = n_joints;
    desc.bind_joint_world_4x4 = bind;
    desc.free_max_distance_m = 0.2f;
    desc.gravity_factor = 1.f;
    desc.iterations = 5;
    soft_id id{};
    CHECK(soft_create_skinned_cloth(desc, id) == soft_result::ok);

    u32 n_vert = 0;
    CHECK(soft_copy_positions(id, nullptr, 0, &n_vert) == soft_result::ok);
    CHECK(n_vert == mesh.vertex_count);
    std::vector<f32> pos(n_vert * 3u);
    std::vector<f32> hard(n_vert * 3u);

    // Quick turn: rotate distal joint about X (~35°), keep updating skin each step.
    f32 pose[n_joints * 16];
    identity_at(pose + 0, 0.f, y0, 0.f);
    rot_x_at(pose + 16, 0.f, y0, spacing * f32(nz - 1) * 0.5f, 0.6f);

    set_running(true);
    for (int i = 0; i < 45; ++i) {
        CHECK(soft_set_joint_matrices_world(id, pose, n_joints, false) == soft_result::ok);
        step_once();
    }

    CHECK(soft_copy_positions(id, pos.data(), n_vert, &n_vert) == soft_result::ok);

    // Hard-skin snapshot = skeleton target for this step (no second soft solve).
    CHECK(soft_set_joint_matrices_world(id, pose, n_joints, true) == soft_result::ok);
    CHECK(soft_copy_positions(id, hard.data(), n_vert, &n_vert) == soft_result::ok);

    // Attach row (MaxDistance=0) must match skeleton target ≤2 mm same step.
    f32 max_attach_err = 0.f;
    for (u32 x = 0; x < nx; ++x) {
        const f32 err = dist3(&pos[x * 3], &hard[x * 3]);
        if (err > max_attach_err) max_attach_err = err;
    }
    CHECK(max_attach_err <= 0.002f);

    // Hem lags: soft positions differ from hard-skinned targets (no double hard skin).
    f32 max_hem_lag = 0.f;
    f32 attach_y = 0.f, hem_y = 0.f;
    for (u32 x = 0; x < nx; ++x) {
        attach_y += pos[x * 3 + 1];
        const u32 hi = x + (nz - 1) * nx;
        hem_y += pos[hi * 3 + 1];
        const f32 lag = dist3(&pos[hi * 3], &hard[hi * 3]);
        if (lag > max_hem_lag) max_hem_lag = lag;
    }
    attach_y /= f32(nx);
    hem_y /= f32(nx);
    CHECK(hem_y < attach_y - 0.02f);
    CHECK(max_hem_lag >= 0.01f);
    std::printf(
        "SoftBody C01 lite n_vert=%u max_attach_err_m=%.5f max_hem_lag_m=%.4f "
        "attach_y=%.4f hem_y=%.4f\n",
        n_vert, max_attach_err, max_hem_lag, attach_y, hem_y);

    soft_remove(id);
    shutdown();

    if (g_fails) {
        std::printf("TestSoftBodySkinnedC01 FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodySkinnedC01 PASSED\n");
    return 0;
}
#endif

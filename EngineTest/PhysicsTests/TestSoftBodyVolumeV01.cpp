// SB5 V01 lite: closed-shell topology / volume gate before soft create.
// Formal: pressure off/low/high expand response + nRT/V logging — deferred.
#include "Simulation/SoftBodyCook.h"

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

static void unit_cube(std::vector<f32>& pos, std::vector<u32>& tri)
{
    // Axis-aligned unit cube [0,1]^3, outward winding.
    pos = {
        0,0,0, 1,0,0, 1,1,0, 0,1,0, // z=0
        0,0,1, 1,0,1, 1,1,1, 0,1,1, // z=1
    };
    // Outward (positive signed volume about origin for unit cube).
    tri = {
        // -Z (looking along +Z from outside ⇒ CW when viewed from +Z? use CCW from outside)
        0,2,1, 0,3,2,
        // +Z
        4,5,6, 4,6,7,
        // -Y
        0,1,5, 0,5,4,
        // +Y
        3,6,2, 3,7,6,
        // -X
        0,7,3, 0,4,7,
        // +X
        1,2,6, 1,6,5,
    };
}

int main()
{
    std::vector<f32> pos;
    std::vector<u32> tri;
    unit_cube(pos, tri);

    soft_cook_issue issue{};
    f32 vol = 0.f;
    CHECK(soft_validate_closed_shell(pos.data(), 8, tri.data(), 12, &vol, &issue)
          == soft_cook_error::ok);
    CHECK(std::fabs(vol - 1.f) < 1e-4f);
    std::printf("SoftBody V01 lite closed_cube volume_m3=%.6f\n", vol);

    // Open shell: drop one triangle.
    {
        std::vector<u32> open(tri.begin(), tri.end() - 3);
        f32 v = 0.f;
        CHECK(soft_validate_closed_shell(pos.data(), 8, open.data(), 11, &v, &issue)
              == soft_cook_error::open_shell);
    }

    // Local reversed winding on one face (breaks opposite-winding edge pairing).
    {
        std::vector<u32> bad = tri;
        // Flip first triangle 0,2,1 → 0,1,2.
        bad[0] = 0; bad[1] = 1; bad[2] = 2;
        f32 v = 0.f;
        CHECK(soft_validate_closed_shell(pos.data(), 8, bad.data(), 12, &v, &issue)
              == soft_cook_error::reversed_winding);
    }

    // Globally inverted shell (all faces flipped) → negative volume.
    {
        std::vector<u32> inv = tri;
        for (u32 f = 0; f < 12; ++f) {
            std::swap(inv[f * 3 + 1], inv[f * 3 + 2]);
        }
        f32 v = 0.f;
        CHECK(soft_validate_closed_shell(pos.data(), 8, inv.data(), 12, &v, &issue)
              == soft_cook_error::reversed_winding);
        CHECK(v < 0.f);
    }

    // Zero volume: squash to plane z=0.
    {
        std::vector<f32> flat = pos;
        for (u32 i = 0; i < 8; ++i) flat[i * 3 + 2] = 0.f;
        f32 v = 0.f;
        CHECK(soft_validate_closed_shell(flat.data(), 8, tri.data(), 12, &v, &issue)
              == soft_cook_error::zero_volume);
        CHECK(std::fabs(v) < 1e-6f);
    }

    if (g_fails) {
        std::printf("TestSoftBodyVolumeV01 FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodyVolumeV01 PASSED\n");
    return 0;
}

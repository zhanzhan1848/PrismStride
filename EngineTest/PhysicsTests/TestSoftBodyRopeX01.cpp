// SB7 X01 lite: rope catenary (fixed ends) + one-end release with floor soft↔rigid contact.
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
    std::printf("TestSoftBodyRopeX01 skipped (PRIMAL_ENABLE_SOFT_BODY=0)\n");
    return 0;
}
#else

static f32 dist3(const f32* a, const math::v3& b)
{
    const f32 dx = a[0] - b.x, dy = a[1] - b.y, dz = a[2] - b.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

int main()
{
    CHECK((soft_capabilities().modes & 16u) == 16u);

    settings s{};
    s.max_worker_threads = 0;
    CHECK(initialize(s));

    body_desc floor{};
    floor.s = body_desc::shape::box;
    floor.m = body_desc::mode::static_body;
    floor.half_extents = math::v3{ 3.f, 0.05f, 3.f };
    floor.position = math::v3{ 0.f, 0.f, 0.f };
    floor.layer = layers::kStatic;
    CHECK(body_create(floor) != 0);

    const math::v3 a{ -0.5f, 1.6f, 0.f };
    const math::v3 b{ 0.5f, 1.6f, 0.f };
    const f32 rest_len = 1.35f; // > span so gravity forms a catenary

    soft_rope_desc rope{};
    rope.segment_count = 20;
    rope.length_m = rest_len;
    rope.width_m = 0.015f;
    rope.anchor_a_m = a;
    rope.anchor_b_m = b;
    rope.fix_anchor_a = true;
    rope.fix_anchor_b = true;
    rope.iterations = 12;
    soft_id id{};
    CHECK(soft_create_rope(rope, id) == soft_result::ok);

    set_running(true);
    for (int i = 0; i < 120; ++i) step_once();

    u32 n = 0;
    CHECK(soft_copy_positions(id, nullptr, 0, &n) == soft_result::ok);
    std::vector<f32> pos(n * 3u);
    CHECK(soft_copy_positions(id, pos.data(), n, &n) == soft_result::ok);

    // Endpoints track anchors (rail 0 verts 0 and last-1*2).
    const u32 n_along = rope.segment_count + 1u;
    CHECK(dist3(&pos[0], a) <= 0.002f);
    CHECK(dist3(&pos[(n_along - 1u) * 2u * 3u], b) <= 0.002f);

    f32 len = 0.f;
    CHECK(soft_get_rope_length(id, &len) == soft_result::ok);
    CHECK(std::fabs(len - rest_len) / rest_len <= 0.03f);

    // Catenary: mid centerline below chord height.
    const u32 mid = (n_along / 2u) * 2u;
    CHECK(pos[mid * 3 + 1] < a.y - 0.02f);
    std::printf("SoftBody X01 catenary len=%.4f mid_y=%.4f\n", len, pos[mid * 3 + 1]);

    soft_remove(id);

    // Release fixture: fix only A; longer rest + short initial span → free end must reach floor.
    rope.fix_anchor_b = false;
    rope.length_m = 1.8f;
    rope.anchor_a_m = math::v3{ 0.f, 1.2f, 0.f };
    rope.anchor_b_m = math::v3{ 0.25f, 1.2f, 0.f };
    CHECK(soft_create_rope(rope, id) == soft_result::ok);
    u32 contacts = 0;
    for (int i = 0; i < 360; ++i) {
        step_once();
        soft_contact_event evs[32];
        contacts += soft_drain_contacts(evs, 32);
    }
    CHECK(soft_copy_positions(id, nullptr, 0, &n) == soft_result::ok);
    pos.resize(n * 3u);
    CHECK(soft_copy_positions(id, pos.data(), n, &n) == soft_result::ok);
    CHECK(dist3(&pos[0], rope.anchor_a_m) <= 0.002f);
    const f32 free_y = pos[(n_along - 1u) * 2u * 3 + 1];
    CHECK(free_y < 0.9f);
    CHECK(contacts > 0 || free_y < 0.2f);
    std::printf("SoftBody X01 release free_y=%.4f contacts=%u\n", free_y, contacts);

    soft_remove(id);
    shutdown();

    if (g_fails) {
        std::printf("TestSoftBodyRopeX01 FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("TestSoftBodyRopeX01 PASSED\n");
    return 0;
}
#endif

// UnitSDFCascadeClip — P9C-1 multi-cascade nested AABB clip & monotonic
// switching + P9.0 SDFTraceAuditCounters + P9B-1 SDFHardwareFilterPolicy tests.
//
// Covers all 4 required P9.md §6 ray geometries against a pointwise finest-
// cascade oracle:
//   1. Outside entering single & 3-cascade nested SDF
//   2. Outside pointing away
//   3. Parallel grazing face (zero direction component)
//   4. Starting in coarse cascade 1 -> entering fine cascade 0 -> returning to
//      coarse cascade 1 -> exiting cascade 1

#include "Graphics/Lumen/SDFTraceAudit.h"
#include "Graphics/Lumen/SDFHardwareFilterPolicy.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace primal::graphics::lumen;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
        ++g_failures; \
    } \
} while (0)

int PointwiseFinestCascade(const float p[3], const SDFCascadeBox* boxes, u32 cc) {
    for (u32 c = 0; c < cc; ++c) {
        if (IsPointInsideBoxCPU(p, boxes[c])) return static_cast<int>(c);
    }
    return -1;
}

void VerifyPlanMatchesOracle(const char* label,
                             const float o[3], const float d[3],
                             const SDFCascadeBox* boxes, u32 cc,
                             float rayMax,
                             bool expectHit, bool expectMonotonic) {
    const auto plan = BuildMultiCascadeClipPlanCPU(o, d, boxes, cc, rayMax);
    EXPECT_TRUE(plan.anyHit == expectHit, label);
    EXPECT_TRUE(plan.monotonicOutward == expectMonotonic, label);
    if (!expectHit) {
        // Verify no sample along [0, rayMax] lands inside any cascade.
        for (int i = 0; i <= 200; ++i) {
            const float t = (rayMax * float(i)) / 200.0f;
            const float p[3] = {o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t};
            EXPECT_TRUE(PointwiseFinestCascade(p, boxes, cc) == -1, label);
        }
        return;
    }

    u32 cursor = 0u;
    const int kSteps = 400;
    for (int i = 0; i <= kSteps; ++i) {
        const float t = (rayMax * float(i)) / float(kSteps);
        const float p[3] = {o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t};
        // Skip exact boundary planes within 1e-4 epsilon where half-open intervals flip.
        bool nearBoundary = false;
        for (u32 c = 0; c < cc; ++c) {
            if (plan.hit[c] && (std::fabs(t - plan.enter[c]) < 2e-3f || std::fabs(t - plan.exit[c]) < 2e-3f)) {
                nearBoundary = true;
            }
        }
        if (nearBoundary) continue;
        const int oracle = PointwiseFinestCascade(p, boxes, cc);
        const int selected = (t < plan.unionEnter || t > plan.unionExit)
            ? -1
            : plan.SelectCascadeAt(t, cursor);
        if (selected != oracle) {
            std::fprintf(stderr, "[FAIL] %s mismatch at t=%.4f: selected=%d oracle=%d (monotonic=%d)\n",
                         label, t, selected, oracle, plan.monotonicOutward ? 1 : 0);
            ++g_failures;
            break;
        }
    }
}

void TestNestedCascades() {
    // 3 strictly nested cascades centered at origin:
    //   c0: [-4, 4]^3, c1: [-12, 12]^3, c2: [-32, 32]^3
    const SDFCascadeBox nested[3] = {
        {{-4.0f, -4.0f, -4.0f}, {8.0f, 8.0f, 8.0f}},
        {{-12.0f, -12.0f, -12.0f}, {24.0f, 24.0f, 24.0f}},
        {{-32.0f, -32.0f, -32.0f}, {64.0f, 64.0f, 64.0f}},
    };

    // Case 1a: Origin inside finest cascade 0 -> strictly monotonic outward 0 -> 1 -> 2 -> exit
    {
        const float o[3] = {0.5f, -0.25f, 0.1f};
        const float d[3] = {0.8f, 0.4f, 0.4472136f};
        VerifyPlanMatchesOracle("nested_inside_c0_monotonic", o, d, nested, 3, 60.0f, true, true);
    }

    // Case 1b: Outside entering 3-cascade nested SDF -> NOT monotonic (enters 2 -> 1 -> 0 -> 1 -> 2)
    {
        const float o[3] = {-40.0f, 0.5f, -0.5f};
        const float d[3] = {1.0f, 0.0f, 0.0f};
        VerifyPlanMatchesOracle("nested_outside_entering", o, d, nested, 3, 90.0f, true, false);
        const auto plan = BuildMultiCascadeClipPlanCPU(o, d, nested, 3, 90.0f);
        EXPECT_TRUE(std::fabs(plan.unionEnter - 8.0f) < 1e-4f, "outside enter = 8.0");
        EXPECT_TRUE(std::fabs(plan.unionExit - 72.0f) < 1e-4f, "outside exit = 72.0");
    }

    // Case 2: Outside pointing away -> miss
    {
        const float o[3] = {40.0f, 0.0f, 0.0f};
        const float d[3] = {1.0f, 0.0f, 0.0f};
        VerifyPlanMatchesOracle("nested_outside_away", o, d, nested, 3, 80.0f, false, false);
    }

    // Case 3: Parallel grazing face (zero direction on Y/Z, inside Y/Z bounds & outside Y/Z bounds)
    {
        const float oIn[3] = {-50.0f, -4.0f, 0.0f};   // exact min face of c0 (inclusive)
        const float dX[3] = {1.0f, 0.0f, 0.0f};
        VerifyPlanMatchesOracle("parallel_face_in", oIn, dX, nested, 3, 100.0f, true, false);

        const float oOut[3] = {-50.0f, 32.0f, 0.0f}; // exact max face of c2 (half-open exclusive)
        VerifyPlanMatchesOracle("parallel_face_out", oOut, dX, nested, 3, 100.0f, false, false);
    }

    // Case 4: Starting in coarse cascade 1 -> entering fine cascade 0 -> returning to coarse cascade 1 -> exiting
    {
        const float o[3] = {-8.0f, 0.0f, 0.0f};
        const float d[3] = {1.0f, 0.0f, 0.0f};
        VerifyPlanMatchesOracle("coarse_to_fine_to_coarse", o, d, nested, 3, 50.0f, true, false);
        const auto plan = BuildMultiCascadeClipPlanCPU(o, d, nested, 3, 50.0f);
        u32 cursor = 0u;
        EXPECT_TRUE(plan.SelectCascadeAt(1.0f, cursor) == 1, "t=1 in c1");
        EXPECT_TRUE(plan.SelectCascadeAt(8.0f, cursor) == 0, "t=8 in c0");
        EXPECT_TRUE(plan.SelectCascadeAt(15.0f, cursor) == 1, "t=15 back in c1");
        EXPECT_TRUE(plan.SelectCascadeAt(25.0f, cursor) == 2, "t=25 in c2");
        EXPECT_TRUE(plan.SelectCascadeAt(45.0f, cursor) == -1, "t=45 exited all");
    }

    // Non-nested cascades must NOT activate monotonicOutward even when starting in c0
    {
        const SDFCascadeBox shifted[2] = {
            {{0.0f, 0.0f, 0.0f}, {10.0f, 10.0f, 10.0f}},
            {{5.0f, 0.0f, 0.0f}, {10.0f, 10.0f, 10.0f}},
        };
        const float o[3] = {2.0f, 2.0f, 2.0f};
        const float d[3] = {1.0f, 0.0f, 0.0f};
        VerifyPlanMatchesOracle("non_nested_fallback", o, d, shifted, 2, 30.0f, true, false);
    }
}

void TestAuditCounters() {
    EXPECT_TRUE(SDFTraceAuditCounters::StepHistogramBucket(0u) == 0u, "hist 0");
    EXPECT_TRUE(SDFTraceAuditCounters::StepHistogramBucket(4u) == 1u, "hist 1..4");
    EXPECT_TRUE(SDFTraceAuditCounters::StepHistogramBucket(5u) == 2u, "hist 5..8");
    EXPECT_TRUE(SDFTraceAuditCounters::StepHistogramBucket(16u) == 3u, "hist 9..16");
    EXPECT_TRUE(SDFTraceAuditCounters::StepHistogramBucket(24u) == 4u, "hist 17..24");
    EXPECT_TRUE(SDFTraceAuditCounters::StepHistogramBucket(32u) == 5u, "hist 25..32");
    EXPECT_TRUE(SDFTraceAuditCounters::StepHistogramBucket(47u) == 6u, "hist 33..47");
    EXPECT_TRUE(SDFTraceAuditCounters::StepHistogramBucket(48u) == 7u, "hist 48+");

    SDFTraceAuditCounters a{}, b{};
    a.total_rays = 100; a.entered_sdf_rays = 80; a.total_steps = 640; a.exit_hit = 60; a.step_hist[2] = 50;
    b.total_rays = 50;  b.entered_sdf_rays = 50; b.total_steps = 300; b.exit_hit = 40; b.step_hist[2] = 25;
    a.Accumulate(b);
    EXPECT_TRUE(a.total_rays == 150 && a.entered_sdf_rays == 130 && a.total_steps == 940 && a.step_hist[2] == 75,
                "audit accumulate");

    // Default policy check: CanHardwareLinearFilterSDF must fail-closed on null device / invalid handle.
    EXPECT_TRUE(!CanHardwareLinearFilterSDF(nullptr, primal::graphics::rhi::handles::INVALID_RESOURCE),
                "policy fail-closed on null device");
}

} // namespace

int main() {
    TestNestedCascades();
    TestAuditCounters();
    if (g_failures > 0) {
        std::fprintf(stderr, "UnitSDFCascadeClip FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("UnitSDFCascadeClip PASSED\n");
    return 0;
}

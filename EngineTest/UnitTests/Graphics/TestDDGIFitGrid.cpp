#include "../TestFramework.h"
#include "Utilities/MathTypes.h"
#include <limits>
#include "../../../Engine/Graphics/Lumen/DDGIFitGrid.h"

using namespace prism::graphics::lumen;

namespace prism::test
{
    // 计划 §6.1：Sponza 几何 AABB（37.2×15.6×22.9）@ spacing 3.0 的逐轴推导
    Engine::Test::TestResult TestFitCountsSponzaSpacing3()
    {
        // ceil(E/S)+1：37.2/3→ceil(12.4)=13+1=14；15.6/3→6+1=7；22.9/3→8+1=9
        TEST_ASSERT(DDGIFitCountForAxis(37.2f, 3.0f) == 14, "x axis 37.2/3.0 must derive 14");
        TEST_ASSERT(DDGIFitCountForAxis(15.6f, 3.0f) == 7,  "y axis 15.6/3.0 must derive 7");
        TEST_ASSERT(DDGIFitCountForAxis(22.9f, 3.0f) == 9,  "z axis 22.9/3.0 must derive 9");
        return Engine::Test::TestResult::Passed;
    }

    // 整盒推导：origin = fit_min 角点、covered = (N-1)*S >= E
    Engine::Test::TestResult TestFitGridFromBounds()
    {
        const math::v3 bmin{-19.21f, -1.26f, -11.83f};
        const math::v3 bmax{ 18.00f, 14.29f,  11.05f};
        const DDGIFitGrid g = DDGIFitGridFromBounds(bmin, bmax, 3.0f);

        TEST_ASSERT(g.count_x == 14 && g.count_y == 7 && g.count_z == 9,
                    "Sponza bbox @3.0 must derive 14x7x9 (plan §3.1)");
        TEST_ASSERT(g.origin.x == bmin.x && g.origin.y == bmin.y && g.origin.z == bmin.z,
                    "probe[0] must sit on the fit box min corner");
        TEST_ASSERT(g.covered.x >= 37.2f && g.covered.y >= 15.6f && g.covered.z >= 22.9f,
                    "(N-1)*S must cover the fit box on every axis");
        TEST_ASSERT_FLOAT_EQ(g.covered.x, 39.0f, 1e-4f, "x covered = 13*3");
        TEST_ASSERT_FLOAT_EQ(g.covered.y, 18.0f, 1e-4f, "y covered = 6*3");
        TEST_ASSERT_FLOAT_EQ(g.covered.z, 24.0f, 1e-4f, "z covered = 8*3");

        // 882 probes：与计划 §3.1 的 probe 数一致
        TEST_ASSERT(g.count_x * g.count_y * g.count_z == 882u, "total probes must be 882");
        return Engine::Test::TestResult::Passed;
    }

    // margin 外扩：每 side +margin 后再推导
    Engine::Test::TestResult TestFitGridMargin()
    {
        const math::v3 bmin{0.0f, 0.0f, 0.0f};
        const math::v3 bmax{30.0f, 30.0f, 30.0f};
        // margin 0: ceil(30/3)+1 = 11
        const DDGIFitGrid g0 = DDGIFitGridFromBounds(bmin, bmax, 3.0f, 0.0f);
        TEST_ASSERT(g0.count_x == 11, "30/3.0 without margin must derive 11");
        // margin 1.5 → extent 33 → ceil(11)+1 = 12
        const DDGIFitGrid g1 = DDGIFitGridFromBounds(bmin, bmax, 3.0f, 1.5f);
        TEST_ASSERT(g1.count_x == 12, "margin 1.5 must expand 30→33 and derive 12");
        TEST_ASSERT_FLOAT_EQ(g1.origin.x, -1.5f, 1e-5f, "margin must move origin outward");
        TEST_ASSERT_FLOAT_EQ(g1.covered.x, 33.0f, 1e-4f, "covered must reach the expanded box");
        return Engine::Test::TestResult::Passed;
    }

    // clamp 边界：[4, 64]（GIEditorPanel 既有钳制范围）
    Engine::Test::TestResult TestFitCountClamp()
    {
        TEST_ASSERT(DDGIFitCountForAxis(0.0f, 3.0f) == 4, "zero extent clamps to min 4");
        TEST_ASSERT(DDGIFitCountForAxis(1.0f, 3.0f) == 4, "tiny extent clamps to min 4");
        TEST_ASSERT(DDGIFitCountForAxis(1e6f, 0.5f) == 64, "huge extent clamps to max 64");
        // 负 extent（反转盒）按 0 处理 → min
        TEST_ASSERT(DDGIFitCountForAxis(-5.0f, 3.0f) == 4, "negative extent clamps to min 4");
        // spacing <= 0 防御：回退 1.0，不产生退化网格
        TEST_ASSERT(DDGIFitCountForAxis(10.0f, 0.0f) == 11, "spacing 0 falls back to 1.0");
        TEST_ASSERT(DDGIFitCountForAxis(10.0f, -2.0f) == 11, "negative spacing falls back to 1.0");
        return Engine::Test::TestResult::Passed;
    }

    // 排除 float 上取整误判：E/S 恰为整数时不得多加一层
    Engine::Test::TestResult TestFitCountExactDivision()
    {
        TEST_ASSERT(DDGIFitCountForAxis(30.0f, 3.0f) == 11, "exact division 30/3 needs ceil=10+1=11");
        TEST_ASSERT(DDGIFitCountForAxis(36.0f, 3.0f) == 13, "exact division 36/3 needs ceil=12+1=13");
        return Engine::Test::TestResult::Passed;
    }

    Engine::Test::TestResult TestStaticBounds()
    {
        DDGIStaticInstanceBoundsInput a{};
        a.world_matrix = math::make_m4x4({0,2,0,0}, {-3,0,0,0}, {0,0,4,0}, {9,8,7,1});
        a.bounds_center = {9,8,7}; // Snapshot centers are already in world space.
        a.bounds_radius = 50;
        a.local_extents = {1,2,3};
        auto excluded = a;
        excluded.bounds_center.x = 100;
        excluded.excluded = true;
        auto zero = a;
        zero.bounds_radius = 0;
        auto invalid = a;
        invalid.bounds_center.y = std::numeric_limits<float>::quiet_NaN();
        auto badMatrix = a;
        math::set_elem(badMatrix.world_matrix, 3, 0, std::numeric_limits<float>::infinity());
        auto badExtent = a;
        badExtent.local_extents.z = std::numeric_limits<float>::infinity();
        DDGIStaticInstanceBoundsInput rejected[]{excluded, zero, invalid, badMatrix, badExtent};
        TEST_ASSERT(!DDGIComputeQuantizedStaticBounds({}).valid &&
                    !DDGIComputeQuantizedStaticBounds(rejected).valid, "No static geometry");
        DDGIStaticInstanceBoundsInput mixed[]{a, excluded, zero, invalid, badMatrix, badExtent};
        auto b = DDGIComputeQuantizedStaticBounds(mixed);
        TEST_ASSERT(b.valid && b.static_instance_count == 1, "Only valid static instances contribute");
        TEST_ASSERT(b.raw_min.x == 3 && b.raw_min.y == 6 && b.raw_min.z == -5 &&
                    b.raw_max.x == 15 && b.raw_max.y == 10 && b.raw_max.z == 19, "Rotated nonuniform affine extent");
        auto sphere = a;
        sphere.local_extents.x = -1;
        sphere.bounds_center = {-1.1875f,0,0};
        sphere.bounds_radius = 1;
        DDGIStaticInstanceBoundsInput pair[]{a, sphere};
        const auto coarse = DDGIComputeQuantizedStaticBounds(pair, 1.0f);
        TEST_ASSERT(coarse.quantized_min.x == -3 && coarse.quantized_max.x == 15,
                    "Whole-metre quantization is still available");
        auto first = DDGIComputeQuantizedStaticBounds(pair, 0.125f);
        TEST_ASSERT(first.raw_min.x == -2.1875f && first.quantized_min.x == -2.25f && first.quantized_max.x == 15,
                    "Round the sphere outward to the next eighth of a metre");
        // All inputs here are exact binary fractions. Walk to +500 m in
        // eighth-metre steps, including the 1 m boundary, without a tolerance.
        for (int i = 1; i <= 4000; ++i) {
            sphere.bounds_center.x += 0.125f;
            const auto shifted = DDGIComputeQuantizedStaticBounds({&sphere, 1}, 0.125f);
            TEST_ASSERT(shifted.quantized_min.x == first.quantized_min.x + i * 0.125f &&
                        shifted.quantized_max.x == -0.125f + i * 0.125f,
                        "Eighth-metre translations preserve both quantized faces exactly");
        }
        const math::v3 delta{500,-240,1000};
        for (auto& instance : pair) {
            instance.bounds_center = instance.bounds_center + delta;
            math::set_column(instance.world_matrix, 3, {509,-232,1007,1});
        }
        auto moved = DDGIComputeQuantizedStaticBounds(pair, 0.125f);
        auto g = DDGIFitGridFromBounds(first.quantized_min, first.quantized_max, 3);
        auto h = DDGIFitGridFromBounds(moved.quantized_min, moved.quantized_max, 3);
        TEST_ASSERT(g.count_x == h.count_x && g.count_y == h.count_y && g.count_z == h.count_z &&
                    h.origin.x == g.origin.x+500 && h.origin.y == g.origin.y-240 && h.origin.z == g.origin.z+1000,
                    "Integer translations preserve counts and shift the origin exactly");
        TEST_ASSERT(h.origin.x+h.covered.x >= moved.raw_max.x && h.origin.y+h.covered.y >= moved.raw_max.y &&
                    h.origin.z+h.covered.z >= moved.raw_max.z, "Full coverage after transformation");
        return Engine::Test::TestResult::Passed;
    }

    Engine::Test::TestResult TestContinuousStaticFit()
    {
        DDGIStaticInstanceBoundsInput box{};
        box.world_matrix = math::make_m4x4({1,0,0,0}, {0,1,0,0}, {0,0,1,0}, {0,0,0,1});
        box.bounds_center = {-0.625f,6.5f,-0.375f};
        box.bounds_radius = 24;
        box.local_extents = {18.59375f,7.78125f,11.4375f};
        const auto first = DDGIComputeQuantizedStaticBounds({&box, 1});
        const auto g = DDGIFitGridFromBounds(first.quantized_min, first.quantized_max, 3);
        TEST_ASSERT(first.valid && g.origin.x == first.raw_min.x && g.origin.y == first.raw_min.y &&
                    g.origin.z == first.raw_min.z && g.count_x == 14 && g.count_y == 7 && g.count_z == 9,
                    "Static auto-fit starts exactly at the tight box");
        const math::v3 delta{500.37f,-12.19f,88.63f};
        box.bounds_center = box.bounds_center + delta;
        math::set_column(box.world_matrix, 3, {delta.x,delta.y,delta.z,1});
        const auto moved = DDGIComputeQuantizedStaticBounds({&box, 1}, 0.0f);
        const auto h = DDGIFitGridFromBounds(moved.quantized_min, moved.quantized_max, 3);
        TEST_ASSERT(h.count_x == g.count_x && h.count_y == g.count_y && h.count_z == g.count_z &&
                    h.origin.x == g.origin.x + delta.x && h.origin.y == g.origin.y + delta.y &&
                    h.origin.z == g.origin.z + delta.z, "Fractional translation preserves grid phase and counts");
        return Engine::Test::TestResult::Passed;
    }

    Engine::Test::TestResult TestAdaptiveSpacing()
    {
        for (auto size : {math::v3{8,4,6}, math::v3{38,17,24}}) {
            auto spacing = DDGIAdaptiveSpacingFromBounds({}, size, 3, 64, 4096);
            TEST_ASSERT(spacing == 3, "Small scenes retain requested spacing");
            auto g = DDGIFitGridFromBounds({}, size, spacing);
            TEST_ASSERT(size.x < 10 || g.count_x*g.count_y*g.count_z == 882, "Reference grid budget");
        }
        const math::v3 large{500,80,500};
        TEST_ASSERT(DDGIAdaptiveSpacingFromBounds({}, large, 3, 2, 4096) == 3,
                    "A reversed spacing interval must respect the requested minimum");
        const float spacing = DDGIAdaptiveSpacingFromBounds({}, large, 3, 64, 4096);
        auto g = DDGIFitGridFromBounds({}, large, spacing);
        TEST_ASSERT(spacing > 3 && spacing <= 64 && g.count_x*g.count_y*g.count_z <= 4096 &&
                    g.covered.x >= 500 && g.covered.y >= 80 && g.covered.z >= 500, "Budget and axis coverage");
        TEST_ASSERT(DDGIAdaptiveSpacingFromBounds({}, large, 3, 16, 4096) == 16, "Respect infeasible cap");
        return Engine::Test::TestResult::Passed;
    }

    void RegisterDDGIFitGridTests(Engine::Test::TestSuite& suite)
    {
        suite.AddTestCase({"Static bounds and affine invariance", TestStaticBounds});
        suite.AddTestCase({"Continuous static fit", TestContinuousStaticFit});
        suite.AddTestCase({"Adaptive spacing", TestAdaptiveSpacing});
        suite.AddTestCase({"FitCounts Sponza Spacing3", TestFitCountsSponzaSpacing3});
        suite.AddTestCase({"FitGrid FromBounds", TestFitGridFromBounds});
        suite.AddTestCase({"FitGrid Margin", TestFitGridMargin});
        suite.AddTestCase({"FitCount Clamp", TestFitCountClamp});
        suite.AddTestCase({"FitCount ExactDivision", TestFitCountExactDivision});
    }
}

int main()
{
    Engine::Test::TestSuite suite("DDGI Fit Grid Tests");

    prism::test::RegisterDDGIFitGridTests(suite);

    const auto runStats = suite.RunAllTests();

    return runStats.failedTests == 0 ? 0 : 1;
}

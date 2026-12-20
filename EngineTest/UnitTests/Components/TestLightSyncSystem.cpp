// === Phase 4.5: LightSyncSystem 集成测试 ===
// 验证 ECS Light 组件 → RenderScene::lights_ 的同步链路真正闭环。
// 这是 Phase 3+4 的"接线"测试：Phase 3 造了组件，Phase 4 让 ForwardSceneRenderer
// 读 GetLights()，Phase 4.5 把两者粘起来。本测试在单元测试层直接调 SyncLightsFromECS
// 验证数据流，不依赖完整渲染管线。

#include "../TestFramework.h"
#include "Engine/Common/PrimitiveTypes.h"
#include "Engine/Common/Id.h"
#include "Engine/Components/Entity.h"
#include "Engine/Components/Transform.h"
#include "Engine/Components/Light.h"
#include "Engine/Components/ComponentTraits.h"
#include "Engine/EngineAPI/GameEntity.h"
#include "Engine/EngineAPI/GameEntity_impl.h"
#include "Engine/Graphics/RenderScene.h"
#include "Engine/Graphics/Scene/LightSyncSystem.h"
#include "Engine/Graphics/Scene/WorldLightSnapshot.h"
#include "Engine/Graphics/Scene/WorldLightGrid.h"
#include <cmath>
#include <vector>
#include <iostream>

using namespace Engine::Test;
using namespace prism::game_entity;
using namespace prism::light;
using namespace prism::component;
using prism::graphics::RenderScene;
using prism::graphics::RenderLight;
using prism::graphics::LightType;
using prism::graphics::scene_sync::SyncLightsFromECS;
using Engine::Test::TestResult;
using Engine::Test::TestSuite;
using Engine::Test::TestCase;

// Helper: create entity with transform at given position
static entity create_entity_at(f32 x, f32 y, f32 z)
{
    prism::transform::init_info tinfo{};
    tinfo.position[0] = x;
    tinfo.position[1] = y;
    tinfo.position[2] = z;
    prism::game_entity::entity_info info{};
    info.transform = &tinfo;
    return prism::game_entity::create(info);
}

// === Test 1: 单个 directional light 同步 ===
TestResult TestSyncOneDirectionalLight()
{
    entity e = create_entity_at(10.f, 20.f, 30.f);
    TEST_ASSERT(e.is_valid(), "Entity should be valid");

    init_info linfo{};
    linfo.type = prism::graphics::light::directional;
    linfo.intensity = 2.5f;
    linfo.color = {0.8f, 0.6f, 0.4f};
    linfo.is_enabled = true;
    e.Add<Light>(linfo);
    TEST_ASSERT(e.Has<Light>(), "Entity should have Light component");

    RenderScene scene;
    SyncLightsFromECS(scene);

    const auto& lights = scene.GetLights();
    TEST_ASSERT_EQ(static_cast<size_t>(1), lights.size(), "Should have 1 light after sync");

    if (!lights.empty()) {
        const RenderLight& rl = lights[0];
        TEST_ASSERT_EQ(static_cast<u32>(LightType::Directional), static_cast<u32>(rl.type),
                       "Type should be Directional");
        TEST_ASSERT(std::abs(2.5f - rl.intensity) < 0.001f, "Intensity should match");
        TEST_ASSERT(std::abs(0.8f - rl.color.x) < 0.001f, "Color R should match");
        TEST_ASSERT(std::abs(0.6f - rl.color.y) < 0.001f, "Color G should match");
        TEST_ASSERT(std::abs(0.4f - rl.color.z) < 0.001f, "Color B should match");
        // Position should come from Transform (10, 20, 30).
        TEST_ASSERT(std::abs(10.f - rl.position.x) < 0.001f, "Position X should come from Transform");
        TEST_ASSERT(std::abs(20.f - rl.position.y) < 0.001f, "Position Y should come from Transform");
        TEST_ASSERT(std::abs(30.f - rl.position.z) < 0.001f, "Position Z should come from Transform");
    }

    e.Remove<Light>();
    prism::game_entity::remove(e.get_id());
    return TestResult::Passed;
}

// === Test 2: 禁用的 light 不应被同步 ===
TestResult TestDisabledLightSkipped()
{
    entity e = create_entity_at(0.f, 0.f, 0.f);
    init_info linfo{};
    linfo.intensity = 1.f;
    linfo.is_enabled = false;  // explicitly disabled
    e.Add<Light>(linfo);

    RenderScene scene;
    SyncLightsFromECS(scene);

    TEST_ASSERT_EQ(static_cast<size_t>(0), scene.GetLights().size(),
                   "Disabled light should be skipped");

    e.Remove<Light>();
    prism::game_entity::remove(e.get_id());
    return TestResult::Passed;
}

// === Test 3: 多 light 同步 + ClearLights 幂等 ===
TestResult TestSyncMultipleLightsAndClear()
{
    entity e1 = create_entity_at(1.f, 2.f, 3.f);
    init_info linfo1{};
    linfo1.type = prism::graphics::light::directional;
    linfo1.color = {1.f, 0.f, 0.f};
    e1.Add<Light>(linfo1);

    entity e2 = create_entity_at(4.f, 5.f, 6.f);
    init_info linfo2{};
    linfo2.type = prism::graphics::light::point;
    linfo2.color = {0.f, 1.f, 0.f};
    linfo2.range = 15.f;
    e2.Add<Light>(linfo2);

    RenderScene scene;
    SyncLightsFromECS(scene);
    TEST_ASSERT_EQ(static_cast<size_t>(2), scene.GetLights().size(), "Should sync 2 lights");

    // Remove e1's Light, re-sync. SyncLightsFromECS calls ClearLights internally,
    // so scene should reflect current ECS state (1 light, not 2).
    e1.Remove<Light>();
    SyncLightsFromECS(scene);
    TEST_ASSERT_EQ(static_cast<size_t>(1), scene.GetLights().size(),
                   "After removing one Light + re-sync, should have 1 light");

    if (!scene.GetLights().empty()) {
        const RenderLight& rl = scene.GetLights()[0];
        TEST_ASSERT_EQ(static_cast<u32>(LightType::Point), static_cast<u32>(rl.type),
                       "Remaining light should be Point");
        TEST_ASSERT(std::abs(15.f - rl.range) < 0.001f, "Range should match");
    }

    e2.Remove<Light>();
    prism::game_entity::remove(e1.get_id());
    prism::game_entity::remove(e2.get_id());
    return TestResult::Passed;
}

// === Test 4: 没有 Light 组件的 entity 不被同步 ===
TestResult TestEntityWithoutLightIgnored()
{
    entity e_with = create_entity_at(0.f, 0.f, 0.f);
    init_info linfo{};
    e_with.Add<Light>(linfo);

    entity e_without = create_entity_at(1.f, 1.f, 1.f);  // Transform only, no Light

    RenderScene scene;
    SyncLightsFromECS(scene);

    // Only e_with should contribute. e_without exists in entity_count() but has no Light.
    TEST_ASSERT_EQ(static_cast<size_t>(1), scene.GetLights().size(),
                   "Only entities with Light component should be synced");

    e_with.Remove<Light>();
    prism::game_entity::remove(e_with.get_id());
    prism::game_entity::remove(e_without.get_id());
    return TestResult::Passed;
}

TestResult TestSpotSnapshotAndReuse()
{
    RenderScene scene;
    std::vector<entity> batch;
    // Fill beyond the ECS free-list quarantine so an actual generation gets reused.
    for (u32 i = 0; i < prism::id::min_deleted_elements + 16; ++i)
        batch.push_back(create_entity_at(0, 0, 0));
    init_info spot{};
    spot.type = prism::graphics::light::spot;
    spot.umbra = 0.34906585f;
    spot.penumbra = 0.52359878f;
    spot.photometric = spot.cast_shadow = true;
    for (u32 i = 0; i < 65; ++i) batch[i].Add<Light>(spot);
    SyncLightsFromECS(scene);
    TEST_ASSERT_EQ(size_t(65), scene.GetLights().size(), "All 65 enabled spots are published");
    const auto light = scene.GetLights()[64];
    TEST_ASSERT(light.entityId == batch[64].get_id() && light.castShadow && light.photometric, "Authored flags and stable ID");
    TEST_ASSERT(std::abs(light.innerCone - 0.93969262f) < 0.00001f &&
                std::abs(light.outerCone - 0.8660254f) < 0.00001f, "Half-angle cosine decoded once");
    for (auto e : batch) prism::game_entity::remove(e.get_id());
    SyncLightsFromECS(scene);
    TEST_ASSERT(scene.GetLights().empty(), "Deleted lights leave an explicit empty list");

    bool reused_spot = false;
    std::vector<entity> replacements;
    for (u32 i = 0; i < 32 && !reused_spot; ++i) {
        auto e = create_entity_at(0, 0, 0);
        replacements.push_back(e);
        for (u32 j = 0; j < 65; ++j) {
            if (prism::id::index(batch[j].get_id()) != prism::id::index(e.get_id())) continue;
            TEST_ASSERT(e.get_id() != batch[j].get_id(), "Reused slot has a new generation");
            e.Add<Light>(init_info{});
            SyncLightsFromECS(scene);
            const auto& lights = scene.GetLights();
            TEST_ASSERT(lights.size() == 1 && lights[0].entityId == e.get_id() &&
                        !lights[0].castShadow && !lights[0].photometric, "Previous light state is gone");
            reused_spot = true;
            break;
        }
    }
    for (auto e : replacements) prism::game_entity::remove(e.get_id());
    TEST_ASSERT(reused_spot, "Fixture must observe a spot slot getting reused");
    return TestResult::Passed;
}

static TestResult TestPackedLightList()
{
    using prism::graphics::PackWorldLights;
    constexpr float pi = 3.14159265359f;
    std::vector<RenderLight> lights(256);
    for (u32 i = 0; i < lights.size(); ++i) {
        lights[i].entityId = i + 1000;
        lights[i].type = LightType::Point;
        lights[i].intensity = 400 * pi;
        lights[i].photometric = true;
    }
    auto& marker = lights[64];
    lights[1].useEntityMeshAsEmitter = true;
    marker.type = LightType::Spot;
    marker.innerCone = std::cos(20.f * pi / 180.f);
    marker.outerCone = std::cos(30.f * pi / 180.f);
    marker.intensity = 100.f * pi * (2.f - marker.innerCone - marker.outerCone);
    marker.castShadow = true;
    for (int order = 0; order < 3; ++order) {
        auto packed = PackWorldLights(lights, 50.f);
        TEST_ASSERT(packed.size() == 256, "All lights must reach the upload table");
        unsigned found = 0;
        for (const auto& record : packed) {
            TEST_ASSERT(std::abs(record.color_intensity.w - 100.f) < 0.001f, "Point and spot flux -> cd");
            TEST_ASSERT(record.cone_bias.z == (record.identity[0] == 1001 ? 1.f : 0.f),
                        "Only the opted-in point light owns its display mesh");
            if (record.identity[0] == 1064) {
                TEST_ASSERT(record.identity[1] == 2 && record.identity[2] && record.identity[3],
                            "65th light keeps full identity and authored flags");
                ++found;
            }
        }
        TEST_ASSERT(found == 1, "Marker must survive a reordered input");
        std::rotate(lights.begin(), lights.begin() + 59, lights.end());
    }
    TEST_ASSERT(PackWorldLights({}, 50.f).empty(), "Explicit empty table stays empty");
    return TestResult::Passed;
}

static TestResult TestWorldGridCoordinateRounding() {
    using namespace prism::graphics;
    std::array<InstanceData,2> instances{};
    instances[0].bounds_center = {121.221146f, 0.f, 0.f};
    instances[1].bounds_center = {53549.36f, 0.f, 0.f};
    const float x = 46870.84765625f;
    WorldLightRecord lamp{};
    lamp.identity[1] = 1;
    lamp.position_range = {x,.001f,0.f,.002f};
    const auto grid = BuildWorldLightGrid(instances, {&lamp,1}, 32);
    TEST_ASSERT(!grid.empty(), "A finite kilometre-scale scene must have a valid grid");
    // Reproduce the shader arithmetic with the uploaded binary32 values.
    const std::array<float,3> receiver{x,0.f,0.f};
    u32 cell = 0;
    for (u32 axis = 0, stride = 1; axis < 3; ++axis, stride *= grid[1]) {
        const auto origin = std::bit_cast<float>(grid[4+axis]);
        const auto inv = std::bit_cast<float>(grid[8+axis]);
        const auto coordinate = static_cast<u32>(std::floor((receiver[axis]-origin)*inv));
        TEST_ASSERT(coordinate < grid[1], "The receiver is inside the grid");
        cell += stride * coordinate;
    }
    const auto first = grid[20+cell*2];
    TEST_ASSERT_EQ(1u, grid[21+cell*2], "The 1 mm receiver-to-light segment must not be culled");
    TEST_ASSERT_EQ(0u, grid[first], "The only light remains in this cell");
    instances[0].bounds_center.x = std::bit_cast<float>(0x7fc00000u);
    TEST_ASSERT(BuildWorldLightGrid(instances, {&lamp,1}, 32).empty(), "Nonfinite bounds must select the full scan");
    return TestResult::Passed;
}

int RunLightSyncTests()
{
    TestSuite suite("Light Sync System Tests (Phase 4.5)");
    suite.AddTestCase(TestCase("World grid floating-point cell boundary", TestWorldGridCoordinateRounding,
        "A finite 2 mm radius still encloses a receiver at a rounded 46.8 km cell boundary"));
    suite.AddTestCase(TestCase("World light upload layout and flux", TestPackedLightList,
        "Decode the 65th spot among 256 lights in three different orderings"));
    suite.AddTestCase(TestCase("Sync One Directional Light",
        TestSyncOneDirectionalLight,
        "ECS Light + Transform → RenderScene.AddLight with correct position/color"));
    suite.AddTestCase(TestCase("Disabled Light Skipped",
        TestDisabledLightSkipped,
        "is_enabled=false lights should not be synced"));
    suite.AddTestCase(TestCase("Multiple Lights + Clear Idempotency",
        TestSyncMultipleLightsAndClear,
        "Multiple lights sync + re-sync after remove should reflect current ECS state"));
    suite.AddTestCase(TestCase("Entity Without Light Ignored",
        TestEntityWithoutLightIgnored,
        "Entities without Light component should be skipped"));
    suite.AddTestCase(TestCase("Spot angles, 65 lights and generation reuse", TestSpotSnapshotAndReuse,
        "Check the published ECS snapshot after destroying and reusing a real light slot"));
    return suite.RunAllTests().failedTests ? 1 : 0;
}

int main()
{
    return RunLightSyncTests();
}

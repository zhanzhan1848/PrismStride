#include "../../TestFramework.h"
#include "Graphics/Utilities/GeometryFirstHit.h"
#include "VulkanStorageBufferFixture.h"
#include "Graphics/Scene/WorldLightSnapshot.h"
#ifdef WORLD_SUN_BOUNDS_HLSL_SPV
#include "WorldSunBoundsFixture.h"
#endif
#include <array>
#include <cstring>
#include <numbers>

using namespace prism;
using namespace prism::graphics;
using namespace prism::graphics::rhi;
using namespace Engine::Test;
namespace {
using test_storage::check;
struct alignas(16) Query {
    std::array<float, 4> positionBias, normalReady, lightDirectional;
};
static_assert(sizeof(Query) == 48);

// Independent world-space double reference. The transformed opaque square
// lies at z=3, x in [-1,1], y in [-1.5,1.5].
int panelVisibility(const Query& q) {
    if (q.normalReady[3] != 1) return -1;
    std::array<double, 3> origin{}, direction{};
    const bool directional = q.lightDirectional[3] == 1;
    double norm = std::hypot(q.normalReady[0], q.normalReady[1], q.normalReady[2]);
    for (int k = 0; k < 3; ++k) {
        origin[k] = q.positionBias[k] + q.normalReady[k] * q.positionBias[3] / norm;
        direction[k] = q.lightDirectional[k] - (directional ? 0.0 : origin[k]);
    }
    if (direction[2] == 0) return 1;
    const double t = (3.0 - origin[2]) / direction[2];
    if (t < 0 || (!directional && t > 1.0)) return 1;
    if (std::abs(origin[0] + t * direction[0]) > 1.0 ||
        std::abs(origin[1] + t * direction[1]) > 1.5) return 1;
    if (t == 0 || (!directional && t == 1.0)) return -1;
    return 0;
}

ray_geometry::SceneBVH makeScene(float panelX=0.f) {
    RHIMeshAsset mesh{};
    const float vertices[][3] = {{-.5f,-.5f,4}, {.5f,-.5f,4}, {.5f,.5f,4}, {-.5f,.5f,4}};
    const u32 indices[] = {0,1,2,0,2,3};
    mesh.num_vertices = 4; mesh.num_indices = 6; mesh.index_size = sizeof(u32);
    mesh.position_buffer.resize(sizeof(vertices));
    mesh.index_buffer.resize(sizeof(indices));
    std::memcpy(mesh.position_buffer.data(), vertices, sizeof(vertices));
    std::memcpy(mesh.index_buffer.data(), indices, sizeof(indices));
    auto blas = ray_geometry::BuildMeshBLAS(mesh);
    check(bool(blas), "Build fixture BLAS");
    auto matrix = prism::math::make_m4x4(prism::math::v4{-2,0,0,0}, prism::math::v4{0,3,0,0},
                                  prism::math::v4{0,0,.25f,0}, prism::math::v4{panelX,0,2,1});
    const ray_geometry::InstanceInput instances[] = {{blas, matrix, 17}};
    ray_geometry::SceneBVH scene;
    check(scene.Build(instances), "Build fixture TLAS");
    return scene;
}

std::vector<u8> dispatch(const ray_geometry::SceneBVH& scene, const void* inputs, size_t inputBytes,
                         size_t outputBytes, u32 queryCount, const char* spv,
                         const std::vector<u8>& lights = {}) {
    test_storage::GPU gpu;
    std::vector<DescriptorBufferInfo> infos;
    auto bind = [&](const void* data, size_t size) {
        const auto buffer = gpu.buffer(size, BufferType::Raw,
                                       data ? GPUMemoryUsage::Dynamic : GPUMemoryUsage::Static, data);
        infos.push_back({buffer, 0, size});
        return buffer;
    };
    bind(inputs, inputBytes);
    const auto output = bind(nullptr, outputBytes);
    bind(scene.top.data(), scene.top.size() * sizeof(ray_geometry::Node));
    bind(scene.bottom.data(), scene.bottom.size() * sizeof(ray_geometry::Node));
    bind(scene.triangles.data(), scene.triangles.size() * sizeof(ray_geometry::Triangle));
    bind(scene.instances.data(), scene.instances.size() * sizeof(ray_geometry::Instance));
    if (!lights.empty()) bind(lights.data(), lights.size());
    gpu.pipeline(spv, "main",
                 std::vector<DescriptorType>(infos.size(), DescriptorType::StorageBuffer), infos);
    return gpu.run(output, outputBytes, (queryCount + 7) / 8);
}

void verify(const ray_geometry::SceneBVH& scene, const std::vector<Query>& queries,
            const std::vector<int>& expected) {
    const size_t outputBytes = expected.size() * sizeof(s32);
    const auto raw = dispatch(scene, queries.data(), queries.size() * sizeof(Query), outputBytes,
                              u32(queries.size()), ANALYTIC_LIGHT_VISIBILITY_SPV);
    std::vector<s32> results(queries.size());
    std::memcpy(results.data(), raw.data(), outputBytes);
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i] != expected[i]) throw std::runtime_error(
            "Visibility query " + std::to_string(i) + " expected " + std::to_string(expected[i]) +
            " got " + std::to_string(results[i]));
    }
}

#ifdef WORLD_SUN_BOUNDS_HLSL_SPV
TestResult runSunBounds() {
    test_sun::verify(dispatch, WORLD_SUN_BOUNDS_HLSL_SPV);
    return TestResult::Passed;
}
#endif

TestResult run() {
    auto scene = makeScene();
    // Fixed and swept point/spot sample positions, and two independent light
    // directions on the same receiver. Non-unit normal catches bias scaling.
    std::vector<Query> queries;
    for (float x : {0.f,.25f,1.75f,4.f}) {
        for (float z : {2.75f,2.999f,3.f,3.001f,7.f}) {
            queries.push_back({{0,0,0,.002f},{0,0,2,1},{x,.125f,z,0}});
        }
    }
    queries.push_back({{0,0,0,.002f},{0,0,2,1},{0,0,2,1}});
    queries.push_back({{0,0,0,.002f},{0,0,2,1},{2,0,.1f,1}});
    // After biasing, the oblique ray crosses the lamp plane closer than the
    // original segment length. The panel sits just 1 mm behind the lamp.
    queries.push_back({{0,0,0,.15f},{1,0,2,1},{.5f,0,2.999f,0}});
    // Producer not ready; an apparently open segment cannot establish visibility.
    queries.push_back({{0,0,0,.002f},{0,0,1,0},{0,0,1,0}});
    std::vector<int> expected;
    for (const Query& q : queries) expected.push_back(panelVisibility(q));
    queries.push_back({{0,0,0,.002f},{0,0,1,1},{0,0,0,0}}); expected.push_back(-1);
    queries.push_back({{0,0,0,.002f},{0,0,1,1},{0,0,0,1}}); expected.push_back(-1);
    queries.push_back({{0,0,0,.002f},{0,0,0,1},{0,0,1,0}}); expected.push_back(-1);
    queries.push_back({{0,0,0,.002f},{0,0,1,1},{0,0,-1,1}}); expected.push_back(0);
    verify(scene, queries, expected);

    const Query hitsPanel{{0,0,0,.002f},{0,0,1,1},{0,0,5,0}};
    scene.top[0].links[2] = ~0u;
    verify(scene, {hitsPanel}, {-1});
    scene.top[0].links[3] = 0;
    scene.top[0].links[0] = scene.top[0].links[1] = 0;
    verify(scene, {hitsPanel}, {-1});
    std::cout << "Opaque analytic light queries passed " << queries.size() + 2 << '\n';
    return TestResult::Passed;
}
struct alignas(16) Receiver { prism::math::v4 position, normal; };
static_assert(sizeof(Receiver) == 32);

void verifyLightValues(const char* label, const ray_geometry::SceneBVH& scene,
                       const std::vector<RenderLight>& lights, const std::vector<Receiver>& samples,
                       const std::vector<std::array<double, 3>>& expected, bool ready=true, double relativeTolerance=.0002) {
    auto records = PackWorldLights(lights, 1.f);
    u32 header[4] = {kWorldLightRecordVersion, u32(records.size()), ready ? 1u : 0u, 0};
    std::vector<u8> table(sizeof(header) + sizeof(WorldLightRecord) * records.size());
    std::memcpy(table.data(), header, sizeof(header));
    if (!records.empty())
        std::memcpy(table.data() + sizeof(header), records.data(), table.size() - sizeof(header));
    const auto bytes = dispatch(scene, samples.data(), sizeof(Receiver) * samples.size(),
                                16 * samples.size(), u32(samples.size()), ANALYTIC_LIGHT_PHOTOMETRY_SPV, table);
    for (size_t i = 0; i < samples.size(); ++i) {
        float measured[4];
        std::memcpy(measured, bytes.data() + 16*i, sizeof(measured));
        if (measured[3] != float(lights.size())) throw std::runtime_error("Incorrect light count");
        for (unsigned k = 0; k < 3; ++k) {
            const double E = expected[i][k];
            if (!(std::abs(measured[k] - E) <= std::max(1e-5, relativeTolerance * std::abs(E))))
                throw std::runtime_error(std::string(label) + " receiver " + std::to_string(i) +
                    " channel " + std::to_string(k) + ": expected " + std::to_string(E) +
                    " got " + std::to_string(measured[k]));
        }
        std::cout << "[LIGHT_REFERENCE] " << label << " count=" << lights.size() << " sample=" << i
                  << " measured=" << measured[0] << "," << measured[1] << "," << measured[2] << '\n';
    }
}

// Double-precision reference integrates actual source area independently of the
// shader grid. The finite blocker is the test mesh at z=3, x∈[-1,1], y∈[-1.5,1.5].
double integrateRectangle(double x, double sourceZ, double width, double height,
                          double nits, bool blocked, bool rotated=false, double panelX=0., int side=512) {
    double incident = 0.;
    for (int u=0; u<side; ++u) {
        for (int v=0; v<side; ++v) {
            const double a = width * ((u+.5)/side - .5), b = height * ((v+.5)/side - .5);
            const double sx = rotated ? -b : a, sy = rotated ? a : b;
            const double dx = sx-x;
            const double d2 = dx*dx + sy*sy + sourceZ*sourceZ;
            const double atPanel = 3./sourceZ;
            if (blocked && atPanel < 1. && std::abs(x+atPanel*dx-panelX) <= 1. &&
                std::abs(atPanel*sy) <= 1.5) continue;
            // cos(receiver) * cos(emitter) / |source-receiver|².
            incident += nits * sourceZ*sourceZ / (d2*d2);
        }
    }
    return incident * width * height / double(side * side);
}

TestResult runRectangle() {
    const auto scene = makeScene();
    RenderLight area{};
    area.type = LightType::Area;
    area.position = {0,0,6};
    area.direction = {0,0,-1};
    area.rectangleRight = {1,0,0};
    area.widthMeters = 4.f; area.heightMeters = 2.f;
    area.range = 0; area.castShadow = true; area.luminanceNits = true;
    area.intensity = 100;
    auto check = [&](const char* name, double nits, bool facesReceiver, bool turned=false) {
        std::vector<Receiver> receivers;
        std::vector<std::array<double,3>> expected;
        for (int x=0; x<=4; ++x) {
            receivers.push_back({{float(x),0,0,1},{0,0,1,0}});
            const double E = facesReceiver ? integrateRectangle(x, area.position.z, area.widthMeters,
                area.heightMeters, nits, area.castShadow, turned) : 0.;
            expected.push_back({E,E,E});
        }
        verifyLightValues(name, scene, {area}, receivers, expected, true, .025);
    };
    // Move the physical blocker across a stationary emitter and receiver.
    // At z=3 the projected source spans x∈[-1,1]. The five panel offsets
    // uncover respectively 0%, 25%, 50%, 75% and 100% of its area.
    for (float panelX : {0.f, .5f, 1.f, 1.5f, 2.f}) {
        auto moved = makeScene(panelX);
        const double fine = integrateRectangle(0., 6., 4., 2., 100., true, false, panelX);
        const double coarse = integrateRectangle(0., 6., 4., 2., 100., true, false, panelX, 256);
        if (std::abs(coarse-fine) > .001)
            throw std::runtime_error("Rectangle occlusion reference failed to converge");
        std::string name = "rect-panel-x" + std::to_string(panelX);
        verifyLightValues(name.c_str(), moved, {area}, {{{0,0,0,1},{0,0,1,0}}},
                          {{fine,fine,fine}}, true, .025);
    }
    check("rect-partial-blocker", 100., true);
    area.castShadow = false;
    check("rect-no-shadow", 100., true);
    area.direction = {0,0,1};
    check("rect-backface", 100., false);
    area.twoSided = true;
    check("rect-two-sided-nits", 100., true);
    area.luminanceNits = false;
    area.intensity = float(100. * 8. * std::numbers::pi);
    check("rect-two-sided-total-lumens", 50., true);
    area.direction = {0,0,-1}; area.twoSided = false;
    area.rectangleRight = {0,1,0};
    check("rect-rotated-lumens", 100., true, true);
    area.widthMeters = 2.f;
    check("rect-half-area-fixed-flux", 200., true, true);
    area.luminanceNits = true;
    area.intensity = 100.f;
    check("rect-half-area-fixed-nits", 100., true, true);
    area.widthMeters = 0.f;
    if (!PackWorldLights(std::span(&area, 1), 1.f).empty())
        throw std::runtime_error("Degenerate rectangle must not enter the light table");
    return TestResult::Passed;
}

TestResult runPhotometry() {
    const auto scene = makeScene();
    RenderLight point{};
    point.type = LightType::Point;
    point.castShadow = true; point.photometric = true; point.range = 0;
    point.intensity = 400 * std::numbers::pi;
    const std::vector<Receiver> distances = {
        {{0,0,-1,1},{0,0,1,0}}, {{0,0,-2,1},{0,0,1,0}}, {{0,0,-4,1},{0,0,1,0}}
    };
    verifyLightValues("point", scene, {point}, distances, {{100,100,100},{25,25,25},{6.25,6.25,6.25}});

    const double radians = std::numbers::pi / 180.0;
    RenderLight spot = point;
    spot.type = LightType::Spot; spot.direction = {0,0,-1};
    const double ci = std::cos(20*radians), co = std::cos(30*radians);
    spot.innerCone = float(ci); spot.outerCone = float(co);
    spot.intensity = float(100 * std::numbers::pi * (2 - ci - co));
    std::vector<Receiver> angles;
    std::vector<std::array<double,3>> coneValues;
    for (double degrees : {10.,25.,35.}) {
        const double x = std::sin(degrees * radians), z = std::cos(degrees * radians);
        angles.push_back({{float(x),0,-float(z),1},{-float(x),0,float(z),0}});
        const double u = std::clamp((z-co)/(ci-co), 0., 1.);
        const double E = 100 * u*u*(3-2*u);
        coneValues.push_back({E,E,E});
    }
    verifyLightValues("spot", scene, {spot}, angles, coneValues);

    RenderLight red{};
    red.photometric = true; red.castShadow = true; red.intensity = 100;
    red.direction = {0,0,-1}; red.color = {1,0,0};
    RenderLight blue = red; blue.direction = {-2,0,-1}; blue.color = {0,0,1};
    const double blueE = 100/std::sqrt(5.);
    const std::vector<Receiver> centerAndSide = {
        {{0,0,0,1},{0,0,1,0}}, {{3,0,0,1},{0,0,1,0}}
    };
    verifyLightValues("two-directions", scene, {red,blue}, centerAndSide, {{0,0,blueE},{100,0,blueE}});
    red.castShadow = false;
    verifyLightValues("shadow-disabled-and-stale", scene, {red,blue}, centerAndSide,
                      {{100,0,0},{100,0,0}}, false);
    verifyLightValues("direction-cosine", scene, {red},
                      {{{0,0,0,1},{0,float(std::sqrt(.75)),.5f,0}}}, {{50,0,0}});
    verifyLightValues("empty", scene, {}, centerAndSide, {{0,0,0},{0,0,0}});
    red.castShadow = true;
    RenderLight green = red; green.color = {0,1,0}; green.castShadow = false; green.intensity = .125f;
    for (u32 count : {1u,8u,64u,65u,256u}) {
        std::vector<RenderLight> lights(count, green);
        lights[count == 1 ? 0 : std::min(count-1,64u)] = red;
        const double greenE = .125 * (count-1);
        for (int order = 0; order < 3; ++order) {
            verifyLightValues("reorder-marker", scene, lights, centerAndSide,
                              {{0,greenE,0},{100,greenE,0}});
            std::rotate(lights.begin(), lights.begin() + count/3, lights.end());
        }
    }
    return TestResult::Passed;
}

}
int main() {
    auto suite = std::make_shared<TestSuite>("VulkanAnalyticLightVisibility");
#ifdef WORLD_SUN_BOUNDS_HLSL_SPV
    suite->AddTestCase(TestCase("world_sun_bounds_hlsl", runSunBounds));
#endif
    suite->AddTestCase(TestCase("finite_segments_and_directional_escape",run));
    suite->AddTestCase(TestCase("rectangle_flux_sidedness_and_penumbra",runRectangle));
    suite->AddTestCase(TestCase("photometry_independent_shadows_and_65th_light",runPhotometry));
    TestRunner::RegisterTestSuite(suite);
    const auto results = TestRunner::RunAllSuites();
    return results.totalTests > 0 && results.passedTests == results.totalTests ? 0 : 1;
}

#include "../../TestFramework.h"
#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/Utilities/GeometryFirstHit.h"
#include "Graphics/Scene/WorldLightBinding.h"
#include "Graphics/Scene/WorldLightSnapshot.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

using namespace prism;
using namespace prism::graphics;
using namespace prism::graphics::rhi;
using namespace Engine::Test;

namespace {

inline void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

std::vector<u8> readBinaryFile(const std::string& relName) {
    std::vector<std::string> candidates;
    if (const char* root = std::getenv("PRIMAL_SHADER_ROOT"); root && *root) {
        candidates.push_back(std::string(root) + "/" + relName);
        candidates.push_back(std::string(root) + "/d3d12/" + relName);
    }
    candidates.push_back("EngineTest/shaders/d3d12/" + relName);
    candidates.push_back(std::string(D3D12_SHADER_ROOT) + "/" + relName);
    for (const auto& path : candidates) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) continue;
        const auto size = f.tellg();
        if (size <= 0) continue;
        f.seekg(0, std::ios::beg);
        std::vector<u8> data(static_cast<size_t>(size));
        if (f.read(reinterpret_cast<char*>(data.data()), size)) return data;
    }
    throw std::runtime_error("Missing D3D12 CSO shader: " + relName);
}

struct SharedD3D12Device {
    RHIDeviceBase* base = nullptr;
    SharedD3D12Device() {
        DeviceDesc d{};
        d.platform = RHIPlatform::D3D12;
        d.enableValidation = true;
        d.enableDebug = true;
        base = CreateRHIDevice(d);
        check(base != nullptr, "D3D12 device init");
    }
    ~SharedD3D12Device() {
        if (base) {
            base->WaitIdle();
            base->Shutdown();
            delete base;
            base = nullptr;
        }
    }
};

RHIDeviceBase* g_d3d12 = nullptr;

struct D3D12Dispatch {
    D3D12Dispatch(const D3D12Dispatch&) = delete;
    D3D12Dispatch& operator=(const D3D12Dispatch&) = delete;
    RHIDeviceBase* base = nullptr;
    std::vector<ResourceHandle> buffers;
    ShaderHandle shader = handles::INVALID_SHADER;
    DescriptorSetLayoutHandle layout = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    PipelineLayoutHandle pl = handles::INVALID_PIPELINE_LAYOUT;
    DescriptorSetHandle ds = handles::INVALID_DESCRIPTOR_SET;
    PipelineHandle pipe = handles::INVALID_PIPELINE;

    explicit D3D12Dispatch(RHIDeviceBase* dev) : base(dev) { check(base != nullptr, "Null D3D12 device"); }
    ~D3D12Dispatch() {
        if (!base) return;
        base->WaitIdle();
        if (ds != handles::INVALID_DESCRIPTOR_SET) base->DestroyDescriptorSet(ds);
        if (pipe != handles::INVALID_PIPELINE) base->DestroyPipeline(pipe);
        if (pl != handles::INVALID_PIPELINE_LAYOUT) base->DestroyPipelineLayout(pl);
        if (layout != handles::INVALID_DESCRIPTOR_SET_LAYOUT) base->DestroyDescriptorSetLayout(layout);
        if (shader != handles::INVALID_SHADER) base->DestroyShader(shader);
        for (auto b : buffers) base->DestroyBuffer(b);
    }

    ResourceHandle buffer(size_t bytes, GPUMemoryUsage usage, u32 bindFlags, const void* data = nullptr) {
        BufferDesc b{};
        b.size = std::max<size_t>(bytes, 16u);
        b.type = BufferType::Raw;
        b.memoryUsage = usage;
        b.usage = usage;
        b.bindFlags = bindFlags;
        b.name = "D3D12AnalyticLightTest";
        auto h = base->CreateBuffer(b);
        check(h != handles::INVALID_RESOURCE, "CreateBuffer(D3D12)");
        buffers.push_back(h);
        if (data && bytes > 0) check(base->UpdateBufferData(h, data, bytes, 0), "Upload test buffer");
        return h;
    }

    void pipeline(const std::vector<u8>& cso, const std::vector<bool>& readonlyFlags,
                  const std::vector<DescriptorBufferInfo>& infos) {
        shader = base->CreateShader(cso.data(), cso.size(), ShaderStage::Compute, "main");
        check(shader != handles::INVALID_SHADER, "CreateShader(D3D12)");
        std::vector<DescriptorSetLayoutBinding> bindings(infos.size());
        for (u32 i = 0; i < infos.size(); ++i) {
            bindings[i] = {i, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr};
            bindings[i].readonly = readonlyFlags[i];
        }
        DescriptorSetLayoutDesc ld{static_cast<u32>(bindings.size()), bindings.data()};
        layout = base->CreateDescriptorSetLayout(ld);
        check(layout != handles::INVALID_DESCRIPTOR_SET_LAYOUT, "Create layout");
        PipelineLayoutDesc pd{1, &layout};
        pl = base->CreatePipelineLayout(pd);
        check(pl != handles::INVALID_PIPELINE_LAYOUT, "Create pipeline layout");
        DescriptorSetDesc sd{layout};
        ds = base->CreateDescriptorSet(sd);
        check(ds != handles::INVALID_DESCRIPTOR_SET, "Create descriptor set");
        std::vector<WriteDescriptorSet> writes(infos.size());
        for (u32 i = 0; i < infos.size(); ++i) {
            writes[i] = {ds, i, 0, 1, DescriptorType::StorageBuffer, nullptr, &infos[i]};
        }
        base->UpdateDescriptorSets(static_cast<u32>(writes.size()), writes.data());
        ComputePipelineDesc cd{};
        cd.computeShader = shader;
        cd.layout = pl;
        cd.threadGroupSize = {8, 1, 1};
        pipe = base->CreateComputePipeline(cd);
        check(pipe != handles::INVALID_PIPELINE, "Create compute pipeline");
    }

    std::vector<u8> run(ResourceHandle output, size_t bytes, u32 groupsX) {
        auto rb = buffer(bytes, GPUMemoryUsage::Readback, static_cast<u32>(BufferUsageFlags::TransferDst));
        auto cmd = base->CreateCommandBuffer(CommandQueueType::Graphics);
        auto* c = GetCommandBuffer(cmd);
        check(c != nullptr, "Get command buffer");
        check(c->Reset() && c->Begin(), "Begin command buffer");
        // D3D12 state tracker: explicitly transition DEFAULT-heap output buffer
        // COMMON -> UNORDERED_ACCESS before Dispatch so CopyBuffer emits the
        // required UNORDERED_ACCESS -> COPY_SOURCE barrier (avoids #538).
        ResourceBarrier toUav{};
        toUav.resource = output;
        toUav.beforeState = ResourceState::General;
        toUav.afterState = ResourceState::UnorderedAccess;
        c->InsertBarrier(&toUav, 1);
        c->BindComputePipeline(pipe);
        c->BindDescriptorSets(PipelineBindPoint::Compute, pl, 0, 1, &ds, 0, nullptr);
        c->Dispatch(groupsX, 1, 1);
        c->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                         AccessFlag::ShaderWrite, AccessFlag::TransferRead);
        ResourceBarrier toCopySrc{};
        toCopySrc.resource = output;
        toCopySrc.beforeState = ResourceState::UnorderedAccess;
        toCopySrc.afterState = ResourceState::CopySource;
        c->InsertBarrier(&toCopySrc, 1);
        c->CopyBuffer(output, rb, 0, 0, bytes);
        check(c->End() && c->Submit(0) && c->WaitForCompletion(), "Complete GPU dispatch");
        base->DestroyCommandBuffer(cmd);
        auto* data = static_cast<const u8*>(base->MapBuffer(rb, 0, bytes));
        check(data != nullptr, "Map readback");
        std::vector<u8> result(data, data + bytes);
        base->UnmapBuffer(rb);
        return result;
    }
};

struct alignas(16) Query {
    std::array<float, 4> positionBias, normalReady, lightDirectional;
};
static_assert(sizeof(Query) == 48);

struct alignas(16) Receiver {
    prism::math::v4 position, normal;
};
static_assert(sizeof(Receiver) == 32);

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

ray_geometry::SceneBVH makeScene(float panelX = 0.f) {
    RHIMeshAsset mesh{};
    const float vertices[][3] = {{-.5f, -.5f, 4}, {.5f, -.5f, 4}, {.5f, .5f, 4}, {-.5f, .5f, 4}};
    const u32 indices[] = {0, 1, 2, 0, 2, 3};
    mesh.num_vertices = 4;
    mesh.num_indices = 6;
    mesh.index_size = sizeof(u32);
    mesh.position_buffer.resize(sizeof(vertices));
    mesh.index_buffer.resize(sizeof(indices));
    std::memcpy(mesh.position_buffer.data(), vertices, sizeof(vertices));
    std::memcpy(mesh.index_buffer.data(), indices, sizeof(indices));
    auto blas = ray_geometry::BuildMeshBLAS(mesh);
    check(bool(blas), "Build fixture BLAS");
    auto matrix = prism::math::make_m4x4(prism::math::v4{-2, 0, 0, 0}, prism::math::v4{0, 3, 0, 0},
                                          prism::math::v4{0, 0, .25f, 0}, prism::math::v4{panelX, 0, 2, 1});
    const ray_geometry::InstanceInput instances[] = {{blas, matrix, 17}};
    ray_geometry::SceneBVH scene;
    check(scene.Build(instances), "Build fixture TLAS");
    return scene;
}

const std::vector<u8>& visCso() {
    static const auto cso = readBinaryFile("Tests/AnalyticLightVisibility.comp.cso");
    return cso;
}

const std::vector<u8>& photCso() {
    static const auto cso = readBinaryFile("Tests/AnalyticLightPhotometry.comp.cso");
    return cso;
}

std::vector<u8> dispatchD3D12(const ray_geometry::SceneBVH& scene, const void* inputs, size_t inputBytes,
                              size_t outputBytes, u32 queryCount, const std::vector<u8>& cso,
                              const std::vector<u8>& lights = {}) {
    D3D12Dispatch gpu(g_d3d12);
    std::vector<bool> ro;
    std::vector<DescriptorBufferInfo> infos;
    auto bindRead = [&](const void* data, size_t size) {
        const auto h = gpu.buffer(size, GPUMemoryUsage::Dynamic, static_cast<u32>(BufferUsageFlags::Storage), data);
        ro.push_back(true);
        infos.push_back({h, 0, std::max<size_t>(size, 16u)});
        return h;
    };
    auto bindWrite = [&](size_t size) {
        const auto h = gpu.buffer(size, GPUMemoryUsage::Static,
                                  static_cast<u32>(BufferUsageFlags::Storage | BufferUsageFlags::TransferSrc), nullptr);
        ro.push_back(false);
        infos.push_back({h, 0, std::max<size_t>(size, 16u)});
        return h;
    };

    bindRead(inputs, inputBytes);
    const auto output = bindWrite(outputBytes);
    bindRead(scene.top.data(), scene.top.size() * sizeof(ray_geometry::Node));
    bindRead(scene.bottom.data(), scene.bottom.size() * sizeof(ray_geometry::Node));
    bindRead(scene.triangles.data(), scene.triangles.size() * sizeof(ray_geometry::Triangle));
    bindRead(scene.instances.data(), scene.instances.size() * sizeof(ray_geometry::Instance));
    const u32 emptyTable[4] = {0, 0, 0, 0};
    if (!lights.empty()) bindRead(lights.data(), lights.size());
    else bindRead(emptyTable, sizeof(emptyTable));

    gpu.pipeline(cso, ro, infos);
    return gpu.run(output, outputBytes, (queryCount + 7u) / 8u);
}

void verify(const ray_geometry::SceneBVH& scene, const std::vector<Query>& queries,
            const std::vector<int>& expected) {
    const size_t outputBytes = expected.size() * sizeof(s32);
    const auto raw = dispatchD3D12(scene, queries.data(), queries.size() * sizeof(Query), outputBytes,
                                   static_cast<u32>(queries.size()), visCso());
    std::vector<s32> results(queries.size());
    std::memcpy(results.data(), raw.data(), outputBytes);
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i] != expected[i]) throw std::runtime_error(
            "D3D12 visibility query " + std::to_string(i) + " expected " + std::to_string(expected[i]) +
            " got " + std::to_string(results[i]));
    }
}

TestResult runVisibility() {
    auto scene = makeScene();
    std::vector<Query> queries;
    for (float x : {0.f, .25f, 1.75f, 4.f}) {
        for (float z : {2.75f, 2.999f, 3.f, 3.001f, 7.f}) {
            queries.push_back({{0, 0, 0, .002f}, {0, 0, 2, 1}, {x, .125f, z, 0}});
        }
    }
    queries.push_back({{0, 0, 0, .002f}, {0, 0, 2, 1}, {0, 0, 2, 1}});
    queries.push_back({{0, 0, 0, .002f}, {0, 0, 2, 1}, {2, 0, .1f, 1}});
    queries.push_back({{0, 0, 0, .15f}, {1, 0, 2, 1}, {.5f, 0, 2.999f, 0}});
    queries.push_back({{0, 0, 0, .002f}, {0, 0, 1, 0}, {0, 0, 1, 0}});
    std::vector<int> expected;
    for (const Query& q : queries) expected.push_back(panelVisibility(q));
    queries.push_back({{0, 0, 0, .002f}, {0, 0, 1, 1}, {0, 0, 0, 0}}); expected.push_back(-1);
    queries.push_back({{0, 0, 0, .002f}, {0, 0, 1, 1}, {0, 0, 0, 1}}); expected.push_back(-1);
    queries.push_back({{0, 0, 0, .002f}, {0, 0, 0, 1}, {0, 0, 1, 0}}); expected.push_back(-1);
    queries.push_back({{0, 0, 0, .002f}, {0, 0, 1, 1}, {0, 0, -1, 1}}); expected.push_back(0);
    verify(scene, queries, expected);

    const Query hitsPanel{{0, 0, 0, .002f}, {0, 0, 1, 1}, {0, 0, 5, 0}};
    scene.top[0].links[2] = ~0u;
    verify(scene, {hitsPanel}, {-1});
    scene.top[0].links[3] = 0;
    scene.top[0].links[0] = scene.top[0].links[1] = 0;
    verify(scene, {hitsPanel}, {-1});
    std::cout << "D3D12 opaque analytic light queries passed " << queries.size() + 2 << '\n';
    return TestResult::Passed;
}

void verifyLightValues(const char* label, const ray_geometry::SceneBVH& scene,
                       const std::vector<RenderLight>& lights, const std::vector<Receiver>& samples,
                       const std::vector<std::array<double, 3>>& expected, bool ready = true,
                       double relativeTolerance = .0002) {
    auto records = PackWorldLights(lights, 1.f);
    u32 header[4] = {kWorldLightRecordVersion, static_cast<u32>(records.size()), ready ? 1u : 0u, 0};
    std::vector<u8> table(sizeof(header) + sizeof(WorldLightRecord) * records.size());
    std::memcpy(table.data(), header, sizeof(header));
    if (!records.empty())
        std::memcpy(table.data() + sizeof(header), records.data(), table.size() - sizeof(header));
    const auto bytes = dispatchD3D12(scene, samples.data(), sizeof(Receiver) * samples.size(),
                                     16 * samples.size(), static_cast<u32>(samples.size()), photCso(), table);
    for (size_t i = 0; i < samples.size(); ++i) {
        float measured[4];
        std::memcpy(measured, bytes.data() + 16 * i, sizeof(measured));
        if (measured[3] != float(lights.size())) throw std::runtime_error("Incorrect light count");
        for (unsigned k = 0; k < 3; ++k) {
            const double E = expected[i][k];
            if (!(std::abs(measured[k] - E) <= std::max(1e-5, relativeTolerance * std::abs(E))))
                throw std::runtime_error(std::string(label) + " receiver " + std::to_string(i) +
                    " channel " + std::to_string(k) + ": expected " + std::to_string(E) +
                    " got " + std::to_string(measured[k]));
        }
        std::cout << "[D3D12_LIGHT_REF] " << label << " count=" << lights.size() << " sample=" << i
                  << " measured=" << measured[0] << "," << measured[1] << "," << measured[2] << '\n';
    }
}

double integrateRectangle(double x, double sourceZ, double width, double height,
                          double nits, bool blocked, bool rotated = false, double panelX = 0., int side = 512) {
    double incident = 0.;
    for (int u = 0; u < side; ++u) {
        for (int v = 0; v < side; ++v) {
            const double a = width * ((u + .5) / side - .5), b = height * ((v + .5) / side - .5);
            const double sx = rotated ? -b : a, sy = rotated ? a : b;
            const double dx = sx - x;
            const double d2 = dx * dx + sy * sy + sourceZ * sourceZ;
            const double atPanel = 3. / sourceZ;
            if (blocked && atPanel < 1. && std::abs(x + atPanel * dx - panelX) <= 1. &&
                std::abs(atPanel * sy) <= 1.5) continue;
            incident += nits * sourceZ * sourceZ / (d2 * d2);
        }
    }
    return incident * width * height / double(side * side);
}

TestResult runRectangle() {
    const auto scene = makeScene();
    RenderLight area{};
    area.type = LightType::Area;
    area.position = {0, 0, 6};
    area.direction = {0, 0, -1};
    area.rectangleRight = {1, 0, 0};
    area.widthMeters = 4.f;
    area.heightMeters = 2.f;
    area.range = 0;
    area.castShadow = true;
    area.luminanceNits = true;
    area.intensity = 100;
    auto checkRect = [&](const char* name, double nits, bool facesReceiver, bool turned = false) {
        std::vector<Receiver> receivers;
        std::vector<std::array<double, 3>> expected;
        for (int x = 0; x <= 4; ++x) {
            receivers.push_back({{float(x), 0, 0, 1}, {0, 0, 1, 0}});
            const double E = facesReceiver ? integrateRectangle(x, area.position.z, area.widthMeters,
                area.heightMeters, nits, area.castShadow, turned) : 0.;
            expected.push_back({E, E, E});
        }
        verifyLightValues(name, scene, {area}, receivers, expected, true, .025);
    };
    for (float panelX : {0.f, .5f, 1.f, 1.5f, 2.f}) {
        auto moved = makeScene(panelX);
        const double fine = integrateRectangle(0., 6., 4., 2., 100., true, false, panelX);
        std::string name = "rect-panel-x" + std::to_string(panelX);
        verifyLightValues(name.c_str(), moved, {area}, {{{0, 0, 0, 1}, {0, 0, 1, 0}}},
                          {{fine, fine, fine}}, true, .025);
    }
    checkRect("rect-partial-blocker", 100., true);
    area.castShadow = false;
    checkRect("rect-no-shadow", 100., true);
    area.direction = {0, 0, 1};
    checkRect("rect-backface", 100., false);
    area.twoSided = true;
    checkRect("rect-two-sided-nits", 100., true);
    area.luminanceNits = false;
    area.intensity = float(100. * 8. * std::numbers::pi);
    checkRect("rect-two-sided-total-lumens", 50., true);
    area.direction = {0, 0, -1};
    area.twoSided = false;
    area.rectangleRight = {0, 1, 0};
    checkRect("rect-rotated-lumens", 100., true, true);
    area.widthMeters = 2.f;
    checkRect("rect-half-area-fixed-flux", 200., true, true);
    area.luminanceNits = true;
    area.intensity = 100.f;
    checkRect("rect-half-area-fixed-nits", 100., true, true);
    return TestResult::Passed;
}

TestResult runPhotometry() {
    const auto scene = makeScene();
    RenderLight point{};
    point.type = LightType::Point;
    point.castShadow = true;
    point.photometric = true;
    point.range = 0;
    point.intensity = float(400 * std::numbers::pi);
    const std::vector<Receiver> distances = {
        {{0, 0, -1, 1}, {0, 0, 1, 0}},
        {{0, 0, -2, 1}, {0, 0, 1, 0}},
        {{0, 0, -4, 1}, {0, 0, 1, 0}}
    };
    verifyLightValues("point", scene, {point}, distances, {{100, 100, 100}, {25, 25, 25}, {6.25, 6.25, 6.25}});

    const double radians = std::numbers::pi / 180.0;
    RenderLight spot = point;
    spot.type = LightType::Spot;
    spot.direction = {0, 0, -1};
    const double ci = std::cos(20 * radians), co = std::cos(30 * radians);
    spot.innerCone = float(ci);
    spot.outerCone = float(co);
    spot.intensity = float(100 * std::numbers::pi * (2 - ci - co));
    std::vector<Receiver> angles;
    std::vector<std::array<double, 3>> coneValues;
    for (double degrees : {10., 25., 35.}) {
        const double x = std::sin(degrees * radians), z = std::cos(degrees * radians);
        angles.push_back({{float(x), 0, -float(z), 1}, {-float(x), 0, float(z), 0}});
        const double u = std::clamp((z - co) / (ci - co), 0., 1.);
        const double E = 100 * u * u * (3 - 2 * u);
        coneValues.push_back({E, E, E});
    }
    verifyLightValues("spot", scene, {spot}, angles, coneValues);

    RenderLight red{};
    red.photometric = true;
    red.castShadow = true;
    red.intensity = 100;
    red.direction = {0, 0, -1};
    red.color = {1, 0, 0};
    RenderLight blue = red;
    blue.direction = {-2, 0, -1};
    blue.color = {0, 0, 1};
    const double blueE = 100 / std::sqrt(5.);
    const std::vector<Receiver> centerAndSide = {
        {{0, 0, 0, 1}, {0, 0, 1, 0}},
        {{3, 0, 0, 1}, {0, 0, 1, 0}}
    };
    verifyLightValues("two-directions", scene, {red, blue}, centerAndSide, {{0, 0, blueE}, {100, 0, blueE}});
    red.castShadow = false;
    verifyLightValues("shadow-disabled-and-stale", scene, {red, blue}, centerAndSide,
                      {{100, 0, 0}, {100, 0, 0}}, false);
    verifyLightValues("direction-cosine", scene, {red},
                      {{{0, 0, 0, 1}, {0, float(std::sqrt(.75)), .5f, 0}}}, {{50, 0, 0}});
    verifyLightValues("empty", scene, {}, centerAndSide, {{0, 0, 0}, {0, 0, 0}});
    red.castShadow = true;
    RenderLight green = red;
    green.color = {0, 1, 0};
    green.castShadow = false;
    green.intensity = .125f;
    for (u32 count : {1u, 8u, 64u, 65u, 256u}) {
        std::vector<RenderLight> lights(count, green);
        lights[count == 1 ? 0 : std::min(count - 1, 64u)] = red;
        const double greenE = .125 * (count - 1);
        for (int order = 0; order < 3; ++order) {
            verifyLightValues("reorder-marker", scene, lights, centerAndSide,
                              {{0, greenE, 0}, {100, greenE, 0}});
            std::rotate(lights.begin(), lights.begin() + count / 3, lights.end());
        }
    }
    return TestResult::Passed;
}

} // namespace

int main() {
    SharedD3D12Device shared;
    g_d3d12 = shared.base;
    auto suite = std::make_shared<TestSuite>("D3D12AnalyticLightVisibility");
    suite->AddTestCase(TestCase("finite_segments_and_directional_escape", runVisibility));
    suite->AddTestCase(TestCase("rectangle_flux_sidedness_and_penumbra", runRectangle));
    suite->AddTestCase(TestCase("photometry_independent_shadows_and_65th_light", runPhotometry));
    TestRunner::RegisterTestSuite(suite);
    const auto results = TestRunner::RunAllSuites();
    return results.totalTests > 0 && results.passedTests == results.totalTests ? 0 : 1;
}

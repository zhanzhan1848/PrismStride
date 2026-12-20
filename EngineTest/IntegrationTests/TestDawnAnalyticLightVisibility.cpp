// Dawn Native WGSL verification of frozen V5 analytic light visibility,
// rectangle area integration/sidedness/penumbra, photometry, and 65/256-light scale.
#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU

#include "Engine/Graphics/RHI/Platforms/Dawn/DawnDevice.h"
#include "Engine/Graphics/RHI/Platforms/Dawn/DawnCommandBuffer.h"
#include "Engine/Graphics/Utilities/GeometryFirstHit.h"
#include "Engine/Graphics/Scene/WorldLightSnapshot.h"
#include "Engine/Common/CoreDiag.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace prism;
using namespace prism::graphics;
using namespace prism::graphics::rhi;

namespace {

inline void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

std::string readTextFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    check(bool(f), ("Open WGSL source: " + path).c_str());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string loadInlinedWGSL(const std::string& entryFile, const std::string& dawnShaderRoot) {
    std::string src = readTextFile(entryFile);
    const std::string needle = "// #include \"Lumen/WorldLightsCommon.wgsl\"";
    auto pos = src.find(needle);
    check(pos != std::string::npos, "Expected WorldLightsCommon.wgsl include");
    std::string common = readTextFile(dawnShaderRoot + "/Lumen/WorldLightsCommon.wgsl");
    src.replace(pos, needle.size(), common);
    return src;
}

DawnDevice* g_dawn = nullptr;

struct DawnDispatch {
    DawnDispatch(const DawnDispatch&) = delete;
    DawnDispatch& operator=(const DawnDispatch&) = delete;
    DawnDevice* dev = nullptr;
    std::vector<ResourceHandle> buffers;
    ShaderHandle shader = handles::INVALID_SHADER;
    DescriptorSetLayoutHandle layout0 = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    DescriptorSetLayoutHandle layout1 = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    PipelineLayoutHandle pl = handles::INVALID_PIPELINE_LAYOUT;
    DescriptorSetHandle ds0 = handles::INVALID_DESCRIPTOR_SET;
    DescriptorSetHandle ds1 = handles::INVALID_DESCRIPTOR_SET;
    PipelineHandle pipe = handles::INVALID_PIPELINE;

    explicit DawnDispatch(DawnDevice* d) : dev(d) { check(dev != nullptr, "Null DawnDevice"); }
    ~DawnDispatch() {
        if (!dev) return;
        if (ds0 != handles::INVALID_DESCRIPTOR_SET) dev->DestroyDescriptorSet(ds0);
        if (ds1 != handles::INVALID_DESCRIPTOR_SET) dev->DestroyDescriptorSet(ds1);
        if (pipe != handles::INVALID_PIPELINE) dev->DestroyPipeline(pipe);
        if (pl != handles::INVALID_PIPELINE_LAYOUT) dev->DestroyPipelineLayout(pl);
        if (layout0 != handles::INVALID_DESCRIPTOR_SET_LAYOUT) dev->DestroyDescriptorSetLayout(layout0);
        if (layout1 != handles::INVALID_DESCRIPTOR_SET_LAYOUT) dev->DestroyDescriptorSetLayout(layout1);
        if (shader != handles::INVALID_SHADER) dev->DestroyShader(shader);
        for (auto b : buffers) dev->DestroyBuffer(b);
    }

    ResourceHandle storageBuffer(size_t bytes, const void* data = nullptr) {
        BufferDesc b{};
        b.size = std::max<size_t>((bytes + 15u) & ~size_t(15u), 16u);
        b.type = BufferType::Raw;
        b.memoryUsage = GPUMemoryUsage::Static;
        b.usage = GPUMemoryUsage::Static;
        b.bindFlags = static_cast<u32>(BufferUsageFlags::Storage | BufferUsageFlags::TransferSrc | BufferUsageFlags::TransferDst);
        b.name = "DawnAnalyticLightTest";
        auto h = dev->CreateBuffer(b);
        check(h != handles::INVALID_RESOURCE, "CreateBuffer(Dawn)");
        buffers.push_back(h);
        if (data && bytes > 0) {
            // Queue upload via DawnDevice::UpdateBufferData
            const size_t aligned = (bytes + 3u) & ~size_t(3u);
            if (aligned == bytes) {
                check(dev->UpdateBufferData(h, data, bytes, 0), "UpdateBufferData(Dawn)");
            } else {
                std::vector<u8> padded(aligned, 0);
                std::memcpy(padded.data(), data, bytes);
                check(dev->UpdateBufferData(h, padded.data(), aligned, 0), "UpdateBufferData(Dawn padded)");
            }
        }
        return h;
    }

    std::vector<u8> run(const std::string& wgslSource, const char* entry,
                        const std::vector<DescriptorBufferInfo>& g0Infos,
                        const std::vector<bool>& g0Readonly,
                        const std::vector<DescriptorBufferInfo>& g1Infos,
                        ResourceHandle output, size_t outputBytes, u32 groupsX) {
        shader = dev->CreateShader(wgslSource.data(), wgslSource.size(), ShaderStage::Compute, entry);
        check(shader != handles::INVALID_SHADER, "CreateShader(Dawn WGSL)");

        std::vector<DescriptorSetLayoutBinding> b0(g0Infos.size());
        for (u32 i = 0; i < g0Infos.size(); ++i) {
            b0[i] = {i, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr};
            b0[i].readonly = g0Readonly[i];
        }
        layout0 = dev->CreateDescriptorSetLayout({static_cast<u32>(b0.size()), b0.data()});
        check(layout0 != handles::INVALID_DESCRIPTOR_SET_LAYOUT, "Create layout0");

        std::vector<DescriptorSetLayoutBinding> b1(g1Infos.size());
        for (u32 i = 0; i < g1Infos.size(); ++i) {
            b1[i] = {i, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr};
            b1[i].readonly = true;
        }
        layout1 = dev->CreateDescriptorSetLayout({static_cast<u32>(b1.size()), b1.data()});
        check(layout1 != handles::INVALID_DESCRIPTOR_SET_LAYOUT, "Create layout1");

        DescriptorSetLayoutHandle layouts[] = {layout0, layout1};
        pl = dev->CreatePipelineLayout({2, layouts});
        check(pl != handles::INVALID_PIPELINE_LAYOUT, "Create pipeline layout");

        ds0 = dev->CreateDescriptorSet({layout0});
        ds1 = dev->CreateDescriptorSet({layout1});
        check(ds0 != handles::INVALID_DESCRIPTOR_SET && ds1 != handles::INVALID_DESCRIPTOR_SET, "Create descriptor sets");

        std::vector<WriteDescriptorSet> writes;
        for (u32 i = 0; i < g0Infos.size(); ++i)
            writes.push_back({ds0, i, 0, 1, DescriptorType::StorageBuffer, nullptr, &g0Infos[i]});
        for (u32 i = 0; i < g1Infos.size(); ++i)
            writes.push_back({ds1, i, 0, 1, DescriptorType::StorageBuffer, nullptr, &g1Infos[i]});
        dev->UpdateDescriptorSets(static_cast<u32>(writes.size()), writes.data());

        ComputePipelineDesc cd{};
        cd.computeShader = shader;
        cd.layout = pl;
        cd.threadGroupSize = {8, 1, 1};
        pipe = dev->CreateComputePipeline(cd);
        check(pipe != handles::INVALID_PIPELINE, "Create compute pipeline(Dawn)");

        const size_t rbSize = std::max<size_t>((outputBytes + 15u) & ~size_t(15u), 16u);
        BufferDesc rbd{};
        rbd.size = rbSize;
        rbd.memoryUsage = GPUMemoryUsage::Readback;
        rbd.usage = GPUMemoryUsage::Readback;
        rbd.name = "DawnAnalyticReadback";
        auto rb = dev->CreateBuffer(rbd);
        check(rb != handles::INVALID_RESOURCE, "Create readback buffer");
        buffers.push_back(rb);

        auto cmdHandle = dev->CreateCommandBuffer(CommandQueueType::Graphics);
        auto* cmd = dev->GetCommandBuffer(cmdHandle);
        check(cmd && cmd->Begin(), "Begin command buffer");
        cmd->BindComputePipeline(pipe);
        DescriptorSetHandle sets[] = {ds0, ds1};
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, pl, 0, 2, sets, 0, nullptr);
        cmd->Dispatch(groupsX, 1, 1);
        cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                           AccessFlag::ShaderWrite, AccessFlag::TransferRead);
        cmd->CopyBuffer(output, rb, 0, 0, rbSize);
        check(cmd->End(), "End command buffer");
        QueueSubmitInfo submit{};
        submit.cmdBuffer = cmdHandle;
        check(dev->Submit(submit), "Submit command buffer");
        check(cmd->WaitForCompletion(), "WaitForCompletion(Dawn)");
        dev->DestroyCommandBuffer(cmdHandle);

        const auto* mapped = static_cast<const u8*>(dev->MapBuffer(rb, 0, rbSize));
        check(mapped != nullptr, "MapBuffer(Dawn readback)");
        std::vector<u8> result(mapped, mapped + outputBytes);
        dev->UnmapBuffer(rb);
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

const std::string& visWgsl() {
    static const std::string src = loadInlinedWGSL(
        "Engine/Graphics/Dawn/shaders/Tests/AnalyticLightVisibility.wgsl",
        "Engine/Graphics/Dawn/shaders");
    return src;
}

const std::string& photWgsl() {
    static const std::string src = loadInlinedWGSL(
        "Engine/Graphics/Dawn/shaders/Tests/AnalyticLightPhotometry.wgsl",
        "Engine/Graphics/Dawn/shaders");
    return src;
}

std::vector<u8> dispatchDawn(const ray_geometry::SceneBVH& scene, const void* inputs, size_t inputBytes,
                             size_t outputBytes, u32 queryCount, const std::string& wgsl,
                             const char* entry, const std::vector<u8>& lights = {}) {
    DawnDispatch gpu(g_dawn);
    auto inBuf = gpu.storageBuffer(inputBytes, inputs);
    auto outBuf = gpu.storageBuffer(outputBytes, nullptr);
    // WebGPU requires runtime-sized array struct buffer >= sizeof(header) + sizeof(WorldLightRecord) = 128 bytes.
    std::vector<u8> tablePadded(std::max<size_t>(lights.size(), 128u), 0u);
    if (!lights.empty()) std::memcpy(tablePadded.data(), lights.data(), lights.size());
    auto lightsBuf = gpu.storageBuffer(tablePadded.size(), tablePadded.data());
    auto topBuf = gpu.storageBuffer(scene.top.size() * sizeof(ray_geometry::Node), scene.top.data());
    auto botBuf = gpu.storageBuffer(scene.bottom.size() * sizeof(ray_geometry::Node), scene.bottom.data());
    auto triBuf = gpu.storageBuffer(scene.triangles.size() * sizeof(ray_geometry::Triangle), scene.triangles.data());
    auto instBuf = gpu.storageBuffer(scene.instances.size() * sizeof(ray_geometry::Instance), scene.instances.data());

    std::vector<DescriptorBufferInfo> g0Infos = {
        {inBuf, 0, inputBytes},
        {outBuf, 0, outputBytes},
    };
    std::vector<bool> g0Ro = {true, false};
    std::vector<DescriptorBufferInfo> g1Infos = {
        {lightsBuf, 0, tablePadded.size()},
        {topBuf, 0, scene.top.size() * sizeof(ray_geometry::Node)},
        {botBuf, 0, scene.bottom.size() * sizeof(ray_geometry::Node)},
        {triBuf, 0, scene.triangles.size() * sizeof(ray_geometry::Triangle)},
        {instBuf, 0, scene.instances.size() * sizeof(ray_geometry::Instance)},
    };
    return gpu.run(wgsl, entry, g0Infos, g0Ro, g1Infos, outBuf, outputBytes, (queryCount + 7u) / 8u);
}

void verify(const ray_geometry::SceneBVH& scene, const std::vector<Query>& queries,
            const std::vector<int>& expected) {
    const size_t outputBytes = expected.size() * sizeof(s32);
    const auto raw = dispatchDawn(scene, queries.data(), queries.size() * sizeof(Query), outputBytes,
                                  static_cast<u32>(queries.size()), visWgsl(), "analyticLightVisibility");
    std::vector<s32> results(queries.size());
    std::memcpy(results.data(), raw.data(), outputBytes);
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i] != expected[i]) throw std::runtime_error(
            "Dawn visibility query " + std::to_string(i) + " expected " + std::to_string(expected[i]) +
            " got " + std::to_string(results[i]));
    }
}

void runVisibility() {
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
    std::cout << "[PASS] Dawn opaque analytic light queries passed " << queries.size() + 2 << '\n';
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
    const auto bytes = dispatchDawn(scene, samples.data(), sizeof(Receiver) * samples.size(),
                                    16 * samples.size(), static_cast<u32>(samples.size()),
                                    photWgsl(), "analyticLightPhotometry", table);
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
        std::cout << "[DAWN_LIGHT_REF] " << label << " count=" << lights.size() << " sample=" << i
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

void runRectangle() {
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
    std::cout << "[PASS] Dawn rectangle flux, sidedness, and penumbra\n";
}

void runPhotometry() {
    const auto scene = makeScene();
    RenderLight point{};
    point.type = LightType::Point;
    point.castShadow = true;
    point.photometric = true;
    point.range = 0;
    point.intensity = 400 * std::numbers::pi;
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
    std::cout << "[PASS] Dawn photometry, independent shadows, and 65/256 lights\n";
}

} // namespace

int main() {
    try {
        DeviceDesc dd{};
        dd.platform = RHIPlatform::Dawn;
        dd.enableValidation = true;
        dd.enableDebug = true;
        DawnDevice device(dd);
        check(device.Initialize(), "DawnDevice::Initialize failed");
        g_dawn = &device;

        WGPULimits limits = WGPU_LIMITS_INIT;
        if (wgpuDeviceGetLimits(device.GetNativeDevice(), &limits) == WGPUStatus_Success) {
            std::cout << "[DAWN_LIMITS] maxStorageBuffersPerShaderStage="
                      << limits.maxStorageBuffersPerShaderStage
                      << " maxStorageBufferBindingSize=" << limits.maxStorageBufferBindingSize
                      << " maxTextureDimension2D=" << limits.maxTextureDimension2D << '\n';
        }

        runVisibility();
        runRectangle();
        runPhotometry();

        g_dawn = nullptr;
        device.Shutdown();
        std::printf("{\"passed\":true,\"tests\":3,\"suite\":\"DawnAnalyticLightVisibility\"}\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] DawnAnalyticLightVisibility: " << e.what() << '\n';
        return 1;
    }
}

#else
int main() { return 0; }
#endif

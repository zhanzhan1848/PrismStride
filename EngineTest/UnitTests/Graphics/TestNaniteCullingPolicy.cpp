#include "MockStreamingDevice.h"
#include "../../Utils/TestEnv.h"
#include "Graphics/Nanite/GPUCullingPipeline.h"
#include "Graphics/Nanite/StaticOcclusion.h"
#include "Graphics/Nanite/MixedBatchPolicy.h"
#include "Graphics/Nanite/ClusterBatchPlan.h"
#include "Graphics/Utils/ShaderRegistry.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>

using namespace prism::graphics;
namespace fs = std::filesystem;

namespace {
void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

void testStaticOccluders() {
    struct Snapshot {
        std::vector<InstanceData> rows;
        u64 scene{1};
        std::span<const InstanceData> ActiveInstances() const { return rows; }
        u64 GeometryRevision(u32) const { return 1; }
        const void* GetSkinPose(u32 id) const { return id == 2 ? this : nullptr; }
        std::array<u64, 4> GetDepthIdentity() const { return {scene}; }
    } snap;
    const auto identity = rhi::math::MatrixIdentity();
    for (u32 i = 1; i <= 3; ++i) {
        auto& row = snap.rows.emplace_back();
        row.entity_id = i;
        row.world_matrix = identity;
        row.bounds_center = {0, 0, .5f};
        row.bounds_radius = 3;
    }
    nanite::StaticOccluderSelection selection;
    const auto update = [&] {
        selection.layout.UpdateFromSnapshot(snap, [](u32 id) { return id == 3; });
    };
    update();
    check(selection.Eligible(0) && !selection.Eligible(1) && !selection.Eligible(2), "skin or initial emitter");
    const auto first = selection.layout.generation;
    snap.rows.emplace_back().entity_id = 4;
    update();
    check(!selection.Eligible(3) && selection.layout.generation == first, "late arrival changed rigid set");
    snap.rows[0].material_id = 12;
    update();
    check(!selection.Eligible(0) && first != selection.layout.generation, "stale static material");
    ++snap.scene;
    update();
    check(selection.Eligible(0) && selection.Eligible(3), "new scene did not reset base");
    snap.rows[0].world_matrix = {};
    update();
    check(!selection.Eligible(0), "changed transform remained static");
    snap.rows[0].world_matrix = identity;
    update();
    selection.seeds = {{0, 7, 22, {0, 0, .5f}, 2.5f}, {0, 8, 21, {20, 0, .5f}, 2.5f}};
    check(selection.Project(snap.rows, identity, identity, 1, 100, {}) && selection.clusterCount == 1 &&
          selection.segments == std::vector<u32>{0, 7, 0, 7 | (1u << 24)}, "prepass segment or projection");
    snap.rows[0].bounds_center.z = -5;
    check(!selection.Project(snap.rows, identity, identity, 1, 100, {}) && selection.segments.empty(),
          "out-of-view owner or stale prepass");

    // Opaque, skin using the same material, emitter, cutout, opaque, inactive
    // reserved slot. A later rigid run must keep its original global IDs.
    ++snap.scene;
    snap.rows.resize(5);
    for (u32 i = 0; i < snap.rows.size(); ++i) {
        auto& row = snap.rows[i];
        row.entity_id = i + 1;
        row.cluster_start = row.cluster_map_base = i * 2;
        row.cluster_count = 2;
        row.material_id = i == 3 ? 8 : 7;
    }
    WorldLightRecord light{};
    light.identity[0] = 3;
    const auto classify = [&](bool cutout) {
        selection.UpdateOwners(snap, {&light, 1}, [cutout](u32 material) {
            return material == 7 || !cutout;
        });
    };
    classify(true);
    auto workload = snap.rows;
    for (auto& row : workload) row.cluster_count = 10000;
    workload[0].cluster_count = 4095;
    workload[4].bounds_center.x = 20.f;
    check(!selection.WorthBuilding(workload, identity, 1920, 1080), "counted skin, emitter, cutout or off-screen owner");
    check(selection.WorthBuilding(workload, identity, 960, 540), "small HZB threshold");
    ++workload[0].cluster_count;
    check(selection.WorthBuilding(workload, identity, 1920, 1080), "static threshold");
    check(!selection.WorthBuilding(workload, identity, 3840, 2160), "large HZB threshold");
    auto resident = snap.rows;
    auto& spare = resident.emplace_back();
    spare.cluster_start = spare.cluster_map_base = 10;
    spare.cluster_count = 2;
    spare.material_id = 7;
    check(selection.Eligible(0) && !selection.Eligible(1) && !selection.Eligible(2) &&
          !selection.Eligible(3) && selection.Eligible(4) && !selection.Eligible(5),
          "mixed static eligibility");
    std::vector<u32> bases, counts;
    check(nanite::ForEachClusterBatch(resident, 12, 10000, 100000, [&](const nanite::ClusterBatch& batch) {
        bases.push_back(static_cast<u32>(batch.global_base));
        counts.push_back(batch.cluster_count);
        return true;
    }, [&](u32, u32 owner) { return selection.Eligible(owner); }) &&
        bases == std::vector<u32>{0, 2, 8, 10} && counts == std::vector<u32>{2, 6, 2, 2},
        "static and original draws must remain in snapshot order");
    using Kind = nanite::MixedBatchKind;
    const auto kind = [&](u32 owner, bool skinned63 = true) {
        return nanite::ClassifyMixedBatch(snap, selection, {&light, 1}, owner, skinned63);
    };
    check(kind(1, false) == Kind::Plain && kind(1) == Kind::SkinnedOpaque && !selection.Eligible(1),
          "skinned draw width must not change static depth membership");
    std::vector<Kind> kinds;
    bases.clear();
    counts.clear();
    check(nanite::ForEachClusterBatch(resident, 12, 10000, 100000, [&](const nanite::ClusterBatch& batch) {
        bases.push_back(static_cast<u32>(batch.global_base));
        counts.push_back(batch.cluster_count);
        kinds.push_back(kind(batch.segments.front().source_instance));
        return true;
    }, [&](u32, u32 owner) { return u32(kind(owner)); }) &&
        bases == std::vector<u32>{0, 2, 4, 8, 10} && counts == std::vector<u32>{2, 2, 4, 2, 2} &&
        kinds == std::vector<Kind>{Kind::StaticOpaque, Kind::SkinnedOpaque, Kind::Plain,
                                    Kind::StaticOpaque, Kind::Plain},
        "isolate ordered skins from rigid, emitter, cutout and inactive rows in draw order");
    light.identity[0] = 2;
    classify(true);
    check(kind(1) == Kind::Plain, "skinned emitter must retain plain IDs");
    light.identity[0] = 3;
    snap.rows[1].material_id = 8;
    classify(true);
    check(kind(1) == Kind::Plain, "skinned cutout must retain plain IDs");
    snap.rows[1].material_id = 7;
    classify(true);
    selection.generation = selection.layout.generation;
    classify(true);
    check(selection.generation == selection.layout.generation, "unchanged coverage dropped seed cache");
    classify(false);
    check(selection.Eligible(3) && !selection.generation, "coverage edit retained stale seed cache");
    selection.generation = selection.layout.generation;
    classify(true);
    check(!selection.Eligible(3) && !selection.generation, "cutout became an occluder");
}

struct Device final : MockRHIDeviceForStreaming {
    enum class Failure { None, Shader, Pipeline } fail{};
    bool wide{}, scan{}, attemptedWide{}, player64{};
    u32 shaders{}, pipelines{}, group{};
    rhi::RHIPlatform GetPlatform() const override { return rhi::RHIPlatform::Vulkan; }
    rhi::ShaderHandle CreateShader(const void* data, size_t size, rhi::ShaderStage, const char* name) override {
        const std::string_view source(static_cast<const char*>(data), size);
        check(source == "wide" || source == "base" || source == "player64", "unexpected shader source");
        if (wide && source != "wide") check(!shaders && !pipelines, "mixed stages during retry");
        wide = source == "wide";
        player64 = source == "player64";
        attemptedWide |= wide;
        scan = std::string_view(name) == "stage6_compact_stable";
        if (scan && wide && fail == Failure::Shader) return rhi::handles::INVALID_SHADER;
        return ++shaders;
    }
    rhi::PipelineHandle CreateComputePipeline(const rhi::ComputePipelineDesc& desc) override {
        const auto x = desc.threadGroupSize.x;
        check(x == (scan && wide ? 256u : 64u), "only stable compaction may use 256 threads");
        if (scan && wide && fail == Failure::Pipeline) return rhi::handles::INVALID_PIPELINE;
        if (scan) group = x;
        return ++pipelines;
    }
    void DestroyShader(rhi::ShaderHandle) override { --shaders; }
    void DestroyPipeline(rhi::PipelineHandle) override { --pipelines; }
};

void exercise(u32 maxX, u32 invocations, bool attempted, u32 activated,
              Device::Failure failure = Device::Failure::None, bool expectPlayer64 = false) {
    Device d;
    d.deviceInfo_.maxComputeWorkGroupSizeX = maxX;
    d.deviceInfo_.maxComputeWorkGroupInvocations = invocations;
    d.fail = failure;
    nanite::CullingConfig config{};
    config.max_instances_per_dispatch = config.max_clusters_per_dispatch = 4;
    nanite::GPUCullingPipeline pipeline;
    check(pipeline.Initialize(&d, config), "culling initialization");
    check(attempted == d.attemptedWide && d.group == activated, "unexpected compaction variant");
    check(d.player64 == expectPlayer64, "incorrect 64-lane module selection");
    check(d.shaders == 6 && d.pipelines == 6, "missing or duplicate stages");
    pipeline.Shutdown();
    check(!d.shaders && !d.pipelines && !d.doubleDestroy && d.bufferStorage_.empty(), "leaked stage handles");
}
} // namespace

int main() {
    static_assert(sizeof(InstanceData) == 192 && offsetof(InstanceData, meshlet_base) == 148 &&
                  offsetof(InstanceData, source_instance_index) == 156 &&
                  offsetof(InstanceData, bounds_radius) == 176 && offsetof(InstanceData, culling_flags) == 180);
    std::array<InstanceData, 2> source{};
    source[1].cluster_count = 150000;
    const std::array<u32, 2> bases{0, 17};
    u32 seen = 0;
    check(nanite::ForEachClusterBatch(source, 150000, 10000, 100000, [&](const auto& batch) {
        std::array<InstanceData, 1> local{};
        if (!batch.Pack(source, bases, 150017, local) || local[0].meshlet_base != 17 + seen ||
            local[0].source_instance_index != 1 || local[0].cluster_start != 0 ||
            local[0].cluster_count != (seen ? 50000 : 100000)) return false;
        seen += local[0].cluster_count;
        return true;
    }) && seen == 150000, "split meshlet addressing");
    testStaticOccluders();
    check(!primaltest::SetEnv("PRIMAL_NANITE_STATIC_HZB", "1"), "test optional HZB shader fallback");
    const auto root = fs::temp_directory_path() / ("nanite-policy-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!fs::create_directory(root)) return 1;
    struct Cleanup {
        fs::path root, previous;
        ~Cleanup() {
            std::error_code ec;
            fs::current_path(previous, ec);
            fs::remove_all(root, ec);
        }
    } cleanup{root, fs::current_path()};
    fs::current_path(root);
    const auto deploy = root / "player";
    check(!primaltest::SetEnv("PRIMAL_SHADER_ROOT", deploy.string().c_str()), "set deployment");
    check(!primaltest::SetEnv("PRIMAL_P1_STABLE_COMPACTION", "1"), "select stable compaction");
    const auto path = [](const char* name) {
        return utils::ShaderRegistry::GetNaniteShaderPath(rhi::RHIPlatform::Vulkan, name);
    };
    const auto base = deploy / path("GPUCullingPipeline");
    const auto wide = path("GPUCullingPipeline256");
    fs::create_directories(base.parent_path());
    fs::create_directories(fs::path(wide).parent_path());
    std::ofstream(base, std::ios::binary) << "base";
    std::ofstream(wide, std::ios::binary) << "stale";
    exercise(256, 256, false, 64); // missing optional shader must not resolve outside deployment
    std::ofstream(deploy / path("GPUCullingPipeline64"), std::ios::binary) << "player64";
    exercise(256, 256, false, 64, Device::Failure::None, true);
    std::ofstream(deploy / wide, std::ios::binary) << "wide";
    exercise(0, 0, false, 64, Device::Failure::None, true);
    exercise(128, 256, false, 64, Device::Failure::None, true);
    exercise(256, 128, false, 64, Device::Failure::None, true);
    exercise(256, 256, true, 256);
    exercise(512, 512, true, 64, Device::Failure::Shader, true);
    exercise(512, 512, true, 64, Device::Failure::Pipeline, true);
    check(!primaltest::SetEnv("PRIMAL_P1_STABLE_COMPACTION", "0"), "select atomic compaction");
    exercise(512, 512, false, 0);
}

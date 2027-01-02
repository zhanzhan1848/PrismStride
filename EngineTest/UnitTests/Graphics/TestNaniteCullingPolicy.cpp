#include "MockStreamingDevice.h"
#include "../../Utils/TestEnv.h"
#include "Graphics/Nanite/GPUCullingPipeline.h"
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
    using Kind = nanite::MixedBatchKind;
    check(nanite::ClassifyMixedBatch(true, false, false) == Kind::StaticOpaque &&
          nanite::ClassifyMixedBatch(true, true, false) == Kind::SkinnedOpaque &&
          nanite::ClassifyMixedBatch(false, false, false) == Kind::Plain &&
          nanite::ClassifyMixedBatch(true, true, true) == Kind::Plain, "mixed material coverage");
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
    check(!prism::test::SetEnv("PRIMAL_SHADER_ROOT", deploy.string().c_str()), "set deployment");
    check(!prism::test::SetEnv("PRIMAL_P1_STABLE_COMPACTION", "1"), "select stable compaction");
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
    check(!prism::test::SetEnv("PRIMAL_P1_STABLE_COMPACTION", "0"), "select atomic compaction");
    exercise(512, 512, false, 0);
}

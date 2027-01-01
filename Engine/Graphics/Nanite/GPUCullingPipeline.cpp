#include "GPUCullingPipeline.h"
#include "ClusterBatchPlan.h"
#include "MixedBatchPolicy.h"
#include "StaticOcclusion.h"
#include "StaticOccluderDepth.h"
#include "Graphics/RenderGraph/LumenCompareCapture.h"
#include "GPUDrivenDrawPipeline.h"
#include "HZBSystem.h"
#include "NaniteComputeAccess.h"
#include "../RHI/Core/RHIDevice.h"
#include "../RHI/Core/RHIResource.h"
#include "../RHI/Core/RHICommand.h"
#include "../Scene/RenderSceneSnapshot.h"
#include "../Nanite/NaniteStreamingManager.h"
#include "../RHI/Core/RHIMath.h"
#include "../Dawn/ShaderLoader.h"
#include "../Utils/ShaderRegistry.h"
#include <iostream>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::nanite {

struct GPUCullingPipeline::StaticDagState {
    enum Index { Walk, Expand, Compact, Count };
    std::array<rhi::ShaderHandle, Count> shaders;
    std::array<rhi::PipelineHandle, Count> pipelines;
    SunCasterLayout layout;
    bool prepared{};
    StaticDagState() {
        shaders.fill(rhi::handles::INVALID_SHADER);
        pipelines.fill(rhi::handles::INVALID_PIPELINE);
    }
    void Release(rhi::RHIDeviceBase& device) {
        for (auto p : pipelines) if (p!=rhi::handles::INVALID_PIPELINE) device.DestroyPipeline(p);
        for (auto s : shaders) if (s!=rhi::handles::INVALID_SHADER) device.DestroyShader(s);
    }
};

struct GPUCullingPipeline::StaticOcclusionState {
    StaticOccluderDepth depth;
    rhi::ShaderHandle shader{rhi::handles::INVALID_SHADER};
    rhi::PipelineHandle pipeline{rhi::handles::INVALID_PIPELINE};
    bool prepared{}, published{}, adaptive{};
    rhi::RHICommandBuffer* recording{};
    math::m4x4 view{}, projection{};
    math::v2 jitter{};
};

GPUCullingPipeline::GPUCullingPipeline() = default;
GPUCullingPipeline::~GPUCullingPipeline() { Shutdown(); }

GPUCullingPipeline& GPUCullingPipeline::Get() {
    static GPUCullingPipeline instance;
    return instance;
}

namespace {
    // Keep the shader ABI bounds independent of user-configured buffer sizes.
    constexpr u32 kMaxInstances = 100'000;
    constexpr u32 kMaxClusters = 1'000'000;

    // N0c: Forks shader loading on backend.
    //   Metal:  loads from EngineTest/shaders/<name>.metal (existing path).
    //   Dawn:   loads from Engine/Graphics/Dawn/shaders/Nanite/<name>.wgsl
    //           (native) or via dawn::LoadWGSL MEMFS lookup (WASM).
    //   Vulkan: loads SPIR-V binary from Engine/Graphics/Vulkan/shaders/Nanite/<name>.spv
    //           via ShaderRegistry. No null terminator (VulkanShader rejects if
    //           size % 4 != 0 — padding bytes would break the SPIR-V parser).
    utl::vector<u8> LoadShaderBytecode(const char* shaderName, const char* entryPoint,
                                       rhi::RHIPlatform platform, bool optional = false) {
#ifdef __EMSCRIPTEN__
        if (platform == rhi::RHIPlatform::Dawn) {
            const std::string fullName = std::string("Nanite/") + shaderName;
            const auto src = dawn::LoadWGSL(fullName.c_str());
            if (src.empty()) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCullingPipeline] Failed to load WGSL shader: "
                          << shaderName << " (entry: " << entryPoint << ")" << std::endl;
                return {};
            }
            // Include the terminator for Dawn's WGPU_STRLEN string view.
            utl::vector<u8> buffer(src.size() + 1);
            std::memcpy(buffer.data(), src.c_str(), src.size() + 1);
            return buffer;
        }
#endif
        // DXIL has a separate container per entry. The other backends package
        // the entire culling pipeline together.
        std::string relative;
        if (platform == rhi::RHIPlatform::D3D12) {
            relative = utils::ShaderRegistry::GetNaniteShaderPath(
                platform, std::string(shaderName) + "." + entryPoint);
        } else if (platform == rhi::RHIPlatform::Vulkan || platform == rhi::RHIPlatform::Dawn) {
            relative = utils::ShaderRegistry::GetNaniteShaderPath(platform, shaderName);
        } else {
            relative = std::string("EngineTest/shaders/") + shaderName + ".metal";
        }
        // An optional Player module must come from the requested deployment.
        // In particular, never borrow a stale 256-wide module from the CWD.
        const char* root = optional ? std::getenv("PRIMAL_SHADER_ROOT") : nullptr;
        std::string path = root && *root ? (std::filesystem::path(root) / relative).string()
                                         : utils::ShaderRegistry::ResolveShaderPath(relative);
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file.is_open() && platform == rhi::RHIPlatform::Metal) {
            path = utils::ShaderRegistry::ResolveShaderPath(std::string("shaders/") + shaderName + ".metal");
            file.open(path, std::ios::binary | std::ios::ate);
        }
        if (!file.is_open()) {
            if (optional) return {};
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCullingPipeline] Failed to load " << path
                                              << " (entry: " << entryPoint << ")" << std::endl;
            return {};
        }
        const std::streamsize size = file.tellg();
        if (size <= 0) return {};
        file.seekg(0, std::ios::beg);

        // Only Dawn expects a trailing zero. Preserve exact SPIR-V and DXIL sizes.
        utl::vector<u8> buffer(static_cast<size_t>(size) + (platform == rhi::RHIPlatform::Dawn), 0);
        if (!file.read(reinterpret_cast<char*>(buffer.data()), size)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCullingPipeline] Failed to read " << path << std::endl;
            return {};
        }
        return buffer;
    }
}

bool GPUCullingPipeline::Initialize(rhi::RHIDeviceBase* device, const CullingConfig& config) {
    if (!device) return false;
    if (initialized_) return true;

    device_ = device;
    config_ = config;
    // Default to stable compaction on all backends so coplanar meshlets
    // preserve deterministic draw order across frames and runs (eliminating
    // GBuffer normal Z-fighting and downstream WorldBounce GI flicker).
    // PRIMAL_P1_STABLE_COMPACTION=0 remains available as an opt-out for A/B debugging.
    const char* order = std::getenv("PRIMAL_P1_STABLE_COMPACTION");
    const bool optOut = order && std::strcmp(order, "0") == 0;
    stable_compaction_ = !optOut;
    const char* cullDiagnostics=std::getenv("PRIMAL_VK_CULL_DIAGNOSTICS");
    vk_cull_diagnostics_enabled_=device_->GetPlatform()!=rhi::RHIPlatform::Vulkan ||
        !(cullDiagnostics && std::strcmp(cullDiagnostics,"0")==0);

    // T4.6.5 part 35.2: HZB occlusion culling now enabled on all platforms.
    // Prior hotfix (part 35.1) disabled it on Vulkan because Stage4's
    // instance-bounds-for-all-clusters mitigation made Stage5 HZB test at
    // instance center → pillars/cloth false-occluded by closer nearby floor.
    // Stage4 now reads per-cluster bounds via cluster_map → meshlets (binding
    // 12); small clusters fall under Stage5's conservative 0.08 screen-space
    // threshold and skip HZB entirely.

    stage_shaders_.fill(rhi::handles::INVALID_SHADER);
    allocated_clusters_ = std::min(config_.max_clusters_per_dispatch, kMaxClusters);
    allocated_instances_ = std::min(config_.max_instances_per_dispatch, kMaxInstances);
    if (!allocated_clusters_ || !allocated_instances_ || !CreatePipelines()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "Failed to create pipelines" << std::endl;
        Shutdown();
        return false;
    }
    
    // Keep the original Stage 4 for the control, non-batched views, and
    // frames whose depth producer is ineligible. No new mandatory shader.
    const char* staticHZB = std::getenv("PRIMAL_NANITE_STATIC_HZB");
    const bool adaptiveHZB = staticHZB && std::strcmp(staticHZB, "auto") == 0;
    if (stable_compaction_ && config_.enable_occlusion_culling &&
        device_->GetPlatform() == rhi::RHIPlatform::Vulkan && staticHZB && (adaptiveHZB || std::strcmp(staticHZB, "1") == 0)) {
        const char* entry = "stage4_cluster_expansion";
        auto bytes = LoadShaderBytecode(compaction_group_size_ == 256 ? "GPUCullingPipelineHZB256" :
                                        "GPUCullingPipelineHZB64", entry, device_->GetPlatform(), true);
        if (!bytes.empty()) {
            auto state = std::make_unique<StaticOcclusionState>();
            state->adaptive = adaptiveHZB;
            state->shader = device_->CreateShader(bytes.data(), bytes.size(), rhi::ShaderStage::Compute, entry);
            if (state->shader != rhi::handles::INVALID_SHADER) {
                rhi::ComputePipelineDesc desc{};
                desc.layout = culling_pipeline_layout_;
                desc.computeShader = state->shader;
                desc.threadGroupSize = {64, 1, 1};
                state->pipeline = device_->CreateComputePipeline(desc);
                if (state->pipeline != rhi::handles::INVALID_PIPELINE) static_occlusion_ = std::move(state);
                else device_->DestroyShader(state->shader);
            }
        }
        if (!static_occlusion_)
            PRIMAL_LOG_STREAM(Warn, "Render") << "[StaticHZB] unavailable, retaining original cluster expansion";
    }
    const auto* directory = std::getenv("PRIMAL_NANITE_DAG_DIR");
    if (directory && *directory && stable_compaction_ && device_->GetPlatform() == rhi::RHIPlatform::Vulkan) {
        constexpr const char* names[] = {"stage4_dag_bvh4","stage4_cluster_expansion","stage6_compact_stable"};
        const auto bytes = LoadShaderBytecode(compaction_group_size_ == 256 ? "GPUCullingPipelineDag256" :
                                             "GPUCullingPipelineDag64", names[0], device_->GetPlatform(), true);
        auto state = std::make_unique<StaticDagState>();
        for (u32 i=0; i<StaticDagState::Count && !bytes.empty(); ++i) {
            const auto s = device_->CreateShader(bytes.data(), bytes.size(), rhi::ShaderStage::Compute, names[i]);
            if (s == rhi::handles::INVALID_SHADER) break;
            state->shaders[i] = s;
            rhi::ComputePipelineDesc d{};
            d.layout = culling_pipeline_layout_;
            d.computeShader = s;
            d.threadGroupSize = {i == StaticDagState::Compact ? compaction_group_size_ : 64u, 1, 1};
            state->pipelines[i] = device_->CreateComputePipeline(d);
            if (state->pipelines[i] == rhi::handles::INVALID_PIPELINE) break;
        }
        if (state->pipelines.back() != rhi::handles::INVALID_PIPELINE) dag_ = std::move(state);
        else {
            state->Release(*device_);
            PRIMAL_LOG_STREAM(Warn, "Render") << "[StaticDag] optional traversal unavailable, using original geometry";
        }
    }
    if (!CreateBuffers()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "Failed to create buffers" << std::endl;
        Shutdown();
        return false;
    }
    
    initialized_ = true;
    if (stable_compaction_) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[P1Compaction] entry=stage6_compact_stable group="
                                         << compaction_group_size_ << " capacity="
                                         << allocated_clusters_ << std::endl;
    }
    if(device_->GetPlatform()==rhi::RHIPlatform::Vulkan)
        PRIMAL_LOG_STREAM(Info,"Render") << "[VK_CULL_DIAGNOSTICS] enabled=" << u32(vk_cull_diagnostics_enabled_)
            << " policy=initialization-time diagnostic_only=1" << std::endl;
    return true;
}

bool GPUCullingPipeline::CreatePipelines() {
    // Create main culling descriptor layout for all stages
    rhi::DescriptorSetLayoutBinding cullingBindings[] = {
        // Binding 0: Instance data buffer (read-only)
        { 0, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        // Binding 1: Instance visibility buffer (read-write)
        { 1, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        // Binding 2: Culling uniforms (read-only)
        { 2, rhi::DescriptorType::UniformBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        // Binding 3: Cluster refs buffer (read-only)
        { 3, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        // Binding 4: Cluster visibility buffer (read-write)
        { 4, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        // Binding 5: Visible counter (atomic)
        { 5, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        // Binding 6: Visible cluster list (write-only)
        { 6, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        // Binding 7: Indirect commands (ordered scatter reads the selected width)
        { 7, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        // Binding 8: HZB texture (read-only, for occlusion culling).
        // HZB is R32Float which is UnfilterableFloat in WebGPU — the layout
        // must declare the matching sample type or pipeline creation fails.
        { 8, rhi::DescriptorType::SampledImage, 1, rhi::ShaderStage::Compute, nullptr },
        // Binding 9: Cluster visibility counter (atomic) - NEW
        { 9, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        // Binding 10: Debug culling buffer (write-only, for debugging culling issues)
        { 10, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        // Binding 11: Global meshlet buffer (read-only, for Normal Cone backface culling)
        { 11, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        // T4.6.5 part 35.2: Binding 12: cluster_map buffer (read-only).
        // Maps flatClusterID → globalMeshletIndex. Stage4 uses this to fetch
        // per-cluster bounds for HZB occlusion testing instead of falling
        // back to instance bounds (which caused false-occlusion of pillars
        // and cloth at mid-frustum).
        { 12, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
    };

    // WebGPU requires the layout's buffer access mode to match the shader's
    // `var<storage, ...>` declaration exactly. Bindings 0, 3, 11, 12 are
    // declared `var<storage, read>` in WGSL → mark them read-only so
    // DawnDescriptorSetLayout emits WGPUBufferBindingType_ReadOnlyStorage.
    cullingBindings[0].readonly = true;  // instances
    cullingBindings[3].readonly = true;  // cluster_refs
    cullingBindings[8].unfilterableFloat = true; // HZB R32Float
    cullingBindings[11].readonly = true; // meshlets
    cullingBindings[12].readonly = true; // cluster_map

    // The eight CS entries share t0/3/8/11/12, b2 and u1/4/5/6/7/9.
    // Neither their DXIL nor the Dawn WGSL consumes diagnostic binding 10.
    const auto platform = device_->GetPlatform();
    const bool exact = ExactNaniteComputeViews(platform);
    rhi::DescriptorSetLayoutBinding compact[12];
    u32 count = 0;
    if (platform == rhi::RHIPlatform::Dawn || exact) {
        for (auto binding : cullingBindings) {
            if (binding.binding == 10) continue;
            if (exact && binding.descriptorType != rhi::DescriptorType::UniformBuffer)
                binding.flags = rhi::DescriptorBindingFlags::ExactAccess;
            compact[count++] = binding;
        }
    }
    rhi::DescriptorSetLayoutDesc cullingLayoutDesc{
        .bindingCount = count ? count : 13u,
        .bindings = count ? compact : cullingBindings
    };

    culling_descriptor_layout_ = device_->CreateDescriptorSetLayout(cullingLayoutDesc);
    if (culling_descriptor_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        PRIMAL_LOG_STREAM(Error, "Render") << "Failed to create culling descriptor layout" << std::endl;
        return false;
    }

    rhi::PipelineLayoutDesc cullingPipelineLayoutDesc{
        .setLayoutCount = 1,
        .setLayouts = &culling_descriptor_layout_,
        .pushConstantRangeCount = 0,
        .pushConstantRanges = nullptr
    };

    culling_pipeline_layout_ = device_->CreatePipelineLayout(cullingPipelineLayoutDesc);
    if (culling_pipeline_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) {
        PRIMAL_LOG_STREAM(Error, "Render") << "Failed to create culling pipeline layout" << std::endl;
        return false;
    }

    // Each module contains all stages. If the optional module fails to
    // initialize, discard every stage before retrying the baseline module.
    const auto& limits = device_->GetDeviceInfo();
    if (stable_compaction_ && platform == rhi::RHIPlatform::Vulkan &&
        limits.maxComputeWorkGroupSizeX >= 256 && limits.maxComputeWorkGroupInvocations >= 256) {
        if (CreateCullingStages(true)) return true;
        DestroyCullingStages();
    }
    return CreateCullingStages(false);
}

void GPUCullingPipeline::DestroyCullingStages() {
    // Stage 0-7 compute pipelines. CreatePipelines() recreates them on re-init.
    auto destroyPipe = [this](rhi::PipelineHandle& p) {
        if (p != rhi::handles::INVALID_PIPELINE) {
            device_->DestroyPipeline(p);
            p = rhi::handles::INVALID_PIPELINE;
        }
    };
    destroyPipe(reset_buffers_pipeline_);
    destroyPipe(frustum_culling_pipeline_);
    destroyPipe(distance_culling_pipeline_);
    destroyPipe(lod_selection_pipeline_);
    destroyPipe(cluster_expansion_pipeline_);
    destroyPipe(occlusion_culling_pipeline_);
    destroyPipe(compaction_pipeline_);
    destroyPipe(indirect_command_pipeline_);
    for (auto& shader : stage_shaders_) {
        if (shader != rhi::handles::INVALID_SHADER) {
            device_->DestroyShader(shader);
            shader = rhi::handles::INVALID_SHADER;
        }
    }
}

bool GPUCullingPipeline::CreateCullingStages(bool wide) {
    const auto platform = device_->GetPlatform();
    const bool exact = ExactNaniteComputeViews(platform);
    compaction_group_size_ = wide ? 256u : 64u;
    // Stage 0 does not initialize the indirect command written by Stage 7.
    // D3D12 exact-view validation also checks the two dormant shader entries.
    struct Stage {
        const char* entry;
        rhi::PipelineHandle& pipeline;
    };
    const Stage stages[]{
        {"stage0_reset_all_buffers", reset_buffers_pipeline_},
        {"stage1_instance_frustum_culling", frustum_culling_pipeline_},
        {"stage2_distance_small_object_culling", distance_culling_pipeline_},
        {"stage3_lod_selection", lod_selection_pipeline_},
        {"stage4_cluster_expansion", cluster_expansion_pipeline_},
        {"stage5_occlusion_culling", occlusion_culling_pipeline_},
        {stable_compaction_ ? "stage6_compact_stable" : "stage6_compact_visible_list", compaction_pipeline_},
        {"stage7_build_indirect_commands", indirect_command_pipeline_},
    };
    static_assert(std::size(stages) == std::tuple_size_v<decltype(stage_shaders_)>);
    // Keep a single revision across stages, including during a shader reload.
    // A retry starts with a fresh read.
    utl::vector<u8> code;
    // Integration tests can deploy the generic module into the same directory.
    // Prefer the Player's rear-plane test even on devices limited to 64 lanes.
    // Old deployments without either specialization retain the generic path.
    if (!wide && stable_compaction_ && platform == rhi::RHIPlatform::Vulkan)
        code = LoadShaderBytecode("GPUCullingPipeline64", stages[0].entry, platform, true);
    for (u32 i = 0; i < std::size(stages); ++i) {
        if (!exact && (i == 2 || i == 3)) continue;
        const bool optional = !wide && !exact && i == 5; // checked before any HZB dispatch
        const auto& stage = stages[i];
        if (code.empty() || platform == rhi::RHIPlatform::D3D12)
            code = LoadShaderBytecode(wide ? "GPUCullingPipeline256" : "GPUCullingPipeline",
                                      stage.entry, platform, wide);
        if (code.empty()) {
            if (optional) continue;
            return false;
        }
        auto& shader = stage_shaders_[i];
        shader = device_->CreateShader(code.data(), code.size(), rhi::ShaderStage::Compute, stage.entry);
        if (shader == rhi::handles::INVALID_SHADER) {
            if (optional) continue;
            if (wide) {
                PRIMAL_LOG_STREAM(Warn, "Render") << "[GPUCulling] Retrying 64-wide shader after " << stage.entry;
                return false;
            }
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] Failed to create shader " << stage.entry;
            return false;
        }
        rhi::ComputePipelineDesc desc{};
        desc.layout = culling_pipeline_layout_;
        desc.computeShader = shader;
        desc.threadGroupSize = {i == 6 ? compaction_group_size_ : 64u, 1, 1};
        stage.pipeline = device_->CreateComputePipeline(desc);
        if (stage.pipeline == rhi::handles::INVALID_PIPELINE) {
            if (optional) continue;
            if (wide) {
                PRIMAL_LOG_STREAM(Warn, "Render") << "[GPUCulling] Retrying 64-wide pipeline after " << stage.entry;
                return false;
            }
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] Failed to create pipeline " << stage.entry;
            return false;
        }
    }
    return true;
}

bool GPUCullingPipeline::CreateBuffers() {
    // Binding 0 already includes world-space bounds in the snapshot's InstanceData.
    // Create triple-buffered frame resources for Culling-Draw synchronization
    for (u32 i = 0; i < 3; i++) {
        auto& frame_res = frame_resources_[i];
        frame_res.frame_index = i;
        frame_res.in_use = false;

        // Instance visibility buffer (progressive filtering results)
        rhi::BufferDesc instanceVisDesc{};
        instanceVisDesc.size = sizeof(u32) * 4 * allocated_instances_;
        instanceVisDesc.type = rhi::BufferType::Structured;
        instanceVisDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        instanceVisDesc.bindFlags = static_cast<u32>(rhi::ResourceUsage::UnorderedAccess) | static_cast<u32>(rhi::BufferUsageFlags::TransferDst);
        frame_res.instance_visibility_buffer = device_->CreateBuffer(instanceVisDesc);

        // Cluster visibility buffer (expanded from instances)
        // 🔥 FIX: Updated size to match new shader ClusterVisibility struct (48 bytes instead of 16)
        // Old: uint4 * max_clusters (16 bytes)
        // New: ClusterVisibility struct with center/radius (48 bytes)
        rhi::BufferDesc clusterVisDesc{};
        clusterVisDesc.size = sizeof(u32) * 12 * allocated_clusters_;  // 48 bytes = 12 uints
        clusterVisDesc.type = rhi::BufferType::Structured;
        clusterVisDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        clusterVisDesc.bindFlags = static_cast<u32>(rhi::ResourceUsage::UnorderedAccess) | static_cast<u32>(rhi::BufferUsageFlags::TransferDst);
        frame_res.cluster_visibility_buffer = device_->CreateBuffer(clusterVisDesc);

        // Visible counter (atomic)
        rhi::BufferDesc counterDesc{};
        counterDesc.size = sizeof(u32);
        counterDesc.type = rhi::BufferType::Structured;
        counterDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        counterDesc.bindFlags = static_cast<u32>(rhi::ResourceUsage::UnorderedAccess) | static_cast<u32>(rhi::BufferUsageFlags::TransferDst);
        frame_res.visible_counter_buffer = device_->CreateBuffer(counterDesc);

        // NEW: Cluster visibility counter for tight packing during expansion
        frame_res.cluster_visibility_counter_buffer = device_->CreateBuffer(counterDesc);

        // Visible cluster list (compacted)
        rhi::BufferDesc visibleListDesc{};
        visibleListDesc.size = sizeof(u32) * allocated_clusters_;
        visibleListDesc.type = rhi::BufferType::Structured;
        visibleListDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        visibleListDesc.bindFlags = static_cast<u32>(rhi::ResourceUsage::UnorderedAccess) | static_cast<u32>(rhi::BufferUsageFlags::TransferDst);
        frame_res.visible_cluster_list_buffer = device_->CreateBuffer(visibleListDesc);

        // Indirect draw commands buffer
        rhi::BufferDesc indirectDesc{};
        indirectDesc.size = sizeof(u32) * 5; // vertex_count + instance_count + first_vertex + first_instance + padding
        indirectDesc.type = rhi::BufferType::Structured;
        indirectDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        // R16：stage7_build_indirect_commands 以 RWByteAddressBuffer u7 写入
        // 本 buffer（D3D12 镜像自然 UAV 行，stage1 镜像同款 u7 声明）——
        // 补显式 UnorderedAccess 绑定位，D3D12 端据此把宿主可见堆改道
        // DEFAULT+ALLOW_UNORDERED_ACCESS；否则 CreateDescriptorSets 的
        // UAV 视图创建即触发设备移除 DXGI_ERROR_INVALID_CALL（f350 frame0
        // 根因链的 binding 7 分支）。跨后端零变化：Vulkan 的 Structured
        // 类型映射已无条件蕴含 STORAGE usage 位、Metal 忽略 bindFlags
        //（Structured 已含 UA）、Dawn 仅在 type 未设时才读 bindFlags 推断。
        indirectDesc.bindFlags = static_cast<u32>(rhi::ResourceUsage::IndirectArg) |
                                 static_cast<u32>(rhi::BufferUsageFlags::TransferDst) |
                                 static_cast<u32>(rhi::ResourceUsage::UnorderedAccess);
        frame_res.indirect_args_buffer = device_->CreateBuffer(indirectDesc);

        // Culling constants buffer
        rhi::BufferDesc constantsDesc{};
        static_assert(sizeof(CullingConstants) == 304);
        static_assert(offsetof(CullingConstants, static_hzb_levels) == 284);
        static_assert(offsetof(CullingConstants, static_hzb_jitter) == 288);
        static_assert(offsetof(CullingConstants, static_hzb_size) == 296);
        static_assert(offsetof(CullingConstants, cluster_count) == 248);
        static_assert(offsetof(CullingConstants, global_cluster_base) == 268);
        static_assert(offsetof(CullingConstants, packed_batch) == 272);
        static_assert(offsetof(CullingConstants, clip_guard_x) == 276);
        constantsDesc.size = sizeof(CullingConstants);
        constantsDesc.type = rhi::BufferType::Constant;
        constantsDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        constantsDesc.bindFlags = static_cast<u32>(rhi::ResourceUsage::ConstantBuffer) | static_cast<u32>(rhi::BufferUsageFlags::TransferDst);
        frame_res.culling_constants_buffer = device_->CreateBuffer(constantsDesc);

        for (auto buffer : {frame_res.instance_visibility_buffer, frame_res.cluster_visibility_buffer,
                            frame_res.visible_counter_buffer, frame_res.cluster_visibility_counter_buffer,
                            frame_res.visible_cluster_list_buffer, frame_res.indirect_args_buffer,
                            frame_res.culling_constants_buffer}) {
            if (buffer == rhi::handles::INVALID_RESOURCE) return false;
        }
    }

    // Binding 8 must match texture_2d<f32> even without history. Stage 5
    // only runs against a valid HZBSystem texture, never this placeholder.
    rhi::TextureDesc hizDesc{};
    hizDesc.size = {1, 1, 1};
    hizDesc.mipLevels = 1;
    hizDesc.arraySize = 1;
    hizDesc.format = rhi::DataFormat::R32_Float;
    hizDesc.type = rhi::TextureType::Texture2D;
    hizDesc.usage = rhi::TextureUsage::ShaderResource;
    hizDesc.memoryUsage = rhi::GPUMemoryUsage::Static;
    hiz_buffer_ = device_->CreateTexture(hizDesc);
    if (hiz_buffer_ == rhi::handles::INVALID_RESOURCE) return false;

    // Debug readback buffer (GPU-to-CPU for debugging)
    // Triple-buffered culling debug buffers for recording detailed culling information
    for (u32 i = 0; i < 3; ++i) {
        rhi::BufferDesc cullingDebugDesc{};
        cullingDebugDesc.size = sizeof(prism::graphics::nanite::CullingDebugData) * MAX_DEBUG_ENTRIES;
        cullingDebugDesc.type = rhi::BufferType::Structured;
        cullingDebugDesc.memoryUsage = rhi::GPUMemoryUsage::Readback;
        cullingDebugDesc.bindFlags = static_cast<u32>(rhi::BufferUsageFlags::TransferDst) | static_cast<u32>(rhi::ResourceUsage::UnorderedAccess);
        culling_debug_buffers_[i] = device_->CreateBuffer(cullingDebugDesc);
        if (culling_debug_buffers_[i] == rhi::handles::INVALID_RESOURCE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] Failed to create debug buffer " << i << std::endl;
            return false;
        }
    }

    // T4.6.5 part 35.4: triple-buffered host-visible staging for indirect_args.
    // Size matches indirectDesc (5 u32 + padding = 20 bytes; round to 32).
    if(vk_cull_diagnostics_enabled_) {
        for (u32 i = 0; i < 3; ++i) {
            rhi::BufferDesc readbackDesc{};
            readbackDesc.size = 32;
            readbackDesc.type = rhi::BufferType::Raw;
            readbackDesc.memoryUsage = rhi::GPUMemoryUsage::Readback;
            readbackDesc.bindFlags = static_cast<u32>(rhi::BufferUsageFlags::TransferDst);
            indirect_readback_staging_[i] = device_->CreateBuffer(readbackDesc);
        }
    }

//    std::cout << "GPU Culling buffers created successfully with triple buffering" << std::endl;

    // Note: Descriptor sets will be created later when we have scene snapshot
    return true;
}

void GPUCullingPipeline::Shutdown() {
    if (!device_) return;

    if (streaming_feedback_pipeline_ != rhi::handles::INVALID_PIPELINE) {
        device_->DestroyPipeline(streaming_feedback_pipeline_);
        streaming_feedback_pipeline_ = rhi::handles::INVALID_PIPELINE;
    }
    if (update_access_time_pipeline_ != rhi::handles::INVALID_PIPELINE) {
        device_->DestroyPipeline(update_access_time_pipeline_);
        update_access_time_pipeline_ = rhi::handles::INVALID_PIPELINE;
    }
    if (check_residency_pipeline_ != rhi::handles::INVALID_PIPELINE) {
        device_->DestroyPipeline(check_residency_pipeline_);
        check_residency_pipeline_ = rhi::handles::INVALID_PIPELINE;
    }
    
    if (streaming_pipeline_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
        device_->DestroyPipelineLayout(streaming_pipeline_layout_);
        streaming_pipeline_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
    }
    if (streaming_descriptor_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        device_->DestroyDescriptorSetLayout(streaming_descriptor_layout_);
        streaming_descriptor_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    }
    // T4.6.5 part 30.6 (X6 fix): triple-buffered streaming descriptor sets.
    for (u32 i = 0; i < 3; ++i) {
        if (streaming_descriptor_sets_[i] != rhi::handles::INVALID_DESCRIPTOR_SET) {
            device_->DestroyDescriptorSet(streaming_descriptor_sets_[i]);
            streaming_descriptor_sets_[i] = rhi::handles::INVALID_DESCRIPTOR_SET;
        }
    }
    
    prepared_ = {};
    material_batches_ = {};
    for (auto& slot : batches_) {
        for (const auto& batch : slot) {
            if (batch.set != rhi::handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(batch.set);
            for (auto buffer : {batch.instances, batch.map, batch.constants,
                                batch.draw.visible_cluster_list_buffer, batch.draw.indirect_args_buffer}) {
                if (buffer != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(buffer);
            }
        }
        slot.clear();
    }

    // Destroy triple-buffered frame resources
    for (auto& frame_res : frame_resources_) {
        if (frame_res.instance_visibility_buffer != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(frame_res.instance_visibility_buffer);
            frame_res.instance_visibility_buffer = rhi::handles::INVALID_RESOURCE;
        }
        if (frame_res.cluster_visibility_buffer != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(frame_res.cluster_visibility_buffer);
            frame_res.cluster_visibility_buffer = rhi::handles::INVALID_RESOURCE;
        }
        if (frame_res.visible_counter_buffer != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(frame_res.visible_counter_buffer);
            frame_res.visible_counter_buffer = rhi::handles::INVALID_RESOURCE;
        }
        if (frame_res.cluster_visibility_counter_buffer != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(frame_res.cluster_visibility_counter_buffer);
            frame_res.cluster_visibility_counter_buffer = rhi::handles::INVALID_RESOURCE;
        }
        if (frame_res.visible_cluster_list_buffer != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(frame_res.visible_cluster_list_buffer);
            frame_res.visible_cluster_list_buffer = rhi::handles::INVALID_RESOURCE;
        }
        if (frame_res.indirect_args_buffer != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(frame_res.indirect_args_buffer);
            frame_res.indirect_args_buffer = rhi::handles::INVALID_RESOURCE;
        }
        if (frame_res.culling_constants_buffer != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(frame_res.culling_constants_buffer);
            frame_res.culling_constants_buffer = rhi::handles::INVALID_RESOURCE;
        }
    }

    if (hiz_buffer_ != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyTexture(hiz_buffer_);
        hiz_buffer_ = rhi::handles::INVALID_RESOURCE;
    }

    // Destroy triple-buffered debug buffers
    for (auto& debug_buffer : culling_debug_buffers_) {
        if (debug_buffer != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(debug_buffer);
            debug_buffer = rhi::handles::INVALID_RESOURCE;
        }
    }

    // T4.6.5 part 35.4: destroy indirect_args readback staging.
    for (auto& staging : indirect_readback_staging_) {
        if (staging != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(staging);
            staging = rhi::handles::INVALID_RESOURCE;
        }
    }
    indirect_readbacks_ = {};
    indirect_sample_count_ = 0;

    // T4.6.5 part 30.2: tear down everything Execute() creates lazily. Without
    // this, culling_descriptor_sets_ + placeholder_meshlet_buffer_ +
    // streaming_constant_buffers_ leak across sub-tests; the next sub-test's
    // Execute sees them as already-valid (stale handles from the dead device)
    // and binds them, triggering the null descriptor set cascade.
    for (u32 i = 0; i < 3; ++i) {
        if (culling_descriptor_sets_[i] != rhi::handles::INVALID_DESCRIPTOR_SET) {
            device_->DestroyDescriptorSet(culling_descriptor_sets_[i]);
            culling_descriptor_sets_[i] = rhi::handles::INVALID_DESCRIPTOR_SET;
        }
        if (streaming_constant_buffers_[i] != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(streaming_constant_buffers_[i]);
            streaming_constant_buffers_[i] = rhi::handles::INVALID_RESOURCE;
        }
    }
    if (placeholder_meshlet_buffer_ != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(placeholder_meshlet_buffer_);
        placeholder_meshlet_buffer_ = rhi::handles::INVALID_RESOURCE;
    }
    if (dag_) {
        dag_->Release(*device_);
        dag_.reset();
    }
    static_selection_.reset();
    if (static_occlusion_) {
        static_occlusion_->depth.Shutdown();
        device_->DestroyPipeline(static_occlusion_->pipeline);
        device_->DestroyShader(static_occlusion_->shader);
        static_occlusion_.reset();
    }
    DestroyCullingStages();
    if (culling_descriptor_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        device_->DestroyDescriptorSetLayout(culling_descriptor_layout_);
        culling_descriptor_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    }
    if (culling_pipeline_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
        device_->DestroyPipelineLayout(culling_pipeline_layout_);
        culling_pipeline_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
    }
    results_ = {};
    allocated_clusters_ = allocated_instances_ = 0;
    execute_call_count_ = 0;
    basic_descriptor_sets_created_ = false;
    bound_geometry_ = {};
    bound_hzb_.fill(rhi::handles::INVALID_RESOURCE);
    matrix_print_count_ = 0;
    warned_streaming_constants_invalid_ = false;

    device_ = nullptr;
    initialized_ = false;
}

bool GPUCullingPipeline::NeedsBatches(const RenderSceneSnapshot& snapshot) const {
    return snapshot.GetClusterRefCount() > std::min(allocated_clusters_, config_.max_clusters_per_dispatch) ||
           snapshot.GetInstanceCount() > std::min(allocated_instances_, config_.max_instances_per_dispatch);
}

bool GPUCullingPipeline::CanBatch(const RenderSceneSnapshot& snapshot) const {
    if (!initialized_ || !config_.enable_gpu_culling || !stable_compaction_ ||
        !config_.max_clusters_per_dispatch || !config_.max_instances_per_dispatch ||
        snapshot.NeedsFullRebuild() || snapshot.HasPendingGeometry()) return false;
    const auto platform = device_->GetPlatform();
    // The global tables remain single bindings. Respect the existing shader
    // ABI limits even though the visibility ID alone has 24 cluster bits.
    return (platform == rhi::RHIPlatform::Metal || platform == rhi::RHIPlatform::Vulkan) &&
           snapshot.GetClusterRefCount() <= kMaxClusters && snapshot.GetInstanceCount() <= kMaxInstances &&
           gpuDrawPipeline_ && gpuDrawPipeline_->GetCullingMeshletCount(snapshot);
}

bool GPUCullingPipeline::PreferMixedStatic(const RenderSceneSnapshot& snapshot) const {
    // A small mixed scene fits one dispatch. Opt into the batched path only
    // for the Vulkan Player with a complete draw map and ordered decoder.
    const auto* opt = std::getenv("PRIMAL_NANITE_MIXED_STATIC");
    return opt && std::strcmp(opt, "1") == 0 && !force_pass_all_debug_ &&
        !config_.enable_debug_output && !config_.debug_visualization &&
        !NeedsBatches(snapshot) && snapshot.GetDepthIdentity()[0] && gpuDrawPipeline_ &&
        gpuDrawPipeline_->IsBatchingEnabled() && !gpuDrawPipeline_->NeedsMaterialBatches() &&
        gpuDrawPipeline_->SupportsOrdered63() && gpuDrawPipeline_->CanCullBatchSides(snapshot) &&
        CanBatch(snapshot);
}

bool GPUCullingPipeline::FitsDispatch(const RenderSceneSnapshot& snapshot) const {
    if (!snapshot.GetInstanceCount() || !snapshot.GetClusterRefCount()) return true;
    // A non-empty GPU draw always requires an initialized indirect command.
    if (!initialized_ || !config_.enable_gpu_culling) return false;
    if (!NeedsBatches(snapshot)) return true;
    const u32 clusters = std::min(allocated_clusters_, config_.max_clusters_per_dispatch);
    const u32 instances = std::min(allocated_instances_, config_.max_instances_per_dispatch);
    PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] refusing out-of-range dispatch clusters="
        << snapshot.GetClusterRefCount() << "/" << clusters
        << " instances=" << snapshot.GetInstanceCount() << "/" << instances;
    return false;
}

void GPUCullingPipeline::CommitIndirectReadback(u32 slot, bool submitted) {
    if (device_) indirect_readbacks_.Commit(device_->FrameSlotCompletions(), slot, submitted);
}

void GPUCullingPipeline::CompleteIndirectReadbackAfterWait(u32 slot) {
    if (const auto count = indirect_readbacks_.TakeAfterWait(slot))
        ReadIndirectCount(slot, *count, true);
}

void GPUCullingPipeline::ReadIndirectCount(u32 slot, u32 sourceClusters, bool waited) {
    const auto staging = indirect_readback_staging_[slot];
    const auto* mapped = static_cast<const u32*>(device_->MapBuffer(staging));
    if (!mapped) return;
    if (indirect_sample_count_++ % 30 == 0) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[CullDiag] gpu_post_cull visible=" << mapped[1]
            << "/" << sourceClusters << " vertex_count=" << mapped[0]
            << " slot=" << slot << " waited=" << waited
            << " serial=" << device_->FrameSlotCompletions().Serial(slot);
    }
    device_->UnmapBuffer(staging);
}

bool GPUCullingPipeline::UploadSnapshot(rhi::RHICommandBuffer* cmdBuffer, const RenderSceneSnapshot& snapshot) {
    // Publish host-written snapshot staging data. Snapshot destinations are
    // reused across frames, after prior copies and culling shader reads.
    cmdBuffer->MemoryBarrier(
        rhi::PipelineStage::Host | rhi::PipelineStage::Transfer | rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::ComputeShader | rhi::PipelineStage::Transfer,
        rhi::AccessFlag::HostWrite | rhi::AccessFlag::TransferWrite | rhi::AccessFlag::ShaderRead,
        rhi::AccessFlag::ShaderRead | rhi::AccessFlag::TransferRead | rhi::AccessFlag::TransferWrite
    );

    // Properly upload snapshot data from staging buffers to GPU buffers
    // This fixes the fundamental issue where data was stuck in staging buffers
    // Note: We need const_cast because UploadToGPUBuffers is not const (it performs GPU operations)
    if (!const_cast<RenderSceneSnapshot&>(snapshot).UploadToGPUBuffers(cmdBuffer)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Failed to upload snapshot data to GPU" << std::endl;
        return false;
    }

    // A D3D12 UAV barrier alone cannot publish COPY_DEST buffers as SRVs.
    cmdBuffer->RequireBufferState(snapshot.GetInstanceBuffer(), rhi::ResourceState::ShaderResource);
    cmdBuffer->RequireBufferState(snapshot.GetClusterRefBuffer(), rhi::ResourceState::ShaderResource);
    cmdBuffer->MemoryBarrier(
        rhi::PipelineStage::Transfer,
        rhi::PipelineStage::ComputeShader,
        rhi::AccessFlag::TransferWrite,
        rhi::AccessFlag::ShaderRead
    );
    return true;
}

bool GPUCullingPipeline::ReserveBatch(BatchResources& batch, u32 instances, u32 clusters, bool first) {
    if (batch.set == rhi::handles::INVALID_DESCRIPTOR_SET) {
        batch.set = device_->CreateDescriptorSet({culling_descriptor_layout_});
        if (batch.set == rhi::handles::INVALID_DESCRIPTOR_SET) return false;
    }

    const auto allocate = [&](rhi::ResourceHandle& buffer, u64 size, rhi::ResourceUsage usage,
                              rhi::BufferType type = rhi::BufferType::Structured) {
        rhi::BufferDesc desc{};
        desc.size = size;
        desc.type = type;
        desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        desc.bindFlags = static_cast<u32>(usage) | static_cast<u32>(rhi::BufferUsageFlags::TransferDst);
        const auto next = device_->CreateBuffer(desc);
        if (next == rhi::handles::INVALID_RESOURCE) return false;
        if (buffer != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(buffer);
        buffer = next;
        return true;
    };
    using Usage = rhi::ResourceUsage;
    if (instances > batch.instanceCapacity) {
        if (!allocate(batch.instances, sizeof(InstanceData) * instances, Usage::ShaderResource)) return false;
        batch.instanceCapacity = instances;
    }
    if (clusters > batch.clusterCapacity) {
        if (!allocate(batch.map, sizeof(ClusterMapEntry) * clusters, Usage::ShaderResource)) return false;
        batch.clusterCapacity = clusters;
    }
    if (!first) {
        const auto listCount = std::max(clusters, batch.orderedCapacity);
        if (listCount > batch.listCapacity) {
            if (!allocate(batch.draw.visible_cluster_list_buffer, sizeof(u32) * listCount, Usage::UnorderedAccess))
                return false;
            batch.listCapacity = listCount;
        }
        if (batch.constants == rhi::handles::INVALID_RESOURCE &&
            !allocate(batch.constants, sizeof(CullingConstants), Usage::ConstantBuffer, rhi::BufferType::Constant))
            return false;
        if (batch.draw.indirect_args_buffer == rhi::handles::INVALID_RESOURCE &&
            !allocate(batch.draw.indirect_args_buffer, 5 * sizeof(u32), Usage::UnorderedAccess | Usage::IndirectArg))
            return false;
    }
    return true;
}

bool GPUCullingPipeline::HasStaticOccluders() const {
    return static_occlusion_ && static_occlusion_->prepared && prepared_.count;
}

bool GPUCullingPipeline::RasterStaticOccluders(rhi::RHICommandBuffer* cmd, const RenderSceneSnapshot& snapshot,
                                              const math::m4x4& view, const math::m4x4& projection, u32 slot,
                                              math::v2 jitter, bool reuseDepthResources) {
    if (!HasStaticOccluders() || prepared_.slot != slot || prepared_.identity != snapshot.GetDepthIdentity() ||
        !gpuDrawPipeline_->CanCullBatchSides(snapshot)) return true;
    if (prepared_.mixed) {
        if (prepared_.materialRevision != gpuDrawPipeline_->MaterialRevision() ||
            prepared_.surfaceRevision != gpuDrawPipeline_->GetWorldSurfaceRevision() ||
            !PreferMixedStatic(snapshot)) return true;
    } else if (!gpuDrawPipeline_->HasOpaqueWorldCoverage()) return true;
    auto& state = *static_occlusion_;
    auto& selection = *static_selection_;
    const auto& size = gpuDrawPipeline_->GetVisibilityConfig();
    const auto constants = MakeCullingConstants(snapshot, view, projection, projection * view,
                                                 extract_camera_position(view), slot, jitter);
    if (!selection.Project(snapshot.ActiveInstances(), view, projection, constants.view_forward_sign,
                           constants.far_plane, jitter)) return true;

    if (!state.depth.Prepare(device_, size.width, size.height, slot, view, projection, jitter, selection.segments, reuseDepthResources))
        return true; // optional resources unavailable, leave all primary geometry alone
    if (!state.depth.Raster(cmd, slot)) return true; // no commands recorded, no depth to publish
    state.view = view;
    state.projection = projection;
    state.jitter = jitter;
    state.recording = cmd;
    return true;
}

bool GPUCullingPipeline::ReduceStaticOccluders(rhi::RHICommandBuffer* cmd, u32 slot) {
    if (!HasStaticOccluders() || prepared_.slot != slot || static_occlusion_->recording != cmd) return true;
    auto& state = *static_occlusion_;
    state.published = state.depth.Reduce(cmd, slot) &&
                      state.depth.Texture(slot) != rhi::handles::INVALID_RESOURCE && state.depth.MipCount() > 0;
    return true;
}

GPUCullingPipeline::BatchPreparation GPUCullingPipeline::PrepareBatches(
        const RenderSceneSnapshot& snapshot, u32 slot, std::span<const WorldLightRecord> lights,
        const math::m4x4* viewProjection) {
    prepared_ = {};
    if (dag_) dag_->prepared = false;
    if (static_occlusion_) {
        static_occlusion_->prepared = static_occlusion_->published = false;
        static_occlusion_->recording = nullptr;
    }
    if (slot >= batches_.size() || !gpuDrawPipeline_ || !gpuDrawPipeline_->CanRecordSlot(slot))
        return BatchPreparation::Invalid;
    const auto meshlets = gpuDrawPipeline_->GetClusterMeshletIndices();
    if (meshlets.size() != snapshot.GetClusterRefCount()) return BatchPreparation::Invalid;
    // A texture-only split fits one geometry dispatch. Its input slices are
    // immutable until an instance, meshlet map or material binding changes.
    // Visibility, indirect counts and camera constants are rebuilt every frame.
    auto& cache = material_batches_[slot];
    const bool splitByPage = gpuDrawPipeline_->NeedsMaterialBatches();
    const bool materialOnly = splitByPage && !NeedsBatches(snapshot);
    if (materialOnly && cache.prepared.count && cache.prepared.identity == snapshot.GetDepthIdentity() &&
        cache.meshletRevision == gpuDrawPipeline_->GetMeshletRevision() &&
        cache.materialRevision == gpuDrawPipeline_->MaterialRevision() &&
        config_.enable_gpu_culling && !snapshot.NeedsFullRebuild() && !snapshot.HasPendingGeometry()) {
        prepared_ = cache.prepared;
        return BatchPreparation::Ready;
    }
    cache = {};
    if (!CanBatch(snapshot)) return BatchPreparation::Invalid;
    const auto& source = snapshot.GetInstanceData();
    const std::span<const InstanceData> instances{source.data(), source.size()};

    const bool mixed = PreferMixedStatic(snapshot);
    const bool opaque = !mixed && (dag_ || static_occlusion_) && !force_pass_all_debug_ && !config_.enable_debug_output && !config_.debug_visualization &&
        !splitByPage && gpuDrawPipeline_->SupportsOrdered63() && gpuDrawPipeline_->HasOpaqueWorldCoverage() &&
        gpuDrawPipeline_->CanCullBatchSides(snapshot);
    const auto& dag = gpuDrawPipeline_->MainDag();
    const bool useDag = dag_ && opaque && dag.tasks && !snapshot.HasPendingGeometry() && snapshot.GetDepthIdentity()[0];
    if (useDag) {
        dag_->layout.UpdateFromSnapshot(snapshot, [lights](u32 entity) {
            return std::any_of(lights.begin(), lights.end(), [entity](const auto& light) {
                return light.identity[0] == entity;
            });
        });
    }
    const bool wantDepth = (opaque || mixed) && static_occlusion_ && config_.enable_occlusion_culling;
    if (mixed || wantDepth) {
        if (!static_selection_) static_selection_ = std::make_unique<StaticOccluderSelection>();
        if (mixed) {
            static_selection_->UpdateOwners(snapshot, lights, [this](u32 material) {
                return gpuDrawPipeline_->HasOpaqueMaterialCoverage(material);
            });
        } else static_selection_->UpdateOwners(snapshot, lights);
    }
    const auto& size = gpuDrawPipeline_->GetVisibilityConfig();
    const bool staticCandidates = wantDepth && (!static_occlusion_->adaptive ||
        (viewProjection && static_selection_->WorthBuilding(snapshot.ActiveInstances(), *viewProjection, size.width, size.height))) &&
        static_selection_->UpdateSeeds(snapshot, gpuDrawPipeline_->GetMeshletRevision(), meshlets,
                                       gpuDrawPipeline_->GetVoxelizationMeshlets(snapshot));
    if (wantDepth && static_occlusion_->adaptive) {
        if (const char* stats = std::getenv("PRIMAL_NANITE_RASTER_STATS"); stats && *stats == '1')
            PRIMAL_LOG_STREAM(Info, "Render") << "[StaticHZBPolicy] auto selected=" << staticCandidates;
    }
    const char* skin = mixed ? std::getenv("PRIMAL_NANITE_SKINNED_63") : nullptr;
    const bool skinned63 = skin && std::strcmp(skin, "1") == 0;
    const auto batchKind = [&](u32 owner) {
        return mixed ? ClassifyMixedBatch(snapshot, *static_selection_, lights, owner, skinned63)
                     : MixedBatchKind::Standard;
    };
    auto& retained = batches_[slot];
    u32 index = 0;
    auto failure = BatchPreparation::Invalid;
    const auto prepare = [&](const ClusterBatch& batch) {
        if (index == retained.size()) retained.emplace_back();
        auto& storage = retained[index];
        const auto count = static_cast<u32>(batch.segments.size());
        const auto owner = batch.segments.front().source_instance;
        storage.kind = batchKind(owner);
        // A small static run may have more segments than source clusters.
        // Reserve at most seven indices per cluster, bounded by the first
        // draw's physical slot. The stable scan can always fall back to 384.
        constexpr u32 maxSegments = (shadow_segments::kTriangleLimit + shadow_segments::kTriangles - 1) /
                                    shadow_segments::kTriangles;
        storage.orderedCapacity = storage.kind == MixedBatchKind::StaticOpaque
            ? std::min(allocated_clusters_, maxSegments * batch.cluster_count) : 0;
        if (!ReserveBatch(storage, count, batch.cluster_count, index == 0)) return false;

        const auto mapFailed = [&](const char* buffer) {
            PRIMAL_LOG_STREAM(Warn, "Render") << "[BatchMap] deferred before recording slot=" << slot
                << " batch=" << index << " base=" << batch.global_base << " count=" << batch.cluster_count
                << " buffer=" << buffer;
            failure = BatchPreparation::MapFailed;
            return false;
        };
        auto* localInstances = static_cast<InstanceData*>(device_->MapBuffer(storage.instances));
        if (!localInstances) return mapFailed("instances");
        auto* localMap = static_cast<ClusterMapEntry*>(device_->MapBuffer(storage.map));
        if (!localMap) {
            device_->UnmapBuffer(storage.instances);
            return mapFailed("clusters");
        }
        const bool packed = batch.Pack(instances, meshlets,
            {localInstances, count}, {localMap, batch.cluster_count});
        // Only the local culling copy carries this flag. The global draw
        // map, emitter identity and CPU snapshot remain unchanged.
        if (packed && (staticCandidates || useDag)) {
            for (u32 i = 0; i < count; ++i) {
                const auto owner = batch.segments[i].source_instance;
                const bool covered = useDag && owner < dag.eligible.size() && dag.eligible[owner] &&
                    owner < dag_->layout.moving.size() && !dag_->layout.moving[owner];
                localInstances[i].padding = covered ? 2u :
                    u32(staticCandidates && static_selection_->Eligible(owner));
            }
        }
        device_->UnmapBuffer(storage.map);
        device_->UnmapBuffer(storage.instances);
        if (!packed) return false;
        storage.instanceCount = count;
        storage.clusterCount = batch.cluster_count;
        storage.globalBase = static_cast<u32>(batch.global_base);
        storage.draw.materialPages = splitByPage ? gpuDrawPipeline_->MaterialPages(instances[owner].material_id) : 0;
        ++index;
        return true;
    };
    if (!ForEachClusterBatch(instances, meshlets.size(),
                             std::min(allocated_instances_, config_.max_instances_per_dispatch),
                             std::min(allocated_clusters_, config_.max_clusters_per_dispatch), prepare,
                             [&](u32 id, u32 owner) {
                                 return mixed ? u32(batchKind(owner)) :
                                        splitByPage ? gpuDrawPipeline_->MaterialPages(id) : 0u;
                             })) return failure;
    // Retained capacity can exceed this frame's demand after a scene change.
    prepared_ = {snapshot.GetDepthIdentity(), slot, index, mixed, gpuDrawPipeline_->MaterialRevision(),
                 gpuDrawPipeline_->GetWorldSurfaceRevision()};
    if (static_occlusion_) static_occlusion_->prepared = staticCandidates;
    if (dag_) dag_->prepared = useDag;
    if (materialOnly)
        cache = {prepared_, gpuDrawPipeline_->GetMeshletRevision(), gpuDrawPipeline_->MaterialRevision()};
    return BatchPreparation::Ready;
}

bool GPUCullingPipeline::ExecuteBatched(rhi::RHICommandBuffer* cmd, const RenderSceneSnapshot& snapshot,
                                         const math::m4x4& view, const math::m4x4& projection, u32 slot,
                                         math::v2 jitter, bool allowOrderedSegments) {
    results_ = {};
    const auto prepared = prepared_;
    prepared_ = {};
    if (!initialized_ || slot >= batches_.size() || snapshot.NeedsFullRebuild()) return false;
    if (!snapshot.GetClusterRefCount()) return !snapshot.HasPendingGeometry();
    if (!prepared.count || prepared.slot != slot || prepared.identity != snapshot.GetDepthIdentity()) return false;
    if (!cmd || cmd->GetType() != rhi::CommandQueueType::Graphics ||
        cmd->GetState() != rhi::CommandBufferState::Recording ||
        snapshot.GetInstanceBuffer() == rhi::handles::INVALID_RESOURCE ||
        snapshot.GetClusterRefBuffer() == rhi::handles::INVALID_RESOURCE) return false;

    if (const char* force = std::getenv("PRIMAL_CULL_FORCEPASS"); force && *force == '1')
        force_pass_all_debug_ = true;
    auto constants = MakeCullingConstants(snapshot, view, projection, projection * view, extract_camera_position(view), slot, jitter);
    const bool useStatic = static_occlusion_ && static_occlusion_->published && static_occlusion_->recording == cmd &&
        allowOrderedSegments && !force_pass_all_debug_ && config_.enable_occlusion_culling &&
        !std::memcmp(&view, &static_occlusion_->view, sizeof(view)) &&
        !std::memcmp(&projection, &static_occlusion_->projection, sizeof(projection)) &&
        jitter.x == static_occlusion_->jitter.x && jitter.y == static_occlusion_->jitter.y;
    if (static_occlusion_) static_occlusion_->published = false;
    auto staticDepth = rhi::handles::INVALID_RESOURCE;
    if (useStatic) {
        const auto& size = gpuDrawPipeline_->GetVisibilityConfig();
        staticDepth = static_occlusion_->depth.Texture(slot);
        constants.static_hzb_levels = static_occlusion_->depth.MipCount();
        constants.static_hzb_size[0] = size.width;
        constants.static_hzb_size[1] = size.height;
        constants.static_hzb_jitter[0] = jitter.x;
        constants.static_hzb_jitter[1] = jitter.y;
        constants.enable_occlusion_culling = 0;
        if (const char* stats = std::getenv("PRIMAL_NANITE_RASTER_STATS"); stats && *stats == '1') {
            const auto& selection = *static_selection_;
            PRIMAL_LOG_STREAM(Info, "Render") << "[StaticHZB] slot=" << slot << " seeds=" << selection.clusterCount
                << " segments=" << selection.segments.size() << " fixed=" << selection.layout.fixed.size()
                << " levels=" << constants.static_hzb_levels << " size=" << size.width << "x" << size.height;
        }
    }
    if (constants.enable_occlusion_culling && (!hzb_system_->IsReady() ||
        hzb_system_->GetHZBTexture() == rhi::handles::INVALID_RESOURCE ||
        hzb_system_->GetHZBTexture() == hiz_buffer_)) return false;
    constants.enable_debug_output = 0;
    // CanBatch requires a complete dense map and stable compaction. The
    // segmented decoder also accepts the original plain IDs on GPU fallback.
    static_assert(kMaxClusters <= (1u << 24));
    const bool ordered = allowOrderedSegments && !force_pass_all_debug_ &&
        !config_.enable_debug_output && !config_.debug_visualization && gpuDrawPipeline_->SupportsOrdered63();
    constants.packed_batch = ordered ? 2u : 1u;
    const auto& dag = gpuDrawPipeline_->MainDag();
    const bool useDag = ordered && dag_ && dag_->prepared && dag.tasks &&
        gpuDrawPipeline_->CanCullBatchSides(snapshot) && gpuDrawPipeline_->HasOpaqueWorldCoverage();
    if (useDag) {
        const auto& size = gpuDrawPipeline_->GetVisibilityConfig();
        constants.total_meshlet_count = dag.meshlets;
        constants.static_hzb_size[0] = size.width;
        constants.static_hzb_size[1] = size.height;
        // Legacy history tests refer to the flat list and cannot filter a DAG cut.
        constants.enable_occlusion_culling = 0;
        if (const char* stats = std::getenv("PRIMAL_NANITE_RASTER_STATS"); stats && *stats == '1')
            PRIMAL_LOG_STREAM(Info, "Render") << "[DagWalk] slot=" << slot << " tasks=" << dag.tasks
                << " batches=" << prepared.count << " max=" << constants.static_hzb_levels;
    }
    if (!force_pass_all_debug_ && gpuDrawPipeline_->CanCullBatchSides(snapshot)) {
        // Cover both the unjittered view and the actual raster shift, with
        // a small NDC margin for projection roundoff at the viewport edge.
        constants.clip_guard_x = 1.001f + std::abs(jitter.x);
        constants.clip_guard_y = 1.001f + std::abs(jitter.y);
    }
    if (!UploadSnapshot(cmd, snapshot)) return false;
    CullingResults pending;
    const auto baseConstants = constants;
    const auto* stats = prepared.mixed ? std::getenv("PRIMAL_NANITE_RASTER_STATS") : nullptr;
    if (prepared.mixed) {
        pending.coverage_material_revision = prepared.materialRevision;
        pending.coverage_surface_revision = prepared.surfaceRevision;
    }
    for (u32 index = 0; index < prepared.count; ++index) {
        const auto& storage = batches_[slot][index];
        constants = baseConstants;
        const bool plain = storage.kind == MixedBatchKind::Plain;
        const bool skinned = storage.kind == MixedBatchKind::SkinnedOpaque;
        if (plain || skinned) {
            // Skinned rows use the same bounds and visibility as the dense
            // path. Only their ordered draw width changes. The unexpanded
            // list makes Stage 6 fall back to whole clusters on overflow.
            if (plain) constants.packed_batch = 1;
            constants.clip_guard_x = constants.clip_guard_y = 0;
            constants.static_hzb_levels = 0;
        } else if (ordered) {
            constants.packed_batch |= storage.orderedCapacity << 2;
        }
        const bool batchDepth = useStatic && !plain && !skinned;
        if (stats && *stats == '1') {
            PRIMAL_LOG_STREAM(Info, "Render") << "[MixedStatic] batch=" << index << " base=" << storage.globalBase
                << " owners=" << storage.instanceCount << " refs=" << storage.clusterCount
                << " plain=" << plain << " hzb=" << batchDepth
                << " orderedCapacity=" << storage.orderedCapacity << " skinned=" << skinned;
        }
        constants.instance_count = storage.instanceCount;
        constants.cluster_count = storage.clusterCount;
        constants.global_cluster_base = storage.globalBase;
        auto frame = frame_resources_[slot];
        if (index) {
            frame.culling_constants_buffer = storage.constants;
            frame.visible_cluster_list_buffer = storage.draw.visible_cluster_list_buffer;
            frame.indirect_args_buffer = storage.draw.indirect_args_buffer;
        }
        const auto cancel = [&](const char* reason) {
            PRIMAL_LOG_STREAM(Warn, "Render") << "[BatchRecord] cancelled slot=" << slot
                << " batch=" << index << " base=" << storage.globalBase << " count=" << storage.clusterCount
                << " reason=" << reason;
            return false;
        };
        if (!WriteBuffer(frame.culling_constants_buffer, &constants, sizeof(constants))) return cancel("constants");
        WriteCullingDescriptors(slot, frame, storage.set, storage.instances, useDag ? dag.hierarchy : snapshot.GetClusterRefBuffer(),
                                gpuDrawPipeline_->GetGlobalMeshletBuffer(), storage.map, staticDepth);
        // The next reset overwrites visibility rows and both counters, including
        // the count read by Stage 7. Inputs and constants are host-written.
        cmd->MemoryBarrier(rhi::PipelineStage::Host | rhi::PipelineStage::ComputeShader,
                           rhi::PipelineStage::ComputeShader,
                           rhi::AccessFlag::HostWrite | rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite,
                           rhi::AccessFlag::UniformRead | rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite);
        const Dispatch dispatch{storage.set, constants.instance_count, constants.cluster_count};
        if (!Stage0_ResetBuffers(cmd, dispatch) || !Stage1_FrustumCulling(cmd, dispatch) ||
            !Stage4_ClusterExpansion(cmd, dispatch.set, dispatch.clusters, batchDepth, useDag) ||
            (constants.enable_occlusion_culling && !Stage5_OcclusionCulling(cmd, dispatch)) ||
            !Stage6_Compaction(cmd, dispatch, useDag) || !Stage7_BuildIndirectCommands(cmd, dispatch)) return cancel("dispatch");
        if (lumencompare::enabled && lumencompare::Selected("Culling.Order")) {
            const auto suffix = "-" + std::to_string(index);
            lumencompare::BufferSlice(device_, cmd, "Culling.Order", "draw" + suffix,
                                      frame.indirect_args_buffer, 0, 4 * sizeof(u32));
            lumencompare::BufferSlice(device_, cmd, "Culling.Order", "ids" + suffix,
                                      frame.visible_cluster_list_buffer, 0,
                                      u64(std::max(storage.clusterCount, storage.orderedCapacity)) * sizeof(u32));
        }
        // Keep the original compact lists, order and draw widths. The mixed
        // owner classification already checked per-material alpha and masks.
        const bool covered = prepared.mixed && (storage.kind == MixedBatchKind::StaticOpaque || skinned);
        if (index) {
            pending.additional_draws.push_back(storage.draw);
            pending.additional_draws.back().opaqueCoverage = covered;
        } else {
            pending.first_material_pages = storage.draw.materialPages;
            pending.first_opaque_coverage = covered;
        }
    }
    cmd->MemoryBarrier(rhi::PipelineStage::ComputeShader,
                       rhi::PipelineStage::DrawIndirect | rhi::PipelineStage::VertexShader,
                       rhi::AccessFlag::ShaderWrite,
                       rhi::AccessFlag::IndirectCommandRead | rhi::AccessFlag::ShaderRead);
    // Like Execute, the counts are upper bounds. The per-draw indirect args
    // contain actual counts. Never publish the final batch's scratch as a full frame.
    pending.visible_cluster_count = snapshot.GetClusterRefCount();
    pending.ordered_segments = ordered;
    pending.batch_map = gpuDrawPipeline_->GetClusterMapBuffer();
    pending.batch_instances = gpuDrawPipeline_->GetGlobalInstanceDataBuffer();
    pending.visible_instance_count = snapshot.GetInstanceCount();
    pending.visible_cluster_list_buffer = frame_resources_[slot].visible_cluster_list_buffer;
    pending.indirect_args_buffer = frame_resources_[slot].indirect_args_buffer;
    current_frame_resource_ = slot;
    results_ = std::move(pending);
    return true;
}

bool GPUCullingPipeline::Execute(rhi::RHICommandBuffer* cmdBuffer,
                 const RenderSceneSnapshot& snapshot,
                 const math::m4x4& viewMatrix,
                 const math::m4x4& projectionMatrix,
                 NaniteStreamingManager* streamingManager,
                 u32 bufferIndex, math::v2 jitter) {
    // Leave no previously published buffers on failure or an empty frame.
    results_ = {};
    ++execute_call_count_;
    if (!initialized_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Not initialized" << std::endl;
        return false;
    }

    // [PassDebugView 排查] PRIMAL_CULL_FORCEPASS=1 强制全部 cluster 通过剔除
    // （A/B：区分"剔除输出空"与"GBuffer 写入故障"）。
    if (const char* e = std::getenv("PRIMAL_CULL_FORCEPASS"); e && e[0] == '1') {
        force_pass_all_debug_ = true;
    }

    // CRITICAL FIX: Use the pre-calculated buffer index directly instead of recalculating
    // This ensures synchronization with BuildRenderGraph and other systems
    if (bufferIndex >= frame_resources_.size() || !FitsDispatch(snapshot)) return false;
    current_frame_resource_ = bufferIndex;

    const u32 instanceCount = snapshot.GetInstanceCount();
    const u32 clusterCount = snapshot.GetClusterRefCount();

    // [PassDebugView 排查] 输入计数变化时打一条（0 = 快照收录/cluster_refs 缺失）。
    {
        static u32 s_lastInst = 0xFFFFFFFF, s_lastClu = 0xFFFFFFFF;
        if (instanceCount != s_lastInst || clusterCount != s_lastClu) {
            s_lastInst = instanceCount;
            s_lastClu = clusterCount;
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[GPUCulling] inputs: instances=" << instanceCount
                << " clusterRefs=" << clusterCount << std::endl;
        }
    }

    if (!instanceCount || !clusterCount) return true;
    if (!cmdBuffer || cmdBuffer->GetState() != rhi::CommandBufferState::Recording ||
        snapshot.GetInstanceBuffer() == rhi::handles::INVALID_RESOURCE ||
        snapshot.GetClusterRefBuffer() == rhi::handles::INVALID_RESOURCE) return false;

    math::m4x4 viewProjection = projectionMatrix * viewMatrix;
    math::v3 cameraPos = extract_camera_position(viewMatrix);

    // [PassDebugView 排查] 前 3 次调用打印相机位置/VP 元素（矩阵传递验证）。
    if (execute_call_count_ <= 3) {
        PRIMAL_LOG_STREAM(Info, "Render")
            << "[GPUCulling] camPos=(" << cameraPos.x << "," << cameraPos.y << ","
            << cameraPos.z << ") VP00=" << math::elem(viewProjection, 0, 0)
            << " VP32=" << math::elem(viewProjection, 3, 2)
            << " far-ish VP23=" << math::elem(viewProjection, 2, 3) << std::endl;
    }

    // current_frame_resource_ is already set at the beginning of Execute()
    auto& current_frame_res = frame_resources_[current_frame_resource_];

    // T4.6.5 part 35.4 diagnostic: capture cull-time state every 30 frames to
    // narrow down "pillars/cloth missing in mid-frustum" symptom. Logs only on
    // Vulkan to avoid spam on Metal/Dawn where the issue isn't reported.
    if (vk_cull_diagnostics_enabled_ && device_->GetPlatform() == rhi::RHIPlatform::Vulkan) {
        static u32 diagCounter = 0;
        if ((diagCounter++ % 30) == 0) {
            const u32 totalMeshlets = gpuDrawPipeline_ ? gpuDrawPipeline_->GetCullingMeshletCount(snapshot) : 0u;
            const bool hzbReady = hzb_system_ ? hzb_system_->IsReady() : false;
            PRIMAL_LOG_STREAM(Info, "Render") << "[CullDiag] frame=" << execute_call_count_
                      << " inst=" << instanceCount << "/" << allocated_instances_
                      << " cluster=" << clusterCount << "/" << allocated_clusters_
                      << " occ=" << (config_.enable_occlusion_culling ? 1 : 0)
                      << " force_pass=" << (force_pass_all_debug_ ? 1 : 0)
                      << " totalMeshlet=" << totalMeshlets
                      << " hzbReady=" << (hzbReady ? 1 : 0)
                      << " hzbBound=" << (hzb_system_ && bound_hzb_[bufferIndex] == hzb_system_->GetHZBTexture() ? 1 : 0)
                      << std::endl;
        }
    }

    const auto& completions = device_->FrameSlotCompletions();
    const auto staging = indirect_readback_staging_[bufferIndex];
    const bool readback = vk_cull_diagnostics_enabled_ && device_->GetPlatform() == rhi::RHIPlatform::Vulkan &&
                          staging != rhi::handles::INVALID_RESOURCE;
    if (readback) {
        if (const auto count = indirect_readbacks_.Take(completions, bufferIndex))
            ReadIndirectCount(bufferIndex, *count, false);
    }

    if (!UploadSnapshot(cmdBuffer, snapshot)) return false;

    // An old pair may be retired by the draw pass later in this recording.
    // Even when the shader skips its reads the descriptor sources must stay
    // valid through submission. Select both handles from the same snapshot.
    // BuildMergedClusterMapKeyed also guarantees dense rows in instance order.
    // CanBatch requires the current complete map and stable Stage 6. Keep the
    // serial layout for raw row captures and the per-cluster debug ring.
    const char* dense = std::getenv("PRIMAL_CULL_DENSE_EXPANSION");
    const bool parallel = dense && std::strcmp(dense, "1") == 0 &&
        !force_pass_all_debug_ && !config_.enable_debug_output && !config_.debug_visualization &&
        !(lumencompare::enabled && (std::getenv("LUMEN_COMPARE_CULL_STAGES") ||
                                   lumencompare::Selected("Culling.Result"))) &&
        CanBatch(snapshot);
    const bool mapReady = parallel || (gpuDrawPipeline_ && gpuDrawPipeline_->GetCullingMeshletCount(snapshot));
    if (!mapReady && placeholder_meshlet_buffer_ == rhi::handles::INVALID_RESOURCE) {
        rhi::BufferDesc desc{};
        desc.size = 64;
        desc.type = rhi::BufferType::Structured;
        desc.memoryUsage = rhi::GPUMemoryUsage::Static;
        desc.bindFlags = static_cast<u32>(rhi::ResourceUsage::ShaderResource);
        placeholder_meshlet_buffer_ = device_->CreateBuffer(desc);
        if (placeholder_meshlet_buffer_ == rhi::handles::INVALID_RESOURCE) return false;
    }
    const auto meshlets = mapReady ? gpuDrawPipeline_->GetGlobalMeshletBuffer() : placeholder_meshlet_buffer_;
    const auto clusterMap = mapReady ? gpuDrawPipeline_->GetClusterMapBuffer() : placeholder_meshlet_buffer_;
    if (!basic_descriptor_sets_created_) {
        if (!CreateDescriptorSets(snapshot, meshlets, clusterMap)) return false;
        basic_descriptor_sets_created_ = true;
    } else if (device_->GetPlatform() == rhi::RHIPlatform::D3D12) {
        // A skipped culling pass can outlive the slot's descriptor snapshot.
        // Unchanged geometry does not imply that its counters and UAVs survived.
        WriteCullingDescriptors(bufferIndex, snapshot, meshlets, clusterMap);
    }
    if (!UpdateHZBBinding(bufferIndex)) return false;
    const std::array<rhi::ResourceHandle, 4> geometry{
        snapshot.GetInstanceBuffer(), snapshot.GetClusterRefBuffer(), meshlets, clusterMap};
    if (bound_geometry_[bufferIndex] != geometry) {
        constexpr u32 bindings[]{0, 3, 11, 12};
        rhi::DescriptorBufferInfo info[4]{};
        rhi::WriteDescriptorSet writes[4]{};
        for (u32 i = 0; i < geometry.size(); ++i) {
            info[i] = {geometry[i], 0, ~u64(0)};
            writes[i].dstSet = culling_descriptor_sets_[bufferIndex];
            writes[i].dstBinding = bindings[i];
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = rhi::DescriptorType::StorageBuffer;
            writes[i].bufferInfo = &info[i];
        }
        device_->UpdateDescriptorSets(4, writes);
        bound_geometry_[bufferIndex] = geometry;
    }

    // Update culling constants data
    auto constants = MakeCullingConstants(snapshot, viewMatrix, projectionMatrix, viewProjection, cameraPos, bufferIndex, jitter);
    if (parallel) {
        // No split or extra side-plane rejection. Base and clip guards stay zero.
        constants.packed_batch = 1;
        constants.enable_debug_output = 0;
        if (std::getenv("PRIMAL_PRESENT_DIAG"))
            PRIMAL_LOG_STREAM(Info, "Render") << "[GPUCulling] parallel_clusters=" << constants.cluster_count;
    }
    if (!WriteBuffer(current_frame_res.culling_constants_buffer, &constants, sizeof(constants))) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Failed to update culling constants" << std::endl;
        return false;
    }

    // D3D12's global UAV barrier orders the dispatches, but does not tell
    // the state tracker that the two draw inputs were first used as UAVs.
    // Record those uses before the reset. Otherwise COMMON promotion may
    // swallow the transitions at the compute -> graphics boundary.
    const bool trackDrawInputs = device_->GetPlatform() == rhi::RHIPlatform::D3D12;
    const bool captureStates = lumencompare::enabled && trackDrawInputs &&
        std::getenv("LUMEN_COMPARE_CULL_STAGES");
    if (captureStates) {
        // Stage snapshots copy live UAVs between dispatches. Track their first
        // use so CopyBuffer can restore UAV access before the next dispatch.
        for (auto buffer : {current_frame_res.instance_visibility_buffer, current_frame_res.cluster_visibility_buffer,
                            current_frame_res.cluster_visibility_counter_buffer, current_frame_res.visible_counter_buffer})
            cmdBuffer->RequireBufferState(buffer, rhi::ResourceState::UnorderedAccess);
    }
    if (trackDrawInputs) {
        if (current_frame_res.visible_cluster_list_buffer == rhi::handles::INVALID_RESOURCE ||
            current_frame_res.indirect_args_buffer == rhi::handles::INVALID_RESOURCE) return false;
        cmdBuffer->RequireBufferState(current_frame_res.visible_cluster_list_buffer, rhi::ResourceState::UnorderedAccess);
        cmdBuffer->RequireBufferState(current_frame_res.indirect_args_buffer, rhi::ResourceState::UnorderedAccess);
    }

    // === STAGE 0: Reset All Buffers (GPU-side cleanup) ===
    // CRITICAL FIX: Run EVERY frame to prevent stale data and counter sync issues
    // GPU-side reset avoids CPU-GPU synchronization conflicts
    // if (frameIndex == 0) {
    //     std::cout << "[GPUCulling] Stage0: GPU Buffer Reset (EVERY FRAME)" << std::endl;
    // }
    const Dispatch dispatch{GetCurrentFrameDescriptorSet(bufferIndex), instanceCount, clusterCount};
    if (!Stage0_ResetBuffers(cmdBuffer, dispatch)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 0 failed" << std::endl;
        return false;
    }

    // === STAGE 1: Instance Frustum Culling ===
    // if (frameIndex == 0) {
    //     std::cout << "[GPUCulling] Stage1: GPU Instance Frustum Culling (" << instanceCount << " instances)" << std::endl;
    // }
    
    // [PassDebugView 排查] stage1 视锥判据 CPU 复算（精确镜像
    // EngineTest/shaders/GPUCullingPipeline.metal stage1 的近平面 + 侧平面
    // 分支，输入 = snapshot InstanceData 的 bounds 字段，即 GPU 实际消费值）。
    if (execute_call_count_ <= 2) {
        const auto& insts = snapshot.GetInstanceData();
        auto mkPlane = [&viewProjection](int row, float sign) {
            const math::v4 c3 = math::column(viewProjection, 3);
            const math::v4 cr = math::column(viewProjection, row);
            math::v4 p{c3.x + sign * cr.x, c3.y + sign * cr.y,
                       c3.z + sign * cr.z, c3.w + sign * cr.w};
            const float len = std::sqrt(p.x*p.x + p.y*p.y + p.z*p.z + p.w*p.w);
            if (len > 1e-8f) { p.x /= len; p.y /= len; p.z /= len; p.w /= len; }
            return p;
        };
        // 与 MakeCullingConstants 相同的投影实测法（列主序索引同上）
        auto clipDepthP = [&projectionMatrix](float z) {
            const float zc = math::elem(projectionMatrix, 2, 2) * z + math::elem(projectionMatrix, 3, 2);
            const float wc = math::elem(projectionMatrix, 2, 3) * z + math::elem(projectionMatrix, 3, 3);
            return (wc > 1e-6f) ? (zc / wc) : -1.0f;
        };
        const float dPlus = clipDepthP(1.0f), dMinus = clipDepthP(-1.0f);
        const float fwdSign = (dPlus >= 0.0f && dPlus <= 1.0f && !(dMinus >= 0.0f && dMinus <= 1.0f)) ? 1.0f : -1.0f;
        for (u32 i = 0; i < instanceCount && i < 6; ++i) {
            const math::v3 c = insts[i].bounds_center;
            const float r = insts[i].bounds_radius;
            const math::v4 vc = viewMatrix * math::v4{c.x, c.y, c.z, 1.0f};
            const float viewZ = vc.z * fwdSign; // 统一"前方为正"
            const bool nearCull = (viewZ + r) < 0.0f;
            const bool farCull = (viewZ > 1000.0f + r); // far_plane 与 MakeCullingConstants 的 1000 硬编码一致
            float side[4]; bool sideCull = false; int sidePlane = -1;
            for (int k = 0; k < 4; ++k) {
                const math::v4 pl = mkPlane(k / 2, (k % 2 == 0) ? 1.0f : -1.0f);
                side[k] = pl.x * vc.x + pl.y * vc.y + pl.w; // xy-only trick，同 shader
                if (side[k] < -2.0f * (r + 2.0f)) { sideCull = true; if (sidePlane < 0) sidePlane = k; }
            }
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[CullProbe] fwdSign=" << fwdSign
                << " i=" << i
                << " center=(" << c.x << "," << c.y << "," << c.z << ") r=" << r
                << " viewz=" << vc.z << " viewxy=(" << vc.x << "," << vc.y << ")"
                << " nearCull=" << (nearCull ? 1 : 0)
                << " farCull=" << (farCull ? 1 : 0)
                << " side=[" << side[0] << "," << side[1] << "," << side[2] << "," << side[3] << "]"
                << " sideCull=" << (sideCull ? 1 : 0) << " sidePlane=" << sidePlane
                << std::endl;
        }
    }

    if (!Stage1_FrustumCulling(cmdBuffer, dispatch)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 1 failed" << std::endl;
        return false;
    }

    // Distance filtering and LOD selection are not scheduled in this pipeline.
    // === STAGE 4: Cluster Expansion ===
    if (!Stage4_ClusterExpansion(cmdBuffer, dispatch.set, parallel ? dispatch.clusters : dispatch.instances)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 4 failed" << std::endl;
        return false;
    }
    if (lumencompare::enabled && std::getenv("LUMEN_COMPARE_CULL_STAGES")) {
        lumencompare::Output(device_, cmdBuffer, "Culling.AfterExpansion", "cluster-visibility", current_frame_res.cluster_visibility_buffer, true);
        lumencompare::Output(device_, cmdBuffer, "Culling.AfterExpansion", "cluster-counter", current_frame_res.cluster_visibility_counter_buffer, true);
    }

    // === STAGE 5: Occlusion Culling (HZB) ===
    const bool occlusionEnabled = constants.enable_occlusion_culling != 0;
    if (occlusionEnabled) {
        if (!hzb_system_->IsReady() || bound_hzb_[bufferIndex] == hiz_buffer_ ||
            bound_hzb_[bufferIndex] != hzb_system_->GetHZBTexture()) return false;
        if (!Stage5_OcclusionCulling(cmdBuffer, dispatch)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 5 failed" << std::endl;
            return false;
        }
    }
    if (lumencompare::enabled && std::getenv("LUMEN_COMPARE_CULL_STAGES")) {
        lumencompare::Output(device_, cmdBuffer, "Culling.AfterOcclusion", "cluster-visibility", current_frame_res.cluster_visibility_buffer, true);
    }

    // === STAGE 6: Visible List Compaction ===
    // if (frameIndex == 0) {
    //     std::cout << "[GPUCulling] Stage6: GPU Visible List Compaction" << std::endl;
    // }
    if (!Stage6_Compaction(cmdBuffer, dispatch)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 6 failed" << std::endl;
        return false;
    }

    // === STAGE 7: Build Indirect Commands ===
    // if (frameIndex == 0) {
    //     std::cout << "[GPUCulling] Stage7: GPU Build Indirect Commands" << std::endl;
    // }
    if (!Stage7_BuildIndirectCommands(cmdBuffer, dispatch)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 7 failed" << std::endl;
        return false;
    }

    // Stage 6 writes the compact cluster IDs read by the vertex shader at
    // binding 5. DrawIndirect alone only covers the Stage 7 argument fetch.
    const bool copyArgs = readback && current_frame_res.indirect_args_buffer != rhi::handles::INVALID_RESOURCE &&
                          indirect_readbacks_.Record(completions, bufferIndex, clusterCount);
    auto stages = rhi::PipelineStage::DrawIndirect | rhi::PipelineStage::VertexInput | rhi::PipelineStage::VertexShader;
    auto accesses = rhi::AccessFlag::IndirectCommandRead | rhi::AccessFlag::VertexAttributeRead | rhi::AccessFlag::ShaderRead;
    if (copyArgs) {
        stages = stages | rhi::PipelineStage::Transfer;
        accesses = accesses | rhi::AccessFlag::TransferRead;
    }
    cmdBuffer->MemoryBarrier(rhi::PipelineStage::ComputeShader, stages, rhi::AccessFlag::ShaderWrite, accesses);
    if (trackDrawInputs) {
        cmdBuffer->RequireBufferState(current_frame_res.visible_cluster_list_buffer, rhi::ResourceState::ShaderResource);
        cmdBuffer->RequireBufferState(current_frame_res.indirect_args_buffer, rhi::ResourceState::IndirectArgument);
    }

    // === GPU TO CPU COPY FOR DEBUGGING ===
    // Copy instance visibility from GPU buffer to CPU readback buffer
    // NOTE: This functionality has been replaced by triple-buffered debug buffers
    // if (current_frame_res.instance_visibility_buffer != rhi::handles::INVALID_RESOURCE &&
    //     debug_readback_buffer_ != rhi::handles::INVALID_RESOURCE) {
    //     u32 copySize = sizeof(u32) * 4 * instanceCount; // InstanceVisibility struct size
    //     cmdBuffer->CopyBuffer(current_frame_res.instance_visibility_buffer, debug_readback_buffer_, 0, 0, copySize);
    //     results_.needs_readback = true;
    // }

    if (copyArgs) {
        cmdBuffer->CopyBuffer(current_frame_res.indirect_args_buffer, staging, 0, 0, 16);
        cmdBuffer->MemoryBarrier(rhi::PipelineStage::Transfer, rhi::PipelineStage::Host,
                                 rhi::AccessFlag::TransferWrite, rhi::AccessFlag::HostRead);
    }

    // Set buffers for GPU-driven draw pipeline using current frame resource
    results_.indirect_args_buffer = current_frame_res.indirect_args_buffer;
    results_.visible_cluster_list_buffer = current_frame_res.visible_cluster_list_buffer;
    results_.instance_visibility_buffer = current_frame_res.instance_visibility_buffer;
    results_.cluster_visibility_buffer = current_frame_res.cluster_visibility_buffer;

    // NOTE: Actual visibility counts will be determined by GPU atomic counter
    // These are maximum possible values - actual counts depend on GPU culling results
    results_.visible_instance_count = instanceCount;
    results_.visible_cluster_count = clusterCount;

    // Small diagnostic for comparing draw order without exporting geometry.
    // Stage 0 clears the entire active prefix. Only the instanceCount entries
    // written by Stage 6 are valid draw IDs.
    if (lumencompare::enabled && lumencompare::Selected("Culling.Order") && clusterCount) {
        lumencompare::BufferSlice(device_, cmdBuffer, "Culling.Order", "draw",
            results_.indirect_args_buffer, 0, 4 * sizeof(u32));
        lumencompare::BufferSlice(device_, cmdBuffer, "Culling.Order", "ids",
            results_.visible_cluster_list_buffer, 0, u64(clusterCount) * sizeof(u32));
    }

    if (lumencompare::enabled && lumencompare::Selected("Culling.Result")) {
        const auto Copy = [&](const char* name, rhi::ResourceHandle buffer) {
            lumencompare::Output(device_, cmdBuffer, "Culling.Result", name, buffer, true);
        };
        Copy("instance-visibility", current_frame_res.instance_visibility_buffer);
        Copy("cluster-visibility", current_frame_res.cluster_visibility_buffer);
        Copy("cluster-counter", current_frame_res.cluster_visibility_counter_buffer);
        Copy("visible-counter", current_frame_res.visible_counter_buffer);
        Copy("visible-cluster-list", current_frame_res.visible_cluster_list_buffer);
        Copy("indirect-args", current_frame_res.indirect_args_buffer);
        Copy("constants", current_frame_res.culling_constants_buffer);
        Copy("input-instances", snapshot.GetInstanceBuffer());
        Copy("input-cluster-refs", snapshot.GetClusterRefBuffer());
        if (mapReady) {
            Copy("input-meshlets", meshlets);
            Copy("input-cluster-map", clusterMap);
        }
        const auto directory = std::filesystem::path(std::getenv("LUMEN_COMPARE_DIR")) /
            ("frame-" + std::to_string(lumencompare::ordinal));
        std::filesystem::create_directories(directory);
        std::ofstream meta(directory / "culling.json");
        meta << "{\"ordinal\":" << lumencompare::ordinal << ",\"execute_call\":" << execute_call_count_
             << ",\"slot\":" << current_frame_resource_ << ",\"instances\":" << instanceCount
             << ",\"cluster_refs\":" << clusterCount << ",\"meshlets_before_draw\":"
             << (gpuDrawPipeline_ ? gpuDrawPipeline_->GetTotalMeshletCount() : 0)
             << ",\"occlusion_requested\":" << (config_.enable_occlusion_culling ? "true" : "false")
             << ",\"hzb_history_valid\":" << (hzb_system_ && hzb_system_->HasValidHistory() ? "true" : "false")
             << ",\"occlusion_enabled\":" << (occlusionEnabled ? "true" : "false")
             << ",\"force_pass\":" << (force_pass_all_debug_ ? "true" : "false")
             << ",\"scope\":\"actual culling output before draw; counts must be decoded from completed GPU readback\"}\n";
    }

    // if (frameIndex == 0) {
    //     std::cout << "[GPUCulling] GPU Progressive Filtering Complete: "
    //               << results_.visible_instance_count << "/" << instanceCount << " instances, "
    //               << results_.visible_cluster_count << "/" << clusterCount << " clusters visible" << std::endl;
    // }

    // NOTE: We defer UpdateResults() until after GPU execution completes
    // The render graph will handle GPU execution and synchronization
    // Mark that we need to update results when GPU finishes
    results_.needs_readback = true;

    return true;
}

bool GPUCullingPipeline::Stage0_ResetBuffers(rhi::RHICommandBuffer* cmdBuffer, const Dispatch& dispatch) {
    if (reset_buffers_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] Reset buffers pipeline not available" << std::endl;
        return false;
    }

    const u32 instanceCount = dispatch.instances;
    if (instanceCount == 0) {
        return true; // Nothing to reset
    }

    // Bind compute pipeline and descriptor sets
    cmdBuffer->BindComputePipeline(reset_buffers_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = dispatch.set;
    if (current_descriptor_set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        const rhi::DescriptorSetHandle descriptor_sets[] = { current_descriptor_set };
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, descriptor_sets,
                                       0, nullptr);
    }

    // Both dispatch entry points bound these prefixes by physical capacity.
    const u32 threadGroups = (std::max(instanceCount, dispatch.clusters) + 63u) / 64u;
    cmdBuffer->Dispatch(threadGroups, 1, 1);

    // CRITICAL: Add memory barrier to ensure buffer clears are visible to subsequent stages
    // Enhanced barrier: Sync with ShaderRead AND IndirectCommandRead to be safe
    // Also include AtomicCounter access which is used for visible cluster counting
    cmdBuffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::ComputeShader | rhi::PipelineStage::DrawIndirect,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite | rhi::AccessFlag::IndirectCommandRead
    );

    return true;
}

bool GPUCullingPipeline::Stage1_FrustumCulling(rhi::RHICommandBuffer* cmdBuffer, const Dispatch& dispatch) {
    if (frustum_culling_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] Frustum culling pipeline not available" << std::endl;
        return false;
    }

    const u32 instanceCount = dispatch.instances;
    if (instanceCount == 0) {
        results_.visible_instance_count = 0;
        return true;
    }
    /*
    // std::cout << "[GPUCulling] Stage1: GPU Instance Frustum Culling (" << instanceCount << " instances)" << std::endl;
    // std::cout << "[GPUCulling] Stage1: Dispatching " << ((instanceCount + 63) / 64) << " thread groups (total threads: " << (((instanceCount + 63) / 64) * 64) << ")" << std::endl;
    */

    // if (frameIndex == 0) {
    //      std::cout << "[GPUCulling] Stage1: GPU Instance Frustum Culling (" << instanceCount << " instances)" << std::endl;
    //      std::cout << "[GPUCulling] Stage1: Dispatching " << ((instanceCount + 63) / 64) << " thread groups (total threads: " << (((instanceCount + 63) / 64) * 64) << ")" << std::endl;
    // }

    // Bind compute pipeline and descriptor sets
    cmdBuffer->BindComputePipeline(frustum_culling_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = dispatch.set;
    if (current_descriptor_set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        const rhi::DescriptorSetHandle descriptor_sets[] = { current_descriptor_set };
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, descriptor_sets,
                                       0, nullptr);
    }

    // Dispatch compute shader - one thread per instance
    u32 threadGroups = (instanceCount + 63) / 64;
    cmdBuffer->Dispatch(threadGroups, 1, 1);

    // Memory barrier: ensure instance visibility is written before next stages
    cmdBuffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::ComputeShader,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite
    );

    // 🔥 DEBUG: Basic output for Stage1 culling
    // std::cout << "[GPUCulling] DEBUG: Stage1 frustum culling completed (" << instanceCount << " instances processed)" << std::endl;

    return true;
}

bool GPUCullingPipeline::Stage2_OcclusionCulling(rhi::RHICommandBuffer* cmdBuffer,
                                                 const RenderSceneSnapshot& snapshot,
                                                 u32 bufferIndex) {
    return true;
}

bool GPUCullingPipeline::Stage4_InstanceCulling(rhi::RHICommandBuffer* cmdBuffer,
                                                const RenderSceneSnapshot& snapshot,
                                                u32 bufferIndex) {
    results_.visible_instance_count = snapshot.GetInstanceCount();
    return true;
}

void GPUCullingPipeline::StreamingFeedback(rhi::RHICommandBuffer* cmdBuffer,
                                            NaniteStreamingManager* streamingManager,
                                            u32 bufferIndex) {
    if (!streamingManager || !cmdBuffer) {
        return;
    }

    rhi::ResourceHandle residencyBuffer = streamingManager->GetResidencyBuffer();
    rhi::ResourceHandle requestBuffer = streamingManager->GetRequestBuffer();
    rhi::ResourceHandle feedbackBuffer = streamingManager->GetFeedbackBuffer();
    
    if (residencyBuffer == rhi::handles::INVALID_RESOURCE ||
        requestBuffer == rhi::handles::INVALID_RESOURCE ||
        feedbackBuffer == rhi::handles::INVALID_RESOURCE) {
        streamingManager->ProcessRequests(bufferIndex);
        return;
    }

    if (streaming_feedback_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        streamingManager->ProcessRequests(bufferIndex);
        return;
    }

    struct StreamingConstants {
        u32 cluster_count;
        u32 max_requests;
        u32 frame_index;
        u32 padding;
    };
    
    StreamingConstants constants{};
    constants.cluster_count = config_.max_clusters_per_dispatch;
    constants.max_requests = streamingManager->GetConfig().max_requests_per_frame;
    constants.frame_index = bufferIndex;
    
    rhi::BufferDesc constantBufferDesc{};
    constantBufferDesc.size = sizeof(StreamingConstants);
    constantBufferDesc.type = rhi::BufferType::Constant;
    constantBufferDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
    rhi::ResourceHandle constantBuffer = device_->CreateBuffer(constantBufferDesc);
    
    if (constantBuffer == rhi::handles::INVALID_RESOURCE) {
        streamingManager->ProcessRequests(bufferIndex);
        return;
    }
    
    void* mapped = device_->MapBuffer(constantBuffer);
    if (mapped) {
        memcpy(mapped, &constants, sizeof(StreamingConstants));
        device_->UnmapBuffer(constantBuffer);
    }
    
    // T4.6.5 part 30.6 (X6 fix): triple-buffer the streaming descriptor set.
    // Single-set variant updated every frame while the prior frame's cmd
    // buffer was still in flight → VUID-vkUpdateDescriptorSets-None-03047.
    const u32 slot = bufferIndex % 3;
    if (streaming_descriptor_sets_[slot] == rhi::handles::INVALID_DESCRIPTOR_SET) {
        rhi::DescriptorSetDesc desc{};
        desc.layout = streaming_descriptor_layout_;
        streaming_descriptor_sets_[slot] = device_->CreateDescriptorSet(desc);
    }

    if (streaming_descriptor_sets_[slot] != rhi::handles::INVALID_DESCRIPTOR_SET) {
        rhi::WriteDescriptorSet writes[4];
        rhi::DescriptorBufferInfo bufferInfos[4];
        
        bufferInfos[0].buffer = residencyBuffer;
        bufferInfos[0].offset = 0;
        bufferInfos[0].range = ~0ull;
        writes[0].dstSet = streaming_descriptor_sets_[slot];
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[0].bufferInfo = &bufferInfos[0];
        
        bufferInfos[1].buffer = requestBuffer;
        bufferInfos[1].offset = 0;
        bufferInfos[1].range = ~0ull;
        writes[1].dstSet = streaming_descriptor_sets_[slot];
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[1].bufferInfo = &bufferInfos[1];
        
        bufferInfos[2].buffer = feedbackBuffer;
        bufferInfos[2].offset = 0;
        bufferInfos[2].range = ~0ull;
        writes[2].dstSet = streaming_descriptor_sets_[slot];
        writes[2].dstBinding = 2;
        writes[2].descriptorCount = 1;
        writes[2].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[2].bufferInfo = &bufferInfos[2];
        
        bufferInfos[3].buffer = constantBuffer;
        bufferInfos[3].offset = 0;
        bufferInfos[3].range = sizeof(StreamingConstants);
        writes[3].dstSet = streaming_descriptor_sets_[slot];
        writes[3].dstBinding = 3;
        writes[3].descriptorCount = 1;
        writes[3].descriptorType = rhi::DescriptorType::UniformBuffer;
        writes[3].bufferInfo = &bufferInfos[3];
        
        device_->UpdateDescriptorSets(4, writes);
        
        cmdBuffer->BindComputePipeline(streaming_feedback_pipeline_);
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       streaming_pipeline_layout_,
                                       0, 1, &streaming_descriptor_sets_[slot],
                                       0, nullptr);
        
        u32 threadGroups = (constants.cluster_count + 63) / 64;
        cmdBuffer->Dispatch(threadGroups, 1, 1);
    }

    // Wait for the compute shader to finish reading the constant buffer before destroying it
    // The constant buffer is used by the dispatch below
    // However, since we are destroying it immediately after dispatch, we need to ensure the GPU is done with it
    // But wait! We are recording commands here, not executing them.
    // The DestroyBuffer command might be executed immediately by the device if it's not deferred.
    // If RHI implementation destroys resources immediately, this is a use-after-free on GPU.
    // Given the context of "flickering" and "race conditions", this is a HUGE red flag.
    // FIX: Do NOT destroy the constant buffer immediately. It needs to be kept alive until the frame is done.
    // Ideally, use a transient buffer allocator or a ring buffer.
    // For now, let's leak it (or better, use a frame-local vector to track it and destroy later)
    // BUT since I can't easily change the class structure right now, let's check if we can reuse a member buffer.

    // Better fix: use a member buffer for streaming constants, similar to culling constants
    // For this specific tool call, I will just COMMENT OUT the destruction to see if it fixes the issue.
    // Real fix should manage lifetime properly.
    // device_->DestroyBuffer(constantBuffer); 
    
    // Actually, looking at culling constants, they use a member buffer. Let's create one for streaming too if it doesn't exist.
    // But for this quick fix to test the hypothesis:
    // We will assume the RHI handles deferred destruction or we should use a proper management.
    // Culling uniforms use frame_resources_[...].culling_constants_buffer.
    // We should probably add a streaming_constants_buffer to FrameResources.
    
    // For now, I'll assume the immediate destruction is indeed the problem.
    // Let's modify the code to NOT destroy it here, but we need to track it to avoid massive leaks.
    // Wait, the code creates a NEW buffer every frame? That's bad for performance and memory.
    // "rhi::ResourceHandle constantBuffer = device_->CreateBuffer(constantBufferDesc);"
    
    // I will replace this whole block with a safer implementation using a static/member buffer if possible, 
    // or just remove the DestroyBuffer for a single-frame test (though it will leak).
    
    // Let's try to find a better place to store this buffer. 
    // Is there a frame resource we can piggyback on?
    // frame_resources_[current_frame_resource_] seems available.
    // Let's use a temporary hack: don't destroy, just leak for a few seconds to verify.
    // NO, leaking is bad.
    
    // Let's look at the "device_->DestroyBuffer(constantBuffer);" line.
    // If I remove it, it leaks.
    // If I keep it, it might be destroyed before GPU reads it.
    
    // Correct fix: Add streaming_constants_buffer to FrameResources in the header, and init it in CreateBuffers.
    // But I can't modify the header easily without potentially breaking ABI/recompiling everything.
    
    // Alternative: Use PushConstants if supported? The binding is UniformBuffer though.
    
    // Let's look at where `constantBuffer` is defined. It is local to this function.
    
    // Proposed Fix:
    // 1. Remove `device_->DestroyBuffer(constantBuffer);`
    // 2. Add `device_->DestroyBuffer(constantBuffer);` to a list of "resources to destroy next frame".
    // Since I can't easily add state, I will try to use the `debug_readback_buffer_` or similar if unused? No.
    
    // Wait, `StreamingFeedback` is called once per frame.
    // I can make `static rhi::ResourceHandle s_streamingConstantBuffers[3]` to cycle them.
    // T4.6.5 part 30.2: converted to streaming_constant_buffers_ member for proper
    // cross-test cleanup. Statics leaked buffers across sub-tests when device changed.

    // Destroy the old buffer for this frame slot if it exists
    if (streaming_constant_buffers_[bufferIndex % 3] != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(streaming_constant_buffers_[bufferIndex % 3]);
        streaming_constant_buffers_[bufferIndex % 3] = rhi::handles::INVALID_RESOURCE;
    }

    // Assign the new buffer to the slot
    streaming_constant_buffers_[bufferIndex % 3] = constantBuffer;
    
    // device_->DestroyBuffer(constantBuffer); // REMOVED
}

bool GPUCullingPipeline::CompactResults(rhi::RHICommandBuffer* cmdBuffer, u32 bufferIndex) {
    (void)cmdBuffer;
    
    if (execute_call_count_ == 1) {
//        std::cout << "[GPUCulling] CompactResults called: visible_clusters=" << results_.visible_cluster_count << std::endl;
    }

    auto& current_frame_res = frame_resources_[current_frame_resource_];
    results_.indirect_args_buffer = current_frame_res.indirect_args_buffer;
    results_.instance_visibility_buffer = current_frame_res.instance_visibility_buffer;
    results_.cluster_visibility_buffer = current_frame_res.cluster_visibility_buffer;
    results_.visible_cluster_list_buffer = current_frame_res.visible_cluster_list_buffer;

    if (results_.visible_cluster_count == 0) {
        if (execute_call_count_ == 1) {
//            std::cout << "[GPUCulling] No visible clusters, skipping indirect draw setup" << std::endl;
        }
        return true;
    }

    struct IndirectDrawArgs {
        u32 vertex_count_per_instance;
        u32 instance_count;
        u32 first_vertex;
        u32 first_instance;
        u32 padding;
    };

    // CRITICAL FIX: Removed CPU fallback code that was overwriting GPU indirect args
    // GPU Stage7 (stage7_build_indirect_commands) is responsible for setting indirect commands
    // based on the actual atomic counter result from GPU culling
    if (execute_call_count_ == 1) {
        // std::cout << "[GPUCulling] Indirect args will be set by GPU Stage7 (not CPU fallback)" << std::endl;
    }

    if (current_frame_res.cluster_visibility_buffer != rhi::handles::INVALID_RESOURCE && !results_.visible_cluster_indices.empty()) {
        void* mapped = device_->MapBuffer(current_frame_res.cluster_visibility_buffer);
        if (mapped) {
            u32* visibilityData = static_cast<u32*>(mapped);
            // NOTE: Buffer is already reset at pipeline start, so just set visible clusters

            for (u32 idx : results_.visible_cluster_indices) {
                if (idx < config_.max_clusters_per_dispatch) {
                    visibilityData[idx * 4] = 1; // is_visible
                }
            }

            device_->UnmapBuffer(current_frame_res.cluster_visibility_buffer);
        }
    }

    // Fill visible cluster list buffer
    if (current_frame_res.visible_cluster_list_buffer != rhi::handles::INVALID_RESOURCE && !results_.visible_cluster_indices.empty()) {
        void* mapped = device_->MapBuffer(current_frame_res.visible_cluster_list_buffer);
        if (mapped) {
            u32* clusterData = static_cast<u32*>(mapped);
            // Copy all visible cluster indices to the buffer
            memcpy(clusterData, results_.visible_cluster_indices.data(), results_.visible_cluster_indices.size() * sizeof(u32));
            device_->UnmapBuffer(current_frame_res.visible_cluster_list_buffer);
            
            if (execute_call_count_ == 1) {
//                std::cout << "[GPUCulling] Compacted cluster buffer updated with " << results_.visible_cluster_indices.size() << " indices" << std::endl;
            }
        } else {
//             std::cout << "[GPUCulling] Failed to map compact cluster buffer" << std::endl;
        }
    }
    
    return true;
}
void GPUCullingPipeline::UpdateResults() {
    // CRITICAL FIX: Use the correct current_frame_resource_ instead of searching all resources
    // This ensures CPU reads from the same buffer that GPU wrote to
    auto& current_frame_res = frame_resources_[current_frame_resource_];

    // CRITICAL: Only read when GPU has finished writing
    // Check if needs_readback is set - this indicates GPU work was submitted
    if (!results_.needs_readback) {
        return; // No GPU work to read back
    }

    // Dawn note: MapBuffer on a GPU-only Storage buffer returns a zeroed
    // staging pointer AND Unmap uploads those zeros back, clobbering the
    // GPU-side visible_counter. Skip the readback; stage7 already wrote
    // the count into indirect_commands[1] for the GPU-side DrawIndirect.

    // Ensure results point to the correct resource buffers
    results_.visible_cluster_list_buffer = current_frame_res.visible_cluster_list_buffer;
    results_.indirect_args_buffer = current_frame_res.indirect_args_buffer;
}

// Helper function to extract camera position from view matrix
math::v3 GPUCullingPipeline::extract_camera_position(const math::m4x4& view_matrix) {
    // Simply invert the view matrix to get the camera position
    math::m4x4 inv_view = rhi::math::Inverse(view_matrix);
    math::v3 camera_pos;
    camera_pos.x = math::elem(inv_view, 3, 0);
    camera_pos.y = math::elem(inv_view, 3, 1);
    camera_pos.z = math::elem(inv_view, 3, 2);
    return camera_pos;
}

// Create 3 descriptor sets for triple buffering and set up all bindings
bool GPUCullingPipeline::CreateDescriptorSets(const RenderSceneSnapshot& snapshot,
                                               rhi::ResourceHandle meshlets, rhi::ResourceHandle clusterMap) {
    rhi::DescriptorSetDesc desc{};
    desc.layout = culling_descriptor_layout_;

    for (u32 i = 0; i < 3; i++) {
        culling_descriptor_sets_[i] = device_->CreateDescriptorSet(desc);
        if (culling_descriptor_sets_[i] == rhi::handles::INVALID_DESCRIPTOR_SET) {
            PRIMAL_LOG_STREAM(Error, "Render") << "Failed to create culling descriptor set for frame " << i << std::endl;
            for (u32 created = 0; created < i; ++created) {
                device_->DestroyDescriptorSet(culling_descriptor_sets_[created]);
                culling_descriptor_sets_[created] = rhi::handles::INVALID_DESCRIPTOR_SET;
            }
            return false;
        }

        WriteCullingDescriptors(i, snapshot, meshlets, clusterMap);
    }
    return true;
}

void GPUCullingPipeline::WriteCullingDescriptors(u32 slot, const RenderSceneSnapshot& snapshot,
                                                 rhi::ResourceHandle meshlets, rhi::ResourceHandle clusterMap) {
    WriteCullingDescriptors(slot, frame_resources_[slot], culling_descriptor_sets_[slot], snapshot.GetInstanceBuffer(),
                            snapshot.GetClusterRefBuffer(), meshlets, clusterMap);
}

void GPUCullingPipeline::WriteCullingDescriptors(u32 slot, const FrameResources& frame, rhi::DescriptorSetHandle set,
                                                 rhi::ResourceHandle instances, rhi::ResourceHandle refs,
                                                 rhi::ResourceHandle meshlets, rhi::ResourceHandle clusterMap,
                                                 rhi::ResourceHandle staticDepth) {
    rhi::WriteDescriptorSet writes[13]{};
    rhi::DescriptorBufferInfo buffers[13]{};
    u32 count = 0;
    const auto buffer = [&](u32 binding, rhi::ResourceHandle resource, u64 range = ~u64(0)) {
        buffers[binding] = {resource, 0, range};
        auto& w = writes[count++];
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = binding == 2 ? rhi::DescriptorType::UniformBuffer : rhi::DescriptorType::StorageBuffer;
        w.bufferInfo = &buffers[binding];
    };

    buffer(0, instances);
    buffer(1, frame.instance_visibility_buffer);
    buffer(2, frame.culling_constants_buffer, sizeof(CullingConstants));
    buffer(3, refs);
    buffer(4, frame.cluster_visibility_buffer);
    buffer(5, frame.visible_counter_buffer, sizeof(u32));
    buffer(6, frame.visible_cluster_list_buffer);
    buffer(7, frame.indirect_args_buffer, 5 * sizeof(u32));

    rhi::DescriptorImageInfo hzb{};
    hzb.imageView = hzb_system_ && hzb_system_->IsReady() ? hzb_system_->GetHZBTexture() : hiz_buffer_;
    if (hzb.imageView == rhi::handles::INVALID_RESOURCE) hzb.imageView = hiz_buffer_;
    if (staticDepth != rhi::handles::INVALID_RESOURCE) hzb.imageView = staticDepth;
    hzb.imageLayout = rhi::ResourceState::ShaderResource;
    auto& image = writes[count++];
    image.dstSet = set;
    image.dstBinding = 8;
    image.descriptorCount = 1;
    image.descriptorType = rhi::DescriptorType::SampledImage;
    image.imageInfo = &hzb;

    buffer(9, frame.cluster_visibility_counter_buffer, sizeof(u32));
    const auto platform = device_->GetPlatform();
    if (platform != rhi::RHIPlatform::Dawn && !ExactNaniteComputeViews(platform))
        buffer(10, culling_debug_buffers_[slot], sizeof(CullingDebugData) * MAX_DEBUG_ENTRIES);
    buffer(11, meshlets);
    buffer(12, clusterMap);

    device_->UpdateDescriptorSets(count, writes);
    if (set == culling_descriptor_sets_[slot]) {
        bound_hzb_[slot] = hzb.imageView;
        bound_geometry_[slot] = {instances, refs, meshlets, clusterMap};
    }
}

bool GPUCullingPipeline::WriteBuffer(rhi::ResourceHandle buffer, const void* data, u64 size) {
    if (buffer == rhi::handles::INVALID_RESOURCE) return false;
    void* mapped = device_->MapBuffer(buffer);
    if (!mapped) return false;
    std::memcpy(mapped, data, size);
    device_->UnmapBuffer(buffer);
    return true;
}

GPUCullingPipeline::CullingConstants GPUCullingPipeline::MakeCullingConstants(
    const RenderSceneSnapshot& snapshot, const math::m4x4& view_matrix, const math::m4x4& projection_matrix,
    const math::m4x4& view_projection, const math::v3& camera_position, u32 frame_index, math::v2 jitter) {
    // Prepare culling constants - use class member structure
    CullingConstants constants;

    // DEBUG: Print struct layout information
    // std::cout << "[GPUCulling] DEBUG - Struct layout analysis:" << std::endl;
    // std::cout << "  sizeof(CullingConstants): " << sizeof(CullingConstants) << std::endl;
    // std::cout << "  Offset of view_matrix: " << offsetof(CullingConstants, view_matrix) << std::endl;
    // std::cout << "  Offset of projection_matrix: " << offsetof(CullingConstants, projection_matrix) << std::endl;
    // std::cout << "  Offset of view_projection_matrix: " << offsetof(CullingConstants, view_projection_matrix) << std::endl;
    // std::cout << "  Offset of camera_position: " << offsetof(CullingConstants, camera_position) << std::endl;
    // std::cout << "  Offset of frame_index: " << offsetof(CullingConstants, frame_index) << std::endl;

    // DEBUG: Print input data before copying
    // std::cout << "[GPUCulling] DEBUG - Input data before copying:" << std::endl;
    // std::cout << "  camera_position: (" << camera_position.x << ", " << camera_position.y << ", " << camera_position.z << ")" << std::endl;
    // std::cout << "  frame_index: " << frame_index << std::endl;

    // Copy matrix data - direct assignment with engine types
    constants.view_matrix = view_matrix;
    constants.projection_matrix = projection_matrix;
    constants.view_projection_matrix = view_projection;

    // 🔥 DEBUG: Print matrix data to verify calculations
    static int matrix_print_count = 0;
    if (matrix_print_count < 3) { // Only print first 3 frames to avoid spam
//        std::cout << "[GPUCulling] Frame " << matrix_print_count << " Matrix Data:" << std::endl;

        // Print View Matrix - try different access methods
//        std::cout << "View Matrix (method 1):" << std::endl;
        for (int row = 0; row < 4; row++) {
            for (int col = 0; col < 4; col++) {
//                std::cout << view_matrix.columns[col][row] << " ";
            }
//            std::cout << std::endl;
        }

        // Also try treating as row-major
//        std::cout << "View Matrix (method 2):" << std::endl;
        for (int row = 0; row < 4; row++) {
            for (int col = 0; col < 4; col++) {
//                std::cout << view_matrix.columns[row][col] << " ";
            }
//            std::cout << std::endl;
        }

        // Print Projection Matrix
//        std::cout << "Projection Matrix:" << std::endl;
        for (int row = 0; row < 4; row++) {
            for (int col = 0; col < 4; col++) {
//                std::cout << projection_matrix.columns[col][row] << " ";
            }
//            std::cout << std::endl;
        }

        // Print View-Projection Matrix
//        std::cout << "View-Projection Matrix:" << std::endl;
        for (int row = 0; row < 4; row++) {
            for (int col = 0; col < 4; col++) {
//                std::cout << view_projection.columns[col][row] << " ";
            }
//            std::cout << std::endl;
        }

        // Print Camera Position
//        std::cout << "Camera Position: (" << camera_position.x << ", " << camera_position.y << ", " << camera_position.z << ")" << std::endl;

//        std::cout << "------------------------" << std::endl;
        matrix_print_count++;
    }

    // Copy camera position - use v4 for proper alignment (w=0)
    constants.camera_position = math::v4{ camera_position.x, camera_position.y, camera_position.z, 0.0f };
    constants.near_plane = 0.1f;
    constants.far_plane = 1000.0f;
    // [PassDebugView 排查] 视锥近平面符号判别（投影变换实测法，约定无关）：
    // 把视空间 (0,0,±1,1) 各做过投影，深度落入 [0,1]（Metal 裁剪域，兼容
    // reversed-Z）且 w>0 的方向即前方。编辑器 MetalCamera 为 +Z forward（LH），
    // 测试壳 CreateLookAtMatrix 为 -Z forward（RH）。旧 P22*P23 同号/异号
    // 启发式在编辑器投影上判错（实得 -1 而 view 实测 +Z forward）。
    {
        // 列主序 m[col][row]：P22=elem(m,2,2)、P23=elem(m,3,2)、
        // P32=elem(m,2,3)、P33=elem(m,3,3)（勿混用 elem(m,2,3)=P32）。
        auto clipDepth = [&projection_matrix](float z) {
            const float zc = math::elem(projection_matrix, 2, 2) * z + math::elem(projection_matrix, 3, 2);
            const float wc = math::elem(projection_matrix, 2, 3) * z + math::elem(projection_matrix, 3, 3);
            return (wc > 1e-6f) ? (zc / wc) : -1.0f;
        };
        const float dPlus = clipDepth(1.0f);
        const float dMinus = clipDepth(-1.0f);
        const bool plusIsFront = (dPlus >= 0.0f && dPlus <= 1.0f);
        const bool minusIsFront = (dMinus >= 0.0f && dMinus <= 1.0f);
        constants.view_forward_sign = (plusIsFront && !minusIsFront) ? 1.0f
                                    : (minusIsFront && !plusIsFront) ? -1.0f
                                    : -1.0f;
    }
    constants.frame_index = frame_index;
    constants.total_meshlet_count = gpuDrawPipeline_ ? gpuDrawPipeline_->GetCullingMeshletCount(snapshot) : 0u;
    // Skinned vertices may move independently of the scene revision.
    constants.enable_occlusion_culling = constants.total_meshlet_count && !force_pass_all_debug_ && config_.enable_occlusion_culling &&
        !gpuDrawPipeline_->HasMergedSkinning() && hzb_system_ &&
        hzb_system_->CanCull({view_projection, snapshot.GetDepthIdentity(), jitter});
    constants.enable_lod_selection = config_.enable_lod_selection ? 1 : 0;
    constants.enable_small_object_culling = config_.enable_small_object_culling ? 1 : 0;
    constants.small_object_threshold = config_.small_object_threshold;
    constants.lod_bias = config_.lod_bias;
    constants.max_lod_levels = config_.max_lod_levels;
    constants.instance_count = std::min(snapshot.GetInstanceCount(), config_.max_instances_per_dispatch);
    constants.cluster_count = std::min(snapshot.GetClusterRefCount(), config_.max_clusters_per_dispatch);
    constants.force_pass_all = force_pass_all_debug_ ? 1u : 0u;
    constants.enable_debug_output = 1;

    // DEBUG: Print struct data after assignment
    // std::cout << "[GPUCulling] DEBUG - CullingConstants data:" << std::endl;
    // std::cout << "  constants.camera_position: (" << constants.camera_position.x << ", " << constants.camera_position.y << ", " << constants.camera_position.z << ")" << std::endl;
    // std::cout << "  constants.frame_index: " << constants.frame_index << std::endl;
    // std::cout << "  constants.instance_count: " << constants.instance_count << std::endl;
    // std::cout << "  constants.cluster_count: " << constants.cluster_count << std::endl;
    // std::cout << "  constants.force_pass_all: " << constants.force_pass_all << std::endl;

    return constants;
}

// Additional stage implementations
bool GPUCullingPipeline::Stage2_DistanceCulling(rhi::RHICommandBuffer* cmdBuffer,
                                                const RenderSceneSnapshot& snapshot,
                                                u32 bufferIndex) {
    if (distance_culling_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        return false;
    }

    const u32 instanceCount = snapshot.GetInstanceCount();
    if (instanceCount == 0) return true;

    cmdBuffer->BindComputePipeline(distance_culling_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = GetCurrentFrameDescriptorSet(bufferIndex);
    if (current_descriptor_set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        const rhi::DescriptorSetHandle descriptor_sets[] = { current_descriptor_set };
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, descriptor_sets,
                                       0, nullptr);
    }

    u32 threadGroups = (instanceCount + 63) / 64;
    cmdBuffer->Dispatch(threadGroups, 1, 1);

    // Memory barrier: ensure distance rank is written (mostly for debug readback)
    cmdBuffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::ComputeShader,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::ShaderRead
    );

    return true;
}

bool GPUCullingPipeline::Stage3_LODSelection(rhi::RHICommandBuffer* cmdBuffer,
                                            const RenderSceneSnapshot& snapshot,
                                            const math::m4x4& view_matrix,
                                            const math::v3& camera_position,
                                            u32 bufferIndex) {
    if (lod_selection_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        return false;
    }

    const u32 instanceCount = snapshot.GetInstanceCount();
    if (instanceCount == 0) return true;

    cmdBuffer->BindComputePipeline(lod_selection_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = GetCurrentFrameDescriptorSet(bufferIndex);
    if (current_descriptor_set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        const rhi::DescriptorSetHandle descriptor_sets[] = { current_descriptor_set };
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, descriptor_sets,
                                       0, nullptr);
    }

    u32 threadGroups = (instanceCount + 63) / 64;
    cmdBuffer->Dispatch(threadGroups, 1, 1);

    // CRITICAL BARRIER: Ensure LOD levels are written before Cluster Expansion (Stage 4) reads them
    // Needs ShaderWrite in dst to trigger the encoder break in Metal
    cmdBuffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::ComputeShader,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite
    );

    return true;
}

bool GPUCullingPipeline::Stage4_ClusterExpansion(rhi::RHICommandBuffer* cmdBuffer,
                                               rhi::DescriptorSetHandle set, u32 workItems, bool staticDepth, bool useDag) {
    if (cluster_expansion_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        return false;
    }

    if (workItems == 0) return true;

    if (useDag) {
        // Stage 0 cleared all visibility slots. Each threaded subtree writes
        // a disjoint subset of them, Stage 4 refines only those survivors.
        cmdBuffer->MemoryBarrier(rhi::PipelineStage::ComputeShader, rhi::PipelineStage::ComputeShader,
            rhi::AccessFlag::ShaderWrite, rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite);
        cmdBuffer->BindComputePipeline(dag_->pipelines[StaticDagState::Walk]);
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, culling_pipeline_layout_, 0, 1, &set, 0, nullptr);
        // Eight lanes cooperate on one stackless subtree (StaticDag.wgsl).
        cmdBuffer->Dispatch((gpuDrawPipeline_->MainDag().tasks + 7u) / 8u, 1, 1);
        cmdBuffer->MemoryBarrier(rhi::PipelineStage::ComputeShader, rhi::PipelineStage::ComputeShader,
            rhi::AccessFlag::ShaderWrite, rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite);
    }
    cmdBuffer->BindComputePipeline(useDag ? dag_->pipelines[StaticDagState::Expand] :
                                    staticDepth ? static_occlusion_->pipeline : cluster_expansion_pipeline_);

    if (set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, &set,
                                       0, nullptr);
    }

    cmdBuffer->Dispatch((workItems + 63) / 64, 1, 1);

    // Memory barrier: ensure cluster expansion is complete before compaction
    // CRITICAL FIX: Need to specify ShaderRead | ShaderWrite because the next stage (Occlusion or Compaction)
    // might read OR write to these buffers. Also ensures the Metal Encoder is broken.
    cmdBuffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::ComputeShader,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite
    );

    return true;
}

bool GPUCullingPipeline::Stage5_OcclusionCulling(rhi::RHICommandBuffer* cmdBuffer, const Dispatch& dispatch) {
    if (occlusion_culling_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        return false;
    }

    const u32 clusterCount = dispatch.clusters;
    if (clusterCount == 0) return true;

    cmdBuffer->BindComputePipeline(occlusion_culling_pipeline_);

    const auto set = dispatch.set;
    if (set == rhi::handles::INVALID_DESCRIPTOR_SET) return false;
    cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, culling_pipeline_layout_,
                                  0, 1, &set, 0, nullptr);

    u32 threadGroups = (clusterCount + 63) / 64;
    cmdBuffer->Dispatch(threadGroups, 1, 1);

    // Memory barrier: ensure occlusion culling results are written before compaction
    cmdBuffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::ComputeShader,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite
    );

    return true;
}

bool GPUCullingPipeline::Stage6_Compaction(rhi::RHICommandBuffer* cmdBuffer, const Dispatch& dispatch, bool useDag) {
    if (compaction_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        return false;
    }

    const u32 clusterCount = dispatch.clusters;
    if (clusterCount == 0) return true;

    cmdBuffer->BindComputePipeline(useDag ? dag_->pipelines[StaticDagState::Compact] : compaction_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = dispatch.set;
    if (current_descriptor_set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        const rhi::DescriptorSetHandle descriptor_sets[] = { current_descriptor_set };
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, descriptor_sets,
                                       0, nullptr);
    }

    const u32 threadGroups = stable_compaction_ ? 1u : (clusterCount + 63) / 64;

    // std::cout << "[GPUCulling] Stage6 Compaction: processing " << clusterCount
    //           << " visibility entries (compact layout)" << std::endl;

    cmdBuffer->Dispatch(threadGroups, 1, 1);

    // CRITICAL Memory barrier: ensure compaction is complete before building indirect commands
    // This is the most important barrier as it ensures the visible cluster list is ready
    // We only need to sync with ComputeShader here because Stage 7 is also a Compute Shader
    // Added ShaderWrite to dstAccessMask to force Metal Encoder break
    cmdBuffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::ComputeShader,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite
    );

    return true;
}

bool GPUCullingPipeline::Stage7_BuildIndirectCommands(rhi::RHICommandBuffer* cmdBuffer, const Dispatch& dispatch) {
    if (indirect_command_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        return false;
    }

    // if (frameIndex == 0) {
    //     std::cout << "[GPUCulling] Stage7: Building indirect commands from GPU atomic counter" << std::endl;
    // }

    cmdBuffer->BindComputePipeline(indirect_command_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = dispatch.set;
    if (current_descriptor_set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        const rhi::DescriptorSetHandle descriptor_sets[] = { current_descriptor_set };
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, descriptor_sets,
                                       0, nullptr);
    }

    // Single thread to build the indirect command
    cmdBuffer->Dispatch(1, 1, 1);

    // CRITICAL BARRIER: Ensure indirect commands are fully written before Draw stage reads them.
    //
    // dstAccessMask notes (T4.6.5 part 18.5): removed ShaderRead — DRAW_INDIRECT and
    // VERTEX_INPUT don't support VK_ACCESS_SHADER_READ_BIT. Indirect args are consumed
    // by DRAW_INDIRECT only; VertexInput is included defensively for any subsequent
    // vertex-fetch from related buffers.
    cmdBuffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::DrawIndirect | rhi::PipelineStage::VertexInput,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::IndirectCommandRead
    );

    // NOTE: A previous debug readback here mapped indirect_args_buffer (a GPU-only
    // Storage buffer) every 3rd frame. On Dawn, MapBuffer on a GPU-only buffer
    // returns zeroed staging and Unmap uploads those zeros back, clobbering the
    // GPU-written indirect args. This caused every-Nth-frame flicker where the
    // draw call saw instanceCount=0 and skipped rendering entirely. Removed.

    return true;
}

// Read back results for debugging
void GPUCullingPipeline::ReadbackResults(const RenderSceneSnapshot& snapshot, u32 bufferIndex) {
    // This functionality has been replaced by triple-buffered debug buffers and ReadDebugData
    // if (debug_readback_buffer_ != rhi::handles::INVALID_RESOURCE) {
    //     void* mapped = device_->MapBuffer(debug_readback_buffer_);
    //     if (mapped) {
    //         u32* visibilityData = static_cast<u32*>(mapped);
    //         u32 visibleInstances = 0;
    //         u32 instanceCount = snapshot.GetInstanceCount();
    //         for (u32 i = 0; i < instanceCount; i++) {
    //             u32 isVisible = visibilityData[i * 4];
    //             if (isVisible == 0xDEADBEEF || isVisible == 1) {
    //                 visibleInstances++;
    //             }
    //         }
    //         results_.visible_instance_count = visibleInstances;
    //         device_->UnmapBuffer(debug_readback_buffer_);
    //     }
    // }

    // Read visible counter (atomic counter should also work)
    auto& current_frame_res = frame_resources_[current_frame_resource_];
    if (current_frame_res.visible_counter_buffer != rhi::handles::INVALID_RESOURCE) {
        // Dawn note: MapBuffer on a GPU-only Storage buffer returns a zeroed
        // staging pointer AND Unmap uploads those zeros back, clobbering the
        // GPU-side visible_counter. We don't need this read for correctness —
        // stage7 already wrote visible_count into indirect_commands[1] on the
        // GPU side. Skip the CPU readback entirely to avoid the clobber.
        results_.visible_cluster_count = results_.visible_cluster_count;
    }

    // Update results buffers for next stage
    results_.indirect_args_buffer = current_frame_res.indirect_args_buffer;
    results_.instance_visibility_buffer = current_frame_res.instance_visibility_buffer;
    results_.cluster_visibility_buffer = current_frame_res.cluster_visibility_buffer;
    results_.visible_cluster_list_buffer = current_frame_res.visible_cluster_list_buffer;
}

// Read debug data from GPU culling buffer
bool GPUCullingPipeline::ReadDebugData(utl::vector<prism::graphics::nanite::CullingDebugData>& out_debug_data) {
    // Read from the previous frame's debug buffer to ensure GPU processing is complete
    // Use (current_frame_resource_ + 2) % 3 to get the oldest frame that should be complete
    u32 read_frame_index = (current_frame_resource_ + 2) % 3;

    if (culling_debug_buffers_[read_frame_index] == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] Debug buffer for frame " << read_frame_index << " not initialized" << std::endl;
        return false;
    }

    // Map the debug buffer for reading
    void* mapped_data = device_->MapBuffer(culling_debug_buffers_[read_frame_index]);
    if (!mapped_data) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] Failed to map debug buffer for frame " << read_frame_index << std::endl;
        return false;
    }

    // 🔥 FIX: Read Stage 4 debug data (cluster-level culling with backface culling)
    // Stage 1 data is at indices [STAGE1_DEBUG_OFFSET, STAGE1_DEBUG_OFFSET + STAGE_DEBUG_COUNT)
    // Stage 4 data is at indices [STAGE4_DEBUG_OFFSET, STAGE4_DEBUG_OFFSET + STAGE_DEBUG_COUNT)
    constexpr u32 STAGE1_DEBUG_OFFSET = 0;
    constexpr u32 STAGE1_DEBUG_COUNT = 500;
    constexpr u32 STAGE4_DEBUG_OFFSET = 500;
    constexpr u32 MAX_DEBUG_ENTRIES = 1000;

    // Read Stage 4 data (cluster-level culling with backface culling)
    u32 debug_count = STAGE1_DEBUG_COUNT;

    // Copy Stage 4 debug data instead of Stage 1
    const prism::graphics::nanite::CullingDebugData* debug_data = static_cast<const prism::graphics::nanite::CullingDebugData*>(mapped_data);
    out_debug_data.resize(debug_count);
    memcpy(out_debug_data.data(), debug_data + STAGE4_DEBUG_OFFSET, sizeof(prism::graphics::nanite::CullingDebugData) * debug_count);

    // Filter out empty entries (where instance_id is 0 and cluster_id is 0)
    utl::vector<prism::graphics::nanite::CullingDebugData> filtered_debug_data;
    for (u32 i = 0; i < debug_count; ++i) {
        const auto& entry = out_debug_data[i];
        // Only include entries that have valid data (either instance_id or cluster_id should be non-zero)
        if (entry.instance_id != 0 || entry.cluster_id != 0) {
            filtered_debug_data.push_back(entry);
        }
    }

    // Replace with filtered data
    out_debug_data = std::move(filtered_debug_data);
    debug_count = out_debug_data.size();

    if (debug_count > 0) {
        // Print debug information
        // std::cout << "[GPUCulling] DEBUG - Reading from frame " << read_frame_index << " (current: " << current_frame_resource_ << "), Culling Analysis (" << debug_count << " entries):" << std::endl;
        // for (u32 i = 0; i < debug_count; ++i) {
        //     const auto& entry = out_debug_data[i];
        //     const char* reason_str = "Unknown";
        //     switch (entry.culling_reason) {
        //         case 0: reason_str = "Frustum"; break;
        //         case 1: reason_str = "Distance"; break;
        //         case 2: reason_str = "None"; break;
        //     }

            // std::cout << "  [" << i << "] Instance=" << entry.instance_id
            //          << " Z=" << entry.view_space_z
            //          << " Radius=" << entry.bounds_radius
            //          << " Distance=" << entry.distance_to_camera
            //          << " Reason=" << reason_str << std::endl;
        //     } 
    }else {
//        std::cout << "[GPUCulling] DEBUG - No culling data recorded in frame " << read_frame_index << " (all objects visible)" << std::endl;   
    }

    device_->UnmapBuffer(culling_debug_buffers_[read_frame_index]);
    return true;
}

bool GPUCullingPipeline::UpdateHZBBinding(u32 slot) {
    const auto texture = hzb_system_ && hzb_system_->IsReady()
        ? hzb_system_->GetHZBTexture() : hiz_buffer_;
    if (texture == rhi::handles::INVALID_RESOURCE ||
        culling_descriptor_sets_[slot] == rhi::handles::INVALID_DESCRIPTOR_SET) return false;
    if (bound_hzb_[slot] == texture) return true;

    rhi::DescriptorImageInfo image{};
    image.imageView = texture;
    image.imageLayout = rhi::ResourceState::ShaderResource;
    rhi::WriteDescriptorSet write{};
    write.dstSet = culling_descriptor_sets_[slot];
    write.dstBinding = 8;
    write.descriptorCount = 1;
    write.descriptorType = rhi::DescriptorType::SampledImage;
    write.imageInfo = &image;
    device_->UpdateDescriptorSets(1, &write);
    bound_hzb_[slot] = texture;
    return true;
}

} // namespace prism::graphics::nanite

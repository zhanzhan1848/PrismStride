#include "GPUCullingPipeline.h"
#include "Graphics/RenderGraph/LumenCompareCapture.h"
#include "GPUDrivenDrawPipeline.h"
#include "HZBSystem.h"
#include "../RHI/Core/RHIDevice.h"
#include "../RHI/Core/RHIResource.h"
#include "../RHI/Core/RHICommand.h"
#include "../Scene/RenderSceneSnapshot.h"
#include "../Nanite/NaniteStreamingManager.h"
#include "../Nanite/NaniteResourceManager.h"
#include "../RHI/Core/RHIGpuMesh.h"
#include "../RHI/Core/RHIMath.h"
#include "../Dawn/ShaderLoader.h"
#include "../Utils/ShaderRegistry.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::nanite {

GPUCullingPipeline& GPUCullingPipeline::Get() {
    static GPUCullingPipeline instance;
    return instance;
}

namespace {
    // N0c: Forks shader loading on backend.
    //   Metal:  loads from EngineTest/shaders/<name>.metal (existing path).
    //   Dawn:   loads from Engine/Graphics/Dawn/shaders/Nanite/<name>.wgsl
    //           (native) or via dawn::LoadWGSL MEMFS lookup (WASM).
    //   Vulkan: loads SPIR-V binary from Engine/Graphics/Vulkan/shaders/Nanite/<name>.spv
    //           via ShaderRegistry. No null terminator (VulkanShader rejects if
    //           size % 4 != 0 — padding bytes would break the SPIR-V parser).
    std::vector<u8> LoadShaderBytecode(const char* shaderName, const char* entryPoint,
                                       rhi::RHIDeviceBase* device) {
        auto platform = device ? device->GetPlatform() : rhi::RHIPlatform::Metal;
        if (platform == rhi::RHIPlatform::Dawn) {
#ifdef __EMSCRIPTEN__
            std::string fullName = std::string("Nanite/") + shaderName;
            std::string src = dawn::LoadWGSL(fullName.c_str());
            if (src.empty()) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCullingPipeline] Failed to load WGSL shader: "
                          << shaderName << " (entry: " << entryPoint << ")" << std::endl;
                return {};
            }
            // +1 for null terminator: Dawn's ToWGPUStringView uses WGPU_STRLEN.
            std::vector<u8> buffer(src.begin(), src.end());
            buffer.push_back(0);
            return buffer;
#else
            std::string path = utils::ShaderRegistry::GetNaniteShaderPath(
                rhi::RHIPlatform::Dawn, shaderName);
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file.is_open()) {
                path = "/Users/zhanyuanwei/Desktop/GameEngine_VulkanCPP/" + path;
                file.open(path, std::ios::binary | std::ios::ate);
            }
            if (!file.is_open()) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCullingPipeline] Failed to load WGSL shader: "
                          << shaderName << " (entry: " << entryPoint << ")" << std::endl;
                return {};
            }
            std::streamsize size = file.tellg();
            file.seekg(0, std::ios::beg);
            // +1 for null terminator: Dawn's ToWGPUStringView uses WGPU_STRLEN,
            // which calls strlen on the buffer. Without a null terminator the
            // parser reads into adjacent memory and reports phantom errors.
            std::vector<u8> buffer(static_cast<size_t>(size) + 1, 0);
            file.read(reinterpret_cast<char*>(buffer.data()), size);
            return buffer;
#endif
        }

        if (platform == rhi::RHIPlatform::Vulkan || platform == rhi::RHIPlatform::D3D12) {
            // D3D12 与 Vulkan 同形：.cso 镜像（GetNaniteShaderPath 按 platform 分派）。
            // T4.6.5 part 35.3: lookup order matters. The previous single
            // fallback resolved to /Users/zhanyuanwei/Desktop/GameEngine_VulkanCPP/
            // which is the MAIN repo (feat/wfc-pcg branch) — its stale .spv
            // files bypassed Part 35.2's per-cluster bounds + Y-flip fixes.
            // Try CWD-relative first (works when shaders are bundled next to
            // the test binary via CMake POST_BUILD), then worktree source root.
            const std::string relPath = utils::ShaderRegistry::GetNaniteShaderPath(platform, shaderName);

            std::vector<std::string> candidates;
            candidates.push_back(relPath);
            // R12-F（2026-11-13，GPUCulling stage0-7 CSO 装载缺口）：D3D12 的
            // stage 镜像是按入口分件的 GPUCullingPipeline.<entry>.cso
            // （build_d3d12_shaders.py R3b 约定；Vulkan 才是单模块多入口
            // .spv 直拼可载）。本 loader 的调用面传 "GPUCullingPipeline" +
            // entry（无中缀装载名），直拼名在 D3D12 恒落空 → 8 个 stage 全
            // 部加载失败 → "Failed to create frustum culling pipeline"（r12
            // Windows 实测 log #110-135）。补 r5w2 同款中缀候选（与
            // GPUDrivenDrawPipeline.cpp LoadShaderBytecode 的既有回退一致）。
            if (platform == rhi::RHIPlatform::D3D12) {
                const std::string entryRel = utils::ShaderRegistry::GetShaderBaseDir(platform) +
                                             "Nanite/" + shaderName + "." + entryPoint + ".cso";
                candidates.push_back(entryRel);
                candidates.push_back(utils::ShaderRegistry::ResolveShaderPath(entryRel));
            }
            candidates.push_back(utils::ShaderRegistry::ResolveShaderPath(relPath));

            std::ifstream file;
            std::string openedPath;
            for (const auto& candidate : candidates) {
                file.open(candidate, std::ios::binary | std::ios::ate);
                if (file.is_open()) {
                    openedPath = candidate;
                    break;
                }
            }
            if (!file.is_open()) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCullingPipeline] Failed to load SPIR-V shader: "
                          << shaderName << " (entry: " << entryPoint << ")"
                          << "\n  tried: " << candidates[0]
                          << "\n  tried: " << candidates[1] << std::endl;
                return {};
            }
            std::streamsize size = file.tellg();
            file.seekg(0, std::ios::beg);
            // Exact byte count — VulkanShader rejects SPIR-V whose size % 4 != 0.
            std::vector<u8> bytecode(static_cast<size_t>(size));
            if (!file.read(reinterpret_cast<char*>(bytecode.data()), size)) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCullingPipeline] Failed to read SPIR-V shader: "
                          << shaderName << " from " << openedPath << std::endl;
                return {};
            }
            return bytecode;
        }

        // Metal path: resolve via PRIMAL_SHADER_ROOT / CWD / executable walk first
        // (matching GPUDrivenDrawPipeline.cpp), keeping legacy dev root as last fallback.
        const std::string filename = std::string(shaderName) + ".metal";
        std::string shaderPath = utils::ShaderRegistry::ResolveShaderPath("EngineTest/shaders/" + filename);
        std::ifstream file(shaderPath, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            shaderPath = utils::ShaderRegistry::ResolveShaderPath("shaders/" + filename);
            file.open(shaderPath, std::ios::binary | std::ios::ate);
        }
        if (!file.is_open()) {
            const std::string devFallback =
                std::string("/Users/zhanyuanwei/Desktop/GameEngine_VulkanCPP/EngineTest/shaders/") + filename;
            if (!utils::ShouldSkipCandidatePath(devFallback)) {
                shaderPath = devFallback;
                file.open(shaderPath, std::ios::binary | std::ios::ate);
            }
        }

        if (!file.is_open()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "Failed to load shader: " << shaderName << std::endl;
            return {};
        }

        std::streamsize size = file.tellg();
        file.seekg(0, std::ios::beg);

        std::vector<u8> buffer(size);
        file.read(reinterpret_cast<char*>(buffer.data()), size);

        return buffer;
    }
}

bool GPUCullingPipeline::Initialize(rhi::RHIDeviceBase* device, const CullingConfig& config) {
    if (!device) return false;
    if (initialized_) return true;

    device_ = device;
    config_ = config;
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

    if (!CreatePipelines()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "Failed to create pipelines" << std::endl;
        return false;
    }
    
    if (!CreateBuffers()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "Failed to create buffers" << std::endl;
        return false;
    }
    
    initialized_ = true;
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
        // Binding 7: Indirect commands buffer (write-only)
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

    // The Dawn WGSL never reads the diagnostic buffer at binding 10. Omitting
    // that binding leaves all culling inputs intact while fitting adapters
    // with ten storage buffers per shader stage.
    rhi::DescriptorSetLayoutBinding dawnBindings[12];
    u32 dawnCount = 0;
    if (device_->GetPlatform() == rhi::RHIPlatform::Dawn) {
        for (const auto& binding : cullingBindings)
            if (binding.binding != 10) dawnBindings[dawnCount++] = binding;
    }
    rhi::DescriptorSetLayoutDesc cullingLayoutDesc{
        .bindingCount = dawnCount ? dawnCount : 13u,
        .bindings = dawnCount ? dawnBindings : cullingBindings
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

    // Load and create GPU culling compute pipelines
    auto loadComputePipeline = [&](const char* shaderName, const char* entryPoint) -> rhi::PipelineHandle {
        auto shaderCode = LoadShaderBytecode(shaderName, entryPoint, device_);
        if (shaderCode.empty()) {
//            std::cout << "GPU Culling shader " << shaderName << " not found, skipping" << std::endl;
            return rhi::handles::INVALID_PIPELINE;
        }

        rhi::ShaderHandle shader = device_->CreateShader(
            shaderCode.data(),
            shaderCode.size(),
            rhi::ShaderStage::Compute,
            entryPoint
        );

        if (shader == rhi::handles::INVALID_SHADER) {
            PRIMAL_LOG_STREAM(Error, "Render") << "Failed to create shader: " << shaderName << std::endl;
            return rhi::handles::INVALID_PIPELINE;
        }

        rhi::ComputePipelineDesc pipelineDesc{};
        pipelineDesc.layout = culling_pipeline_layout_;
        pipelineDesc.computeShader = shader;

        // Set appropriate thread group size for each shader
        // This is critical for Metal performance - must match shader's [[threadgroup_position_in_grid]] usage
        if (std::string(shaderName) == "GPUCullingPipeline") {
            if (std::string(entryPoint) == "stage0_reset_all_buffers") {
                // Reset buffers - need enough threads to cover max clusters
                pipelineDesc.threadGroupSize = {64, 1, 1};
            } else if (std::string(entryPoint) == "stage1_instance_frustum_culling") {
                // Process instances in parallel - 64 threads per group for good GPU utilization
                pipelineDesc.threadGroupSize = {64, 1, 1};
            } else if (std::string(entryPoint) == "stage2_distance_small_object_culling") {
                // Cluster culling - 64 threads per group
                pipelineDesc.threadGroupSize = {64, 1, 1};
            } else if (std::string(entryPoint) == "stage3_lod_selection") {
                // LOD selection - 64 threads per group
                pipelineDesc.threadGroupSize = {64, 1, 1};
            } else if (std::string(entryPoint) == "stage4_cluster_expansion") {
                // Cluster expansion - 64 threads per group
                pipelineDesc.threadGroupSize = {64, 1, 1};
            } else if (std::string(entryPoint) == "stage5_occlusion_culling") {
                // Occlusion culling - 64 threads per group
                pipelineDesc.threadGroupSize = {64, 1, 1};
            } else if (std::string(entryPoint) == "stage6_compact_visible_list") {
                // Compaction - 64 threads per group
                pipelineDesc.threadGroupSize = {64, 1, 1};
            } else if (std::string(entryPoint) == "stage7_build_indirect_commands") {
                // Command building - 64 threads per group
                pipelineDesc.threadGroupSize = {64, 1, 1};
            } else {
                // Default fallback
                pipelineDesc.threadGroupSize = {64, 1, 1};
            }
        } else {
            // Default for other shaders
            pipelineDesc.threadGroupSize = {64, 1, 1};
        }

        rhi::PipelineHandle pipeline = device_->CreateComputePipeline(pipelineDesc);
        if (pipeline == rhi::handles::INVALID_PIPELINE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "Failed to create pipeline: " << shaderName << std::endl;
        } else {
//            std::cout << "Created GPU culling pipeline: " << shaderName
//                      << " (ThreadGroupSize: " << pipelineDesc.threadGroupSize.x
//                      << ", " << pipelineDesc.threadGroupSize.y
//                      << ", " << pipelineDesc.threadGroupSize.z << ")" << std::endl;
        }

        return pipeline;
    };

    // Create progressive filtering pipeline stages
    reset_buffers_pipeline_ = loadComputePipeline("GPUCullingPipeline", "stage0_reset_all_buffers");
    frustum_culling_pipeline_ = loadComputePipeline("GPUCullingPipeline", "stage1_instance_frustum_culling");
    distance_culling_pipeline_ = loadComputePipeline("GPUCullingPipeline", "stage2_distance_small_object_culling");
    lod_selection_pipeline_ = loadComputePipeline("GPUCullingPipeline", "stage3_lod_selection");
    cluster_expansion_pipeline_ = loadComputePipeline("GPUCullingPipeline", "stage4_cluster_expansion");
    occlusion_culling_pipeline_ = loadComputePipeline("GPUCullingPipeline", "stage5_occlusion_culling");
    compaction_pipeline_ = loadComputePipeline("GPUCullingPipeline", "stage6_compact_visible_list");
    indirect_command_pipeline_ = loadComputePipeline("GPUCullingPipeline", "stage7_build_indirect_commands");

    // Check if we have at least the basic GPU pipelines
    if (frustum_culling_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "Critical: Failed to create frustum culling pipeline" << std::endl;
        return false;
    }

//    std::cout << "GPU Culling pipelines created successfully (progressive filtering)" << std::endl;
    return true;
}

bool GPUCullingPipeline::CreateBuffers() {
    // Instance bounds buffer (bounding spheres) - triple buffered.
    // Skip pre-initialization: the staging→wgpuQueueWriteBuffer pattern in
    // a tight loop triggers an intermittent crash in Dawn's Metal backend
    // (the freed staging ptr from iter 0 gets reused by iter 1's malloc,
    // and Dawn's internal queue work races the free). RenderSceneSnapshot's
    // per-frame upload populates this buffer with real data before any cull
    // stage reads it; the first frame's transient garbage is acceptable.
    for (u32 i = 0; i < 3; i++) {
        auto& frame_res = frame_resources_[i];

        rhi::BufferDesc instanceBoundsDesc{};
        instanceBoundsDesc.size = sizeof(float) * 4 * config_.max_instances_per_dispatch; // center(3) + radius(1)
        instanceBoundsDesc.type = rhi::BufferType::Structured;
        instanceBoundsDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        instanceBoundsDesc.bindFlags = static_cast<u32>(rhi::ResourceUsage::ShaderResource) | static_cast<u32>(rhi::BufferUsageFlags::TransferDst);
        frame_res.instance_bounds_buffer = device_->CreateBuffer(instanceBoundsDesc);
    }

    // Create triple-buffered frame resources for Culling-Draw synchronization
    for (u32 i = 0; i < 3; i++) {
        auto& frame_res = frame_resources_[i];
        frame_res.frame_index = i;
        frame_res.in_use = false;

        // Instance visibility buffer (progressive filtering results)
        rhi::BufferDesc instanceVisDesc{};
        instanceVisDesc.size = sizeof(u32) * 4 * config_.max_instances_per_dispatch;
        instanceVisDesc.type = rhi::BufferType::Structured;
        instanceVisDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        instanceVisDesc.bindFlags = static_cast<u32>(rhi::ResourceUsage::UnorderedAccess) | static_cast<u32>(rhi::BufferUsageFlags::TransferDst);
        frame_res.instance_visibility_buffer = device_->CreateBuffer(instanceVisDesc);

        // Cluster visibility buffer (expanded from instances)
        // 🔥 FIX: Updated size to match new shader ClusterVisibility struct (48 bytes instead of 16)
        // Old: uint4 * max_clusters (16 bytes)
        // New: ClusterVisibility struct with center/radius (48 bytes)
        rhi::BufferDesc clusterVisDesc{};
        clusterVisDesc.size = sizeof(u32) * 12 * config_.max_clusters_per_dispatch;  // 48 bytes = 12 uints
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
        visibleListDesc.size = sizeof(u32) * config_.max_clusters_per_dispatch;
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
        // T4.6.5 part 35.3: struct is 276 bytes (3 m4x4 + v4 + 17 u32/float
        // after Part 35.2 added total_meshlet_count). Round up to 16-byte
        // alignment for Vulkan UBO requirements (288 bytes). Previous 272-byte
        // allocation caused memcpy to overflow by 4 bytes and WGSL reads of
        // _pad_cm1/_pad_cm2 were outside the descriptor range.
        constexpr u32 kCullingConstantsBufSize = 288;
        constantsDesc.size = kCullingConstantsBufSize;
        constantsDesc.type = rhi::BufferType::Constant;
        constantsDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        constantsDesc.bindFlags = static_cast<u32>(rhi::ResourceUsage::ConstantBuffer) | static_cast<u32>(rhi::BufferUsageFlags::TransferDst);
        frame_res.culling_constants_buffer = device_->CreateBuffer(constantsDesc);

//        std::cout << "[GPUCulling] Created frame_resources_[" << i << "] buffers" << std::endl;
    }

    // HZB texture for occlusion culling (shared)
    rhi::TextureDesc hizDesc{};
    hizDesc.size = {2048, 2048, 1};
    hizDesc.mipLevels = 1;
    hizDesc.arraySize = 1;
    hizDesc.format = rhi::DataFormat::D32_Float;
    hizDesc.type = rhi::TextureType::Texture2D;
    hizDesc.usage = rhi::TextureUsage::DepthStencil | rhi::TextureUsage::ShaderResource;
    hizDesc.memoryUsage = rhi::GPUMemoryUsage::Static;
    hiz_buffer_ = device_->CreateTexture(hizDesc);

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

    if (reset_buffers_pipeline_ != rhi::handles::INVALID_PIPELINE) {
        device_->DestroyPipeline(reset_buffers_pipeline_);
        reset_buffers_pipeline_ = rhi::handles::INVALID_PIPELINE;
    }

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
    
    // Destroy triple-buffered frame resources
    for (auto& frame_res : frame_resources_) {
        if (frame_res.instance_bounds_buffer != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(frame_res.instance_bounds_buffer);
            frame_res.instance_bounds_buffer = rhi::handles::INVALID_RESOURCE;
        }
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
    indirect_readback_idx_ = 0;
    indirect_readback_filled_ = 0;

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
    if (culling_descriptor_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        device_->DestroyDescriptorSetLayout(culling_descriptor_layout_);
        culling_descriptor_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    }
    if (culling_pipeline_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
        device_->DestroyPipelineLayout(culling_pipeline_layout_);
        culling_pipeline_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
    }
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
    execute_call_count_ = 0;
    basic_descriptor_sets_created_ = false;
    bound_geometry_ = {};
    hzb_bindings_updated_ = false;
    matrix_print_count_ = 0;
    warned_streaming_constants_invalid_ = false;

    device_ = nullptr;
    initialized_ = false;
}

static u32 callCount = 0;  // T4.6.5 part 30.2: legacy file-scope static kept for debug-log only — production state is execute_call_count_ member.

bool GPUCullingPipeline::Execute(rhi::RHICommandBuffer* cmdBuffer,
                 const RenderSceneSnapshot& snapshot,
                 const math::m4x4& viewMatrix,
                 const math::m4x4& projectionMatrix,
                 NaniteStreamingManager* streamingManager,
                 u32 bufferIndex) {
    if (execute_call_count_ == 0) {//        std::cout << "[GPUCulling] GPU Progressive Filtering Execute called, initialized_=" << initialized_ << std::endl;
    }
    ++execute_call_count_;
    callCount = execute_call_count_;  // mirror for any debug-log reads; remove after Part 30 cleanup.

    if (!initialized_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Not initialized" << std::endl;
        return false;
    }

    // [PassDebugView 排查] PRIMAL_CULL_FORCEPASS=1 强制全部 cluster 通过剔除
    // （A/B：区分"剔除输出空"与"GBuffer 写入故障"）。
    if (const char* e = std::getenv("PRIMAL_CULL_FORCEPASS"); e && e[0] == '1') {
        force_pass_all_debug_ = true;
    }

    if (!config_.enable_gpu_culling) {
        if (execute_call_count_ == 1) {
//            std::cout << "[GPUCulling] GPU culling disabled, skipping" << std::endl;
        }
        return true;
    }

    // CRITICAL FIX: Use the pre-calculated buffer index directly instead of recalculating
    // This ensures synchronization with BuildRenderGraph and other systems
    current_frame_resource_ = bufferIndex;

    // 🔥 CRITICAL: Check if HZB system became ready and update bindings if needed
    // This fixes the issue where descriptor sets are created before HZB is ready
    if (!hzb_bindings_updated_ && hzb_system_ && hzb_system_->IsReady()) {
//        std::cout << "[GPUCulling] HZB system became ready at call #" << execute_call_count_ << ", updating bindings..." << std::endl;
        if (UpdateHZBBindings()) {
            hzb_bindings_updated_ = true;
//            std::cout << "[GPUCulling] HZB bindings updated successfully!" << std::endl;
        } else {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] Failed to update HZB bindings" << std::endl;
        }
    }

    // Reduce spam: only print first 5 calls
    if (execute_call_count_ <= 5) {
        // std::cout << "[GPUCulling] Execute call #" << execute_call_count_ << " using buffer_index=" << bufferIndex << " (resource " << current_frame_resource_ << ")" << std::endl;
    }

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

    if (instanceCount == 0 || clusterCount == 0) {
        results_.visible_instance_count = 0;
        results_.visible_cluster_count = 0;
        return true;
    }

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

    // Double check counts to prevent buffer overflows that cause flickering/hangs
    const u32 safeInstanceCount = std::min(instanceCount, config_.max_instances_per_dispatch);
    const u32 safeClusterCount = std::min(clusterCount, config_.max_clusters_per_dispatch);

    // T4.6.5 part 35.4 diagnostic: capture cull-time state every 30 frames to
    // narrow down "pillars/cloth missing in mid-frustum" symptom. Logs only on
    // Vulkan to avoid spam on Metal/Dawn where the issue isn't reported.
    if (vk_cull_diagnostics_enabled_ && device_->GetPlatform() == rhi::RHIPlatform::Vulkan) {
        static u32 diagCounter = 0;
        if ((diagCounter++ % 30) == 0) {
            const u32 totalMeshlets = gpuDrawPipeline_ ? gpuDrawPipeline_->GetTotalMeshletCount() : 0u;
            const bool hzbReady = hzb_system_ ? hzb_system_->IsReady() : false;
            PRIMAL_LOG_STREAM(Error, "Render") << "[CullDiag] frame=" << execute_call_count_
                      << " inst=" << safeInstanceCount << "/" << instanceCount
                      << " cluster=" << safeClusterCount << "/" << clusterCount
                      << " occ=" << (config_.enable_occlusion_culling ? 1 : 0)
                      << " force_pass=" << (force_pass_all_debug_ ? 1 : 0)
                      << " totalMeshlet=" << totalMeshlets
                      << " hzbReady=" << (hzbReady ? 1 : 0)
                      << " hzbBound=" << (hzb_bindings_updated_ ? 1 : 0)
                      << std::endl;
        }
    }

    // T4.6.5 part 35.4: drain previous frame's indirect_args readback. We
    // staged a copy last frame; the test loop's WaitForCompletion guarantees
    // the GPU has finished, so the staging slot is safe to map.
    if (vk_cull_diagnostics_enabled_ && device_->GetPlatform() == rhi::RHIPlatform::Vulkan &&
        indirect_readback_filled_ >= 1 &&
        execute_call_count_ >= 2) {
        const u32 readSlot = (indirect_readback_idx_ + (3 - indirect_readback_filled_)) % 3;
        if (indirect_readback_staging_[readSlot] != rhi::handles::INVALID_RESOURCE) {
            const u32* mapped = static_cast<const u32*>(device_->MapBuffer(indirect_readback_staging_[readSlot]));
            if (mapped) {
                // Layout: [vertex_count, instance_count, first_vertex, first_instance]
                static u32 visibleCounter = 0;
                if ((visibleCounter++ % 30) == 0) {
                    PRIMAL_LOG_STREAM(Error, "Render") << "[CullDiag] gpu_post_cull visible=" << mapped[1]
                              << "/" << safeClusterCount
                              << " vertex_count=" << mapped[0] << std::endl;
                }
                device_->UnmapBuffer(indirect_readback_staging_[readSlot]);
            }
        }
    }

    if (execute_call_count_ == 1) {
        // std::cout << "[GPUCulling] Camera parameters:" << std::endl;
        // std::cout << "  Camera position: " << cameraPos.x << ", " << cameraPos.y << ", " << cameraPos.z << std::endl;
        // std::cout << "  Instance count: " << instanceCount << " (safe: " << safeInstanceCount << ")" << std::endl;
        // std::cout << "  Cluster count: " << clusterCount << " (safe: " << safeClusterCount << ")" << std::endl;
        // std::cout << "  Using frame_resources_[" << current_frame_resource_ << "] for triple buffering" << std::endl;
    }

    // Fill instance bounds buffer with actual geometry data
    if (current_frame_res.instance_bounds_buffer != rhi::handles::INVALID_RESOURCE) {
        // Map the buffer and fill with bounding spheres for each instance
        void* mapped = device_->MapBuffer(current_frame_res.instance_bounds_buffer);
        if (mapped) {
            struct BoundingSphere {
                math::v3 center;
                float radius;
            };

            BoundingSphere* bounds = static_cast<BoundingSphere*>(mapped);

            // For each instance, get its geometry bounds
            for (u32 i = 0; i < safeInstanceCount; ++i) {
                // Get instance data to find which geometry it uses
                const auto& instanceData = snapshot.GetInstanceData();
                if (i < instanceData.size()) {
                    // Get geometry ID from instance data
                    id::id_type geometryId = instanceData[i].geometry_id;

                    // Get the Nanite resource for this geometry
                    auto& resource_manager = nanite::NaniteResourceManager::Get();
                    nanite::NaniteRuntimeResource* resource = resource_manager.GetOrCreateResource(geometryId);

                    // [PassDebugView 排查] mesh 数据完整性（resource/gpu_mesh/bounds 来源）。
                    if (callCount <= 2 && i < 6) {
                        const f32* bmin = (resource && resource->gpu_mesh) ? resource->gpu_mesh->GetBoundsMin() : nullptr;
                        const f32* bmax = (resource && resource->gpu_mesh) ? resource->gpu_mesh->GetBoundsMax() : nullptr;
                        PRIMAL_LOG_STREAM(Info, "Render")
                            << "[CullBounds] inst=" << i
                            << " geom=" << geometryId
                            << " resource=" << (resource ? "ok" : "null")
                            << " gpu_mesh=" << ((resource && resource->gpu_mesh) ? "ok" : "null")
                            << " bounds=" << ((bmin && bmax) ? "ok" : "null")
                            << " center=(" << math::elem(instanceData[i].world_matrix, 3, 0) << ","
                            << math::elem(instanceData[i].world_matrix, 3, 1) << ","
                            << math::elem(instanceData[i].world_matrix, 3, 2) << ")" << std::endl;
                    }

                    if (resource && resource->gpu_mesh) {
                        // Get actual mesh bounds
                        const f32* boundsMin = resource->gpu_mesh->GetBoundsMin();
                        const f32* boundsMax = resource->gpu_mesh->GetBoundsMax();

                        // 🔥 CRITICAL FIX: Validate bounds data before using
                        if (boundsMin && boundsMax) {
                            // Calculate bounding sphere from AABB
                            math::v3 minPoint{boundsMin[0], boundsMin[1], boundsMin[2]};
                            math::v3 maxPoint{boundsMax[0], boundsMax[1], boundsMax[2]};
                            math::v3 center = (minPoint + maxPoint) * 0.5f;
                            math::v3 extent = maxPoint - minPoint;
                            float radius = std::sqrt(extent.x * extent.x + extent.y * extent.y + extent.z * extent.z) * 0.5f;

                            // 🔥 CRITICAL FIX: Validate calculated bounds
                            if (std::isnan(radius) || std::isinf(radius) || radius < 0.0f) {
                                radius = 1.0f; // Fallback to safe radius
                            }

                            // Transform to world space using instance transform
                            math::v4 worldCenter4 = instanceData[i].world_matrix * math::v4{center.x, center.y, center.z, 1.0f};
                            bounds[i].center = math::v3{worldCenter4.x, worldCenter4.y, worldCenter4.z};

                            // 🔥 CRITICAL FIX: Validate center position
                            if (std::isnan(bounds[i].center.x) || std::isinf(bounds[i].center.x)) {
                                bounds[i].center.x = 0.0f;
                            }
                            if (std::isnan(bounds[i].center.y) || std::isinf(bounds[i].center.y)) {
                                bounds[i].center.y = 0.0f;
                            }
                            if (std::isnan(bounds[i].center.z) || std::isinf(bounds[i].center.z)) {
                                bounds[i].center.z = 0.0f;
                            }

                            // Scale radius by the maximum scale factor from the transform matrix
                            math::v3 col0{math::elem(instanceData[i].world_matrix, 0, 0),
                                            math::elem(instanceData[i].world_matrix, 0, 1),
                                            math::elem(instanceData[i].world_matrix, 0, 2)};
                            math::v3 col1{math::elem(instanceData[i].world_matrix, 1, 0),
                                            math::elem(instanceData[i].world_matrix, 1, 1),
                                            math::elem(instanceData[i].world_matrix, 1, 2)};
                            math::v3 col2{math::elem(instanceData[i].world_matrix, 2, 0),
                                            math::elem(instanceData[i].world_matrix, 2, 1),
                                            math::elem(instanceData[i].world_matrix, 2, 2)};
                            float scale0 = std::sqrt(col0.x * col0.x + col0.y * col0.y + col0.z * col0.z);
                            float scale1 = std::sqrt(col1.x * col1.x + col1.y * col1.y + col1.z * col1.z);
                            float scale2 = std::sqrt(col2.x * col2.x + col2.y * col2.y + col2.z * col2.z);
                            float maxScale = std::max({scale0, scale1, scale2});

                            // 🔥 CRITICAL FIX: Validate scale values
                            if (std::isnan(maxScale) || std::isinf(maxScale) || maxScale < 0.0f) {
                                maxScale = 1.0f; // Fallback to safe scale
                            }

                            bounds[i].radius = radius * maxScale;

                            // Final validation of the resulting radius
                            if (std::isnan(bounds[i].radius) || std::isinf(bounds[i].radius) || bounds[i].radius < 0.001f) {
                                bounds[i].radius = 1.0f; // Ensure minimum safe radius
                            }
                        } else {
                            // Fallback to default bounds if mesh bounds are invalid
                            bounds[i].center = math::v3{0.0f, 0.0f, 0.0f};
                            bounds[i].radius = 1.0f;
                        }
                    } else {
                        // Fallback to default bounds if no mesh data
                        bounds[i].center = math::v3{0.0f, 0.0f, 0.0f};
                        bounds[i].radius = 1.0f;
                    }
                } else {
                    bounds[i].center = math::v3{0.0f, 0.0f, 0.0f};
                    bounds[i].radius = 1.0f;
                }
            }

            device_->UnmapBuffer(current_frame_res.instance_bounds_buffer);
            if (callCount == 1) {
                // std::cout << "[GPUCulling] Filled instance bounds buffer for " << instanceCount << " instances" << std::endl;

                // DEBUG: Print first few bounds to verify data
                // std::cout << "[GPUCulling] DEBUG - First 3 instance bounds:" << std::endl;
                // for (u32 i = 0; i < 3 && i < instanceCount; i++) {
                //     std::cout << "  Instance " << i << ": center=("
                //               << bounds[i].center.x << "," << bounds[i].center.y << "," << bounds[i].center.z
                //               << "), radius=" << bounds[i].radius << std::endl;
                // }
            }
        }
    }

    // Publish host-written bounds and staging data. Snapshot destinations are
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

    // The first snapshot supplies the initial storage bindings.
    if (!basic_descriptor_sets_created_) {
        if (!CreateDescriptorSets(snapshot)) return false;
        basic_descriptor_sets_created_ = true;
    }
    // All three descriptors may refer to an older meshlet/cluster-map pair after an
    // instance is inserted or removed. The submitted slots are updated on their own fences.
    const auto meshlets = gpuDrawPipeline_ ? gpuDrawPipeline_->GetGlobalMeshletBuffer() : rhi::handles::INVALID_RESOURCE;
    const auto clusterMap = gpuDrawPipeline_ ? gpuDrawPipeline_->GetClusterMapBuffer() : rhi::handles::INVALID_RESOURCE;
    const std::array<rhi::ResourceHandle, 4> geometry{
        snapshot.GetInstanceBuffer(), snapshot.GetClusterRefBuffer(),
        meshlets == rhi::handles::INVALID_RESOURCE ? placeholder_meshlet_buffer_ : meshlets,
        clusterMap == rhi::handles::INVALID_RESOURCE ? placeholder_meshlet_buffer_ : clusterMap};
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
    if (!UpdateCullingDescriptorSet(snapshot, viewMatrix, projectionMatrix, viewProjection, cameraPos, bufferIndex)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Failed to update culling constants" << std::endl;
        return false;
    }

    // These two outputs change roles between compute and the indirect draw.
    cmdBuffer->RequireBufferState(current_frame_res.visible_cluster_list_buffer, rhi::ResourceState::UnorderedAccess);
    cmdBuffer->RequireBufferState(current_frame_res.indirect_args_buffer, rhi::ResourceState::UnorderedAccess);

    // === STAGE 0: Reset All Buffers (GPU-side cleanup) ===
    // CRITICAL FIX: Run EVERY frame to prevent stale data and counter sync issues
    // GPU-side reset avoids CPU-GPU synchronization conflicts
    // if (frameIndex == 0) {
    //     std::cout << "[GPUCulling] Stage0: GPU Buffer Reset (EVERY FRAME)" << std::endl;
    // }
    if (!Stage0_ResetBuffers(cmdBuffer, snapshot, bufferIndex)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 0 failed" << std::endl;
        return false;
    }

    // === STAGE 1: Instance Frustum Culling ===
    // if (frameIndex == 0) {
    //     std::cout << "[GPUCulling] Stage1: GPU Instance Frustum Culling (" << safeInstanceCount << " instances)" << std::endl;
    // }
    
    // Safety check for instance count
    if (safeInstanceCount > config_.max_instances_per_dispatch) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] CRITICAL ERROR: Instance count (" << safeInstanceCount 
                  << ") exceeds max buffer capacity (" << config_.max_instances_per_dispatch << ")" << std::endl;
        return false;
    }
    
    // [PassDebugView 排查] stage1 视锥判据 CPU 复算（精确镜像
    // EngineTest/shaders/GPUCullingPipeline.metal stage1 的近平面 + 侧平面
    // 分支，输入 = snapshot InstanceData 的 bounds 字段，即 GPU 实际消费值）。
    if (callCount <= 2) {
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
        // 与 UpdateCullingConstants 相同的投影实测法（列主序索引同上）
        auto clipDepthP = [&projectionMatrix](float z) {
            const float zc = math::elem(projectionMatrix, 2, 2) * z + math::elem(projectionMatrix, 3, 2);
            const float wc = math::elem(projectionMatrix, 2, 3) * z + math::elem(projectionMatrix, 3, 3);
            return (wc > 1e-6f) ? (zc / wc) : -1.0f;
        };
        const float dPlus = clipDepthP(1.0f), dMinus = clipDepthP(-1.0f);
        const float fwdSign = (dPlus >= 0.0f && dPlus <= 1.0f && !(dMinus >= 0.0f && dMinus <= 1.0f)) ? 1.0f : -1.0f;
        for (u32 i = 0; i < safeInstanceCount && i < 6; ++i) {
            const math::v3 c = insts[i].bounds_center;
            const float r = insts[i].bounds_radius;
            const math::v4 vc = viewMatrix * math::v4{c.x, c.y, c.z, 1.0f};
            const float viewZ = vc.z * fwdSign; // 统一"前方为正"
            const bool nearCull = (viewZ + r) < 0.0f;
            const bool farCull = (viewZ > 1000.0f + r); // far_plane 与 UpdateCullingConstants 的 1000 硬编码一致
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

    if (!Stage1_FrustumCulling(cmdBuffer, snapshot, viewProjection, bufferIndex)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 1 failed" << std::endl;
        return false;
    }

    // === STAGE 2: Distance & Small Object Culling ===
    if(false)
    {
        if (config_.enable_small_object_culling) {
            if (!Stage2_DistanceCulling(cmdBuffer, snapshot, bufferIndex)) {
                PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 2 failed" << std::endl;
                return false;
            }
        }
    }

    // === STAGE 3: LOD Selection ===
    if(false)
    {
        if (config_.enable_lod_selection) {
            if (!Stage3_LODSelection(cmdBuffer, snapshot, viewMatrix, cameraPos, bufferIndex)) {
                PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 3 failed" << std::endl;
                return false;
            }
        }
    }

    // === STAGE 4: Cluster Expansion ===
    if (!Stage4_ClusterExpansion(cmdBuffer, snapshot, bufferIndex)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 4 failed" << std::endl;
        return false;
    }
    if (lumencompare::enabled && std::getenv("LUMEN_COMPARE_CULL_STAGES")) {
        lumencompare::Output(device_, cmdBuffer, "Culling.AfterExpansion", "cluster-visibility", current_frame_res.cluster_visibility_buffer, true);
        lumencompare::Output(device_, cmdBuffer, "Culling.AfterExpansion", "cluster-counter", current_frame_res.cluster_visibility_counter_buffer, true);
    }

    // === STAGE 5: Occlusion Culling (HZB) ===
    const bool occlusionEnabled = config_.enable_occlusion_culling &&
        hzb_system_ && hzb_system_->HasValidHistory();
    if (occlusionEnabled) {
        if (!Stage5_OcclusionCulling(cmdBuffer, snapshot, bufferIndex)) {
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
    if (!Stage6_Compaction(cmdBuffer, snapshot, bufferIndex)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 6 failed" << std::endl;
        return false;
    }

    // === STAGE 7: Build Indirect Commands ===
    // if (frameIndex == 0) {
    //     std::cout << "[GPUCulling] Stage7: GPU Build Indirect Commands" << std::endl;
    // }
    if (!Stage7_BuildIndirectCommands(cmdBuffer, snapshot, bufferIndex)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "GPUCullingPipeline: Stage 7 failed" << std::endl;
        return false;
    }

    // The vertex shader indexes the compacted list while DrawIndirect reads the args.
    cmdBuffer->RequireBufferState(current_frame_res.visible_cluster_list_buffer, rhi::ResourceState::ShaderResource);
    cmdBuffer->RequireBufferState(current_frame_res.indirect_args_buffer, rhi::ResourceState::IndirectArgument);
    cmdBuffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::DrawIndirect | rhi::PipelineStage::VertexShader,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::IndirectCommandRead | rhi::AccessFlag::ShaderRead
    );

    // === GPU TO CPU COPY FOR DEBUGGING ===
    // Copy instance visibility from GPU buffer to CPU readback buffer
    // NOTE: This functionality has been replaced by triple-buffered debug buffers
    // if (current_frame_res.instance_visibility_buffer != rhi::handles::INVALID_RESOURCE &&
    //     debug_readback_buffer_ != rhi::handles::INVALID_RESOURCE) {
    //     u32 copySize = sizeof(u32) * 4 * safeInstanceCount; // InstanceVisibility struct size
    //     cmdBuffer->CopyBuffer(current_frame_res.instance_visibility_buffer, debug_readback_buffer_, 0, 0, copySize);
    //     results_.needs_readback = true;
    // }

    // T4.6.5 part 35.4: schedule indirect_args readback. Stage7 wrote
    // visible_count into indirect_commands[1] on the GPU. indirect_args is
    // GPU-only on Vulkan, so we copy to a host-visible staging slot and read
    // the previous frame's slot at the top of the next Execute().
    if (vk_cull_diagnostics_enabled_ && device_->GetPlatform() == rhi::RHIPlatform::Vulkan &&
        current_frame_res.indirect_args_buffer != rhi::handles::INVALID_RESOURCE &&
        indirect_readback_staging_[indirect_readback_idx_] != rhi::handles::INVALID_RESOURCE) {
        cmdBuffer->CopyBuffer(current_frame_res.indirect_args_buffer,
                              indirect_readback_staging_[indirect_readback_idx_],
                              0, 0, 16);
        indirect_readback_idx_ = (indirect_readback_idx_ + 1) % 3;
        if (indirect_readback_filled_ < 3) ++indirect_readback_filled_;
    }

    // Set buffers for GPU-driven draw pipeline using current frame resource
    results_.indirect_args_buffer = current_frame_res.indirect_args_buffer;
    results_.visible_cluster_list_buffer = current_frame_res.visible_cluster_list_buffer;
    results_.instance_visibility_buffer = current_frame_res.instance_visibility_buffer;
    results_.cluster_visibility_buffer = current_frame_res.cluster_visibility_buffer;

    // NOTE: Actual visibility counts will be determined by GPU atomic counter
    // These are maximum possible values - actual counts depend on GPU culling results
    results_.visible_instance_count = safeInstanceCount;
    results_.visible_cluster_count = safeClusterCount;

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
        if (gpuDrawPipeline_) {
            Copy("input-meshlets", gpuDrawPipeline_->GetGlobalMeshletBuffer());
            Copy("input-cluster-map", gpuDrawPipeline_->GetClusterMapBuffer());
        }
        const auto directory = std::filesystem::path(std::getenv("LUMEN_COMPARE_DIR")) /
            ("frame-" + std::to_string(lumencompare::ordinal));
        std::filesystem::create_directories(directory);
        std::ofstream meta(directory / "culling.json");
        meta << "{\"ordinal\":" << lumencompare::ordinal << ",\"execute_call\":" << execute_call_count_
             << ",\"slot\":" << current_frame_resource_ << ",\"instances\":" << safeInstanceCount
             << ",\"cluster_refs\":" << safeClusterCount << ",\"meshlets_before_draw\":"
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

bool GPUCullingPipeline::Stage0_ResetBuffers(rhi::RHICommandBuffer* cmdBuffer,
                                             const RenderSceneSnapshot& snapshot,
                                             u32 bufferIndex) {
    if (reset_buffers_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] Reset buffers pipeline not available" << std::endl;
        return false;
    }

    const u32 instanceCount = snapshot.GetInstanceCount();
    if (instanceCount == 0) {
        return true; // Nothing to reset
    }

    // Bind compute pipeline and descriptor sets
    cmdBuffer->BindComputePipeline(reset_buffers_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = GetCurrentFrameDescriptorSet(bufferIndex);
    if (current_descriptor_set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        const rhi::DescriptorSetHandle descriptor_sets[] = { current_descriptor_set };
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, descriptor_sets,
                                       0, nullptr);
    }

    // Calculate dispatch size: need enough threads to cover MAX_CLUSTERS
    // Each thread group has 64 threads, so we need ceil(MAX_CLUSTERS / 64) groups
    // CRITICAL: Ensure we clear enough range! Using a fixed large number to be safe.
    // Sometimes max_clusters_per_dispatch might be smaller than actual clusters if config changed.
    const u32 maxClustersToClear = std::max(config_.max_clusters_per_dispatch, snapshot.GetClusterRefCount());
    const u32 maxInstancesToClear = std::max(config_.max_instances_per_dispatch, snapshot.GetInstanceCount());
    u32 threadGroups = (std::max(maxClustersToClear, maxInstancesToClear) + 63) / 64;

    // if (frameIndex == 0) {
    //     std::cout << "[GPUCulling] Stage0: Dispatching " << threadGroups
    //               << " thread groups to clear " << maxClustersToClear
    //               << " cluster entries + " << maxInstancesToClear << " instance entries" << std::endl;
    // }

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

bool GPUCullingPipeline::Stage1_FrustumCulling(rhi::RHICommandBuffer* cmdBuffer,
                                               const RenderSceneSnapshot& snapshot,
                                               const math::m4x4& viewProjection,
                                               u32 bufferIndex) {
    if (frustum_culling_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] Frustum culling pipeline not available" << std::endl;
        return false;
    }

    const u32 instanceCount = snapshot.GetInstanceCount();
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

    rhi::DescriptorSetHandle current_descriptor_set = GetCurrentFrameDescriptorSet(bufferIndex);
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
    // Let's look at how UpdateCullingConstants works - it uses frame_resources_[...].culling_constants_buffer.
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
    
    if (callCount == 1) {
//        std::cout << "[GPUCulling] CompactResults called: visible_clusters=" << results_.visible_cluster_count << std::endl;
    }

    auto& current_frame_res = frame_resources_[current_frame_resource_];
    results_.indirect_args_buffer = current_frame_res.indirect_args_buffer;
    results_.instance_visibility_buffer = current_frame_res.instance_visibility_buffer;
    results_.cluster_visibility_buffer = current_frame_res.cluster_visibility_buffer;
    results_.visible_cluster_list_buffer = current_frame_res.visible_cluster_list_buffer;

    if (results_.visible_cluster_count == 0) {
        if (callCount == 1) {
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
    if (callCount == 1) {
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
            
            if (callCount == 1) {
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
bool GPUCullingPipeline::CreateDescriptorSets(const RenderSceneSnapshot& snapshot) {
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

        // Set up all bindings for this frame's descriptor set
        auto& frame_res = frame_resources_[i];
        rhi::WriteDescriptorSet writes[13];  // T4.6.5 part 35.2: bumped from 12 to 13 (added cluster_map)
        rhi::DescriptorBufferInfo bufferInfos[13];  // T4.6.5 part 35.2: bumped from 12 to 13
        rhi::DescriptorImageInfo imageInfo;
        u32 writeCount = 0;

        // Binding 0: Instance data
        bufferInfos[writeCount].buffer = snapshot.GetInstanceBuffer();
        bufferInfos[writeCount].offset = 0;
        bufferInfos[writeCount].range = ~0ull;
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 0;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[writeCount].bufferInfo = &bufferInfos[writeCount];
        writeCount++;

        // Binding 1: Instance visibility (frame-specific)
        bufferInfos[writeCount].buffer = frame_res.instance_visibility_buffer;
        bufferInfos[writeCount].offset = 0;
        bufferInfos[writeCount].range = ~0ull;
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 1;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[writeCount].bufferInfo = &bufferInfos[writeCount];
        writeCount++;

        // Binding 2: Culling constants (frame-specific)
        // WGSL uniform structs are padded to a 16-byte multiple; CullingConstants
        // T4.6.5 part 35.3: descriptor range matches the 288-byte buffer
        // allocation. WGSL CullingUniforms has 21 fields (3 mat4 + 1 vec4 +
        // 17 u32/float) = 276 bytes; 16-byte aligned → 288.
        bufferInfos[writeCount].buffer = frame_res.culling_constants_buffer;
        bufferInfos[writeCount].offset = 0;
        bufferInfos[writeCount].range = 288;
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 2;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::UniformBuffer;
        writes[writeCount].bufferInfo = &bufferInfos[writeCount];
        writeCount++;

        // Binding 3: Cluster reference
        bufferInfos[writeCount].buffer = snapshot.GetClusterRefBuffer();
        bufferInfos[writeCount].offset = 0;
        bufferInfos[writeCount].range = ~0ull;
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 3;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[writeCount].bufferInfo = &bufferInfos[writeCount];
        writeCount++;

        // Binding 4: Cluster visibility (frame-specific)
        bufferInfos[writeCount].buffer = frame_res.cluster_visibility_buffer;
        bufferInfos[writeCount].offset = 0;
        bufferInfos[writeCount].range = ~0ull;
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 4;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[writeCount].bufferInfo = &bufferInfos[writeCount];
        writeCount++;

        // Binding 5: Visible counter (frame-specific)
        bufferInfos[writeCount].buffer = frame_res.visible_counter_buffer;
        bufferInfos[writeCount].offset = 0;
        bufferInfos[writeCount].range = sizeof(u32);
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 5;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[writeCount].bufferInfo = &bufferInfos[writeCount];
        writeCount++;

        // Binding 6: Visible cluster list (frame-specific)
        bufferInfos[writeCount].buffer = frame_res.visible_cluster_list_buffer;
        bufferInfos[writeCount].offset = 0;
        bufferInfos[writeCount].range = ~0ull;
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 6;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[writeCount].bufferInfo = &bufferInfos[writeCount];
        writeCount++;

        // Binding 7: Indirect commands (frame-specific)
        bufferInfos[writeCount].buffer = frame_res.indirect_args_buffer;
        bufferInfos[writeCount].offset = 0;
        bufferInfos[writeCount].range = sizeof(u32) * 5;
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 7;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[writeCount].bufferInfo = &bufferInfos[writeCount];
        writeCount++;

        // Binding 8: HZB texture
        // Use HZBSystem's texture if available, otherwise fall back to internal hiz_buffer_
        rhi::ResourceHandle hzbTexture = hiz_buffer_;
        if (hzb_system_ && hzb_system_->IsReady()) {
            hzbTexture = hzb_system_->GetHZBTexture();
            if (hzbTexture == rhi::handles::INVALID_RESOURCE) {
//                std::cout << "[GPUCulling] HZBSystem texture invalid, falling back to internal buffer" << std::endl;
                hzbTexture = hiz_buffer_;
            } else {
//                std::cout << "[GPUCulling] Frame " << i << ": Using HZBSystem texture " << hzbTexture << std::endl;
            }
        } else {
//            std::cout << "[GPUCulling] Frame " << i << ": HZB system not ready, using fallback buffer" << std::endl;
        }

        imageInfo.imageView = hzbTexture;
        imageInfo.imageLayout = rhi::ResourceState::ShaderResource;
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 8;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::SampledImage;
        writes[writeCount].imageInfo = &imageInfo;
        writeCount++;

        // Binding 9: Cluster visibility counter (frame-specific) - NEW
        bufferInfos[writeCount].buffer = frame_res.cluster_visibility_counter_buffer;
        bufferInfos[writeCount].offset = 0;
        bufferInfos[writeCount].range = sizeof(u32);
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 9;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[writeCount].bufferInfo = &bufferInfos[writeCount];
        writeCount++;

        // Binding 10 is not part of the Dawn layout: its WGSL does not use it.
        if (device_->GetPlatform() != rhi::RHIPlatform::Dawn) {
        bufferInfos[writeCount].buffer = culling_debug_buffers_[i];
        bufferInfos[writeCount].offset = 0;
        bufferInfos[writeCount].range = sizeof(prism::graphics::nanite::CullingDebugData) * MAX_DEBUG_ENTRIES;
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 10;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[writeCount].bufferInfo = &bufferInfos[writeCount];
        writeCount++;
        }

        // Binding 11: Global meshlet buffer (for Normal Cone backface culling) - CRITICAL: Always bind
        auto global_meshlet_buffer = gpuDrawPipeline_ ? gpuDrawPipeline_->GetGlobalMeshletBuffer() : rhi::handles::INVALID_RESOURCE;
        if (global_meshlet_buffer == rhi::handles::INVALID_RESOURCE) {
            // Create a placeholder buffer if meshlet buffer is not available yet
            // This prevents Metal validation errors while waiting for meshlet buffer to be ready
            // T4.6.5 part 30.2: converted to placeholder_meshlet_buffer_ member for cross-test cleanup.
            if (placeholder_meshlet_buffer_ == rhi::handles::INVALID_RESOURCE) {
                rhi::BufferDesc placeholderDesc{};
                placeholderDesc.size = sizeof(float) * 16; // Minimal valid buffer size
                placeholderDesc.type = rhi::BufferType::Structured;
                placeholderDesc.memoryUsage = rhi::GPUMemoryUsage::Static;
                placeholderDesc.bindFlags = static_cast<u32>(rhi::ResourceUsage::ShaderResource);
                placeholder_meshlet_buffer_ = device_->CreateBuffer(placeholderDesc);
//                std::cout << "[GPUCulling] Created placeholder meshlet buffer for binding 11" << std::endl;
            }
            global_meshlet_buffer = placeholder_meshlet_buffer_;
        }

        bufferInfos[writeCount].buffer = global_meshlet_buffer;
        bufferInfos[writeCount].offset = 0;
        bufferInfos[writeCount].range = ~0ull; // Use full range for both real and placeholder buffers
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 11;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[writeCount].bufferInfo = &bufferInfos[writeCount];
        writeCount++;

        // T4.6.5 part 35.2: Binding 12: cluster_map (flatClusterID → globalMeshletIndex).
        // Critical for per-cluster bounds in Stage4. Falls back to placeholder
        // (same as binding 11) when GPUDrivenDrawPipeline hasn't populated it
        // yet — Stage4 shader detects OOB via total_meshlet_count uniform
        // and falls back to instance bounds.
        auto cluster_map_buffer = gpuDrawPipeline_ ? gpuDrawPipeline_->GetClusterMapBuffer() : rhi::handles::INVALID_RESOURCE;
        if (cluster_map_buffer == rhi::handles::INVALID_RESOURCE) {
            if (placeholder_meshlet_buffer_ == rhi::handles::INVALID_RESOURCE) {
                rhi::BufferDesc placeholderDesc{};
                placeholderDesc.size = sizeof(float) * 16;
                placeholderDesc.type = rhi::BufferType::Structured;
                placeholderDesc.memoryUsage = rhi::GPUMemoryUsage::Static;
                placeholderDesc.bindFlags = static_cast<u32>(rhi::ResourceUsage::ShaderResource);
                placeholder_meshlet_buffer_ = device_->CreateBuffer(placeholderDesc);
            }
            cluster_map_buffer = placeholder_meshlet_buffer_;
        }

        bufferInfos[writeCount].buffer = cluster_map_buffer;
        bufferInfos[writeCount].offset = 0;
        bufferInfos[writeCount].range = ~0ull;
        writes[writeCount].dstSet = culling_descriptor_sets_[i];
        writes[writeCount].dstBinding = 12;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[writeCount].bufferInfo = &bufferInfos[writeCount];
        writeCount++;

        device_->UpdateDescriptorSets(writeCount, writes);
        // std::cout << "[GPUCulling] Created and configured descriptor set for frame " << i << std::endl;
    }
    return true;
}

// Update culling constants data for current frame
bool GPUCullingPipeline::UpdateCullingConstants(u32 frame_index, const CullingConstants& constants) {
    auto& current_frame_res = frame_resources_[current_frame_resource_];
    if (current_frame_res.culling_constants_buffer != rhi::handles::INVALID_RESOURCE) {
        void* mapped = device_->MapBuffer(current_frame_res.culling_constants_buffer);
        if (mapped) {
            // T4.6.5 part 35.3: struct sizeof on Apple is 288 bytes (m4x4
            // alignment-16 forces trailing pad; field layout is 3*64 + 16 +
            // 17*4 = 276, padded to 288). Buffer allocation is also 288, so
            // the memcpy covers the full struct.
            constexpr u32 kStructBytes = sizeof(CullingConstants);
            constexpr u32 kBufBytes = 288;
            static_assert(kStructBytes == 288, "CullingConstants layout changed");
            memcpy(mapped, &constants, kStructBytes);
            // Defensive: if struct ever shrinks, zero the trailing bytes.
            if (kBufBytes > kStructBytes) {
                memset(static_cast<u8*>(mapped) + kStructBytes, 0, kBufBytes - kStructBytes);
            }
            device_->UnmapBuffer(current_frame_res.culling_constants_buffer);
            return true;
        }
    }
    return false;
}

// Update culling data and call update constants
bool GPUCullingPipeline::UpdateCullingDescriptorSet(const RenderSceneSnapshot& snapshot,
                                                   const math::m4x4& view_matrix,
                                                   const math::m4x4& projection_matrix,
                                                   const math::m4x4& view_projection,
                                                   const math::v3& camera_position,
                                                   u32 frame_index) {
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
    constants.enable_occlusion_culling = config_.enable_occlusion_culling &&
        hzb_system_ && hzb_system_->HasValidHistory() ? 1 : 0;
    constants.enable_lod_selection = config_.enable_lod_selection ? 1 : 0;
    constants.enable_small_object_culling = config_.enable_small_object_culling ? 1 : 0;
    constants.small_object_threshold = config_.small_object_threshold;
    constants.lod_bias = config_.lod_bias;
    constants.max_lod_levels = config_.max_lod_levels;
    constants.instance_count = std::min(snapshot.GetInstanceCount(), config_.max_instances_per_dispatch);
    constants.cluster_count = std::min(snapshot.GetClusterRefCount(), config_.max_clusters_per_dispatch);
    constants.force_pass_all = force_pass_all_debug_ ? 1u : 0u;
    constants.enable_debug_output = 1;
    // T4.6.5 part 35.2: per-cluster bounds OOB guard. 0 on first frame
    // (gpuDraw hasn't run yet) — Stage4 falls back to instance bounds.
    constants.total_meshlet_count = gpuDrawPipeline_ ? gpuDrawPipeline_->GetTotalMeshletCount() : 0u;
    // view_forward_sign 已在本函数上方（near/far 赋值处）按投影矩阵算出；
    // 勿在此处清零覆盖。
    constants._pad_cm1 = 0;
    constants._pad_cm2 = 0;

    // DEBUG: Print struct data after assignment
    // std::cout << "[GPUCulling] DEBUG - CullingConstants data:" << std::endl;
    // std::cout << "  constants.camera_position: (" << constants.camera_position.x << ", " << constants.camera_position.y << ", " << constants.camera_position.z << ")" << std::endl;
    // std::cout << "  constants.frame_index: " << constants.frame_index << std::endl;
    // std::cout << "  constants.instance_count: " << constants.instance_count << std::endl;
    // std::cout << "  constants.cluster_count: " << constants.cluster_count << std::endl;
    // std::cout << "  constants.force_pass_all: " << constants.force_pass_all << std::endl;

    // Only update culling constants buffer every frame (descriptor sets are pre-configured)
    return UpdateCullingConstants(frame_index, constants);
}

// Additional stage implementations
bool GPUCullingPipeline::Stage2_DistanceCulling(rhi::RHICommandBuffer* cmdBuffer,
                                                const RenderSceneSnapshot& snapshot,
                                                u32 bufferIndex) {
    if (distance_culling_pipeline_ == rhi::handles::INVALID_PIPELINE) {
//        std::cout << "[GPUCulling] Distance culling pipeline not available, skipping" << std::endl;
        return true;
    }

    const u32 instanceCount = snapshot.GetInstanceCount();
    if (instanceCount == 0) return true;
    const u32 safeInstanceCount = std::min(instanceCount, config_.max_instances_per_dispatch);

    cmdBuffer->BindComputePipeline(distance_culling_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = GetCurrentFrameDescriptorSet(bufferIndex);
    if (current_descriptor_set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        const rhi::DescriptorSetHandle descriptor_sets[] = { current_descriptor_set };
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, descriptor_sets,
                                       0, nullptr);
    }

    u32 threadGroups = (safeInstanceCount + 63) / 64;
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
//        std::cout << "[GPUCulling] LOD selection pipeline not available, skipping" << std::endl;
        return true;
    }

    const u32 instanceCount = snapshot.GetInstanceCount();
    if (instanceCount == 0) return true;
    const u32 safeInstanceCount = std::min(instanceCount, config_.max_instances_per_dispatch);

    cmdBuffer->BindComputePipeline(lod_selection_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = GetCurrentFrameDescriptorSet(bufferIndex);
    if (current_descriptor_set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        const rhi::DescriptorSetHandle descriptor_sets[] = { current_descriptor_set };
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, descriptor_sets,
                                       0, nullptr);
    }

    u32 threadGroups = (safeInstanceCount + 63) / 64;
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
                                                 const RenderSceneSnapshot& snapshot,
                                                 u32 bufferIndex) {
    if (cluster_expansion_pipeline_ == rhi::handles::INVALID_PIPELINE) {
//        std::cout << "[GPUCulling] Cluster expansion pipeline not available, skipping" << std::endl;
        return true;
    }

    const u32 instanceCount = snapshot.GetInstanceCount();
    if (instanceCount == 0) return true;
    const u32 safeInstanceCount = std::min(instanceCount, config_.max_instances_per_dispatch);

    cmdBuffer->BindComputePipeline(cluster_expansion_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = GetCurrentFrameDescriptorSet(bufferIndex);
    if (current_descriptor_set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        const rhi::DescriptorSetHandle descriptor_sets[] = { current_descriptor_set };
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, descriptor_sets,
                                       0, nullptr);
    }

    u32 threadGroups = (safeInstanceCount + 63) / 64;
    cmdBuffer->Dispatch(threadGroups, 1, 1);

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

bool GPUCullingPipeline::Stage5_OcclusionCulling(rhi::RHICommandBuffer* cmdBuffer,
                                                 const RenderSceneSnapshot& snapshot,
                                                 u32 bufferIndex) {
    if (occlusion_culling_pipeline_ == rhi::handles::INVALID_PIPELINE) {
//        std::cout << "[GPUCulling] Occlusion culling pipeline not available, skipping" << std::endl;
        return true;
    }

    const u32 clusterCount = snapshot.GetClusterRefCount();
    if (clusterCount == 0) return true;
    const u32 safeClusterCount = std::min(clusterCount, config_.max_clusters_per_dispatch);

    cmdBuffer->BindComputePipeline(occlusion_culling_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = GetCurrentFrameDescriptorSet(bufferIndex);
    if (current_descriptor_set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        const rhi::DescriptorSetHandle descriptor_sets[] = { current_descriptor_set };
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, descriptor_sets,
                                       0, nullptr);
    }

    u32 threadGroups = (safeClusterCount + 63) / 64;
    cmdBuffer->Dispatch(threadGroups, 1, 1);

    // Memory barrier: ensure occlusion culling results are written before compaction
    cmdBuffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::ComputeShader,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::ShaderRead
    );

    return true;
}

bool GPUCullingPipeline::Stage6_Compaction(rhi::RHICommandBuffer* cmdBuffer,
                                          const RenderSceneSnapshot& snapshot,
                                          u32 bufferIndex) {
    if (compaction_pipeline_ == rhi::handles::INVALID_PIPELINE) {
//        std::cout << "[GPUCulling] Compaction pipeline not available, skipping" << std::endl;
        return true;
    }

    const u32 clusterCount = snapshot.GetClusterRefCount();
    if (clusterCount == 0) return true;

    cmdBuffer->BindComputePipeline(compaction_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = GetCurrentFrameDescriptorSet(bufferIndex);
    if (current_descriptor_set != rhi::handles::INVALID_DESCRIPTOR_SET) {
        const rhi::DescriptorSetHandle descriptor_sets[] = { current_descriptor_set };
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                       culling_pipeline_layout_,
                                       0, 1, descriptor_sets,
                                       0, nullptr);
    }

    // For cluster-level rendering, process cluster visibility
    // const u32 clusterCount = snapshot.GetClusterRefCount();
    const u32 safeClusterCount = std::min(clusterCount, config_.max_clusters_per_dispatch);
    u32 threadGroups = (safeClusterCount + 63) / 64;

    // std::cout << "[GPUCulling] Stage6 Compaction: processing " << safeClusterCount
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

bool GPUCullingPipeline::Stage7_BuildIndirectCommands(rhi::RHICommandBuffer* cmdBuffer,
                                                     const RenderSceneSnapshot& snapshot,
                                                     u32 bufferIndex) {
    if (indirect_command_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        static bool warned = false;
        if (!warned) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] Stage7: indirect_command_pipeline_ is INVALID! Skipping." << std::endl;
            warned = true;
        }
        return true;
    }

    // if (frameIndex == 0) {
    //     std::cout << "[GPUCulling] Stage7: Building indirect commands from GPU atomic counter" << std::endl;
    // }

    cmdBuffer->BindComputePipeline(indirect_command_pipeline_);

    rhi::DescriptorSetHandle current_descriptor_set = GetCurrentFrameDescriptorSet(bufferIndex);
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

bool GPUCullingPipeline::UpdateHZBBindings() {
    if (!hzb_system_ || !hzb_system_->IsReady()) {
//        std::cout << "[GPUCulling] HZB system not ready, skipping HZB binding update" << std::endl;
        return false;
    }

    rhi::ResourceHandle hzbTexture = hzb_system_->GetHZBTexture();
    if (hzbTexture == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUCulling] HZB texture is invalid" << std::endl;
        return false;
    }

//    std::cout << "[GPUCulling] ========== Updating HZB Bindings ==========" << std::endl;
//    std::cout << "[GPUCulling] HZB Texture Handle: " << hzbTexture << std::endl;

    // Update HZB binding for all three frame descriptor sets
    for (u32 i = 0; i < 3; i++) {
        if (culling_descriptor_sets_[i] == rhi::handles::INVALID_DESCRIPTOR_SET) {
            continue;
        }

        rhi::DescriptorImageInfo imageInfo;
        imageInfo.imageView = hzbTexture;
        imageInfo.imageLayout = rhi::ResourceState::ShaderResource;
        imageInfo.sampler = rhi::handles::INVALID_SAMPLER;

        rhi::WriteDescriptorSet write;
        write.dstSet = culling_descriptor_sets_[i];
        write.dstBinding = 8;  // HZB texture binding - FIXED: Match shader [[texture(8)]]
        write.descriptorCount = 1;
        write.descriptorType = rhi::DescriptorType::SampledImage;
        write.imageInfo = &imageInfo;

        device_->UpdateDescriptorSets(1, &write);

//        std::cout << "[GPUCulling] Frame " << i << ": Descriptor Set " << culling_descriptor_sets_[i]
//                  << " Binding 8 -> Texture " << hzbTexture << std::endl;
    }

//    std::cout << "[GPUCulling] HZB bindings updated successfully" << std::endl;
    return true;
}

}

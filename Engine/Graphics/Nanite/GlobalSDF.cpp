#include "GlobalSDF.h"
#include "../RHI/Core/RHIDevice.h"
#include "../RHI/Core/RHICommand.h"
#include "../RHI/Core/RHIMath.h"
#include "../Dawn/ShaderLoader.h"
#include "../Utils/ShaderRegistry.h"
#if !defined(__EMSCRIPTEN__)
#if defined(__APPLE__)
#include "../RHI/Platforms/Metal/MetalDevice.h"
#endif
// P4c: Vulkan 分支仅在 ENABLE_VULKAN 下编译(修 OFF 构建未守卫问题)
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "../RHI/Platforms/Vulkan/VulkanDevice.h"
#include "../RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#endif
#endif
#include "Graphics/Field/FieldRegistry.h"
#include "../RenderGraph/LumenCompareCapture.h"
#include "../RHI/Core/RHIMeshAsset.h"
#include "Utilities/MathAccess.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <set>
#include <iostream>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::nanite {

GlobalSDF& GlobalSDF::Get() {
    static GlobalSDF instance;
    return instance;
}

bool GlobalSDF::Initialize(rhi::RHIDeviceBase* device, const GlobalSDFConfig& config) {
    if (initialized_) {
        return true;
    }
    
    if (!device) {
        return false;
    }
    
    device_ = device;
    config_ = config;
    
    cascades_.resize(config.cascade_count);
    cascade_bindings_.resize(config.cascade_count);
    
    for (u32 i = 0; i < config.cascade_count; ++i) {
        cascades_[i].cascade_index = i;
        cascades_[i].resolution = config.base_resolution;
        cascades_[i].voxel_size = config.voxel_size_base * 
                          std::pow(config.cascade_scale_factor, i);
    }
    
    if (!CreateCascades() || !CreateGlobalTexture()) {
        Shutdown();
        return false;
    }

    // F4: verify all cascade textures and the global texture are non-INVALID.
    // CreateCascades/CreateGlobalTexture already return false on allocation
    // failure, but belt-and-suspenders guards against silent regressions.
    init_resources_valid_ = true;
    for (const auto& cascade : cascades_) {
        if (cascade.sdf_texture == rhi::handles::INVALID_RESOURCE) {
            init_resources_valid_ = false;
            break;
        }
    }
    if (global_sdf_texture_ == rhi::handles::INVALID_RESOURCE) {
        init_resources_valid_ = false;
    }

    initialized_ = true;
    RegisterToFieldRegistry();
    return true;
}

void GlobalSDF::Shutdown() {
    if (!device_) {
        // Even when Initialize() never ran, a prior SetDataProvider() may have
        // plugged in a provider. Reset it here while device_ is still non-null
        // (set by Initialize on first init) — the provider's destructor calls
        // device_->Destroy* and needs a live device. Singleton destruction at
        // program-exit runs after the test has freed its RHI device, so leaving
        // the provider alive guarantees use-after-free on shutdown.
        data_provider_.reset();
        return;
    }

    if (initialized_) UnregisterFromFieldRegistry();

    // Tear down data_provider_ BEFORE freeing cascades/device — its destructor
    // issues device_->Destroy* calls that require a live device.
    data_provider_.reset();

    for (auto& bindings : cascade_bindings_) {
        for (auto& slot : bindings.frame) {
            if (slot.set != rhi::handles::INVALID_DESCRIPTOR_SET)
                device_->DestroyDescriptorSet(slot.set);
            if (slot.uniforms != rhi::handles::INVALID_RESOURCE)
                device_->DestroyBuffer(slot.uniforms);
            if (slot.tiles != rhi::handles::INVALID_RESOURCE)
                device_->DestroyBuffer(slot.tiles);
        }
        for (auto set : bindings.mips) {
            if (set != rhi::handles::INVALID_DESCRIPTOR_SET)
                device_->DestroyDescriptorSet(set);
        }
        if (bindings.nearest_pairs != rhi::handles::INVALID_RESOURCE)
            device_->DestroyBuffer(bindings.nearest_pairs);
    }
    cascade_bindings_.clear();
    motion_bounds_ = {};
    if (unused_pairs_ != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(unused_pairs_);
        unused_pairs_ = rhi::handles::INVALID_RESOURCE;
    }
    // Layout numbers are local to the device. Retire the lazy mip chain
    // together with the voxelization pipeline before another device starts.
    using namespace rhi;
    for (auto* p : {&vox_pipeline_, &mip_pipeline_}) {
        if (*p != handles::INVALID_PIPELINE) device_->DestroyPipeline(*p);
        *p = handles::INVALID_PIPELINE;
    }
    for (auto* layout : {&vox_layout_, &mip_layout_}) {
        if (*layout != handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(*layout);
        *layout = handles::INVALID_PIPELINE_LAYOUT;
    }
    for (auto* layout : {&vox_set_layout_, &mip_set_layout_}) {
        if (*layout != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device_->DestroyDescriptorSetLayout(*layout);
        *layout = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    }
    for (auto* shader : {&vox_shader_, &mip_shader_}) {
        if (*shader != handles::INVALID_SHADER) device_->DestroyShader(*shader);
        *shader = handles::INVALID_SHADER;
    }
    for (auto& cascade : cascades_) {
        for (auto& mip : cascade.mip_textures) FreeTexture(mip);
        FreeTexture(cascade.sdf_texture);
    }
    FreeTexture(global_sdf_texture_);
    cascades_.clear();
    vox_resources_ = {};
    init_resources_valid_ = voxelization_ready_ = false;
    provider_frame_counter_ = 0;
    device_ = nullptr;
    initialized_ = false;
}

void GlobalSDF::Update(const RenderSceneSnapshot& snapshot, u64 current_frame, 
                       const math::v3& camera_position) {
    if (!initialized_ || !device_) {
        return;
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    u32 updates_this_frame = 0;
    bool boundsChanged = false;
    f32 budget_remaining_ms = config_.update_budget_ms;
    
    for (u32 i = 0; i < cascades_.size(); ++i) {
        auto& cascade = cascades_[i];
        
        f32 distance = rhi::math::Length(camera_position - cascade.origin);
        cascade.needs_update = (distance < config_.max_cascade_distance);
        
        if (cascade.needs_update && budget_remaining_ms > 0.0f) {
            auto cascade_start = std::chrono::high_resolution_clock::now();
            
            const auto origin = cascade.origin;
            const auto extent = cascade.extent;
            UpdateCascade(cascade, snapshot, camera_position);
            boundsChanged |= origin.x != cascade.origin.x || origin.y != cascade.origin.y ||
                             origin.z != cascade.origin.z || extent.x != cascade.extent.x ||
                             extent.y != cascade.extent.y || extent.z != cascade.extent.z;
            cascade.last_update_frame = current_frame;
            
            auto cascade_end = std::chrono::high_resolution_clock::now();
            auto cascade_duration = std::chrono::duration_cast<std::chrono::microseconds>(
                cascade_end - cascade_start);
            f32 cascade_time_ms = static_cast<f32>(cascade_duration.count()) / 1000.0f;
            
            budget_remaining_ms -= cascade_time_ms;
            updates_this_frame++;
        } else if (cascade.needs_update) {
            stats_.skipped_updates++;
        }
    }
    
    MergeCascades();
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto total_duration = std::chrono::duration_cast<std::chrono::microseconds>(
        end_time - start_time);
    
    stats_.update_time_ms = static_cast<f32>(total_duration.count()) / 1000.0f;
    stats_.updates_this_frame = updates_this_frame;
    
    UpdateStats(current_frame);

    // Textures and resolution are registered at initialization. Only the
    // snapped bounds can change here, independently of re-voxelization.
    if (!boundsChanged) return;
    auto descs = GetCascadeDescriptors();
    auto& registry = field::FieldRegistry::Get();
    for (u32 i = 0; i < config_.cascade_count && i < 4; ++i) {
        registry.Update(field::FieldSemantic::GlobalSDF, descs[i]);
    }
}

bool GlobalSDF::CreateCascades() {
    for (auto& cascade : cascades_) {
        u32 resolution = cascade.resolution;
        // T3.2 (D7): mip 0 in sdf_texture, PLUS a conservative min-mip chain
        // as standalone textures (mip_textures[k] holds resolution >> (k+1)).
        // Mip 0 stays the only voxelization target; the chain is regenerated
        // by DispatchMipChain right after each voxelization dispatch. Enables
        // cone-width-aware sampling (consumers land with T3.2 cone tracing).
        constexpr u32 kMaxMips = SDFCascade::kMaxMipLevels;
        cascade.mip_levels = 1;   // mip 0 allocation stays single-level
        u32 mipRes = resolution / 2;
        cascade.mip_count = 0;
        for (u32 k = 0; k < kMaxMips && mipRes >= 4; ++k) {
            if (!AllocateTexture(cascade.mip_textures[k], mipRes, 1)) {
                PRIMAL_LOG_STREAM(Warn, "Render") << "[GlobalSDF] mip texture alloc failed (level "
                          << k << ", res " << mipRes << ") — cone sampling disabled"
                          << std::endl;
                break;
            }
            ++cascade.mip_count;
            mipRes /= 2;
        }

        if (!AllocateTexture(cascade.sdf_texture, resolution, cascade.mip_levels)) {
            return false;
        }

        cascade.is_valid = true;
    }

    return true;
}

bool GlobalSDF::CreateGlobalTexture() {
    u32 max_resolution = 0;
    for (const auto& cascade : cascades_) {
        if (cascade.resolution > max_resolution) {
            max_resolution = cascade.resolution;
        }
    }
    
    u32 mip_levels = static_cast<u32>(std::log2(max_resolution)) + 1;
    
    return AllocateTexture(global_sdf_texture_, max_resolution, mip_levels);
}

void GlobalSDF::UpdateCascade(SDFCascade& cascade, const RenderSceneSnapshot& snapshot,
                              const math::v3& camera_position) {
    if (!cascade.is_valid) {
        return;
    }

    cascade.extent = math::v3{
        cascade.resolution * cascade.voxel_size,
        cascade.resolution * cascade.voxel_size,
        cascade.resolution * cascade.voxel_size
    };

    // When a data_provider_ is set (Strategy path), freeze cascade origin
    // centered on world origin so the provider's SDF data stays stable under
    // camera movement. Without this lock, CalculateCascadeOrigin snaps the
    // cascade to a grid based on camera position; when the camera crosses a
    // cascade_size boundary the origin jumps, shifting SDF data out from
    // under the fixed-bounds SurfaceNets mesh. Result: mesh topology changes
    // every snap, geometry flickers / goes solid at mesh bounds.
    // Freezing here means AnalyticSDFProvider (sphere at origin) writes the
    // same texel values each frame, SurfaceNets samples the same world
    // positions, mesh stays stable regardless of camera movement.
    if (data_provider_) {
        cascade.origin = math::v3{
            -cascade.extent.x * 0.5f,
            -cascade.extent.y * 0.5f,
            -cascade.extent.z * 0.5f
        };
        return;
    }

    // Mark re-voxelization needed only when the snapped grid cell changes.
    math::v3 new_origin = CalculateCascadeOrigin(cascade.cascade_index, camera_position, cascade.voxel_size);
    if (!cascade.ever_voxelized
        || new_origin.x != cascade.origin.x
        || new_origin.y != cascade.origin.y
        || new_origin.z != cascade.origin.z) {
        cascade.needs_voxelization = true;
        cascade_bindings_[cascade.cascade_index].meshlet_revision = 0;
    }
    cascade.origin = new_origin;
}

// T4.1 (D8): mark ALL cascades for re-voxelization — called on dirty
// transform events so the SDF tracks geometry that moved without changing
// the proxy count (which A14's count-based check cannot detect).
void GlobalSDF::MarkAllCascadesForRevox(bool transform_change) {
    for (auto& cascade : cascades_) {
        if (cascade.is_valid) cascade.needs_voxelization = true;
        if (!transform_change) cascade_bindings_[cascade.cascade_index].meshlet_revision = 0;
    }
}

// T3.1 (D6): cascade-chain consistency merge. The runtime field is UNSIGNED
// (min-distance voxelization) and the tracer resolves overlaps by finest-
// cascade-first selection (sampleBestSDF_elseIf), so a data-copying GPU
// merge is unnecessary; what this hook must guarantee instead is that the
// cascade chain is *consistent* — every coarse cascade fully covers the one
// above it and voxel sizes double per level. Violations would silently
// produce holes in the else-if selection (voxels attributed to no cascade).
// A GPU data merge becomes relevant only when cone tracing (T3.2) lands.
void GlobalSDF::MergeCascades() {
    const u32 count = static_cast<u32>(cascades_.size());
    if (count < 2u) return;

    for (u32 i = 0u; i + 1u < count; ++i) {
        const auto& fine = cascades_[i];
        const auto& coarse = cascades_[i + 1u];
        if (!fine.is_valid || !coarse.is_valid) continue;

        // Coverage: coarse extent must be >= fine extent (else-if fallback
        // relies on the coarser cascade to own everything the finer misses).
        const f32 fine_extent = fine.extent.x;   // cascades are cubic
        const f32 coarse_extent = coarse.extent.x;
        if (coarse_extent + 1e-3f < fine_extent) {
            PRIMAL_LOG_STREAM(Warn, "Render")
                << "[GlobalSDF] cascade " << i << " extent " << fine_extent
                << " exceeds coarser cascade " << (i + 1) << " extent "
                << coarse_extent << " — else-if selection will fall through"
                << std::endl;
        }

        // Voxel-size doubling per level (clipmap invariant).
        const f32 ratio = coarse.voxel_size / fine.voxel_size;
        if (ratio < 1.9f || ratio > 2.1f) {
            PRIMAL_LOG_STREAM(Warn, "Render")
                << "[GlobalSDF] cascade voxel ratio " << i << "->" << (i + 1)
                << " = " << ratio << " (expected 2.0)" << std::endl;
        }
    }
}

void GlobalSDF::UpdateStats(u64 current_frame) {
    stats_.cascade_count = static_cast<u32>(cascades_.size());
    stats_.active_cascades = 1;
    
    for (const auto& cascade : cascades_) {
        if (cascade.is_valid) {
            stats_.active_cascades++;
        }
    }
    
    u32 total_bytes = 1;
    for (const auto& cascade : cascades_) {
        if (cascade.sdf_texture != rhi::handles::INVALID_RESOURCE) {
            total_bytes += cascade.resolution * cascade.resolution * cascade.resolution;
        }
    }
    
    if (global_sdf_texture_ != rhi::handles::INVALID_RESOURCE) {
        u32 global_res = config_.base_resolution;
        total_bytes += global_res * global_res * global_res;
    }
    
    stats_.total_memory_mb = total_bytes / (1024 * 1024);
}

bool GlobalSDF::AllocateTexture(rhi::ResourceHandle& handle, u32 resolution, u32 mip_levels) {
    rhi::TextureDesc desc{};
    desc.size = {resolution, resolution, resolution};
    desc.mipLevels = mip_levels;
    desc.arraySize = 1;
    desc.format = rhi::DataFormat::R32_Float;
    desc.type = rhi::TextureType::Texture3D;
    desc.usage = rhi::TextureUsage::ShaderResource | rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::CopySource;
    desc.memoryUsage = rhi::GPUMemoryUsage::Static;
    
    handle = device_->CreateTexture(desc);
    return handle != rhi::handles::INVALID_RESOURCE;
}

void GlobalSDF::FreeTexture(rhi::ResourceHandle& handle) {
    if (device_ && handle != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyTexture(handle);
        handle = rhi::handles::INVALID_RESOURCE;
    }
}

u32 GlobalSDF::CalculateRequiredResolution(f32 distance, u32 cascade_index) const {
    if (!config_.enable_adaptive_quality) {
        return config_.base_resolution;
    }
    
    f32 distance_factor = std::max(1.0f, distance / 100.0f);
    u32 resolution = static_cast<u32>(config_.base_resolution / distance_factor);
    
    resolution = std::max(32u, std::min(resolution, config_.base_resolution));
    
    return resolution;
}

math::v3 GlobalSDF::CalculateCascadeOrigin(u32 cascade_index, const math::v3& camera_position,
                                            f32 voxel_size) const {
    f32 cascade_size = config_.base_resolution * voxel_size;

    // Snap camera to grid, then offset by -half to CENTER the cascade on the camera.
    // This ensures geometry at the camera position is covered even if it extends
    // in the negative direction (e.g. Sponza centered at origin).
    f32 half = cascade_size * 0.5f;

    math::v3 snapped_pos{
        std::floor((camera_position.x + half) / cascade_size) * cascade_size - half,
        std::floor((camera_position.y + half) / cascade_size) * cascade_size - half,
        std::floor((camera_position.z + half) / cascade_size) * cascade_size - half
    };

    return snapped_pos;
}

f32 GlobalSDF::CalculateCascadeVoxelSize(u32 cascade_index) const {
    return config_.voxel_size_base * std::pow(config_.cascade_scale_factor, cascade_index);
}

// ============================================================================
// Field System integration
// ============================================================================

GlobalSDF::CascadeDescriptors GlobalSDF::GetCascadeDescriptors() const {
    CascadeDescriptors descs{};
    for (u32 i = 0; i < config_.cascade_count && i < 4; ++i) {
        const auto& c = cascades_[i];
        auto& d = descs[i];

        d.type = field::FieldType::SDF;
        d.semantic = field::FieldSemantic::GlobalSDF;
        d.origin = c.origin;
        d.extent = c.extent;
        d.is_valid = c.is_valid;

        d.Set(field::FieldAttr::VoxelSize, c.voxel_size);
        d.Set(field::FieldAttr::Resolution, c.resolution);
        d.Set(field::FieldAttr::MipLevels, c.mip_levels);
        d.Set(field::FieldAttr::CascadeIndex, i);
        d.Set(field::FieldAttr::CascadeCount, config_.cascade_count);
        d.Set(field::FieldAttr::CascadeScale, static_cast<f32>(config_.cascade_scale_factor));

        d.SetResource(field::FieldResourceSlot::Primary, c.sdf_texture);
    }
    return descs;
}

void GlobalSDF::RegisterToFieldRegistry() {
    auto& registry = field::FieldRegistry::Get();
    auto descs = GetCascadeDescriptors();
    for (u32 i = 0; i < config_.cascade_count && i < 4; ++i) {
        registry.Register(descs[i]);
    }
}

void GlobalSDF::UnregisterFromFieldRegistry() {
    field::FieldRegistry::Get().Unregister(field::FieldSemantic::GlobalSDF);
}

const SDFCascade& GlobalSDF::GetCascade(u32 index) const {
    static SDFCascade invalid_cascade{};
    if (index >= cascades_.size()) {
        return invalid_cascade;
    }
    return cascades_[index];
}

bool GlobalSDF::CascadeNeedsVoxelization(u32 index) const {
    if (index >= cascades_.size()) return false;
    return cascades_[index].needs_voxelization;
}

// ============================================================================
// Shader loading (same pattern as LumenDDGIPass)
// ============================================================================

namespace {

static const std::string SDF_SHADER_DIR =
    "/Users/zhanyuanwei/Desktop/GameEngine_VulkanCPP/Engine/Graphics/Metal/shaders/Nanite/";

static std::string ReadFileToString(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) return {};
    std::stringstream ss;
    ss << file.rdbuf();
    return ss.str();
}

static std::vector<u8> LoadShaderSource(const char* name, rhi::RHIDeviceBase* device) {
    auto platform = device ? device->GetPlatform() : rhi::RHIPlatform::Metal;
    if (platform == rhi::RHIPlatform::Dawn) {
        // dawn::LoadWGSL has two overloads (ShaderLoader.h):
        //   WASM:   LoadWGSL(const char* name) — kShaderMap + MEMFS fallback at
        //           /Engine/Graphics/Dawn/shaders/{name}.wgsl
        //   Native: LoadWGSL(const std::string& path) — opens filesystem path as-is
        // Nanite/ shaders live in Engine/Graphics/Dawn/shaders/Nanite/, so both
        // paths must prepend the subdirectory.
        std::string src;
#ifdef __EMSCRIPTEN__
        std::string fullName = std::string("Nanite/") + name;
        src = dawn::LoadWGSL(fullName.c_str());
#else
        std::string path = std::string("Engine/Graphics/Dawn/shaders/Nanite/") + name + ".wgsl";
        src = dawn::LoadWGSL(path);
#endif
        if (src.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] Failed to load WGSL shader: " << name << std::endl;
            return {};
        }
        return std::vector<u8>(src.begin(), src.end());
    }
    if (platform == rhi::RHIPlatform::Vulkan || platform == rhi::RHIPlatform::D3D12) {
        // T4.6.5 part 35.3: CWD-relative first (bundled next to test binary),
        // then worktree source root. Previous single fallback hit the MAIN
        // repo (feat/wfc-pcg) with stale .spv files.
        // D3D12 与 Vulkan 同形：.cso 镜像（GetNaniteShaderPath 按 platform 分派）。
        const std::string relPath = utils::ShaderRegistry::GetNaniteShaderPath(platform, name);
        std::vector<std::string> candidates;
        candidates.push_back(relPath);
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
            PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] Failed to open SPIR-V: " << name
                      << "\n  tried: " << candidates[0]
                      << "\n  tried: " << candidates[1] << std::endl;
            return {};
        }
        std::streamsize size = file.tellg();
        file.seekg(0, std::ios::beg);
        std::vector<u8> bytecode(static_cast<size_t>(size));
        if (!file.read(reinterpret_cast<char*>(bytecode.data()), size)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] Failed to read SPIR-V: " << openedPath << std::endl;
            return {};
        }
        return bytecode;
    }
    const std::string relPath = utils::ShaderRegistry::GetNaniteShaderPath(platform, name);
    std::string path = utils::ShaderRegistry::ResolveShaderPath(relPath);
    std::string source = ReadFileToString(path);
    if (source.empty()) {
        const std::string devFallback = SDF_SHADER_DIR + std::string(name) + ".metal";
        if (!utils::ShouldSkipCandidatePath(devFallback)) {
            path = devFallback;
            source = ReadFileToString(path);
        }
    }
    if (source.empty()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] Failed to load shader: " << path << std::endl;
        return {};
    }
    return std::vector<u8>(source.begin(), source.end());
}

struct DescriptorData {
    u32 binding;
    rhi::DescriptorType type;
    rhi::ResourceHandle resource;
    u32 count{ 1 };
};

static void UpdateDescriptorSet(rhi::RHIDeviceBase* device, rhi::DescriptorSetHandle set,
                                 const DescriptorData* params, u32 count) {
    utl::vector<rhi::WriteDescriptorSet> writes(count);
    utl::vector<rhi::DescriptorBufferInfo> bufferInfos(count);
    utl::vector<rhi::DescriptorImageInfo> imageInfos(count);

    for (u32 i = 0; i < count; ++i) {
        writes[i].dstSet = set;
        writes[i].dstBinding = params[i].binding;
        writes[i].descriptorCount = params[i].count;
        writes[i].descriptorType = params[i].type;

        if (params[i].type == rhi::DescriptorType::UniformBuffer ||
            params[i].type == rhi::DescriptorType::StorageBuffer) {
            bufferInfos[i].buffer = params[i].resource;
            bufferInfos[i].offset = 0;
            bufferInfos[i].range = ~0ull;
            writes[i].bufferInfo = &bufferInfos[i];
        } else if (params[i].type == rhi::DescriptorType::StorageImage ||
                   params[i].type == rhi::DescriptorType::SampledImage) {
            imageInfos[i].imageView = params[i].resource;
            imageInfos[i].imageLayout = rhi::ResourceState::ShaderResource;
            writes[i].imageInfo = &imageInfos[i];
        }
    }
    device->UpdateDescriptorSets(count, writes.data());
}

} // anonymous namespace

// ============================================================================
// InitVoxelization
// ============================================================================

bool GlobalSDF::InitVoxelization(const SDFVoxelizationResources& resources) {
    if (!initialized_ || !device_) return false;

    vox_resources_ = resources;
    if (voxelization_ready_) return true;

    // Load shader source
    auto code = LoadShaderSource("GlobalSDFVoxelization", device_);
    if (code.empty()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] Failed to load voxelization shader" << std::endl;
        // F4: shader/pipeline creation failed — IsInitialized() must return false
        // so consumers don't proceed with corrupt state. Shutdown() releases the
        // partial texture resources (already created in Initialize()), then we
        // clear both flags so Shutdown() can be called again safely if needed.
        Shutdown();
        init_resources_valid_ = false;
        return false;
    }

    vox_shader_ = device_->CreateShader(code.data(), code.size(), rhi::ShaderStage::Compute, "voxelize_sdf");
    if (vox_shader_ == rhi::handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] Failed to compile voxelization shader" << std::endl;
        Shutdown();
        init_resources_valid_ = false;
        return false;
    }

    // Create descriptor set layout
    // Metal: texture(0) = SDF output, buffer(0..8) = cascade, geometry, tiles and nearest pairs
    //        (Metal has separate texture/buffer namespaces — indices can overlap)
    // WebGPU/Vulkan: single namespace. D3D12 retains its original 8 bindings.
    bool isDawn = (device_->GetPlatform() == rhi::RHIPlatform::Dawn ||
                   device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                   device_->GetPlatform() == rhi::RHIPlatform::D3D12);
    if (isDawn) {
        // WebGPU/WGSL bindings — see GlobalSDFVoxelization.wgsl header comment.
        // F2 (2026-07-13): storage texture is R32Float 3D (was RGBA16Float 2D).
        // Only the nearest-pair buffer is writable in WGSL.
        rhi::DescriptorSetLayoutBinding bindings[] = {
            {0, rhi::DescriptorType::StorageImage,  1, rhi::ShaderStage::Compute, nullptr},  // sdf_output
            {1, rhi::DescriptorType::UniformBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // CascadeUniforms
            {2, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // vertex_positions
            {3, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // meshlets
            {4, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // meshlet_vertex_indices
            {5, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // meshlet_triangle_indices
            {6, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // cluster_map
            {7, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // instance_data
            {8, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // voxel_tiles
            {9, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // nearest_pairs
        };
        bindings[0].format = rhi::DataFormat::R32_Float;
        bindings[0].is3D   = true;
        bindings[2].readonly = true;
        bindings[3].readonly = true;
        bindings[4].readonly = true;
        bindings[5].readonly = true;
        bindings[6].readonly = true;
        bindings[7].readonly = true;
        bindings[8].readonly = true;
        rhi::DescriptorSetLayoutDesc layoutDesc{device_->GetPlatform() == rhi::RHIPlatform::D3D12 ? 8u : 10u, bindings};
        vox_set_layout_ = device_->CreateDescriptorSetLayout(layoutDesc);
    } else {
        rhi::DescriptorSetLayoutBinding bindings[] = {
            // Texture
            {0, rhi::DescriptorType::StorageImage,  1, rhi::ShaderStage::Compute, nullptr},
            // Buffers (separate Metal namespace)
            {0, rhi::DescriptorType::UniformBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // CascadeUniforms
            {1, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // vertex positions
            {2, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // meshlets
            {3, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // meshlet vertex indices
            {4, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // meshlet triangle indices
            {5, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // cluster map
            {6, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // instance data
            {7, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // voxel tiles
            {8, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // nearest pairs
        };
        rhi::DescriptorSetLayoutDesc layoutDesc{10, bindings};
        vox_set_layout_ = device_->CreateDescriptorSetLayout(layoutDesc);
    }

    // Create pipeline layout
    {
        rhi::PipelineLayoutDesc plDesc;
        plDesc.setLayoutCount = 1;
        plDesc.setLayouts = &vox_set_layout_;
        vox_layout_ = device_->CreatePipelineLayout(plDesc);
    }

    // Create compute pipeline
    {
        rhi::ComputePipelineDesc pipeDesc{};
        pipeDesc.computeShader = vox_shader_;
        pipeDesc.layout = vox_layout_;
        pipeDesc.threadGroupSize = {4, 4, 4};
        vox_pipeline_ = device_->CreateComputePipeline(pipeDesc);
    }

    if (vox_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] Failed to create voxelization pipeline" << std::endl;
        Shutdown();
        init_resources_valid_ = false;
        return false;
    }

    // The shader still needs a non-aliased writable binding when reuse is off.
    if (device_->GetPlatform() != rhi::RHIPlatform::D3D12) {
        unused_pairs_ = CreateNearestPairs(1);
        if (unused_pairs_ == rhi::handles::INVALID_RESOURCE) {
            Shutdown();
            return false;
        }
    }
    rhi::BufferDesc cbDesc{};
    cbDesc.size = 64;
    cbDesc.type = rhi::BufferType::Constant;
    cbDesc.usage = rhi::GPUMemoryUsage::Dynamic;
    cbDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
    for (auto& bindings : cascade_bindings_) {
        for (auto& slot : bindings.frame) {
            slot.uniforms = device_->CreateBuffer(cbDesc);
            slot.set = device_->CreateDescriptorSet({vox_set_layout_});
            if (slot.uniforms == rhi::handles::INVALID_RESOURCE ||
                slot.set == rhi::handles::INVALID_DESCRIPTOR_SET) {
                Shutdown();
                return false;
            }
        }
    }

    voxelization_ready_ = true;
    PRIMAL_LOG_STREAM(Info, "Render") << "[GlobalSDF] Voxelization pipeline ready (" << resources.num_instances
              << " instances)" << std::endl;
    return true;
}

// ============================================================================
// DispatchVoxelization
// ============================================================================

bool GlobalSDF::IsVoxelizationReady() const {
    const bool provider_ready = (data_provider_ && data_provider_->IsReady());
    static int s_checks = 0;
    if (s_checks < 3) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[GlobalSDF] IsVoxelizationReady check #" << s_checks
                  << " vox_pipe=" << voxelization_ready_
                  << " provider=" << (data_provider_ ? "set" : "null")
                  << " provider_ready=" << (provider_ready ? "yes" : "no")
                  << " -> " << (voxelization_ready_ || provider_ready ? "TRUE" : "FALSE")
                  << std::endl;
        ++s_checks;
    }
    return voxelization_ready_ || provider_ready;
}

// T3.2 (D7): mipmap pipeline — 2 storage images (src read, dst write),
// flat bindings on Vulkan (0/1), Metal texture namespace (0/1).
bool GlobalSDF::CreateMipPipeline() {
    if (mip_pipeline_ != rhi::handles::INVALID_PIPELINE) return true;

    // Metal: the kernel lives in GlobalSDFVoxelization.metal (runtime multi-
    // entry compile). Vulkan: build_spv.sh emits GlobalSDFMipmap.spv from the
    // same source's second entry.
    const char* shaderName = (device_->GetPlatform() == rhi::RHIPlatform::Metal)
        ? "GlobalSDFVoxelization" : "GlobalSDFMipmap";
    auto code = LoadShaderSource(shaderName, device_);
    if (code.empty()) return false;
    if (mip_shader_ == rhi::handles::INVALID_SHADER)
        mip_shader_ = device_->CreateShader(code.data(), code.size(), rhi::ShaderStage::Compute, "global_sdf_mipmap");
    if (mip_shader_ == rhi::handles::INVALID_SHADER) return false;

    rhi::DescriptorSetLayoutBinding bindings[] = {
        {0, rhi::DescriptorType::StorageImage, 1, rhi::ShaderStage::Compute, nullptr},  // src (read)
        {1, rhi::DescriptorType::StorageImage, 1, rhi::ShaderStage::Compute, nullptr},  // dst (write)
    };
    if (mip_set_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT)
        mip_set_layout_ = device_->CreateDescriptorSetLayout({2, bindings});
    if (mip_set_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) return false;

    rhi::PipelineLayoutDesc plDesc;
    plDesc.setLayoutCount = 1;
    plDesc.setLayouts = &mip_set_layout_;
    if (mip_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT)
        mip_layout_ = device_->CreatePipelineLayout(plDesc);
    if (mip_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) return false;

    rhi::ComputePipelineDesc pipeDesc{};
    pipeDesc.computeShader = mip_shader_;
    pipeDesc.layout = mip_layout_;
    pipeDesc.threadGroupSize = {4, 4, 4};
    mip_pipeline_ = device_->CreateComputePipeline(pipeDesc);
    return mip_pipeline_ != rhi::handles::INVALID_PIPELINE;
}

// Dispatch the min-mip chain for one cascade: level k reads level k-1 (or
// mip-0 voxelization output for k=1) and MIN-downsamples 2x2x2 -> 1. One
// dispatch + barrier per level; all inside the caller's command buffer.
bool GlobalSDF::DispatchMipChain(rhi::RHICommandBuffer* cmd, u32 cascade_index) {
    auto& cascade = cascades_[cascade_index];
    if (cascade.mip_count == 0) return true;
    if (!CreateMipPipeline()) return false;

    rhi::ResourceHandle levels[SDFCascade::kMaxMipLevels + 1] = { cascade.sdf_texture,
        cascade.mip_textures[0], cascade.mip_textures[1],
        cascade.mip_textures[2], cascade.mip_textures[3] };

    u32 prevRes = cascade.resolution;
    u32 refreshed = 0;
    for (u32 k = 0; k < cascade.mip_count; ++k) {
        const u32 curRes = std::max<u32>(1u, prevRes >> 1);

        auto& mipSet = cascade_bindings_[cascade_index].mips[k];
        const bool create = mipSet == rhi::handles::INVALID_DESCRIPTOR_SET;
        if (create) {
            mipSet = device_->CreateDescriptorSet({mip_set_layout_});
            if (mipSet == rhi::handles::INVALID_DESCRIPTOR_SET) return false;
        }
        // A static cascade may skip many D3D12 heap rotations. The set handle
        // survives, but both UAV descriptors must be written into its new range.
        if (create || device_->GetPlatform() == rhi::RHIPlatform::D3D12) {
            const DescriptorData params[] = {
                {0, rhi::DescriptorType::StorageImage, levels[k]},
                {1, rhi::DescriptorType::StorageImage, levels[k + 1]},
            };
            UpdateDescriptorSet(device_, mipSet, params, 2);
            if (!create) ++refreshed;
        }

        // Storage-image 描述符固定绑 GENERAL,两侧必须真的处于 GENERAL:
        //   - 源 levels[k]:k==0 上一帧消费者(如 AnalyticSDFProvider)可能把它留在
        //     SHADER_READ_ONLY;同帧跟在体素化后时已是 GENERAL(屏障自动变 no-op)。
        //   - 目标 levels[k+1]:新建纹理 tracked=UNDEFINED,从未进过 GENERAL。
        // InsertBarrier 以跟踪布局推导 oldLayout,声明值只作语义文档。
        {
            rhi::ResourceBarrier srcReady{};
            srcReady.resource = levels[k];
            srcReady.beforeState = rhi::ResourceState::ShaderResource;
            srcReady.afterState = rhi::ResourceState::UnorderedAccess;
            srcReady.subresource = 0xFFFFFFFF;
            srcReady.queueFamily = 0xFFFFFFFF;
            cmd->InsertBarrier(&srcReady, 1);

            rhi::ResourceBarrier dstReady{};
            dstReady.resource = levels[k + 1];
            dstReady.beforeState = rhi::ResourceState::Unknown;
            dstReady.afterState = rhi::ResourceState::UnorderedAccess;
            dstReady.subresource = 0xFFFFFFFF;
            dstReady.queueFamily = 0xFFFFFFFF;
            cmd->InsertBarrier(&dstReady, 1);
        }

        cmd->BindComputePipeline(mip_pipeline_);
        const rhi::DescriptorSetHandle sets[] = { mipSet };
        cmd->BindDescriptorSets(rhi::PipelineBindPoint::Compute, mip_layout_, 0, 1, sets, 0, nullptr);
        const u32 g = (curRes + 3) / 4;
        cmd->Dispatch(g, g, g);

        // 级间 write→read 内存依赖。同布局的 image barrier 会被 InsertBarrier
        // 整体跳过,这里用全局 memory barrier 保证下一级读到本级写入。
        cmd->MemoryBarrier(
            rhi::PipelineStage::ComputeShader,
            rhi::PipelineStage::ComputeShader,
            rhi::AccessFlag::ShaderWrite,
            rhi::AccessFlag::ShaderRead
        );

        prevRes = curRes;
    }
    if (refreshed && std::getenv("PRIMAL_PRESENT_DIAG"))
        PRIMAL_LOG_STREAM(Info, "Render") << "[GlobalSDF] cascade=" << cascade_index
            << " refreshed_mip_tables=" << refreshed;

    // 链后收尾:同帧下游消费方(SurfaceCache tile march/ATLAS_INIT、SPGI、
    // DDGI trace)以 SampledImage 采样级联 SDF 与 mip,必须落在
    // SHADER_READ_ONLY,否则采样描述符(layout=SR)与实际 GENERAL 冲突。
    // 下一帧 DispatchVoxelization 的 preBarrier(SR→UA)负责转回。
    for (u32 k = 0; k <= cascade.mip_count; ++k) {
        rhi::ResourceBarrier toSr{};
        toSr.resource = levels[k];
        toSr.beforeState = rhi::ResourceState::UnorderedAccess;
        toSr.afterState = rhi::ResourceState::ShaderResource;
        toSr.subresource = 0xFFFFFFFF;
        toSr.queueFamily = 0xFFFFFFFF;
        cmd->InsertBarrier(&toSr, 1);
    }
    return true;
}

void GlobalSDF::DispatchVoxelization(rhi::RHICommandBuffer* cmd, u32 cascade_index) {
    if (cascade_index < cascades_.size())
        DispatchVoxelization(cmd, cascade_index, static_cast<u32>(cascades_[cascade_index].last_update_frame % kFrameSlots));
}

static bool TrackVoxelLayout() {
    static const bool enabled = [] {
        const char* value = std::getenv("PRIMAL_SDF_LOCAL_REBIND");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// Each 4x4x4 workgroup reads one ordered list of [instance, count, meshlet...]
// runs. The prefix contains absolute word offsets, including an end sentinel.
// Only discard tiles outside the shader's expanded meshlet sphere. The shader
// still performs both sphere tests and the original triangle walk per voxel.
enum class StaticSource : u32 { None, Scan, Cached };

static std::vector<u32> BuildVoxelTiles(const SDFCascade& cascade, const SDFVoxelizationInput& input,
                                        std::span<const InstanceData> previous, u32 moving, std::span<const u32> movedMask,
                                        u32& tileOffset, u32& tileCount, u32 boundCapacity,
                                        std::span<const sdf_motion::MotionSphere> changedSpheres, u32 pairDomain,
                                        sdf_motion::StaticRuns& cache, StaticSource& staticSource) {
    constexpr u32 maxWords = 4u * 1024 * 1024; // Fall back to the full walk, never truncate.
    if (input.meshlets.empty() || input.cluster_meshlets.empty() || cascade.resolution > 128) return {};
    const u32 axis = (cascade.resolution + 3) / 4;
    const float side = cascade.voxel_size * 4;
    const float origin[] = {cascade.origin.x, cascade.origin.y, cascade.origin.z};
    struct Tile {
        std::vector<u32> words;
        u32 instance = ~0u;
        u32 count_index{};
        u32 moving_words{};
        bool dirty{};
    };
    std::vector<Tile> tiles(axis * axis * axis);
    u32 size = static_cast<u32>(tiles.size()) + 1;
    const auto visit = [&](const InstanceData& inst, auto&& emit) {
        if (u64(inst.cluster_start) + inst.cluster_count > input.cluster_meshlets.size()) return false;
        const auto& world = inst.world_matrix;
        float maxScaleSq = 0.f;
        for (u32 col = 0; col < 3; ++col) {
            float sq = 0.f;
            for (u32 row = 0; row < 3; ++row) {
                const float a = math::elem(world, col, row);
                sq += a * a;
            }
            maxScaleSq = std::max(maxScaleSq, sq);
        }
        const float scale = std::sqrt(maxScaleSq);
        for (u32 c = 0; c < inst.cluster_count; ++c) {
            const u32 id = input.cluster_meshlets[inst.cluster_start + c];
            if (id >= input.meshlets.size()) return false;
            const auto& meshlet = input.meshlets[id];
            const float radius = meshlet.radius * scale + 2.f * cascade.voxel_size;
            u32 lo[3], hi[3];
            for (u32 row = 0; row < 3; ++row) {
                float center = math::elem(world, 3, row);
                float magnitude = std::abs(center) + std::abs(origin[row]) + radius + axis * side;
                for (u32 col = 0; col < 3; ++col) {
                    const float term = math::elem(world, col, row) * meshlet.center[col];
                    center += term;
                    magnitude += std::abs(term);
                }
                // Allow for GPU fused operations and cancellation at large coordinates.
                const float expanded = radius + 32.f * std::numeric_limits<float>::epsilon() * magnitude;
                const float d = center - origin[row];
                if (!std::isfinite(d) || !std::isfinite(expanded)) return false;
                lo[row] = u32(std::clamp(std::floor((d - expanded) / side), 0.f, float(axis)));
                hi[row] = u32(std::clamp(std::floor((d + expanded) / side) + 1.f, 0.f, float(axis)));
            }
            for (u32 z = lo[2]; z < hi[2]; ++z)
            for (u32 y = lo[1]; y < hi[1]; ++y)
            for (u32 x = lo[0]; x < hi[0]; ++x) {
                if (!emit(tiles[x + axis * (y + axis * z)], id)) return false;
            }
        }
        return true;
    };

    // Old meshlet IDs cannot address the rebuilt buffers. Both shaders
    // reject beyond the world-space instance sphere plus four voxels,
    // before looking up a single meshlet. Cover both versions of each row.
    for (const auto& sphere : changedSpheres) {
        const float radius = sphere.radius + side;
        u32 lo[3], hi[3];
        for (u32 k = 0; k < 3; ++k) {
            const float d = sphere.center[k] - origin[k];
            const float magnitude = std::abs(sphere.center[k]) + std::abs(origin[k]) + radius + axis * side;
            const float expanded = radius + 32.f * std::numeric_limits<float>::epsilon() * magnitude;
            if (!std::isfinite(d) || !std::isfinite(expanded) || sphere.radius < 0.f) return {};
            lo[k] = u32(std::clamp(std::floor((d - expanded) / side), 0.f, float(axis)));
            hi[k] = u32(std::clamp(std::floor((d + expanded) / side) + 1.f, 0.f, float(axis)));
        }
        for (u32 z = lo[2]; z < hi[2]; ++z)
        for (u32 y = lo[1]; y < hi[1]; ++y)
        for (u32 x = lo[0]; x < hi[0]; ++x)
            tiles[x + axis * (y + axis * z)].dirty = true;
    }
    // Use the same conservative test on the old and new poses. Even tiles
    // that lost their last contributor must run to restore the empty value.
    if (!previous.empty()) {
        auto mark = [](Tile& tile, u32) { tile.dirty = true; return true; };
        for (const auto& old : previous) if (!visit(old, mark)) return {};
        for (const auto& range : input.snapshot->ChangedInstances())
            for (u32 i = range.first; i < range.first + range.count; ++i)
                if (!visit(input.instances[i], mark)) return {};
    }
    if (!previous.empty() || !changedSpheres.empty()) {
        tileCount = static_cast<u32>(std::count_if(tiles.begin(), tiles.end(), [](const Tile& t) { return t.dirty; }));
        size += tileCount;
    }

    // A zero count means a full dispatch, including motion outside this grid.
    const bool single = tileCount && moving != ~0u;
    const bool multi = tileCount && !movedMask.empty();
    if (multi) {
        size += tileCount + static_cast<u32>(movedMask.size());
        if (size > maxWords) return {};
    }
    // For a large mover the bind-pose spheres cover the whole animated
    // character. Reference the current posed meshlet bounds across all tiles.
    std::vector<u32> bounds;
    const auto appendInstance = [&](u32 i, bool movingOwner) {
        u32 last = ~0u;
        const auto append = [&](Tile& tile, u32 id) {
            if (tileCount && !tile.dirty) return true;
            if (tile.instance != i) {
                tile.instance = i;
                tile.words.push_back(i);
                tile.count_index = static_cast<u32>(tile.words.size());
                tile.words.push_back(0);
                size += 2;
            }
            if (++size > maxWords) return false;
            if (movingOwner && boundCapacity) {
                if (id != last) {
                    if (size + 2 > maxWords || bounds.size() / 2 >= boundCapacity) return false;
                    bounds.push_back(i);
                    bounds.push_back(id);
                    size += 2;
                    last = id;
                }
                tile.words.push_back(static_cast<u32>(bounds.size() / 2 - 1));
            } else tile.words.push_back(id);
            ++tile.words[tile.count_index];
            return true;
        };
        return visit(input.instances[i], append);
    };
    if (multi) {
        // Put all movers first. Only voxels that lost both nearest
        // contributors need the static suffix to find a replacement.
        const auto moved = [&](u32 i) { return movedMask[i / 32] & (1u << (i % 32)); };
        for (u32 i = 0; i < input.instances.size(); ++i)
            if (moved(i) && !appendInstance(i, true)) return {};
        for (auto& tile : tiles) tile.moving_words = static_cast<u32>(tile.words.size());
        if (sdf_motion::NeedsStaticRuns(movedMask, pairDomain)) {
            const u32 cells = static_cast<u32>(tiles.size());
            if (cache.Covers(movedMask, cells, [&](u32 i) { return tiles[i].dirty; })) {
                staticSource = StaticSource::Cached;
                for (u32 i = 0; i < cells; ++i)
                    if (tiles[i].dirty) size += cache.ranges[i].count;
                if (size > maxWords) return {};
            } else {
                staticSource = StaticSource::Scan;
                const u32 before = size;
                for (u32 i = 0; i < input.instances.size(); ++i)
                    if (!moved(i) && !appendInstance(i, false)) return {};
                cache.Reset(movedMask, cells, size - before);
                for (u32 i = 0; i < cells; ++i) {
                    const auto& tile = tiles[i];
                    if (tile.dirty)
                        cache.Store(i, std::span<const u32>(tile.words).subspan(tile.moving_words));
                }
            }
        }
    } else {
        const auto end = single ? moving + 1 : input.instances.size();
        for (u32 i = single ? moving : 0; i < end; ++i)
            if (!appendInstance(i, single)) return {};
    }
    std::vector<u32> table(tiles.size() + 1);
    table.reserve(size);
    table.insert(table.end(), bounds.begin(), bounds.end());
    for (size_t i = 0; i < tiles.size(); ++i) {
        table[i] = static_cast<u32>(table.size());
        if (multi && tiles[i].dirty) table.push_back(table[i] + 1 + tiles[i].moving_words);
        table.insert(table.end(), tiles[i].words.begin(), tiles[i].words.end());
        if (staticSource == StaticSource::Cached && tiles[i].dirty) {
            const auto suffix = cache.Read(static_cast<u32>(i));
            table.insert(table.end(), suffix.begin(), suffix.end());
        }
    }
    table[tiles.size()] = static_cast<u32>(table.size());
    if (tileCount) {
        tileOffset = static_cast<u32>(table.size());
        for (u32 i = 0; i < tiles.size(); ++i)
            if (tiles[i].dirty) table.push_back(i);
        if (multi) table.insert(table.end(), movedMask.begin(), movedMask.end());
    }
    return table;
}

// The compact dynamic builder is an exact specialization of BuildVoxelTiles.
// It leaves initial fills, unproven rebinds, saved static suffixes and sparse
// bound ranks on the original path. The GPU still visits every dirty tile.
static bool BuildMovingTiles(const SDFCascade& cascade, const SDFVoxelizationInput& input,
                             std::span<const InstanceData> previous, u32 moving,
                             std::span<const u32> mask, u32 capacity, u32 domain,
                             std::span<const sdf_motion::MotionSphere> changedSpheres,
                             sdf_motion::MotionBounds& bounds, sdf_motion::DynamicTiles& tiles,
                             sdf_motion::MotionStats& stats) {
    const bool rebind = !changedSpheres.empty();
    if (!capacity || (previous.empty() && !rebind) || !input.snapshot || !input.track_motion ||
        cascade.resolution > 128 || input.cluster_meshlets.empty()) return false;
    if (rebind && (!previous.empty() || mask.empty())) return false;
    if (mask.empty()) {
        if (moving == ~0u || previous.size() != 1) return false;
    } else if (sdf_motion::NeedsStaticRuns(mask, domain) ||
               mask.size() < (input.instances.size() + 31) / 32) return false;

    const auto transform = [](const InstanceData& inst) {
        sdf_motion::MotionTransform result{};
        for (u32 col = 0; col < 4; ++col)
            for (u32 r = 0; r < 3; ++r)
                result.columns[col][r] = math::elem(inst.world_matrix, col, r);
        return result;
    };
    u32 count = 0, retained = 0;
    std::vector<sdf_motion::MotionBounds::Owner> owners;
    owners.reserve(previous.size());
    const auto add = [&](u32 i, const InstanceData* prior) {
        const auto& row = input.instances[i];
        const auto& old = prior ? *prior : row;
        if (row.cluster_start != old.cluster_start || row.cluster_count != old.cluster_count ||
            u64(row.cluster_start) + row.cluster_count > input.cluster_meshlets.size() ||
            u64(count) + row.cluster_count > std::min(capacity, sdf_motion::DynamicTiles::maxBounds))
            return false;
        // A landed emitter may stay in the moving prefix. Limit the extra
        // rank checks for unchanged owners; larger changes use the fallback.
        if (!prior && (retained += row.cluster_count) > 64) return false;
        owners.push_back({i, count, row.cluster_count, transform(old), transform(row), prior != nullptr});
        count += row.cluster_count;
        return true;
    };
    u32 cursor = 0, changed = 0;
    const auto moved = [&](u32 i) { return mask[i / 32] & (1u << (i % 32)); };
    if (rebind) {
        // Only current geometry can provide ranks after a rebind. The
        // independent instance footprints describe all old and new cells.
        for (; cursor < input.instances.size(); ++cursor)
            if (moved(cursor) && !add(cursor, &input.instances[cursor])) return false;
    } else for (const auto& range : input.snapshot->ChangedInstances()) {
        if (range.first < cursor || u64(range.first) + range.count > input.instances.size()) return false;
        if (!mask.empty()) {
            for (; cursor < range.first; ++cursor)
                if (moved(cursor) && !add(cursor, nullptr)) return false;
        }
        for (cursor = range.first; cursor < range.first + range.count; ++cursor) {
            if (changed >= previous.size() || (mask.empty() ? cursor != moving : !moved(cursor)) ||
                !add(cursor, &previous[changed++])) return false;
        }
    }
    if (!mask.empty()) {
        for (; cursor < input.instances.size(); ++cursor)
            if (moved(cursor) && !add(cursor, nullptr)) return false;
    }
    if (!count || changed != previous.size()) return false;
    bool valid = true;
    bounds.Update(owners, count, [&](u32 owner, u32 index, sdf_motion::MotionSphere& local) {
        const auto at = input.instances[owner].cluster_start + index;
        const auto id = input.cluster_meshlets[at];
        if (id >= input.meshlets.size() || (index && input.cluster_meshlets[at - 1] == id)) {
            valid = false;
            local = {};
            return id;
        }
        const auto& m = input.meshlets[id];
        local = {{m.center[0], m.center[1], m.center[2]}, m.radius};
        return id;
    }, stats);
    const auto& p = cascade.origin;
    return valid && tiles.Build({{p.x, p.y, p.z}, cascade.voxel_size, (cascade.resolution + 3) / 4},
                                bounds, mask, stats, changedSpheres);
}

rhi::ResourceHandle GlobalSDF::CreateNearestPairs(u32 resolution, u32 bound_capacity) {
    rhi::BufferDesc desc{};
    desc.name = "GlobalSDF.NearestPairs";
    desc.type = rhi::BufferType::Structured;
    desc.usage = desc.memoryUsage = rhi::GPUMemoryUsage::Static;
    desc.bindFlags = u32(rhi::BufferUsageFlags::Storage);
    // Three (distance, owner) pairs keep one static contributor when two
    // coincident surfaces move together. Preserve full float and ID precision.
    desc.size = (u64(resolution) * resolution * resolution + bound_capacity) * 6 * sizeof(u32);
    return device_->CreateBuffer(desc);
}

GlobalSDF::VoxelDispatch GlobalSDF::UploadVoxelTiles(VoxelizationSlot& slot, const SDFCascade& cascade,
                                                    SDFVoxelizationInput input) {
    if (input.instances.size() != vox_resources_.num_instances || input.meshlets.empty()) return {};
    auto& bindings = cascade_bindings_[cascade.cascade_index];
    std::span<const InstanceData> previous;
    if (input.snapshot && bindings.meshlet_revision && bindings.meshlet_revision == input.meshlet_revision)
        previous = input.snapshot->PreviousTransforms(bindings.pose);
    VoxelDispatch dispatch{(cascade.resolution + 3) / 4};
    // PreviousTransforms certifies an unbroken partial-update chain on
    // the same meshlet revision and grid. Layout rebinds, origin snaps,
    // failed dispatches and geometry changes all break this chain.
    if (previous.empty() || !bindings.pairs_valid) bindings.static_runs = {};
    auto& mask = bindings.moved_mask;
    std::vector<sdf_motion::MotionSphere> changedSpheres;
    const auto& owners = bindings.owners;
    // A Multi repair may write only unmarked owners. Since every inserted
    // slot is marked, no saved owner can exceed the last full build's domain.
    // A shrink below that domain needs a rebuild: the shader treats an
    // out-of-range owner as the empty sentinel, not as a deleted instance.
    if (TrackVoxelLayout() && input.track_motion && input.snapshot && previous.empty() &&
        bindings.pairs_valid && bindings.meshlet_revision && bindings.pair_domain &&
        !owners.empty() && owners.size() != input.instances.size() &&
        input.instances.size() >= bindings.pair_domain && !input.snapshot->HasPendingGeometry() &&
        bindings.pose[0] && bindings.pose[0] == input.snapshot->GetDepthIdentity()[0]) {
        const size_t count = std::max(input.instances.size(), owners.size());
        const auto cover = [&](const math::v4& s) { changedSpheres.push_back({{s.x, s.y, s.z}, s.w}); };
        mask.resize(std::max(mask.size(), (count + 31) / 32));
        auto mark = [&](u32 i) { mask[i / 32] |= 1u << (i % 32); };
        if (bindings.moving_instance != ~0u) mark(bindings.moving_instance);
        for (u32 i = 0; i < count; ++i) {
            if (i < input.instances.size()) {
                const auto& row = input.instances[i];
                const math::v4 sphere{row.bounds_center.x, row.bounds_center.y, row.bounds_center.z, row.bounds_radius};
                if (i < owners.size()) {
                    const auto& prior = owners[i];
                    if (prior.entity == row.entity_id && prior.geometry == row.geometry_id &&
                        prior.revision && prior.revision == input.snapshot->GeometryRevision(i) &&
                        !input.snapshot->GetSkinPose(row.entity_id) && prior.clusters == row.cluster_count &&
                        !std::memcmp(&prior.world, &row.world_matrix, sizeof(prior.world)) &&
                        !std::memcmp(&prior.sphere, &sphere, sizeof(sphere))) continue;
                }
                cover(sphere);
            }
            if (i < owners.size()) cover(owners[i].sphere);
            mark(i);
        }
        // If a removal also displaced several surviving ordinals (e.g.
        // swap-removal), rebuilding once is the only safe way to forget
        // those stale owners. Empty footprints force a full Build below.
        if (owners.size() > input.instances.size() &&
            !sdf_motion::CanRetireTail(mask, bindings.pair_domain, static_cast<u32>(input.instances.size())))
            changedSpheres.clear();
    }
    if (!previous.empty() && bindings.pairs_valid) {
        const u32 first = input.snapshot->ChangedInstances().front().first;
        if (previous.size() == 1 && mask.empty() &&
            (bindings.moving_instance == ~0u || bindings.moving_instance == first)) {
            dispatch.moving_instance = first;
        } else {
            if (mask.empty()) mask.resize((input.instances.size() + 31) / 32);
            const auto mark = [&](u32 i) { mask[i / 32] |= 1u << (i % 32); };
            if (bindings.moving_instance != ~0u) mark(bindings.moving_instance);
            for (const auto& range : input.snapshot->ChangedInstances())
                for (u32 i = range.first; i < range.first + range.count; ++i) mark(i);
        }
    }
    const char* option = std::getenv("PRIMAL_SDF_PARALLEL_MOTION");
    const bool parallel = option && std::strcmp(option, "1") == 0 && cascade.resolution % 4 == 0;
    // Only the moving prefix uses the bound scratch. A small insertion
    // need not disable it for the entire lifetime of the new layout.
    size_t required = input.cluster_meshlets.size();
    if (parallel && required > bindings.bound_capacity && !mask.empty() && TrackVoxelLayout() &&
        (!previous.empty() || !changedSpheres.empty())) {
        required = 0;
        for (u32 i = 0; i < input.instances.size(); ++i)
            if (mask[i / 32] & (1u << (i % 32))) required += input.instances[i].cluster_count;
    }
    const u32 capacity = parallel && required <= bindings.bound_capacity ? bindings.bound_capacity : 0;
    StaticSource staticSource{};
    const auto enabled = [](const char* key, bool fallback = false) {
        const char* value = std::getenv(key);
        return value ? std::strcmp(value, "1") == 0 : fallback;
    };
    static const bool incremental = enabled("PRIMAL_SDF_INCREMENTAL", true);
    static const bool verify = enabled("PRIMAL_SDF_VERIFY");
    static const bool trace = enabled("PRIMAL_P0_STATS");
    const bool candidate = incremental && device_->GetPlatform() == rhi::RHIPlatform::Vulkan;
    using Clock = std::chrono::steady_clock;
    const auto start = trace ? Clock::now() : Clock::time_point{};
    auto& cached = bindings.dynamic_tiles;
    sdf_motion::MotionStats stats;
    const bool applied = candidate && BuildMovingTiles(cascade, input, previous, dispatch.moving_instance,
        mask, capacity, bindings.pair_domain, changedSpheres, motion_bounds_, cached, stats);
    std::vector<u32> reference;
    if (!applied || verify) {
        reference = BuildVoxelTiles(cascade, input, previous, dispatch.moving_instance, mask,
                                    dispatch.tile_offset, dispatch.tile_count, capacity, changedSpheres,
                                    bindings.pair_domain, bindings.static_runs, staticSource);
    }
    const bool match = !applied || !verify || (cached.table == reference &&
        cached.tileOffset == dispatch.tile_offset && cached.tileCount == dispatch.tile_count);
    if (!match) PRIMAL_LOG_STREAM(Error, "Render") << "[SDFIncremental] mismatch cascade=" << cascade.cascade_index;
    if (applied && match) {
        dispatch.tile_offset = cached.tileOffset;
        dispatch.tile_count = cached.tileCount;
    }
    const auto& table = applied && match ? cached.table : reference;
    if (trace || (applied && verify)) {
        const auto ms = trace ? std::chrono::duration<double, std::milli>(Clock::now() - start).count() : 0.;
        PRIMAL_LOG_STREAM(Info, "Render") << "[SDFIncremental] cascade=" << cascade.cascade_index
            << " applied=" << int(applied) << " verified=" << int(applied && verify && match)
            << " transforms=" << stats.transforms << " projections=" << stats.projections
            << " changed=" << stats.changed << " rebuilt=" << stats.rebuilt << " reused=" << stats.reused
            << " tiles=" << dispatch.tile_count << " words=" << table.size() << " build_ms=" << ms;
    }
    if (table.empty()) return {};
    if (!changedSpheres.empty() && std::getenv("PRIMAL_PRESENT_DIAG"))
        PRIMAL_LOG_STREAM(Info, "Render") << "[SDF_REBIND] cascade=" << cascade.cascade_index
            << " before=" << owners.size() << " after=" << input.instances.size()
            << " spheres=" << changedSpheres.size() << " tiles=" << dispatch.tile_count;
    dispatch.bound_count = (table.front() - dispatch.axis * dispatch.axis * dispatch.axis - 1) / 2;
    if (!dispatch.tile_count && input.track_motion) {
        if (bindings.nearest_pairs == rhi::handles::INVALID_RESOURCE) {
            bindings.bound_capacity = parallel ? static_cast<u32>(input.cluster_meshlets.size()) : 0;
            bindings.nearest_pairs = CreateNearestPairs(cascade.resolution, bindings.bound_capacity);
        }
        if (bindings.nearest_pairs != rhi::handles::INVALID_RESOURCE) dispatch.pairs = PairMode::Build;
        dispatch.moving_instance = ~0u;
    } else if (dispatch.tile_count && dispatch.moving_instance != ~0u) {
        dispatch.pairs = PairMode::Reuse;
    } else if (dispatch.tile_count && !mask.empty()) {
        dispatch.pairs = PairMode::Multi;
    }
    if (slot.tile_capacity < table.size()) {
        rhi::BufferDesc desc{};
        desc.name = "GlobalSDF.VoxelTiles";
        desc.type = rhi::BufferType::Structured;
        desc.usage = desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        desc.bindFlags = u32(rhi::BufferUsageFlags::Storage);
        desc.size = table.size() * sizeof(u32);
        const auto replacement = device_->CreateBuffer(desc);
        if (replacement == rhi::handles::INVALID_RESOURCE) return {};
        if (slot.tiles != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.tiles);
        slot.tiles = replacement;
        slot.tile_capacity = static_cast<u32>(table.size());
    }
    auto* dest = device_->MapBuffer(slot.tiles);
    if (!dest) return {};
    std::memcpy(dest, table.data(), table.size() * sizeof(u32));
    device_->UnmapBuffer(slot.tiles);
    if (!cascade.ever_voxelized)
        PRIMAL_LOG_STREAM(Info, "Render") << "[GlobalSDF] cascade=" << cascade.cascade_index
            << " tile_words=" << table.size() << std::endl;
    if (dispatch.tile_count && std::getenv("PRIMAL_PRESENT_DIAG"))
        PRIMAL_LOG_STREAM(Info, "Render") << "[GlobalSDF] cascade=" << cascade.cascade_index
            << " motion_groups=" << dispatch.tile_count << "/" << dispatch.axis * dispatch.axis * dispatch.axis
            << " reuse=" << (dispatch.pairs == PairMode::Reuse) << " tile_words=" << table.size()
            << " multi=" << (dispatch.pairs == PairMode::Multi)
            << " static_runs=" << (staticSource == StaticSource::Cached ? "cached" :
                                    staticSource == StaticSource::Scan ? "scan" : "none");
    return dispatch;
}

void GlobalSDF::DispatchVoxelization(rhi::RHICommandBuffer* cmd, u32 cascade_index, u32 frame_slot,
                                     SDFVoxelizationInput input) {
    if (!cmd) return;
    if (cascade_index >= cascades_.size()) return;

    static int s_dv_calls = 0;
    if (s_dv_calls < 3) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[GlobalSDF] DispatchVoxelization #" << s_dv_calls
                  << " cascade=" << cascade_index
                  << " provider_set=" << (data_provider_ ? "yes" : "no")
                  << " provider_ready=" << (data_provider_ && data_provider_->IsReady() ? "yes" : "no")
                  << " vox_ready=" << voxelization_ready_
                  << " num_instances=" << vox_resources_.num_instances
                  << " res=" << cascades_[cascade_index].resolution
                  << std::endl;
        ++s_dv_calls;
    }

    auto& cascade = cascades_[cascade_index];
    if (!cascade.is_valid || cascade.sdf_texture == rhi::handles::INVALID_RESOURCE) return;

    // Strategy path — preferred when a provider is plugged in (e.g., editor_mode
    // uses AnalyticSDFProvider; runtime Nanite path leaves this null and uses
    // the legacy vox_pipeline_ below).
    if (data_provider_ && data_provider_->IsReady()) {
        cascade_bindings_[cascade_index].meshlet_revision = 0;
        // Use per-frame counter for triple-buffer slot, NOT cascade_index%3.
        // With only cascade 0 dispatched, cascade_index%3 is always 0, which
        // causes params_cb_[0] to be rewritten every frame while the previous
        // frame's GPU dispatch is still reading it — CPU-GPU race that
        // corrupts SDF data and destabilizes the SurfaceNets mesh.
        const u32 frame_slot = provider_frame_counter_++ % 3;
        data_provider_->DispatchCascade(cmd, frame_slot, cascade);
        return;
    }

    if (!voxelization_ready_) return;

    // The legacy Nanite voxelization path reads scene geometry from
    // vox_resources_ (SetVoxelizationResources). When no source ever
    // registered (e.g. offscreen smoke tests), all six SSBOs are INVALID:
    // dispatching anyway writes VK_NULL_HANDLE descriptors on Vulkan and
    // nil buffer arguments on Metal. num_instances is 0, so the dispatch
    // would be a no-op anyway — skip it entirely.
    if (vox_resources_.vertex_buffer == rhi::handles::INVALID_RESOURCE ||
        vox_resources_.meshlet_buffer == rhi::handles::INVALID_RESOURCE ||
        vox_resources_.instance_data_buffer == rhi::handles::INVALID_RESOURCE) {
        static bool s_log_skip = false;
        if (!s_log_skip) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] Skip voxelization: no geometry resources "
                         "(SetVoxelizationResources never called)" << std::endl;
            s_log_skip = true;
        }
        return;
    }

    // Determine frame index for triple-buffered resources
    auto& bindings = cascade_bindings_[cascade_index];
    auto& slot = bindings.frame[frame_slot % kFrameSlots];
    const auto dispatch = UploadVoxelTiles(slot, cascade, input);
    const auto tileBuffer = dispatch.axis ? slot.tiles : vox_resources_.cluster_map_buffer;
    const auto pairBuffer = dispatch.pairs == PairMode::Off ? unused_pairs_ : bindings.nearest_pairs;
    bindings.meshlet_revision = 0;

    // Upload cascade uniforms
    {
        // Must match Metal CascadeUniforms layout EXACTLY:
        // offset 0:  float4 origin (xyz=origin, w=voxel_size) — 16 bytes
        // offset 16: uint res_x, res_y, res_z              — 12 bytes
        // offset 28: uint num_instances                  — 4 bytes
        // offset 32: uint tile_axis, 0 means full walk
        struct alignas(16) CascadeUniformsCB {
            f32 origin_x, origin_y, origin_z, voxel_size;  // offset 0-15
            u32 res_x, res_y, res_z;                      // offset 16-27
            u32 num_instances;                            // offset 28-31
            u32 tile_axis, tile_offset, pair_mode, moving_instance;
        };

        auto* mapped = static_cast<CascadeUniformsCB*>(device_->MapBuffer(slot.uniforms));
        if (mapped) {
            mapped->origin_x = cascade.origin.x;
            mapped->origin_y = cascade.origin.y;
            mapped->origin_z = cascade.origin.z;
            mapped->voxel_size = cascade.voxel_size;
            mapped->res_x = cascade.resolution;
            mapped->res_y = cascade.resolution;
            mapped->res_z = cascade.resolution;
            mapped->num_instances = vox_resources_.num_instances;
            mapped->tile_axis = dispatch.axis;
            mapped->tile_offset = dispatch.tile_offset;
            mapped->pair_mode = static_cast<u32>(dispatch.pairs);
            mapped->moving_instance = dispatch.pairs == PairMode::Multi
                ? dispatch.tile_offset + dispatch.tile_count : dispatch.moving_instance;
            device_->UnmapBuffer(slot.uniforms);
        } else {
            static bool logMapFail = false;
            if (!logMapFail) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] ERROR: MapBuffer failed for cascade CB!" << std::endl;
                logMapFail = true;
            }
            return;
        }
    }

    // Update descriptor set
    bool isDawn = (device_->GetPlatform() == rhi::RHIPlatform::Dawn ||
                   device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                   device_->GetPlatform() == rhi::RHIPlatform::D3D12);
    {
        if (isDawn) {
            // WebGPU/WGSL bindings: 0=texture, 1=UBO, 2-9=SSBOs.
            DescriptorData params[] = {
                {0, rhi::DescriptorType::StorageImage,   cascade.sdf_texture},
                {1, rhi::DescriptorType::UniformBuffer,  slot.uniforms},
                {2, rhi::DescriptorType::StorageBuffer,  vox_resources_.vertex_buffer},
                {3, rhi::DescriptorType::StorageBuffer,  vox_resources_.meshlet_buffer},
                {4, rhi::DescriptorType::StorageBuffer,  vox_resources_.meshlet_vertices_buffer},
                {5, rhi::DescriptorType::StorageBuffer,  vox_resources_.meshlet_triangles_buffer},
                {6, rhi::DescriptorType::StorageBuffer,  vox_resources_.cluster_map_buffer},
                {7, rhi::DescriptorType::StorageBuffer,  vox_resources_.instance_data_buffer},
                {8, rhi::DescriptorType::StorageBuffer,  tileBuffer},
                {9, rhi::DescriptorType::StorageBuffer,  pairBuffer},
            };
            UpdateDescriptorSet(device_, slot.set, params, device_->GetPlatform() == rhi::RHIPlatform::D3D12 ? 8 : 10);
        } else {
            DescriptorData params[] = {
                // Texture (SDF output)
                {0, rhi::DescriptorType::StorageImage, cascade.sdf_texture},
                // Buffers
                {0, rhi::DescriptorType::UniformBuffer, slot.uniforms},
                {1, rhi::DescriptorType::StorageBuffer, vox_resources_.vertex_buffer},
                {2, rhi::DescriptorType::StorageBuffer, vox_resources_.meshlet_buffer},
                {3, rhi::DescriptorType::StorageBuffer, vox_resources_.meshlet_vertices_buffer},
                {4, rhi::DescriptorType::StorageBuffer, vox_resources_.meshlet_triangles_buffer},
                {5, rhi::DescriptorType::StorageBuffer, vox_resources_.cluster_map_buffer},
                {6, rhi::DescriptorType::StorageBuffer, vox_resources_.instance_data_buffer},
                {7, rhi::DescriptorType::StorageBuffer, tileBuffer},
                {8, rhi::DescriptorType::StorageBuffer, pairBuffer},
            };
            UpdateDescriptorSet(device_, slot.set, params, 10);
        }
    }

    if (dispatch.axis) {
        cmd->MemoryBarrier(rhi::PipelineStage::Host, rhi::PipelineStage::ComputeShader,
            rhi::AccessFlag::HostWrite, rhi::AccessFlag::ShaderRead | rhi::AccessFlag::UniformRead);
    }
    if (dispatch.pairs != PairMode::Off) {
        const auto access = rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite;
        cmd->MemoryBarrier(rhi::PipelineStage::ComputeShader, rhi::PipelineStage::ComputeShader, access, access);
    }
    // Pre-barrier: ensure SDF texture is in GENERAL (UAV) layout for storage write.
    {
        rhi::ResourceBarrier preBarrier{};
        preBarrier.resource = cascade.sdf_texture;
        preBarrier.beforeState = rhi::ResourceState::ShaderResource;
        preBarrier.afterState = rhi::ResourceState::UnorderedAccess;
        preBarrier.subresource = 0xFFFFFFFF;
        preBarrier.queueFamily = 0xFFFFFFFF;
        cmd->InsertBarrier(&preBarrier, 1);
    }

    cmd->BindComputePipeline(vox_pipeline_);
    const rhi::DescriptorSetHandle sets[] = { slot.set };
    cmd->BindDescriptorSets(rhi::PipelineBindPoint::Compute, vox_layout_, 0, 1, sets, 0, nullptr);

    const u32 axis = (cascade.resolution + 3) / 4;
    // A small moving footprint can still contain thousands of triangles at
    // each voxel. Share one voxel per group only for cached motion updates.
    const char* split = std::getenv("PRIMAL_SDF_PARALLEL_MOTION");
    const bool splitMotion = (dispatch.pairs == PairMode::Reuse || dispatch.pairs == PairMode::Multi) &&
                             cascade.resolution % 4 == 0 && split && std::strcmp(split, "1") == 0;
    if (dispatch.bound_count) {
        cmd->Dispatch((dispatch.bound_count + 127u) / 128u, 2, 1);
        cmd->MemoryBarrier(rhi::PipelineStage::ComputeShader, rhi::PipelineStage::ComputeShader,
                           rhi::AccessFlag::ShaderWrite, rhi::AccessFlag::ShaderRead);
    }
    if (splitMotion && std::getenv("PRIMAL_PRESENT_DIAG"))
        PRIMAL_LOG_STREAM(Info, "Render") << "[GlobalSDF] cascade=" << cascade_index
            << " parallel_voxels=" << 64u * dispatch.tile_count << " bounds=" << dispatch.bound_count;
    if (dispatch.tile_count) cmd->Dispatch(dispatch.tile_count, splitMotion ? 64u : 1u, 1);
    else cmd->Dispatch(axis, axis, axis);

    // Record the dispatch for this cascade and mark it satisfied until the
    // next origin snap. One-shot semantics: each origin change records exactly
    // one dispatch. Without this, needs_voxelization stays true forever and
    // TestDawnForwardRenderer re-dispatches every frame.
    cascade.needs_voxelization = false;
    cascade.ever_voxelized     = true;

    // Barrier: SDF texture UAV → SRV (for DDGI trace to read)
    {
        rhi::ResourceBarrier barrier{};
        barrier.resource = cascade.sdf_texture;
        barrier.beforeState = rhi::ResourceState::UnorderedAccess;
        barrier.afterState = rhi::ResourceState::ShaderResource;
        barrier.subresource = 0xFFFFFFFF;
        cmd->InsertBarrier(&barrier, 1);
    }

    // T3.2 (D7): regenerate the conservative min-mip chain so cone-aware
    // sampling (and future consumers) see this cascade's fresh data.
    const bool mipsReady = DispatchMipChain(cmd, cascade_index);
    if (mipsReady && dispatch.axis && input.snapshot) {
        bindings.pose = input.snapshot->GetDepthIdentity();
        bindings.meshlet_revision = input.meshlet_revision;
        bindings.pairs_valid = dispatch.pairs != PairMode::Off;
        bindings.moving_instance = dispatch.moving_instance;
        if (dispatch.pairs != PairMode::Multi) {
            bindings.moved_mask.clear();
            bindings.static_runs = {};
        } else if (bindings.owners.size() > input.instances.size() &&
                   sdf_motion::CanRetireTail(bindings.moved_mask, bindings.pair_domain,
                                             static_cast<u32>(input.instances.size()))) {
            // This dispatch still used the full mask and covered the deleted
            // row's old footprint. Only now can we drop tail rows that never
            // entered the saved owner domain. Preserve the surviving stale
            // owner in Single so a different next mover promotes back to Multi.
            const auto live = sdf_motion::Count(bindings.moved_mask, static_cast<u32>(input.instances.size()));
            bindings.moving_instance = live.first;
            bindings.moved_mask.clear();
            bindings.static_runs = {};
            if (std::getenv("PRIMAL_PRESENT_DIAG"))
                PRIMAL_LOG_STREAM(Info, "Render") << "[SDF_REBIND] cascade=" << cascade_index
                    << " repaired=1 surviving_movers=" << live.count;
        }
        if (TrackVoxelLayout() && input.track_motion && bindings.pairs_valid) {
            if (dispatch.pairs == PairMode::Build)
                bindings.pair_domain = static_cast<u32>(input.instances.size());
            const bool refreshAll = dispatch.pairs == PairMode::Build ||
                                    bindings.owners.size() != input.instances.size();
            bindings.owners.resize(input.instances.size());
            const auto record = [&](u32 i) {
                const auto& row = input.instances[i];
                const auto c = row.bounds_center;
                // A skinned mesh can deform with bit-identical bounds.
                const u64 revision = input.snapshot->GetSkinPose(row.entity_id) ? 0 : input.snapshot->GeometryRevision(i);
                bindings.owners[i] = {row.world_matrix, {c.x, c.y, c.z, row.bounds_radius},
                                      revision, row.entity_id, row.geometry_id, row.cluster_count};
            };
            if (refreshAll) {
                for (u32 i = 0; i < input.instances.size(); ++i) record(i);
            } else {
                for (const auto& range : input.snapshot->ChangedInstances())
                    for (u32 i = range.first; i < range.first + range.count; ++i) record(i);
            }
        } else {
            bindings.pair_domain = 0;
        }
    }
    if (mipsReady && lumencompare::enabled && lumencompare::Selected("GlobalSDF.Volume")) {
        for (u32 level = 0; level <= cascade.mip_count; ++level) {
            const auto texture = level ? cascade.mip_textures[level - 1] : cascade.sdf_texture;
            lumencompare::Output(device_, cmd, "GlobalSDF.Volume",
                "c" + std::to_string(cascade_index) + "-m" + std::to_string(level),
                texture, false, rhi::ResourceState::ShaderResource);
        }
    }
}

// --- f32 → f16 bit conversion (IEEE 754 half) ---
// Used by DebugFill to write R16_Float cascade textures from CPU.
static inline u16 f32_to_f16(f32 f) {
    u32 x;
    std::memcpy(&x, &f, sizeof(x));
    const u32 sign = (x >> 16) & 0x8000;
    const int e = static_cast<int>((x >> 23) & 0xFF) - 127 + 15;
    const u32 m = x & 0x7FFFFF;

    if (e <= 0) {
        // Denormal / underflow → zero (good enough for debug SDF)
        return static_cast<u16>(sign);
    }
    if (e >= 31) {
        // Inf / NaN / overflow → Inf
        return static_cast<u16>(sign | 0x7C00);
    }
    return static_cast<u16>(sign | (e << 10) | (m >> 13));
}

bool GlobalSDF::DebugFill(std::function<f32(const math::v3&)> sdf_fn) {
    if (!initialized_ || !device_) return false;
    if (!sdf_fn) return false;
    for (auto& bindings : cascade_bindings_) bindings.meshlet_revision = 0;

    // Find max cascade resolution to size the staging buffer once.
    u32 max_res = 0;
    for (const auto& c : cascades_) {
        if (c.resolution > max_res) max_res = c.resolution;
    }
    if (max_res == 0) return false;

    const u64 staging_bytes = static_cast<u64>(max_res) * max_res * max_res * sizeof(f32);
    rhi::BufferDesc bufDesc{
        staging_bytes,
        rhi::BufferType::Unknown,
        rhi::GPUMemoryUsage::Staging,
        rhi::GPUMemoryUsage::Staging,
        0,
    };
    rhi::ResourceHandle staging = device_->CreateBuffer(bufDesc);
    if (staging == rhi::handles::INVALID_RESOURCE) return false;

    // Scratch CPU buffer for the largest cascade; reused for smaller ones.
    // Cascade textures are R32_Float (AllocateTexture line 278), so we write
    // f32 directly — no f32_to_f16 conversion needed.
    utl::vector<f32> cpu_data;
    cpu_data.resize(max_res * max_res * max_res);

    bool all_ok = true;

    for (const auto& c : cascades_) {
        if (c.sdf_texture == rhi::handles::INVALID_RESOURCE) continue;
        if (!c.is_valid) continue;

        const u32 res = c.resolution;
        const f32 inv_res = 1.0f / static_cast<f32>(res);
        // Voxel center world position = origin + (voxel + 0.5) * extent / res
        const math::v3 voxel_step{c.extent.x * inv_res,
                                   c.extent.y * inv_res,
                                   c.extent.z * inv_res};

        for (u32 z = 0; z < res; ++z) {
            for (u32 y = 0; y < res; ++y) {
                for (u32 x = 0; x < res; ++x) {
                    const math::v3 p{
                        c.origin.x + (static_cast<f32>(x) + 0.5f) * voxel_step.x,
                        c.origin.y + (static_cast<f32>(y) + 0.5f) * voxel_step.y,
                        c.origin.z + (static_cast<f32>(z) + 0.5f) * voxel_step.z};
                    const f32 d = sdf_fn(p);
                    cpu_data[(z * res + y) * res + x] = d;
                }
            }
        }

        const u64 cascade_bytes = static_cast<u64>(res) * res * res * sizeof(f32);
        if (!device_->UpdateBufferData(staging, cpu_data.data(), cascade_bytes, 0)) {
            all_ok = false;
            continue;
        }

        auto cmdHandle = device_->CreateCommandBuffer(rhi::CommandQueueType::Graphics);
        // Bypass rhi::GetCommandBuffer (global singleton): test binaries that use
        // C++ engine APIs link both libEngine.a (static) and libEngineDLL.dylib,
        // producing two singleton instances. The dylib registers, the static
        // reads — lookup fails. PlatformDevice::GetCommandBuffer routes through
        // the device's own allocator and is singleton-free.
#if defined(__EMSCRIPTEN__)
        auto* cmd = rhi::GetCommandBuffer(cmdHandle);
#else
        rhi::RHICommandBuffer* cmd = nullptr;
#if defined(__APPLE__)
        if (auto* metal_dev = dynamic_cast<rhi::MetalDevice*>(device_)) {
            cmd = metal_dev->GetCommandBuffer(cmdHandle);
        } else
#endif
        {
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
            if (auto* vk_dev = dynamic_cast<rhi::VulkanDevice*>(device_)) {
                cmd = vk_dev->GetCommandBuffer(cmdHandle);
            }
#endif
        }
#endif
        if (!cmd) { all_ok = false; continue; }

        cmd->Begin();
        rhi::BufferTextureCopyRegion region;
        region.bufferOffset = 0;
        region.bufferRowLength = 0;  // tightly packed
        region.bufferImageHeight = 0;
        region.imageSubresource.mipLevel = 0;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {res, res, res};
        cmd->CopyBufferToTexture(staging, c.sdf_texture, &region, 1);

        // Vulkan: CopyBufferToTexture leaves dst in TRANSFER_DST_OPTIMAL; cascade
        // textures are bound as StorageImage in voxelization shaders which
        // requires GENERAL. Transition back so subsequent dispatches don't hit
        // VUID-vkCmdDraw-None-09600. Dawn/Metal InsertBarrier are no-ops.
        rhi::ResourceBarrier toUA{};
        toUA.resource = c.sdf_texture;
        toUA.beforeState = rhi::ResourceState::CopyDest;
        toUA.afterState = rhi::ResourceState::UnorderedAccess;
        toUA.subresource = 0xFFFFFFFF;
        toUA.queueFamily = 0xFFFFFFFF;
        cmd->InsertBarrier(&toUA, 1);

        cmd->End();

        rhi::QueueSubmitInfo submit{};
        submit.cmdBuffer = cmdHandle;
        device_->Submit(submit);
        cmd->WaitForCompletion();
    }

    device_->DestroyBuffer(staging);
    return all_ok;
}

} // namespace prism::graphics::nanite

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
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <set>
#include <iostream>
#include "Engine/Common/CoreLogStream.h"

namespace primal::graphics::nanite {

GlobalSDF& GlobalSDF::Get() {
    static GlobalSDF instance;
    return instance;
}

rhi::DataFormat GlobalSDF::ResolveCascadeFormat(rhi::RHIDeviceBase* device,
                                                const GlobalSDFConfig& config) const {
    if (!device) return rhi::DataFormat::R32_Float;
    if (device->GetPlatform() == rhi::RHIPlatform::Dawn) {
        return rhi::DataFormat::R32_Float;
    }
    if (const char* forceOff = std::getenv("PRIMAL_SDF_FORCE_NO_DYNAMIC_R16F");
        forceOff && std::strcmp(forceOff, "0") != 0) {
        return rhi::DataFormat::R32_Float;
    }
    bool wantR16F = config.prefer_r16f;
    if (const char* env = std::getenv("PRIMAL_SDF_DYNAMIC_R16F")) {
        wantR16F = (std::strcmp(env, "0") != 0);
    }
    if (!wantR16F) return rhi::DataFormat::R32_Float;
    if (!device->SupportsTexture3DStorageFormat(rhi::DataFormat::R16_Float)) {
        PRIMAL_LOG_STREAM(Warn, "Render")
            << "[GlobalSDF] P9B-2 R16_Float requested but device lacks 3D storage/typed-UAV support; falling back to R32_Float"
            << std::endl;
        return rhi::DataFormat::R32_Float;
    }
    return rhi::DataFormat::R16_Float;
}

bool GlobalSDF::Initialize(rhi::RHIDeviceBase* device, const GlobalSDFConfig& config) {
    if (initialized_) {
        return true;
    }
    
    if (!device || config.cascade_count == 0 || config.base_resolution == 0) {
        return false;
    }
    
    device_ = device;
    config_ = config;
    init_resources_valid_ = false;
    stats_ = {};
    cascade_format_ = ResolveCascadeFormat(device, config);
    vox_supports_dirty_region_ = false;
    stats_.cascade_format = cascade_format_;
    
    cascades_.resize(config.cascade_count);
    cascade_bindings_.resize(config.cascade_count);
    
    for (u32 i = 0; i < config.cascade_count; ++i) {
        cascades_[i].cascade_index = i;
        cascades_[i].resolution = config.base_resolution;
        cascades_[i].voxel_size = config.voxel_size_base * 
                          std::pow(config.cascade_scale_factor, i);
        cascades_[i].full_revox_required = true;
        cascades_[i].dirty_region_valid = false;
    }
    
    if (!CreateCascades()) {
        ReleaseOwnedResources();
        return false;
    }

    // F4 + P9A-1: verify all cascade textures are non-INVALID. The unused
    // global_sdf_texture_ is no longer allocated by default.
    init_resources_valid_ = !cascades_.empty();
    for (const auto& cascade : cascades_) {
        if (!cascade.is_valid || cascade.sdf_texture == rhi::handles::INVALID_RESOURCE) {
            init_resources_valid_ = false;
            break;
        }
    }
    if (!init_resources_valid_) {
        ReleaseOwnedResources();
        return false;
    }

    initialized_ = true;
    UpdateStats(0);
    RegisterToFieldRegistry();
    PRIMAL_LOG_STREAM(Info, "Render")
        << "[GlobalSDF] Initialized cascades=" << config.cascade_count
        << " res=" << config.base_resolution
        << " format=" << (cascade_format_ == rhi::DataFormat::R16_Float ? "R16_Float" : "R32_Float")
        << " bytes=" << stats_.total_memory_bytes << std::endl;
    return true;
}

void GlobalSDF::ReleaseOwnedResources() {
    // Tear down data_provider_ BEFORE freeing cascades/device — its destructor
    // issues device_->Destroy* calls that require a live device.
    data_provider_.reset();

    if (device_) {
        for (auto& bindings : cascade_bindings_) {
            for (auto& slot : bindings.frame) {
                if (slot.set != rhi::handles::INVALID_DESCRIPTOR_SET) {
                    device_->DestroyDescriptorSet(slot.set);
                    slot.set = rhi::handles::INVALID_DESCRIPTOR_SET;
                }
                if (slot.uniforms != rhi::handles::INVALID_RESOURCE) {
                    device_->DestroyBuffer(slot.uniforms);
                    slot.uniforms = rhi::handles::INVALID_RESOURCE;
                }
            }
            for (auto& set : bindings.mips) {
                if (set != rhi::handles::INVALID_DESCRIPTOR_SET) {
                    device_->DestroyDescriptorSet(set);
                    set = rhi::handles::INVALID_DESCRIPTOR_SET;
                }
            }
            for (auto& cb : bindings.mip_uniforms) {
                if (cb != rhi::handles::INVALID_RESOURCE) {
                    device_->DestroyBuffer(cb);
                    cb = rhi::handles::INVALID_RESOURCE;
                }
            }
        }

        if (vox_pipeline_ != rhi::handles::INVALID_PIPELINE) {
            device_->DestroyPipeline(vox_pipeline_);
            vox_pipeline_ = rhi::handles::INVALID_PIPELINE;
        }
        if (vox_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
            device_->DestroyPipelineLayout(vox_layout_);
            vox_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
        }
        if (vox_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
            device_->DestroyDescriptorSetLayout(vox_set_layout_);
            vox_set_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
        }
        if (vox_shader_ != rhi::handles::INVALID_SHADER) {
            device_->DestroyShader(vox_shader_);
            vox_shader_ = rhi::handles::INVALID_SHADER;
        }

        if (mip_pipeline_ != rhi::handles::INVALID_PIPELINE) {
            device_->DestroyPipeline(mip_pipeline_);
            mip_pipeline_ = rhi::handles::INVALID_PIPELINE;
        }
        if (mip_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
            device_->DestroyPipelineLayout(mip_layout_);
            mip_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
        }
        if (mip_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
            device_->DestroyDescriptorSetLayout(mip_set_layout_);
            mip_set_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
        }
        if (mip_shader_ != rhi::handles::INVALID_SHADER) {
            device_->DestroyShader(mip_shader_);
            mip_shader_ = rhi::handles::INVALID_SHADER;
        }

        for (auto& cascade : cascades_) {
            for (u32 k = 0; k < SDFCascade::kMaxMipLevels; ++k) {
                if (cascade.mip_textures[k] != rhi::handles::INVALID_RESOURCE) {
                    FreeTexture(cascade.mip_textures[k]);
                }
            }
            cascade.mip_count = 0;
            if (cascade.sdf_texture != rhi::handles::INVALID_RESOURCE) {
                FreeTexture(cascade.sdf_texture);
            }
            cascade.is_valid = false;
        }

        if (global_sdf_texture_ != rhi::handles::INVALID_RESOURCE) {
            FreeTexture(global_sdf_texture_);
        }
    }

    cascade_bindings_.clear();
    cascades_.clear();
    vox_resources_ = {};
    stats_ = {};
    voxelization_ready_ = false;
    mip_pipeline_tried_ = false;
    init_resources_valid_ = false;
    vox_supports_dirty_region_ = false;
    cascade_format_ = rhi::DataFormat::R32_Float;
    provider_frame_counter_ = 0;
    device_ = nullptr;
    initialized_ = false;
}

void GlobalSDF::Shutdown() {
    if (initialized_) {
        UnregisterFromFieldRegistry();
    }
    ReleaseOwnedResources();
}

void GlobalSDF::Update(const RenderSceneSnapshot& snapshot, u64 current_frame, 
                       const math::v3& camera_position) {
    if (!initialized_ || !device_) {
        return;
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    u32 updates_this_frame = 0;
    f32 budget_remaining_ms = config_.update_budget_ms;
    
    for (u32 i = 0; i < cascades_.size(); ++i) {
        auto& cascade = cascades_[i];
        
        f32 distance = rhi::math::Length(camera_position - cascade.origin);
        cascade.needs_update = (distance < config_.max_cascade_distance);
        
        if (cascade.needs_update && budget_remaining_ms > 0.0f) {
            auto cascade_start = std::chrono::high_resolution_clock::now();
            
            UpdateCascade(cascade, snapshot, camera_position);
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

    // Update field registry with latest cascade data (origins may have shifted)
    auto descs = GetCascadeDescriptors();
    auto& registry = field::FieldRegistry::Get();
    for (u32 i = 0; i < config_.cascade_count && i < 4; ++i) {
        registry.Update(field::FieldSemantic::GlobalSDF, descs[i]);
    }
}

bool GlobalSDF::CreateCascades() {
    for (auto& cascade : cascades_) {
        u32 resolution = cascade.resolution;
        cascade.is_valid = false;
        cascade.sdf_texture = rhi::handles::INVALID_RESOURCE;
        for (u32 k = 0; k < SDFCascade::kMaxMipLevels; ++k) {
            cascade.mip_textures[k] = rhi::handles::INVALID_RESOURCE;
        }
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
        cascade.full_revox_required = true;
        cascade.dirty_region_valid = false;
    }
    cascade.origin = new_origin;
}

// T4.1 (D8): mark ALL cascades for full re-voxelization — called on dirty
// transform events so the SDF tracks geometry that moved without changing
// the proxy count (which A14's count-based check cannot detect).
void GlobalSDF::MarkAllCascadesForRevox() {
    for (auto& cascade : cascades_) {
        if (cascade.is_valid) {
            cascade.needs_voxelization = true;
            cascade.full_revox_required = true;
            cascade.dirty_region_valid = false;
        }
    }
}

void GlobalSDF::MarkDirtyWorldBounds(const math::v3& world_min, const math::v3& world_max,
                                     f32 extra_margin_world) {
    if (!initialized_) return;
    static const bool s_dirtyRegionDisabled = [] {
        const char* e = std::getenv("PRIMAL_SDF_DIRTY_REGION");
        return e && std::strcmp(e, "0") == 0;
    }();
    if (s_dirtyRegionDisabled) {
        MarkAllCascadesForRevox();
        return;
    }
    static const u32 s_marginVoxels = [] {
        const char* e = std::getenv("PRIMAL_SDF_DIRTY_MARGIN_VOXELS");
        const long v = e ? std::atol(e) : 4;
        return static_cast<u32>((v >= 1 && v <= 16) ? v : 4);
    }();

    const f32 lo[3] = { std::min(world_min.x, world_max.x),
                        std::min(world_min.y, world_max.y),
                        std::min(world_min.z, world_max.z) };
    const f32 hi[3] = { std::max(world_min.x, world_max.x),
                        std::max(world_min.y, world_max.y),
                        std::max(world_min.z, world_max.z) };

    for (auto& cascade : cascades_) {
        if (!cascade.is_valid || cascade.resolution == 0 || !(cascade.voxel_size > 0.0f)) continue;
        if (!cascade.ever_voxelized || cascade.full_revox_required) {
            cascade.needs_voxelization = true;
            cascade.full_revox_required = true;
            continue;
        }
        const f32 pad = std::max(extra_margin_world, cascade.voxel_size * static_cast<f32>(s_marginVoxels));
        const f32 origin[3] = { cascade.origin.x, cascade.origin.y, cascade.origin.z };
        const f32 invVoxel = 1.0f / cascade.voxel_size;
        const s32 resI = static_cast<s32>(cascade.resolution);

        u32 vmin[3]{};
        u32 vmax[3]{};
        bool intersects = true;
        for (u32 a = 0; a < 3; ++a) {
            const s32 mn = static_cast<s32>(std::floor((lo[a] - pad - origin[a]) * invVoxel));
            const s32 mx = static_cast<s32>(std::ceil((hi[a] + pad - origin[a]) * invVoxel));
            if (mx <= 0 || mn >= resI) {
                intersects = false;
                break;
            }
            vmin[a] = static_cast<u32>(std::clamp(mn, 0, resI - 1));
            vmax[a] = static_cast<u32>(std::clamp(mx, static_cast<s32>(vmin[a]) + 1, resI));
        }
        if (!intersects) continue;

        if (!cascade.dirty_region_valid) {
            for (u32 a = 0; a < 3; ++a) {
                cascade.dirty_min[a] = vmin[a];
                cascade.dirty_max[a] = vmax[a];
            }
            cascade.dirty_region_valid = true;
        } else {
            for (u32 a = 0; a < 3; ++a) {
                cascade.dirty_min[a] = std::min(cascade.dirty_min[a], vmin[a]);
                cascade.dirty_max[a] = std::max(cascade.dirty_max[a], vmax[a]);
            }
        }
        cascade.needs_voxelization = true;

        // If accumulated dirty box covers >= 50% of cascade volume, promote to full revox.
        const u64 dirtyVol = static_cast<u64>(cascade.dirty_max[0] - cascade.dirty_min[0]) *
                             static_cast<u64>(cascade.dirty_max[1] - cascade.dirty_min[1]) *
                             static_cast<u64>(cascade.dirty_max[2] - cascade.dirty_min[2]);
        const u64 fullVol = static_cast<u64>(cascade.resolution) *
                            static_cast<u64>(cascade.resolution) *
                            static_cast<u64>(cascade.resolution);
        if (dirtyVol * 2ull >= fullVol) {
            cascade.full_revox_required = true;
            cascade.dirty_region_valid = false;
        }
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

void GlobalSDF::UpdateStats(u64 /*current_frame*/) {
    const u64 kBytesPerTexel = static_cast<u64>(GetBytesPerTexel());
    auto tex3dBytes = [kBytesPerTexel](u32 res, u32 mip_levels) -> u64 {
        u64 bytes = 0;
        u32 dim = res;
        for (u32 m = 0; m < mip_levels; ++m) {
            const u64 d = static_cast<u64>(std::max<u32>(1u, dim));
            bytes += d * d * d * kBytesPerTexel;
            dim >>= 1;
        }
        return bytes;
    };

    stats_.cascade_count = static_cast<u32>(cascades_.size());
    stats_.active_cascades = 0;
    stats_.cascade_format = cascade_format_;

    u64 total_bytes = 0;
    for (const auto& cascade : cascades_) {
        if (cascade.is_valid && cascade.sdf_texture != rhi::handles::INVALID_RESOURCE) {
            stats_.active_cascades++;
        }
        if (cascade.sdf_texture != rhi::handles::INVALID_RESOURCE) {
            total_bytes += tex3dBytes(cascade.resolution, std::max<u32>(1u, cascade.mip_levels));
        }
        for (u32 k = 0; k < cascade.mip_count && k < SDFCascade::kMaxMipLevels; ++k) {
            if (cascade.mip_textures[k] != rhi::handles::INVALID_RESOURCE) {
                const u32 mipRes = std::max<u32>(1u, cascade.resolution >> (k + 1u));
                total_bytes += tex3dBytes(mipRes, 1u);
            }
        }
    }

    if (global_sdf_texture_ != rhi::handles::INVALID_RESOURCE) {
        u32 max_res = config_.base_resolution;
        for (const auto& cascade : cascades_) {
            max_res = std::max(max_res, cascade.resolution);
        }
        const u32 mip_levels = max_res > 0 ? static_cast<u32>(std::log2(max_res)) + 1u : 0u;
        total_bytes += tex3dBytes(max_res, mip_levels);
    }

    stats_.total_memory_bytes = total_bytes;
    stats_.total_memory_mb = static_cast<u32>(total_bytes / (1024ull * 1024ull));
}

bool GlobalSDF::AllocateTexture(rhi::ResourceHandle& handle, u32 resolution, u32 mip_levels) {
    rhi::TextureDesc desc{};
    desc.size = {resolution, resolution, resolution};
    desc.mipLevels = mip_levels;
    desc.arraySize = 1;
    desc.format = cascade_format_;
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
    utils::ShaderRegistry::ResolveShaderPath("Engine/Graphics/Metal/shaders/Nanite/") + "/";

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
    std::string path = SDF_SHADER_DIR + std::string(name) + ".metal";
    std::string source = ReadFileToString(path);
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
    if (voxelization_ready_) {
        vox_resources_ = resources;
        return true;
    }

    vox_resources_ = resources;

    // Load format-matched voxelization shader:
    // - Vulkan/D3D12: GLSL-derived GlobalSDFVoxelization_r16f (when R16_Float)
    //   or GlobalSDFVoxelization_r32f (when R32_Float, fallback to legacy WGSL spv).
    // - Metal: GlobalSDFVoxelization.metal (format-agnostic R32F/R16F + dirty region).
    // - Dawn: GlobalSDFVoxelization.wgsl (R32F full-cascade).
    const auto platform = device_->GetPlatform();
    std::vector<u8> code;
    vox_supports_dirty_region_ = false;
    if (platform == rhi::RHIPlatform::Vulkan || platform == rhi::RHIPlatform::D3D12) {
        if (cascade_format_ == rhi::DataFormat::R16_Float) {
            code = LoadShaderSource("GlobalSDFVoxelization_r16f", device_);
            vox_supports_dirty_region_ = !code.empty();
        } else {
            code = LoadShaderSource("GlobalSDFVoxelization_r32f", device_);
            if (!code.empty()) {
                vox_supports_dirty_region_ = true;
            } else {
                code = LoadShaderSource("GlobalSDFVoxelization", device_);
            }
        }
    } else if (platform == rhi::RHIPlatform::Metal) {
        code = LoadShaderSource("GlobalSDFVoxelization", device_);
        vox_supports_dirty_region_ = !code.empty();
    } else {
        code = LoadShaderSource("GlobalSDFVoxelization", device_);
    }
    if (code.empty()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] Failed to load voxelization shader" << std::endl;
        Shutdown();
        init_resources_valid_ = false;
        return false;
    }

    vox_shader_ = device_->CreateShader(code.data(), code.size(),
                                        rhi::ShaderStage::Compute, "voxelize_sdf");
    if (vox_shader_ == rhi::handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] Failed to compile voxelization shader" << std::endl;
        Shutdown();
        return false;
    }

    // Create descriptor set layout
    // Metal: texture(0) = SDF output, buffer(0..6) = cascade + geometry data
    //        (Metal has separate texture/buffer namespaces — indices can overlap)
    // WebGPU/Vulkan: single namespace — texture + UBO + 6 SSBOs use bindings 0..7
    bool isDawn = (device_->GetPlatform() == rhi::RHIPlatform::Dawn ||
                   device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                   device_->GetPlatform() == rhi::RHIPlatform::D3D12);
    if (isDawn) {
        // WebGPU/WGSL bindings — see GlobalSDFVoxelization.wgsl header comment.
        // F2 (2026-07-13): storage texture is R32Float 3D (was RGBA16Float 2D).
        // All storage buffers are read-only in WGSL (`var<storage, read>`) — must
        // mark readonly=true or Dawn validation rejects the pipeline.
        rhi::DescriptorSetLayoutBinding bindings[] = {
            {0, rhi::DescriptorType::StorageImage,  1, rhi::ShaderStage::Compute, nullptr},  // sdf_output
            {1, rhi::DescriptorType::UniformBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // CascadeUniforms
            {2, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // vertex_positions
            {3, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // meshlets
            {4, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // meshlet_vertex_indices
            {5, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // meshlet_triangle_indices
            {6, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // cluster_map
            {7, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // instance_data
        };
        bindings[0].format = cascade_format_;
        bindings[0].is3D   = true;
        bindings[2].readonly = true;
        bindings[3].readonly = true;
        bindings[4].readonly = true;
        bindings[5].readonly = true;
        bindings[6].readonly = true;
        bindings[7].readonly = true;
        rhi::DescriptorSetLayoutDesc layoutDesc{8, bindings};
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
        };
        rhi::DescriptorSetLayoutDesc layoutDesc{8, bindings};
        vox_set_layout_ = device_->CreateDescriptorSetLayout(layoutDesc);
    }

    if (vox_set_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] Failed to create voxelization descriptor set layout" << std::endl;
        Shutdown();
        return false;
    }

    // Create pipeline layout
    {
        rhi::PipelineLayoutDesc plDesc;
        plDesc.setLayoutCount = 1;
        plDesc.setLayouts = &vox_set_layout_;
        vox_layout_ = device_->CreatePipelineLayout(plDesc);
    }
    if (vox_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] Failed to create voxelization pipeline layout" << std::endl;
        Shutdown();
        return false;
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
        return false;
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

    auto cleanupPartial = [this]() {
        if (!device_) return;
        if (mip_pipeline_ != rhi::handles::INVALID_PIPELINE) {
            device_->DestroyPipeline(mip_pipeline_);
            mip_pipeline_ = rhi::handles::INVALID_PIPELINE;
        }
        if (mip_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
            device_->DestroyPipelineLayout(mip_layout_);
            mip_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
        }
        if (mip_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
            device_->DestroyDescriptorSetLayout(mip_set_layout_);
            mip_set_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
        }
        if (mip_shader_ != rhi::handles::INVALID_SHADER) {
            device_->DestroyShader(mip_shader_);
            mip_shader_ = rhi::handles::INVALID_SHADER;
        }
    };

    // Metal: the kernel lives in GlobalSDFVoxelization.metal (runtime multi-
    // entry compile). Vulkan/D3D12: format-matched GlobalSDFMipmap[_r16f].
    const auto platform = device_->GetPlatform();
    const char* shaderName = (platform == rhi::RHIPlatform::Metal)
        ? "GlobalSDFVoxelization"
        : (cascade_format_ == rhi::DataFormat::R16_Float ? "GlobalSDFMipmap_r16f" : "GlobalSDFMipmap");
    auto code = LoadShaderSource(shaderName, device_);
    if (code.empty()) return false;
    mip_shader_ = device_->CreateShader(code.data(), code.size(),
                                        rhi::ShaderStage::Compute, "global_sdf_mipmap");
    if (mip_shader_ == rhi::handles::INVALID_SHADER) return false;

    const bool flatBindings = (platform == rhi::RHIPlatform::Dawn ||
                               platform == rhi::RHIPlatform::Vulkan ||
                               platform == rhi::RHIPlatform::D3D12);
    if (flatBindings) {
        rhi::DescriptorSetLayoutBinding bindings[] = {
            {0, rhi::DescriptorType::StorageImage,  1, rhi::ShaderStage::Compute, nullptr},  // src (read)
            {1, rhi::DescriptorType::StorageImage,  1, rhi::ShaderStage::Compute, nullptr},  // dst (write)
            {2, rhi::DescriptorType::UniformBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // MipRegion
        };
        bindings[0].format = cascade_format_;
        bindings[0].is3D = true;
        bindings[0].readonly = true;
        bindings[1].format = cascade_format_;
        bindings[1].is3D = true;
        mip_set_layout_ = device_->CreateDescriptorSetLayout({3, bindings});
    } else {
        rhi::DescriptorSetLayoutBinding bindings[] = {
            {0, rhi::DescriptorType::StorageImage,  1, rhi::ShaderStage::Compute, nullptr},  // src [[texture(0)]]
            {1, rhi::DescriptorType::StorageImage,  1, rhi::ShaderStage::Compute, nullptr},  // dst [[texture(1)]]
            {0, rhi::DescriptorType::UniformBuffer, 1, rhi::ShaderStage::Compute, nullptr},  // MipRegion [[buffer(0)]]
        };
        mip_set_layout_ = device_->CreateDescriptorSetLayout({3, bindings});
    }
    if (mip_set_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        cleanupPartial();
        return false;
    }

    rhi::PipelineLayoutDesc plDesc;
    plDesc.setLayoutCount = 1;
    plDesc.setLayouts = &mip_set_layout_;
    mip_layout_ = device_->CreatePipelineLayout(plDesc);
    if (mip_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) {
        cleanupPartial();
        return false;
    }

    rhi::ComputePipelineDesc pipeDesc{};
    pipeDesc.computeShader = mip_shader_;
    pipeDesc.layout = mip_layout_;
    pipeDesc.threadGroupSize = {4, 4, 4};
    mip_pipeline_ = device_->CreateComputePipeline(pipeDesc);
    if (mip_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        cleanupPartial();
        return false;
    }
    return true;
}

void GlobalSDF::RebuildMipChain(rhi::RHICommandBuffer* cmd, u32 cascade_index) {
    if (!cmd || cascade_index >= cascades_.size()) return;
    const auto& cascade = cascades_[cascade_index];
    if (!cascade.is_valid || cascade.sdf_texture == rhi::handles::INVALID_RESOURCE) return;
    const u32 fullMin[3] = {0u, 0u, 0u};
    const u32 fullMax[3] = {cascade.resolution, cascade.resolution, cascade.resolution};
    DispatchMipChain(cmd, cascade_index, fullMin, fullMax);
}

// Dispatch the min-mip chain for one cascade over [region_min, region_max):
// level k reads level k-1 (or mip-0 voxelization output for k=1) and
// MIN-downsamples 2x2x2 -> 1. Supports incremental dirty regions.
void GlobalSDF::DispatchMipChain(rhi::RHICommandBuffer* cmd, u32 cascade_index,
                                 const u32 region_min[3], const u32 region_max[3]) {
    auto& cascade = cascades_[cascade_index];
    if (cascade.mip_count == 0) return;
    if (!CreateMipPipeline()) return;

    struct alignas(16) MipRegionCB {
        u32 region_min[4];
        u32 region_extent[4];
    };
    static_assert(sizeof(MipRegionCB) == 32);

    const bool flatBindings = (device_->GetPlatform() == rhi::RHIPlatform::Dawn ||
                               device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                               device_->GetPlatform() == rhi::RHIPlatform::D3D12);

    rhi::ResourceHandle levels[SDFCascade::kMaxMipLevels + 1] = { cascade.sdf_texture,
        cascade.mip_textures[0], cascade.mip_textures[1],
        cascade.mip_textures[2], cascade.mip_textures[3] };

    u32 prevRes = cascade.resolution;
    u32 curMin[3] = { region_min[0], region_min[1], region_min[2] };
    u32 curMax[3] = { region_max[0], region_max[1], region_max[2] };
    for (u32 k = 0; k < cascade.mip_count; ++k) {
        const u32 curRes = std::max<u32>(1u, prevRes >> 1);
        u32 mipMin[3]{};
        u32 mipMax[3]{};
        u32 mipExt[3]{};
        for (u32 a = 0; a < 3; ++a) {
            mipMin[a] = std::min(curMin[a] >> 1u, curRes - 1u);
            mipMax[a] = std::min(curRes, std::max(mipMin[a] + 1u, (curMax[a] + 1u) >> 1u));
            mipExt[a] = mipMax[a] - mipMin[a];
        }

        auto& mipCb = cascade_bindings_[cascade_index].mip_uniforms[k];
        if (mipCb == rhi::handles::INVALID_RESOURCE) {
            rhi::BufferDesc cbDesc{};
            cbDesc.size = sizeof(MipRegionCB);
            cbDesc.type = rhi::BufferType::Constant;
            cbDesc.usage = rhi::GPUMemoryUsage::Dynamic;
            cbDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
            mipCb = device_->CreateBuffer(cbDesc);
            if (mipCb == rhi::handles::INVALID_RESOURCE) return;
        }
        if (auto* mapped = static_cast<MipRegionCB*>(device_->MapBuffer(mipCb))) {
            *mapped = MipRegionCB{
                {mipMin[0], mipMin[1], mipMin[2], 0u},
                {mipExt[0], mipExt[1], mipExt[2], 0u}
            };
            device_->UnmapBuffer(mipCb);
        }

        auto& mipSet = cascade_bindings_[cascade_index].mips[k];
        if (mipSet == rhi::handles::INVALID_DESCRIPTOR_SET) {
            mipSet = device_->CreateDescriptorSet({mip_set_layout_});
            if (mipSet == rhi::handles::INVALID_DESCRIPTOR_SET) return;
            const DescriptorData params[] = {
                {0, rhi::DescriptorType::StorageImage, levels[k]},
                {1, rhi::DescriptorType::StorageImage, levels[k + 1]},
                {flatBindings ? 2u : 0u, rhi::DescriptorType::UniformBuffer, mipCb},
            };
            UpdateDescriptorSet(device_, mipSet, params, 3);
        }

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
        const u32 gx = (mipExt[0] + 3u) / 4u;
        const u32 gy = (mipExt[1] + 3u) / 4u;
        const u32 gz = (mipExt[2] + 3u) / 4u;
        cmd->Dispatch(gx, gy, gz);

        cmd->MemoryBarrier(
            rhi::PipelineStage::ComputeShader,
            rhi::PipelineStage::ComputeShader,
            rhi::AccessFlag::ShaderWrite,
            rhi::AccessFlag::ShaderRead
        );

        prevRes = curRes;
        for (u32 a = 0; a < 3; ++a) { curMin[a] = mipMin[a]; curMax[a] = mipMax[a]; }
    }

    for (u32 k = 0; k <= cascade.mip_count; ++k) {
        rhi::ResourceBarrier toSr{};
        toSr.resource = levels[k];
        toSr.beforeState = rhi::ResourceState::UnorderedAccess;
        toSr.afterState = rhi::ResourceState::ShaderResource;
        toSr.subresource = 0xFFFFFFFF;
        toSr.queueFamily = 0xFFFFFFFF;
        cmd->InsertBarrier(&toSr, 1);
    }
}

void GlobalSDF::DispatchVoxelization(rhi::RHICommandBuffer* cmd, u32 cascade_index) {
    if (cascade_index < cascades_.size())
        DispatchVoxelization(cmd, cascade_index, static_cast<u32>(cascades_[cascade_index].last_update_frame % kFrameSlots));
}

void GlobalSDF::DispatchVoxelization(rhi::RHICommandBuffer* cmd, u32 cascade_index, u32 frame_slot) {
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

    // Determine dispatch sub-region (incremental dirty box vs full cascade).
    const u32 res = cascade.resolution;
    const bool useDirtyRegion = vox_supports_dirty_region_ &&
                                cascade.ever_voxelized &&
                                !cascade.full_revox_required &&
                                cascade.dirty_region_valid;
    u32 regMin[3] = { 0u, 0u, 0u };
    u32 regMax[3] = { res, res, res };
    if (useDirtyRegion) {
        for (u32 a = 0; a < 3; ++a) {
            regMin[a] = std::min(cascade.dirty_min[a], res - 1u);
            regMax[a] = std::clamp(cascade.dirty_max[a], regMin[a] + 1u, res);
        }
    }
    const u32 regExt[3] = { regMax[0] - regMin[0], regMax[1] - regMin[1], regMax[2] - regMin[2] };

    // Determine frame index for triple-buffered resources
    auto& slot = cascade_bindings_[cascade_index].frame[frame_slot % kFrameSlots];

    // Upload cascade uniforms (64 bytes, includes dirty-region offset/extent)
    {
        struct alignas(16) CascadeUniformsCB {
            f32 origin_x, origin_y, origin_z, voxel_size;  // offset 0-15
            u32 res_x, res_y, res_z;                       // offset 16-27
            u32 num_instances;                             // offset 28-31
            u32 region_min_x, region_min_y, region_min_z, flags;       // offset 32-47
            u32 region_ext_x, region_ext_y, region_ext_z, reserved;    // offset 48-63
        };
        static_assert(sizeof(CascadeUniformsCB) == 64);

        auto* mapped = static_cast<CascadeUniformsCB*>(device_->MapBuffer(slot.uniforms));
        if (mapped) {
            mapped->origin_x = cascade.origin.x;
            mapped->origin_y = cascade.origin.y;
            mapped->origin_z = cascade.origin.z;
            mapped->voxel_size = cascade.voxel_size;
            mapped->res_x = res;
            mapped->res_y = res;
            mapped->res_z = res;
            mapped->num_instances = vox_resources_.num_instances;
            mapped->region_min_x = regMin[0];
            mapped->region_min_y = regMin[1];
            mapped->region_min_z = regMin[2];
            mapped->flags = useDirtyRegion ? 1u : 0u;
            mapped->region_ext_x = regExt[0];
            mapped->region_ext_y = regExt[1];
            mapped->region_ext_z = regExt[2];
            mapped->reserved = 0u;
            device_->UnmapBuffer(slot.uniforms);
        } else {
            static bool logMapFail = false;
            if (!logMapFail) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GlobalSDF] ERROR: MapBuffer failed for cascade CB!" << std::endl;
                logMapFail = true;
            }
        }
    }

    // Update descriptor set
    bool isDawn = (device_->GetPlatform() == rhi::RHIPlatform::Dawn ||
                   device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                   device_->GetPlatform() == rhi::RHIPlatform::D3D12);
    {
        if (isDawn) {
            // WebGPU/WGSL bindings: 0=texture, 1=UBO, 2-7=SSBOs (matches WGSL header).
            DescriptorData params[] = {
                {0, rhi::DescriptorType::StorageImage,   cascade.sdf_texture},
                {1, rhi::DescriptorType::UniformBuffer,  slot.uniforms},
                {2, rhi::DescriptorType::StorageBuffer,  vox_resources_.vertex_buffer},
                {3, rhi::DescriptorType::StorageBuffer,  vox_resources_.meshlet_buffer},
                {4, rhi::DescriptorType::StorageBuffer,  vox_resources_.meshlet_vertices_buffer},
                {5, rhi::DescriptorType::StorageBuffer,  vox_resources_.meshlet_triangles_buffer},
                {6, rhi::DescriptorType::StorageBuffer,  vox_resources_.cluster_map_buffer},
                {7, rhi::DescriptorType::StorageBuffer,  vox_resources_.instance_data_buffer},
            };
            UpdateDescriptorSet(device_, slot.set, params, 8);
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
            };
            UpdateDescriptorSet(device_, slot.set, params, 8);
        }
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

    // Dispatch: ceil(regExt / 4) groups with threadGroupSize (4,4,4)
    const u32 gx = (regExt[0] + 3u) / 4u;
    const u32 gy = (regExt[1] + 3u) / 4u;
    const u32 gz = (regExt[2] + 3u) / 4u;
    cmd->Dispatch(gx, gy, gz);

    const u64 dispatchedVoxels = static_cast<u64>(regExt[0]) * regExt[1] * regExt[2];
    const u64 fullVoxels = static_cast<u64>(res) * res * res;
    cascade.last_dispatch_voxels = dispatchedVoxels;
    stats_.voxels_dispatched_last_frame = dispatchedVoxels;
    if (useDirtyRegion) {
        stats_.dirty_region_dispatches++;
        stats_.voxels_saved_by_dirty_region += (fullVoxels > dispatchedVoxels) ? (fullVoxels - dispatchedVoxels) : 0ull;
    } else {
        stats_.full_cascade_dispatches++;
    }

    // Record the dispatch for this cascade and mark it satisfied until the
    // next origin snap or dirty transform.
    cascade.needs_voxelization = false;
    cascade.ever_voxelized     = true;
    cascade.full_revox_required = false;
    cascade.dirty_region_valid = false;

    // Barrier: SDF texture UAV → SRV (for DDGI trace to read)
    {
        rhi::ResourceBarrier barrier{};
        barrier.resource = cascade.sdf_texture;
        barrier.beforeState = rhi::ResourceState::UnorderedAccess;
        barrier.afterState = rhi::ResourceState::ShaderResource;
        barrier.subresource = 0xFFFFFFFF;
        cmd->InsertBarrier(&barrier, 1);
    }

    // T3.2 (D7) + incremental dirty region: regenerate conservative min-mip
    // chain over the exact modified voxel sub-region.
    DispatchMipChain(cmd, cascade_index, regMin, regMax);
}

// --- f32 → finite f16 bit conversion (IEEE 754 half, clamped to ±32768) ---
// Used by DebugFill when P9B-2 R16_Float cascades are active; never emits Inf/NaN.
static inline u16 f32_to_f16_finite(f32 f) {
    if (!std::isfinite(f)) f = 32768.0f;
    f = std::clamp(f, -32768.0f, 32768.0f);
    u32 x;
    std::memcpy(&x, &f, sizeof(x));
    const u32 sign = (x >> 16) & 0x8000u;
    const int e = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    const u32 m = x & 0x7FFFFFu;

    if (e <= 0) {
        return static_cast<u16>(sign);
    }
    if (e >= 31) {
        return static_cast<u16>(sign | 0x7800u); // exact 32768.0 in binary16
    }
    // Round-to-nearest-even for accurate SDF quantization.
    const u32 halfMant = (m + 0x1000u) >> 13;
    if (halfMant >= 0x400u) {
        const int nextE = e + 1;
        if (nextE >= 31) return static_cast<u16>(sign | 0x7800u);
        return static_cast<u16>(sign | (static_cast<u32>(nextE) << 10));
    }
    return static_cast<u16>(sign | (static_cast<u32>(e) << 10) | halfMant);
}

bool GlobalSDF::DebugFill(std::function<f32(const math::v3&)> sdf_fn) {
    if (!initialized_ || !device_) return false;
    if (!sdf_fn) return false;

    u32 max_res = 0;
    for (const auto& c : cascades_) {
        if (c.resolution > max_res) max_res = c.resolution;
    }
    if (max_res == 0) return false;

    const bool isR16F = (cascade_format_ == rhi::DataFormat::R16_Float);
    const u64 bpt = isR16F ? sizeof(u16) : sizeof(f32);
    const u64 staging_bytes = static_cast<u64>(max_res) * max_res * max_res * bpt;
    rhi::BufferDesc bufDesc{
        staging_bytes,
        rhi::BufferType::Unknown,
        rhi::GPUMemoryUsage::Staging,
        rhi::GPUMemoryUsage::Staging,
        0,
    };
    rhi::ResourceHandle staging = device_->CreateBuffer(bufDesc);
    if (staging == rhi::handles::INVALID_RESOURCE) return false;

    utl::vector<f32> cpu_f32;
    utl::vector<u16> cpu_f16;
    if (isR16F) cpu_f16.resize(static_cast<u64>(max_res) * max_res * max_res);
    else        cpu_f32.resize(static_cast<u64>(max_res) * max_res * max_res);

    bool all_ok = true;

    for (auto& c : cascades_) {
        if (c.sdf_texture == rhi::handles::INVALID_RESOURCE) continue;
        if (!c.is_valid) continue;

        const u32 res = c.resolution;
        const f32 inv_res = 1.0f / static_cast<f32>(res);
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
                    const u64 idx = (static_cast<u64>(z) * res + y) * res + x;
                    if (isR16F) cpu_f16[idx] = f32_to_f16_finite(d);
                    else        cpu_f32[idx] = d;
                }
            }
        }

        const u64 cascade_bytes = static_cast<u64>(res) * res * res * bpt;
        const void* srcPtr = isR16F ? static_cast<const void*>(cpu_f16.data())
                                    : static_cast<const void*>(cpu_f32.data());
        if (!device_->UpdateBufferData(staging, srcPtr, cascade_bytes, 0)) {
            all_ok = false;
            continue;
        }

        auto cmdHandle = device_->CreateCommandBuffer(rhi::CommandQueueType::Graphics);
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
        c.ever_voxelized = true;
        c.full_revox_required = false;
    }

    device_->DestroyBuffer(staging);
    return all_ok;
}

} // namespace primal::graphics::nanite

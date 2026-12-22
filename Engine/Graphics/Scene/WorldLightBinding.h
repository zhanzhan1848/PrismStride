#pragma once

#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RenderGraph/RenderGraphDefinitions.h"
#include <array>
#include <cstdlib>
#include <cstring>

namespace primal::graphics {

inline bool WantsWorldLights(rhi::RHIPlatform platform) {
    if (const char* shared = std::getenv("PRIMAL_WORLD_LIGHTS");
        shared && std::strcmp(shared, "1") == 0 &&
        (platform == rhi::RHIPlatform::Vulkan || platform == rhi::RHIPlatform::Metal ||
         platform == rhi::RHIPlatform::D3D12)) {
        return true;
    }
    if (platform == rhi::RHIPlatform::Vulkan) {
        const char* option = std::getenv("PRIMAL_VK_WORLD_LIGHTS");
        return option && std::strcmp(option, "1") == 0;
    }
    if (platform == rhi::RHIPlatform::Metal) {
        const char* option = std::getenv("PRIMAL_METAL_WORLD_LIGHTS");
        return option && std::strcmp(option, "1") == 0;
    }
    if (platform == rhi::RHIPlatform::D3D12) {
        const char* option = std::getenv("PRIMAL_D3D12_WORLD_LIGHTS");
        return option && std::strcmp(option, "1") == 0;
    }
    return false;
}

// Companion element-count metadata for Metal MSL (where raw device pointers have no .length()).
struct alignas(16) WorldLightMetalMeta {
    u32 geom_counts[4]{};
    u32 surface_words{};
    u32 surface_geom_words{};
    u32 grid_words{};
    u32 sun_bounds_vec4s{};
    u32 shadow_pages{};
    u32 analytic_records{}; // valid records including the optional WLM2 suffix
    u32 audit_block_words{};
    u32 _pad{};
};
static_assert(sizeof(WorldLightMetalMeta) == 48, "WorldLightMetalMeta ABI");

// An open world-space box disjoint from all TLAS leaves. Zero extent
// disables the shortcut. Shared by sampled Vulkan lighting and its exact GI passes.
struct WorldLightEmptyBox {
    float low[4]{}, high[4]{};
};

// Traits of the WLS1 sampled population, excluding the exact hero.
struct SampledPointGroup {
    float common_power{}; // positive only for equal-power photometric points
    bool unshadowed{};
    bool reused_table{}; // WLS1 proposal order and light records are unchanged
    u32 uniform_step{}; // 24-bit fractional interval step + 1, zero selects the WLS1 search
};

struct WorldLightBinding {
    SampledPointGroup di_points{};
    WorldLightEmptyBox di_empty_box{};
    rhi::ResourceHandle table{rhi::handles::INVALID_RESOURCE};
    std::array<rhi::ResourceHandle, 4> geometry{};
    std::array<u64, 4> geometry_bytes{};
    u64 table_bytes{}; // authored header and records, excluding WLG2 metadata
    u64 metadata_bytes{}, grid_version{}, grid_snapshot{}, grid_epoch{};
    u32 grid_layout{}, grid_words{}, audit_block_words{};
    u64 TableBindingBytes() const { return table_bytes + metadata_bytes; }
    u32 slot{};
    u32 sky_samples{};
    int sky_display_mode{-1}; // -1 legacy procedural, 0 hidden, 1 authored HDR
    rhi::ResourceHandle display_sky{rhi::handles::INVALID_RESOURCE};
    u64 scene_epoch{};
    rhi::ResourceHandle immutable_material{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle diffuse_sky{rhi::handles::INVALID_RESOURCE};
    rhi::SamplerHandle sky_sampler{rhi::handles::INVALID_SAMPLER};
    rendergraph::RGResourceHandle shadow_atlas_rg{};
    rhi::ResourceHandle shadow_atlas{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle shadow_views{rhi::handles::INVALID_RESOURCE};
    u64 shadow_view_bytes{};
    rhi::ResourceHandle sun_info{rhi::handles::INVALID_RESOURCE};
    u64 sun_info_bytes{};
    u64 sun_cache_generation{};
    u32 sun_entity{};
    float sun_bias{};
    rhi::ResourceHandle candidates{rhi::handles::INVALID_RESOURCE};
    u64 candidate_bytes{};
    rhi::ResourceHandle audit_uav{rhi::handles::INVALID_RESOURCE}; // D3D12 cannot write the upload-heap SRV
    rhi::ResourceHandle surface_table{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle surface_geometry{rhi::handles::INVALID_RESOURCE};
    u64 surface_table_bytes{}, surface_geometry_bytes{};
    rhi::ResourceHandle surface_emission{rhi::handles::INVALID_RESOURCE};
    rendergraph::RGResourceHandle surface_emission_rg{};
    std::array<rhi::ResourceHandle, 4> sun_depth{};
    std::array<rendergraph::RGResourceHandle, 4> sun_depth_rg{};
    rhi::ResourceHandle metal_meta{rhi::handles::INVALID_RESOURCE};
    bool sun_only{false};
};

} // namespace primal::graphics

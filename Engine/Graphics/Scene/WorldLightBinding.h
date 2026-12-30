#pragma once

#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RenderGraph/RenderGraphDefinitions.h"
#include <array>
#include <cstdlib>
#include <cstring>

namespace prism::graphics {

// Vulkan world lighting defaults to hard shadow maps. Explicit page budgets
// without a mode switch retain the conservative atlas / BVH test contract.
enum class WorldShadowMode { Legacy, Exact, Map };

inline WorldShadowMode SelectWorldShadowMode(rhi::RHIPlatform platform, const char* mode,
                                             const char* pages, const char* vkPages, const char* audit) {
    if (platform != rhi::RHIPlatform::Vulkan) return WorldShadowMode::Legacy;
    if (mode && std::strcmp(mode, "0") == 0) return WorldShadowMode::Exact;
    if (mode && std::strcmp(mode, "1") == 0) return WorldShadowMode::Map;
    if (pages || vkPages || (audit && std::strcmp(audit, "1") == 0)) return WorldShadowMode::Legacy;
    return WorldShadowMode::Map;
}

inline WorldShadowMode GetWorldShadowMode(rhi::RHIPlatform platform) {
    return SelectWorldShadowMode(platform, std::getenv("PRIMAL_VK_WORLD_SHADOW_MAP"),
                                 std::getenv("PRIMAL_LIGHT_SHADOW_PAGES"),
                                 std::getenv("PRIMAL_VK_LIGHT_SHADOW_PAGES"),
                                 std::getenv("PRIMAL_VK_SUN_SCREEN_AUDIT"));
}

inline bool WantsWorldShadowMap(rhi::RHIPlatform platform) {
    return GetWorldShadowMode(platform) == WorldShadowMode::Map;
}

inline bool ForceWorldShadowRedraw() {
    const char* value = std::getenv("PRIMAL_VK_SHADOW_FORCE_REDRAW");
    return value && std::strcmp(value, "1") == 0;
}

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
    u32 analytic_records{};
    u32 _pad[2]{};
};
static_assert(sizeof(WorldLightMetalMeta) == 48, "WorldLightMetalMeta ABI");

struct WorldLightBinding {
    rhi::ResourceHandle table{rhi::handles::INVALID_RESOURCE};
    std::array<rhi::ResourceHandle, 4> geometry{};
    std::array<u64, 4> geometry_bytes{};
    u64 table_bytes{};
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
    rhi::ResourceHandle surface_table{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle surface_geometry{rhi::handles::INVALID_RESOURCE};
    u64 surface_table_bytes{}, surface_geometry_bytes{};
    rhi::ResourceHandle surface_emission{rhi::handles::INVALID_RESOURCE};
    rendergraph::RGResourceHandle surface_emission_rg{};
    std::array<rhi::ResourceHandle, 4> sun_depth{};
    std::array<rendergraph::RGResourceHandle, 4> sun_depth_rg{};
    rhi::ResourceHandle metal_meta{rhi::handles::INVALID_RESOURCE};
    // One-based TLAS node excluded from the background visibility key.
    u32 sun_moving_leaf{};
    bool sun_only{false};
    math::v3 procedural_sky_scale{1.f, 1.f, 1.f};
};

} // namespace prism::graphics

// include 列表对所有编译器统一。此前 _MSC_VER 分支只保留了文件早期版本的 8 个
// include，后来新增的 PipelineLight/Transform/std::cerr 等代码只更新了 __clang__
// 分支——MSVC 编译时 PipelineLightDesc、transform::component_cache、std::cerr
// 全部未声明（report-14 的 C2039/C2065 级联）。GCC 此前无任何分支可用，一并修复。
#include "Common.h"
#include "CommonHeaders.h"
#include "Graphics/RenderPipeline/RenderPipeline.h"
#include "Graphics/RenderPipeline/StandardRenderPipeline.h"
#include "Graphics/Utils/HaltonSequence.h"
#include "Graphics/RenderPipeline/ResourceLifetimeCycle.h"
#include "Graphics/Nanite/NaniteStreamingManager.h"
#include "Graphics/Nanite/GPUDrivenDrawPipeline.h"
#include "Graphics/Nanite/NanitePoolPressure.h"
#include "Graphics/RenderPipeline/StreamingMesh.h"
#include "Graphics/Fluid/OceanMesh.h"
#include "Graphics/Fluid/LiquidMesh.h"
#include "Graphics/RenderPipeline/Modules/ForwardSceneRenderer.h"
#include "Fluid/FluidSession.h"
#include "Engine/Fluid/LiquidSurfaceMesh.h"
#include "Fluid/PointCachePlayback.h"
#include "ParticleFX/interop/CacheFileIO.h"
#include "FluidAPI.h"
#include "Simulation/SimulationAPI.h"
#include "NeuralObservation.h"
#include "Graphics/RenderPipeline/PipelineQualityConfig.h"
#include "Graphics/RenderPipeline/GIEditorPanel.h"   // M6/T6.1 GI 面板 API（轻量头）
#include "Graphics/RenderPipeline/GIVolumeGizmo.h"   // M6/T6.2 GI volume gizmo（轻量头）
#include "Graphics/Lumen/LumenTypes.h"
#include "Graphics/Scene/RenderSceneSnapshot.h"
#include "Graphics/Scene/WorldLightBinding.h"
#include "Graphics/RenderGraph/LumenCompareCapture.h"
#include "PipelineLightDesc.h"
#include "DiagnosticsAPI.h"
#include "Components/Transform.h"
#include "EngineAPI/Light.h"
#include "Components/Light.h"
#include "Components/Entity.h"
#include "EngineAPI/GameEntity.h"
#include "EngineAPI/GameEntity_impl.h"
#include "Graphics/Camera/RenderViewBuilder.h"
#include "Graphics/Scene/LightSyncSystem.h"
#include "Graphics/RHI/Core/RHITypes.h"  // for rhi::handles::INVALID_SYNC
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RenderTexture.h"      // for RenderTexture::GetDesc/GetHandle
#include "Graphics/Renderer.h"           // for graphics::render_surface definition
#include "EngineAPIInternal.h"           // for engine_dll::GetRenderTarget/GetSurface
// include 顺序敏感：StaticProbeBaker.h 经 BVH.hpp 打开 prism::graphics::utl，
// 遮蔽后续头文件对 prism::utl（vector）的名字查找——必须放在上面所有 Engine
// 头之后。其完整类型仅为下方 GIBakeStaticProbes 的 ProbeBakingScene/Params。
#include "Graphics/Lumen/StaticProbe/StaticProbeBaker.h"
#include "Content/ContentToEngine.h"
#include "Graphics/Utilities/GeometryFirstHit.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/Utilities/GeometryBVHStore.h"
#include "Graphics/Utilities/CPUStallAudit.h"
#include <cmath>
#include <array>
#include <cstdlib>
#include <exception>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>
#include "Engine/Common/CoreLogStream.h"

#if defined(_MSC_VER)
#pragma comment(lib, "Engine.lib")
#endif

using namespace prism;
using namespace prism::graphics;

// Existing EngineDLL entry points used for the opaque buoyancy-body mesh.
EDITOR_INTERFACE u64 ProceduralMeshCreate(u32 mesh_type, const f32* params, u32 param_count);
EDITOR_INTERFACE void ProceduralMeshDestroy(u64 content_id);
EDITOR_INTERFACE void SetEntityTransform(id::id_type entity_id, const f32* position,
                                         const f32* rotation, const f32* scale);

namespace {

// Forward declaration via extern — definition is later in this TU's
// anonymous namespace. GetStdPipeline prefers g_owned_pipeline (set by
// CreateStandardRenderPipeline) over RenderPipeline::Get() to avoid an
// ODR split between the dylib's `s_instance = this` write and its
// inline-Get() read when the test binary also statically links libEngine.a.
extern StandardRenderPipeline* g_owned_pipeline;

// The editor learns the native viewport size before it creates the owned
// pipeline.  Preserve that size so CreateStandardRenderPipeline can apply it
// before SetLumenConfig initializes ForwardSceneRenderer and its fixed-size
// render targets.  Previously SetPipelineViewportSize silently returned when
// no pipeline existed, leaving the renderer at its 1280x720 defaults even
// when the embedded target was a different size (for example 846x407).
u32 g_pending_viewport_width = 0;
u32 g_pending_viewport_height = 0;

StandardRenderPipeline* GetStdPipeline() {
    if (g_owned_pipeline) return g_owned_pipeline;
    auto* p = RenderPipeline::Get();
    return p ? static_cast<StandardRenderPipeline*>(p) : nullptr;
}

// Build quaternion that rotates +Z to `fwd`. Handles degenerate input.
// Used to translate a PipelineLightDesc direction vector into the Transform
// component rotation that the engine's forward-render / deferred lighting
// expects (lights face down +Z by convention in this engine).
prism::math::v4 quat_from_forward(prism::math::v3 fwd) {
    // Clamp tiny vectors to a default to avoid NaN.
    float len_sq = fwd.x * fwd.x + fwd.y * fwd.y + fwd.z * fwd.z;
    if (len_sq < 1e-10f) {
        return prism::math::v4{0.f, 0.f, 0.f, 1.f};  // identity
    }
    float inv = 1.f / std::sqrt(len_sq);
    fwd.x *= inv; fwd.y *= inv; fwd.z *= inv;

    prism::math::v3 axis{0.f, 0.f, 1.f};
    float d = axis.x * fwd.x + axis.y * fwd.y + axis.z * fwd.z;
    if (d > 0.99999f) return prism::math::v4{0.f, 0.f, 0.f, 1.f};       // identity
    if (d < -0.99999f) return prism::math::v4{0.f, 1.f, 0.f, 0.f};      // 180° around Y

    prism::math::v3 xyz{
        axis.y * fwd.z - axis.z * fwd.y,
        axis.z * fwd.x - axis.x * fwd.z,
        axis.x * fwd.y - axis.y * fwd.x
    };
    float w = 1.f + d;
    // Normalize
    float n = std::sqrt(xyz.x * xyz.x + xyz.y * xyz.y + xyz.z * xyz.z + w * w);
    return prism::math::v4{xyz.x / n, xyz.y / n, xyz.z / n, w / n};
}

// Apply position + optional rotation (from forward direction) to the light
// entity's Transform component via the public component_cache + update() API.
// The transform_id is derived from entity_id (same underlying value).
void apply_light_transform(id::id_type entity_id,
                           const prism::math::v3& position,
                           const prism::math::v3* fwd_optional) {
    transform::component_cache cache{};
    cache.id = transform::transform_id{ entity_id };
    cache.flags = transform::component_flags::position;
    cache.position = position;
    if (fwd_optional) {
        cache.flags |= transform::component_flags::rotation;
        cache.rotation = quat_from_forward(*fwd_optional);
    }
    transform::update(&cache, 1);
}

// Validate all numeric inputs on PipelineLightDesc are finite (rejects NaN/Inf
// which would flow into the engine unguarded and, under -ffast-math, could
// silently corrupt downstream comparisons).
bool light_desc_floats_ok(const PipelineLightDesc* d) {
    using std::isfinite;
    for (int i = 0; i < 3; ++i) {
        if (!isfinite(d->color[i])) return false;
        if (!isfinite(d->position[i])) return false;
        if (!isfinite(d->direction[i])) return false;
    }
    if (!isfinite(d->intensity)) return false;
    if (!isfinite(d->range)) return false;
    if (!isfinite(d->umbra)) return false;
    if (!isfinite(d->penumbra)) return false;
    return true;
}
}

prism::graphics::FinalBlitModule* prism::engine_dll::GetWindowBlit() {
    auto* pipeline = GetStdPipeline();
    return pipeline ? pipeline->GetFinalBlitModule() : nullptr;
}

namespace {
// Keep native parameter-descriptor offsets. Only explicitly listed POD fields
// cross the boundary. GI volume ownership stays with the volume CRUD API.
static_assert(sizeof(RenderPipelineSettings) <= UINT32_MAX);
static_assert(sizeof(bool) == 1 && sizeof(u32) == 4);

template<class Settings, class Transfer>
void VisitSettingsFields(Settings& settings, Transfer transfer) {
    const auto field = [&](auto& member) {
        static_assert(std::is_trivially_copyable_v<std::remove_reference_t<decltype(member)>>);
        const auto offset = reinterpret_cast<const unsigned char*>(&member) -
                            reinterpret_cast<const unsigned char*>(&settings);
        transfer(member, offset);
    };
    field(settings.quality);
    field(settings.lighting);
    field(settings.advanced);
    field(settings.bloom);
    field(settings.taa);
    field(settings.ssr);
    field(settings.volume);
    field(settings.froxel);
    field(settings.fluid);
    auto& gi = settings.lumen;
    field(gi.quality);
    field(gi.axes);
    field(gi.ssgi_ray_count);
    field(gi.ssgi_radius);
    field(gi.ssgi_temporal_weight);
    field(gi.ddgi_probe_count_x);
    field(gi.ddgi_probe_count_y);
    field(gi.ddgi_probe_count_z);
    field(gi.ddgi_rays_per_probe);
    field(gi.ddgi_probe_spacing);
    field(gi.ddgi_irradiance_temporal_weight);
    field(gi.ddgi_depth_temporal_weight);
    field(gi.ddgi_ray_max_distance);
    field(gi.ddgi_fit_to_bounds);
    field(gi.ddgi_fit_bounds_min);
    field(gi.ddgi_fit_bounds_max);
    field(gi.ddgi_fit_margin);
    field(gi.ddgi_fit_bounds_auto);
    field(gi.ddgi_enable_far_volume);
    field(gi.ddgi_far_probe_count_x);
    field(gi.ddgi_far_probe_count_y);
    field(gi.ddgi_far_probe_count_z);
    field(gi.ddgi_far_probe_spacing);
    field(gi.ddgi_far_ray_max_distance);
    field(gi.surface_cache_atlas_size);
    field(gi.surface_cache_page_size);
    field(gi.surface_cache_capture_budget);
    field(gi.surface_cache_max_cards);
    field(gi.surface_cache_update_distance);
    field(gi.surface_cache_importance_weight);
    field(gi.gtao_radius);
    field(gi.gtao_power);
    field(gi.gtao_direction_count);
    field(gi.gtao_sample_count);
    field(gi.gtao_temporal_weight);
    field(gi.ssdo_radius);
    field(gi.ssdo_sample_count);
    field(gi.ssdo_depth_bias);
    field(gi.ssdo_color_bleed_intensity);
    field(gi.ssdo_temporal_weight);
    field(gi.shadow_cascade_count);
    field(gi.shadow_map_resolution);
    field(gi.shadow_cascade_split_0);
    field(gi.shadow_cascade_split_1);
    field(gi.shadow_quality);
    field(gi.screen_probes_spacing);
    field(gi.screen_probes_rays);
    field(gi.screen_probes_jitter);
    field(gi.screen_probes_far_cache_start);
    field(gi.screen_probes_importance);
    field(gi.screen_probes_adaptive_pos_error);
    field(gi.wrc_enable);
    field(gi.wrc_probe_count_x);
    field(gi.wrc_probe_count_y);
    field(gi.wrc_probe_count_z);
    field(gi.wrc_probe_spacing);
    field(gi.wrc_rays_per_probe);
    field(gi.wrc_ray_max_distance);
    field(gi.wrc_update_budget_probes_per_frame);
    field(gi.wrc_enable_far_volume);
    field(gi.wrc_far_probe_count_x);
    field(gi.wrc_far_probe_count_y);
    field(gi.wrc_far_probe_count_z);
    field(gi.wrc_far_probe_spacing);
    field(gi.wrc_far_ray_max_distance);
    field(gi.wrc_propagate_sc);
    field(gi.wrc_spgi_consume);
    field(gi.max_gi_time_ms);
    field(gi.ssgi_use_history_depth);
    field(gi.ssgi_enable_edge_trace);
    field(gi.screen_probes_near_field_mode);
    field(gi.ddgi_use_surface_transport);
    field(gi.ddgi_sync_depth_history);
    field(gi.ddgi_enable_placement_sdf);
}

void ReadSettingsFields(void* out) {
    auto* p = GetStdPipeline();
    if (p) {
        VisitSettingsFields(p->GetSettings(), [out](const auto& field, size_t offset) {
            std::memcpy(static_cast<unsigned char*>(out) + offset, &field, sizeof(field));
        });
    } else {
        RenderPipelineSettings defaults{};
        VisitSettingsFields(defaults, [out](const auto& field, size_t offset) {
            std::memset(static_cast<unsigned char*>(out) + offset, 0, sizeof(field));
        });
    }
}
} // namespace

extern "C" {

// ============================================================================
// Pass Toggles
// ============================================================================

EDITOR_INTERFACE void SetRenderPassEnabled(u32 pass_id, u32 enabled) {
    auto* p = GetStdPipeline();
    if (!p) return;
    p->SetPassEnabled(static_cast<RenderPassID>(pass_id), enabled != 0);
}

EDITOR_INTERFACE u32 IsRenderPassEnabled(u32 pass_id) {
    auto* p = GetStdPipeline();
    if (!p) return 0;
    return p->IsPassEnabled(static_cast<RenderPassID>(pass_id)) ? 1u : 0u;
}

EDITOR_INTERFACE u32 IsRenderPassActive(u32 pass_id) {
    auto* p = GetStdPipeline();
    if (!p) return 0;
    return p->IsPassActive(static_cast<RenderPassID>(pass_id)) ? 1u : 0u;
}

EDITOR_INTERFACE u32 GetRenderPassCount() {
    return StandardRenderPipeline::GetPassCount();
}

// ============================================================================
// Settings
// ============================================================================

EDITOR_INTERFACE u32 GetRenderPipelineSettingsSizeNative() {
    return static_cast<u32>(sizeof(RenderPipelineSettings));
}

EDITOR_INTERFACE void GetRenderPipelineSettings(RenderPipelineSettings* out) {
    if (out) ReadSettingsFields(out);
}

EDITOR_INTERFACE u32 GetRenderPipelineSettingsChecked(void* out, u32 size) {
    if (!out || size != GetRenderPipelineSettingsSizeNative()) return 0;
    std::memset(out, 0, size); // opaque buffer, including the unused vector slot
    ReadSettingsFields(out);
    return 1;
}

EDITOR_INTERFACE u32 UpdateRenderPipelineSettingsChecked(const void* in, u32 size) {
    auto* p = GetStdPipeline();
    if (!p || !in || size != GetRenderPipelineSettingsSizeNative()) return 0;
    auto next = p->GetSettings();
    VisitSettingsFields(next, [in](auto& field, size_t offset) {
        std::memcpy(&field, static_cast<const unsigned char*>(in) + offset, sizeof(field));
    });
    p->UpdateSettings(next);
    return 1;
}

EDITOR_INTERFACE void UpdateRenderPipelineSettings(const RenderPipelineSettings* settings) {
    UpdateRenderPipelineSettingsChecked(settings, GetRenderPipelineSettingsSizeNative());
}

EDITOR_INTERFACE void PipelineSetSceneAssetContext(const char* scene_dir, const char* scene_name) {
    if (auto* p = GetStdPipeline()) p->SetSceneAssetContext(scene_dir ? scene_dir : "", scene_name ? scene_name : "");
}

EDITOR_INTERFACE void PipelineSetDDGIPlacementSdfPath(const char* cache_path) {
    if (auto* p = GetStdPipeline()) p->SetDDGIPlacementSdfOverride(cache_path ? cache_path : "");
}

// ============================================================================
// Parameter Introspection (static data)
// ============================================================================

EDITOR_INTERFACE const ParamDescriptor* GetPipelineParamDescriptors(u32* out_count) {
    if (!out_count) return nullptr;
    return GetParamDescriptors(*out_count);
}

EDITOR_INTERFACE void GetPipelinePassInfo(u32 pass_id,
    const char** out_name, const char** out_description, u32* out_default_enabled) {
    if (pass_id >= static_cast<u32>(RenderPassID::Count)) return;
    const auto& info = GetRenderPassInfo(static_cast<RenderPassID>(pass_id));
    if (out_name)             *out_name = info.name;
    if (out_description)      *out_description = info.description;
    if (out_default_enabled)  *out_default_enabled = info.default_enabled ? 1u : 0u;
}

// ============================================================================
// Viewport
// ============================================================================

EDITOR_INTERFACE void SetPipelineViewportSize(u32 width, u32 height) {
    if (width == 0 || height == 0) return;
    g_pending_viewport_width = width;
    g_pending_viewport_height = height;
    auto* p = GetStdPipeline();
    if (!p) return;
    p->SetViewportSize(width, height);
}

// ============================================================================
// Shader Hot-Reload
// ============================================================================

EDITOR_INTERFACE u32 ReloadPipelineShader(u64 shader_handle, const void* data, u32 data_size) {
    if (!data || data_size == 0) return 0;
    auto* p = GetStdPipeline();
    if (!p) return 0;
    return p->ReloadShader(
        static_cast<rhi::ShaderHandle>(shader_handle), data, data_size) ? 1u : 0u;
}

// ============================================================================
// Mesh Entity Registration (content_id → ECS entity → render pipeline)
// ============================================================================

EDITOR_INTERFACE u32 HasRenderPipeline() {
    return GetStdPipeline() != nullptr ? 1u : 0u;
}

// Import a cooked texture on the exact RHI device owned by the World Editor's
// StandardRenderPipeline. The generic content import path cannot infer this
// device because editor-created devices are not registered in the legacy
// global device manager; importing there produces a content id without an RHI
// handle and ForwardSceneRenderer consequently falls back to white.
static u64 ImportPipelineTexture(rhi::RHIDeviceBase* device, const u8* bytes, const char* label) {
    const auto texture_id = content::create_resource(
        bytes, content::asset_type::texture, content::GraphicsAPI::RHI, device);
    if (texture_id == id::invalid_id) return id::invalid_id;
    if (content::get_rhi_texture_handle(texture_id) == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[ImportPipelineTexture] texture has no RHI handle: " << label;
        content::destroy_resource(texture_id, content::asset_type::texture);
        return id::invalid_id;
    }
    return texture_id;
}

EDITOR_INTERFACE u64 PipelineImportCookedTexture(const char* path) {
    auto* p = GetStdPipeline();
    if (!p || !p->GetDevice() || !path) {
        return static_cast<u64>(id::invalid_id);
    }

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return static_cast<u64>(id::invalid_id);
    const auto size = file.tellg();
    if (size <= 0) return static_cast<u64>(id::invalid_id);
    file.seekg(0, std::ios::beg);
    std::vector<u8> bytes(static_cast<size_t>(size));
    if (!file.read(reinterpret_cast<char*>(bytes.data()), size)) {
        return static_cast<u64>(id::invalid_id);
    }

    return ImportPipelineTexture(p->GetDevice(), bytes.data(), path);
}

// One cooked 2D slice: width, height, row pitch, slice pitch (u32), then RGBA8.
// The editor retains the supplied bytes only for this synchronous upload.
EDITOR_INTERFACE u64 PipelineImportEditorRgba8(const u8* slice, u32 size, u32 width, u32 height,
                                              u32 format, u32 flags, u32 srgb) {
    auto* p = GetStdPipeline();
    using F = content::texture_flags;
    u32 layout[4];
    if (!p || !p->GetDevice() || !slice || size < sizeof(layout) || !width || !height ||
        (format != 28 && format != 29 && format != 70) || srgb > 1 ||
        (flags & (F::is_hdr | F::is_cube_map | F::is_volume_map)) ||
        (srgb && (flags & F::is_imported_as_normal_map))) return id::invalid_id;

    std::memcpy(layout, slice, sizeof(layout));
    const auto [w, h, rowPitch, slicePitch] = layout;
    if (w != width || h != height || rowPitch < u64(width) * 4 ||
        slicePitch != u64(rowPitch) * height || slicePitch != size - sizeof(layout)) return id::invalid_id;

    // Match portable TEXR sampling. The Metal cooker uses format 70, while
    // ContentToEngine takes DXGI IDs and Vulkan expects tightly packed rows.
    flags = srgb ? flags | F::is_srgb : flags & ~F::is_srgb;
    const u32 row = width * 4, pixels = row * height;
    const u32 header[] = {width, height, 1, flags, 1, srgb ? 29u : 28u, row, pixels};
    std::vector<u8> raw(sizeof(header) + pixels);
    std::memcpy(raw.data(), header, sizeof(header));
    const u8* src = slice + sizeof(layout);
    u8* dst = raw.data() + sizeof(header);
    if (rowPitch == row) {
        std::memcpy(dst, src, pixels);
    } else {
        for (u32 y = 0; y < height; ++y)
            std::memcpy(dst + y * row, src + y * rowPitch, row);
    }
    return ImportPipelineTexture(p->GetDevice(), raw.data(), "editor RGBA8");
}

// Releases a texture imported by either pipeline texture path once every
// consumer is gone. An already released or failed import is harmless.
EDITOR_INTERFACE u32 PipelineReleaseCookedTexture(u64 id64) {
    const auto tid = static_cast<id::id_type>(id64);
    if (tid == id::invalid_id || content::get_rhi_texture_handle(tid) == rhi::handles::INVALID_RESOURCE)
        return 0;
    content::destroy_resource(tid, content::asset_type::texture);
    return 1;
}

EDITOR_INTERFACE void PipelineReserveTransientMesh(u64 geometry, u32 slots) {
    if (auto* pipeline = GetStdPipeline())
        pipeline->ReserveTransientMesh(static_cast<id::id_type>(geometry), slots);
}

// Register a mesh resource with the pipeline and create an ECS entity that
// participates in rendering. geometry_content_id from ProceduralMeshCreate or
// ImportSceneBinary; texture_content_ids is typically [albedo, normal, orm]
// (use 0 / invalid_id for fallback). Returns entity_id, 0 on failure.
EDITOR_INTERFACE u64 PipelineRegisterMeshEntity(u64 geometry_content_id,
                                                const u64* texture_content_ids,
                                                u32 texture_count) {
    auto* p = GetStdPipeline();
    if (!p) return 0;
    // id::invalid_id = 0xffffffff (u32) cast to u64. Slot 0 is a VALID id
    // (first slot allocated by the FreeList). Treat only invalid_id as
    // failure, NOT 0.
    constexpr u64 kInvalidContentId = static_cast<u64>(0xffffffffu);
    if (geometry_content_id == kInvalidContentId) return 0;

    // Convert u64 array → id::id_type array for the engine API.
    // Caller may pass nullptr + texture_count=0 for untextured meshes.
    static thread_local id::id_type tex_buf[8];
    const id::id_type* tex_ptr = nullptr;
    if (texture_content_ids && texture_count > 0) {
        const u32 n = (texture_count < 8) ? texture_count : 8;
        for (u32 i = 0; i < n; ++i) {
            tex_buf[i] = static_cast<id::id_type>(texture_content_ids[i]);
        }
        tex_ptr = tex_buf;
        texture_count = n;
    }

    const id::id_type eid = p->RegisterMeshEntity(
        static_cast<id::id_type>(geometry_content_id), tex_ptr, texture_count);
    return static_cast<u64>(eid);
}

EDITOR_INTERFACE u32 PipelineBeginWorldMaterials(u32 albedo, u32 normal, u32 orm) {
    return nanite::GPUDrivenDrawPipeline::Get().BeginWorldMaterials({albedo, normal, orm}) ? 1u : 0u;
}

// Editor proxies have been removed by the synchronizer. Confirm the last
// submission before replacing the arrays or releasing their source textures.
EDITOR_INTERFACE u32 PipelineBeginEditorMaterials(u32 albedo, u32 normal, u32 orm) {
    auto* pipeline = GetStdPipeline();
    if (!pipeline || !pipeline->DrainResourceSubmissions()) return 0;
    return PipelineBeginWorldMaterials(albedo, normal, orm);
}

// Each entry addresses the cooked material header, independent of primitive order.
// textureIds contains [albedo, normal, ORM] per entry, UINT32_MAX for an omitted map.
EDITOR_INTERFACE u64 PipelineRegisterMeshEntityMaterials(u64 geometry, const u32* slots,
                                                         const u64* textureIds, u32 count) {
    auto* p = GetStdPipeline();
    if (!p || geometry >= id::invalid_id || !slots || !textureIds || !count) return id::invalid_id;
    StandardRenderPipeline::MeshMaterialTextures materials;
    for (u32 i = 0; i < count; ++i) {
        auto [it, inserted] = materials.try_emplace(slots[i]);
        if (!inserted) return id::invalid_id;
        for (size_t role = 0; role < 3; ++role) {
            const auto texture = textureIds[size_t(i)*3 + role];
            if (texture > id::invalid_id) return id::invalid_id;
            it->second[role] = static_cast<id::id_type>(texture);
        }
    }
    return p->RegisterMeshEntity(static_cast<id::id_type>(geometry), nullptr, 0, &materials);
}

// A budgeted material batch updates descriptors only after all earlier draws finish.
EDITOR_INTERFACE u32 PipelineAssignMeshTextureBatch(const u32* entities, const u64* textureIds, u32 count) {
    auto* p = GetStdPipeline();
    if (!p || !p->GetDevice() || !entities || !textureIds || !count) return 0;
    p->GetDevice()->WaitIdle();
    for (u32 i = 0; i < count; ++i) {
        const auto* ids = textureIds + size_t(i) * 3;
        id::id_type textures[3];
        for (size_t role = 0; role < 3; ++role) {
            if (ids[role] > id::invalid_id) return i;
            textures[role] = static_cast<id::id_type>(ids[role]);
            if (textures[role] != id::invalid_id &&
                content::get_rhi_texture_handle(textures[role]) == rhi::handles::INVALID_RESOURCE) return i;
        }
        if (!p->UpdateMeshEntityTextures(entities[i], textures)) return i;
    }
    return count;
}

EDITOR_INTERFACE void PipelineSetCosmeticSpriteLimit(u32 limit) {
    if (auto* p = GetStdPipeline(); p && p->GetForwardRenderer())
        p->GetForwardRenderer()->SetSpriteDrawLimit(limit);
}

EDITOR_INTERFACE u32 PipelineOmittedCosmeticSprites() {
    auto* p = GetStdPipeline();
    return p && p->GetForwardRenderer() ? p->GetForwardRenderer()->OmittedSprites() : 0;
}

// Unregister a mesh entity and destroy the underlying ECS entity.
// Safe to call with invalid_id (no-op). Note: 0 is a VALID entity id
// (first slot allocated by ECS); only id::invalid_id (0xffffffff) is null.
EDITOR_INTERFACE void PipelineUnregisterMeshEntity(u64 entity_id) {
    auto* p = GetStdPipeline();
    constexpr u64 kInvalidId = static_cast<u64>(0xffffffffu);
    if (!p || entity_id == kInvalidId) return;
    p->UnregisterMeshEntity(static_cast<id::id_type>(entity_id));
}

// ============================================================================
// Material-graph compiled variants (editor world-material path)
// ============================================================================

// Compile the graph JSON (editor serialization with absolute texture paths,
// the same expansion the preview pane uses) and attach the resulting
// generated-shader pipeline as the entity's material. Returns 1 on success.
// On failure nothing changes — the entity keeps rendering through the fixed
// three-slot material path, and the reason is logged to stderr.
EDITOR_INTERFACE u32 PipelineSetEntityMaterialGraph(u32 entity_id, const char* utf8_json) {
    auto* p = GetStdPipeline();
    auto* fwd = p ? p->GetForwardRenderer() : nullptr;
    if (!fwd || !utf8_json) return 0;
    return fwd->SetEntityGraphMaterial(static_cast<id::id_type>(entity_id), utf8_json)
               != ForwardSceneRenderer::kInvalidGraphVariant
               ? 1u : 0u;
}

// Detach a previously registered graph material from an entity (e.g. when
// the inspector replaces the material with one that has no graph).
EDITOR_INTERFACE void PipelineClearEntityMaterialGraph(u32 entity_id) {
    auto* p = GetStdPipeline();
    auto* fwd = p ? p->GetForwardRenderer() : nullptr;
    if (!fwd) return;
    fwd->ClearEntityGraphMaterial(static_cast<id::id_type>(entity_id));
}

// ============================================================================
// Streaming Mesh Entity Registration (Phase 9.3b)
// ============================================================================
// GPU-resident streaming meshes (e.g., from GlobalSDFMeshNode) bypass
// content_id and register here directly. Caller owns the StreamingMesh's
// GPU buffers; the pipeline holds only a non-owning pointer.

EDITOR_INTERFACE u64 PipelineRegisterStreamingMeshEntity(
    prism::graphics::StreamingMesh* streaming_mesh,
    const f32* bounds_min,
    const f32* bounds_max)
{
    auto* p = GetStdPipeline();
    if (!p || streaming_mesh == nullptr || !streaming_mesh->IsValid()) return 0;
    if (bounds_min == nullptr || bounds_max == nullptr) return 0;
    auto* scene = p->GetCurrentScene();
    if (scene == nullptr) return 0;

    prism::math::v3 bmin{bounds_min[0], bounds_min[1], bounds_min[2]};
    prism::math::v3 bmax{bounds_max[0], bounds_max[1], bounds_max[2]};
    // C ABI clients are single-buffered (no triple-buffering) — slot=0.
    const id::id_type eid = scene->RegisterStreamingMesh(streaming_mesh, 0, bmin, bmax);
    return eid == id::invalid_id ? 0u : static_cast<u64>(eid);
}

EDITOR_INTERFACE u64 PipelineRegisterPublishedStreamingMesh(prism::graphics::PublishedStreamingMesh* mesh,
                                                          const f32* lo, const f32* hi) {
    auto* p = GetStdPipeline();
    auto* scene = p ? p->GetCurrentScene() : nullptr;
    if (!scene || !mesh || !lo || !hi || mesh->sections.empty()) return 0;
    return scene->RegisterStreamingMesh(mesh, mesh->slot, {lo[0],lo[1],lo[2]}, {hi[0],hi[1],hi[2]});
}

EDITOR_INTERFACE u64 PipelineCreateStreamingMaterial(u64 albedo) {
    auto* p = GetStdPipeline();
    auto* fwd = p ? p->GetForwardRenderer() : nullptr;
    return fwd ? fwd->CreateStreamingMaterial(albedo) : prism::graphics::rhi::handles::INVALID_DESCRIPTOR_SET;
}

EDITOR_INTERFACE void PipelineUpdateStreamingMeshEntity(
    u64 entity_id,
    u64 generation,
    const f32* bounds_min,
    const f32* bounds_max)
{
    auto* p = GetStdPipeline();
    if (!p || entity_id == 0) return;
    if (bounds_min == nullptr || bounds_max == nullptr) return;
    auto* scene = p->GetCurrentScene();
    if (scene == nullptr) return;

    prism::math::v3 bmin{bounds_min[0], bounds_min[1], bounds_min[2]};
    prism::math::v3 bmax{bounds_max[0], bounds_max[1], bounds_max[2]};
    scene->UpdateStreamingMesh(static_cast<id::id_type>(entity_id), generation, bmin, bmax);
}

EDITOR_INTERFACE void PipelineUnregisterStreamingMeshEntity(u64 entity_id) {
    auto* p = GetStdPipeline();
    if (!p || entity_id == 0) return;
    auto* scene = p->GetCurrentScene();
    if (scene == nullptr) return;
    scene->UnregisterStreamingMesh(static_cast<id::id_type>(entity_id));
}

// ============================================================================
// Editor Mode Toggle
// ============================================================================

// Enable/disable editor mode (lightweight forward rendering path).
EDITOR_INTERFACE void PipelineSetEditorMode(u32 enable) {
    auto* p = GetStdPipeline();
    if (!p) return;
    p->SetEditorMode(enable != 0);
}

EDITOR_INTERFACE u32 PipelineIsEditorMode() {
    auto* p = GetStdPipeline();
    if (!p) return 0;
    return p->IsEditorMode() ? 1u : 0u;
}

static bool play_collision_cache_enabled() {
    const auto* value = std::getenv("PRIMAL_PLAY_COLLISION_CACHE");
    return value && std::strcmp(value, "1") == 0;
}

EDITOR_INTERFACE void PipelineClearPlayShapeCache() {
    simulation::clear_play_shape_cache();
}

// Clear with count=0. Mesh IDs are registered render proxies for authored static geometry.
EDITOR_INTERFACE u32 PipelineSetPlayCameraCollision(const u32* meshes, u32 count) {
    auto* p = GetStdPipeline();
    return p && (meshes || !count) && p->SetPlayCameraCollision(meshes, count, play_collision_cache_enabled());
}

static bool play_partitions_enabled() {
    const auto* value = std::getenv("PRIMAL_PLAY_COLLISION_PARTITIONS");
    return value && std::strcmp(value, "1") == 0 && play_collision_cache_enabled();
}

static bool collect_play_triangles(std::span<const ray_geometry::InstanceInput> geometry,
                                   std::vector<prism::math::v3>& vertices, bool correctWinding) {
    for (const auto& instance : geometry) {
        if (!instance.mesh) return false;
        bool reverse = false;
        if (correctWinding) {
            const auto axis = [&](u32 i) { return prism::math::xyz(prism::math::column(instance.world, i)); };
            const float det = rhi::math::Dot(axis(0), rhi::math::Cross(axis(1), axis(2)));
            if (!std::isfinite(det) || det == 0) return false;
            reverse = det < 0;
        }
        for (const auto& triangle : instance.mesh->triangles) {
            const prism::math::v4 corner{triangle.a[0], triangle.a[1], triangle.a[2], 1.f};
            const auto a = instance.world * corner;
            const auto b = instance.world * (corner + prism::math::v4{triangle.e1[0], triangle.e1[1], triangle.e1[2], 0.f});
            const auto c = instance.world * (corner + prism::math::v4{triangle.e2[0], triangle.e2[1], triangle.e2[2], 0.f});
            vertices.push_back(prism::math::xyz(a));
            vertices.push_back(prism::math::xyz(reverse ? c : b));
            vertices.push_back(prism::math::xyz(reverse ? b : c));
        }
    }
    return !vertices.empty();
}

static bool prepare_play_cells(std::span<const ray_geometry::InstanceInput> geometry, u64* body) {
    // Keep crossing objects intact. The owner is the 16 m cell containing
    // the transformed box centre. Index locally so another cell can unload.
    std::map<std::array<float, 2>, std::vector<ray_geometry::InstanceInput>> cells;
    for (const auto& instance : geometry) {
        if (!instance.mesh || instance.mesh->nodes.empty()) return false;
        const auto& box = instance.mesh->nodes[0];
        const auto center = instance.world * prism::math::v4{
            (box.lo[0] + box.hi[0]) * .5f, (box.lo[1] + box.hi[1]) * .5f,
            (box.lo[2] + box.hi[2]) * .5f, 1.f};
        if (!std::isfinite(center.x) || !std::isfinite(center.y) || !std::isfinite(center.z)) return false;
        auto& cell = cells[{std::floor(center.x / 16.f), std::floor(center.z / 16.f)}];
        cell.push_back({instance.mesh, instance.world, static_cast<u32>(cell.size())});
    }
    std::vector<simulation::play_mesh_partition> parts;
    parts.reserve(cells.size());
    for (const auto& entry : cells) {
        std::span<const ray_geometry::InstanceInput> cell = entry.second;
        const auto key = ray_geometry::SceneSourceDigest(cell);
        if (!key) return false;
        parts.push_back({key, [cell](auto& vertices) { return collect_play_triangles(cell, vertices, true); }});
    }
    return simulation::prepare_play_partitions(parts, std::getenv("PRIMAL_PLAY_SHAPE_CACHE_DIR"), body);
}

// Offline only, after registering the static proxies and initializing physics.
// Cache both selections without installing a camera collider or creating a body.
EDITOR_INTERFACE u32 PipelineBakePlayCollision(const u32* characterMeshes, u32 characterCount,
                                              const u32* cameraMeshes, u32 cameraCount) {
    auto* p = GetStdPipeline();
    if (!p || !play_partitions_enabled() || (!characterCount && !cameraCount) ||
        (characterCount && !characterMeshes) || (cameraCount && !cameraMeshes)) return 0;
    if (characterCount && !prepare_play_cells(p->CollectPlayGeometry({characterMeshes, characterCount}), nullptr))
        return 0;
    if (cameraCount) {
        const auto geometry = p->CollectPlayGeometry({cameraMeshes, cameraCount});
        const auto key = ray_geometry::SceneSourceDigest(geometry);
        if (!key) return 0;
        // Use the same camera slots and full source check as SetPlayCameraCollision.
        const auto slot = (key ^ (key >> 32)) % 4;
        const auto path = ray_geometry::GeometryCacheDirectory() / "play" /
                          ("camera-" + std::to_string(slot) + ".tlas");
        ray_geometry::SceneBVH collision;
        const bool hit = ray_geometry::LoadSceneBVH(path, key, collision);
        if (!hit && (!collision.Build(geometry) || !ray_geometry::SaveSceneBVH(path, collision, key))) return 0;
        PRIMAL_LOG_STREAM(Info, "Render") << "[PlayCollision] camera cached=" << hit
            << " instances=" << geometry.size() << " bake=1";
    }
    return 1;
}

// Turn the selected render proxies (including their mesh parts) into a single
// Jolt static surface in world metres. The Play session owns the returned body.
EDITOR_INTERFACE u64 PipelineCreatePlayMeshBody(const u32* meshes, u32 count) {
    auto* pipeline = GetStdPipeline();
    if (!pipeline || !meshes || !count) return 0;
    const auto geometry = pipeline->CollectPlayGeometry({meshes, count});
    if (play_partitions_enabled()) {
        u64 id = 0;
        return prepare_play_cells(geometry, &id) ? id : 0;
    }
    simulation::body_desc body{};
    body.m = simulation::body_desc::mode::static_body;
    body.layer = simulation::layers::kStatic;
    simulation::play_mesh_source source;
    if (play_collision_cache_enabled()) {
        source.key = ray_geometry::SceneSourceDigest(geometry);
        source.trusted_directory = std::getenv("PRIMAL_PLAY_SHAPE_CACHE_DIR");
    }
    if (source.key) {
        u64 id = 0;
        const bool hit = simulation::try_create_cached_play_body(body, source, id);
        PRIMAL_LOG_STREAM(Info, "Simulation") << "[PlayCollision] mesh cached=" << hit
                                               << " instances=" << geometry.size();
        if (hit) return id;
    }
    std::vector<prism::math::v3> vertices;
    if (!collect_play_triangles(geometry, vertices, false) || vertices.size() > UINT32_MAX) return 0;
    std::vector<u32> indices(vertices.size());
    std::iota(indices.begin(), indices.end(), 0u);
    return simulation::body_create_mesh(body, vertices.data(), static_cast<u32>(vertices.size()),
        indices.data(), static_cast<u32>(indices.size()), source);
}

// Origin and unit direction are world-space float3. Return the first hit in metres or maxDistance.
EDITOR_INTERFACE f32 PipelineTracePlayCameraCollision(const f32* origin, const f32* direction, f32 maxDistance) {
    auto* p = GetStdPipeline();
    if (!p || !origin || !direction) return maxDistance;
    const auto limit = p->TracePlayCameraCollision(origin, direction, maxDistance);
    return simulation::clip_play_camera_kinematic({origin[0], origin[1], origin[2]},
        {direction[0], direction[1], direction[2]}, limit);
}

// ============================================================================
// Lumen GI Quality Preset
// ============================================================================

// Set Lumen GI quality preset. Triggers Lumen subsystem re-init (expensive —
// do not call per-frame). preset: 0=Off, 1=Low, 2=Medium, 3=High, 4=Ultra, 5=UltraRT.
EDITOR_INTERFACE void PipelineSetLumenConfig(u32 quality_preset) {
    auto* p = GetStdPipeline();
    if (!p) return;
    lumen::LumenConfig config{};
    config.quality = static_cast<lumen::LumenQualityPreset>(quality_preset);
    p->SetLumenConfig(config);
}

// ============================================================================
// Editor Render Mode Preset (plan §6.1 B3)
// ============================================================================
// Atomically apply one of the editor toolbar's viewport render modes. One call
// instead of N x SetRenderPassEnabled avoids rendering frames with partially
// applied pass sets (UpdateSettings rebuild happens once, next frame).
//   0 Forward               — deferred lighting off, no shadow/AO/GI (lightweight preview)
//   1 Deferred              — deferred lighting, no shadow/AO/GI
//   2 DeferredShadowAO      — deferred + shadow + SSAO
//   3 DeferredShadowAOGI    — deferred + shadow + SSAO + GI (editor default; pins Lumen Medium)
EDITOR_INTERFACE void PipelineApplyModePreset(u32 mode) {
    auto* p = GetStdPipeline();
    if (!p) return;

    bool deferred = false, shadow = false, ssao = false, gi = false;
    switch (mode) {
        case 0: break;
        case 1: deferred = true; break;
        case 2: deferred = true; shadow = true; ssao = true; break;
        case 3: default:
            deferred = true; shadow = true; ssao = true; gi = true; break;
    }

    // Order matters only for logging; SetPassEnabled flags settings_dirty_ once
    // per actual change and the rebuild consumes the final state next frame.
    p->SetPassEnabled(RenderPassID::DeferredLighting, deferred);
    p->SetPassEnabled(RenderPassID::Shadow, shadow);
    p->SetPassEnabled(RenderPassID::SSAO, ssao);
    // GI chain = DDGI + SSGI (FusionComposite/GIGather derive from enable_ddgi).
    p->SetPassEnabled(RenderPassID::DDGI, gi);
    p->SetPassEnabled(RenderPassID::SSGI, gi);

    if (gi && p->GetSettings().quality.preset == lumen::LumenQualityPreset::Off) {
        lumen::LumenConfig config{};
        config.quality = lumen::LumenQualityPreset::Medium;
        p->SetLumenConfig(config);
    }
}

// BuiltinScenePipeline IDs are stable. Call between frames on the scene-renderer path.
EDITOR_INTERFACE u32 PipelineSetBuiltinScenePipeline(u32 preset) {
    auto* p = GetStdPipeline();
    auto* renderer = p && p->IsEditorMode() ? p->GetForwardRenderer() : nullptr;
    return renderer && renderer->SetBuiltinPipeline(static_cast<BuiltinScenePipeline>(preset));
}

// Select the Metal forward renderer's screen-space diffuse GI pass.
EDITOR_INTERFACE u32 PipelineSetForwardScreenSpaceGI(u32 enabled) {
    auto* p = GetStdPipeline();
    auto* renderer = p && p->IsEditorMode() ? p->GetForwardRenderer() : nullptr;
    return renderer && renderer->SetScreenSpaceGIEnabled(enabled != 0);
}

// ============================================================================
// Editor View Mode (plan §6.3 A7)
// ============================================================================
// Viewport view mode for the deferred GBuffer path. Orthogonal to
// PipelineApplyModePreset (which selects pass combos); this selects how
// geometry is drawn. Cheap per-frame value — no pipeline rebuild.
//   0 Shaded     — normal lit output (default)
//   1 Wireframe  — GBuffer pipeline's FillMode::Wireframe twin (Metal
//                  TriangleFillModeLines / Vulkan VK_POLYGON_MODE_LINE);
//                  falls back to shaded on backends without fill modes
//                  (WebGPU/Dawn) or if twin creation failed.
//   2 Unlit      — reserved (needs a deferred-shader variant; not implemented)
EDITOR_INTERFACE void PipelineSetViewMode(u32 mode) {
    auto* p = GetStdPipeline();
    if (!p) return;
    p->SetViewMode(mode);
}

EDITOR_INTERFACE u32 PipelineGetViewMode() {
    auto* p = GetStdPipeline();
    if (!p) return 0;
    return p->GetViewMode();
}

// ============================================================================
// B1 L3: DDGI Probe Sphere Overlay (Editor toggle)
// ============================================================================
// Renders one icosphere per DDGI probe on top of the tonemapped frame
// (per-probe stable hue + sun diffuse). Module self-loads its shader
// bytecode; the toggle is a cheap per-frame bool.
EDITOR_INTERFACE void PipelineSetProbeSphereDebug(u32 enabled) {
    auto* p = GetStdPipeline();
    if (!p) return;
    p->SetProbeSphereDebug(enabled != 0);
}

EDITOR_INTERFACE u32 PipelineGetProbeSphereDebug() {
    auto* p = GetStdPipeline();
    if (!p) return 0;
    return p->IsProbeSphereDebugEnabled() ? 1u : 0u;
}

// ============================================================================
// B1 L2: DDGI Probe Readback (Inspector data source)
// ============================================================================
// The DDGI buffers live in shared memory on Metal (Dynamic usage = mappable),
// so the inspector maps them directly — no frame-hook stage-copy needed.
// Layouts (see DDGIUpdateIrradiance.metal / LumenDDGIPass.cpp):
//   irradiance : probeIdx × 9 float4 (SH9 coefficients, latest-written slot)
//   confidence : probeIdx × float4 (rayHitRatio, temporalStability,
//                visibilityConf, convergenceAge)

namespace {
// The volume constants are written during recording. They identify a slot,
// but only a completed editor draw makes that slot readable by the inspector.
u64 completed_probe_frame_count = 0;
// A discarded request has no inspectable result. The previous completed
// frame still authorizes another retry even if several requests fail.
bool editor_frame_discarded = false;

void PublishEditorCompletion(u64 count) {
    completed_probe_frame_count = count;
    editor_frame_discarded = false;
}

lumen::LumenDDGIPass* InspectableProbePass() {
    auto* pipeline = g_owned_pipeline;
    if (!pipeline || !pipeline->CanRecordFrame() || pipeline->ResourceSubmissions().Pending()) return nullptr;
    const u64 count = pipeline->GetFrameCount();
    if (editor_frame_discarded || !count || count != completed_probe_frame_count) return nullptr;
    auto* pass = pipeline->GetDDGIPass();
    if (!pass || !pass->IsInitialized() || !pass->GetLastUpdateCount() ||
        pass->GetVolumeData().FrameIndex != static_cast<u32>(count - 1))
        return nullptr;
    // Mapping a Dawn storage buffer stages a write. Unmapping would clear the field.
    if (pass->GetDevice()->GetPlatform() == rhi::RHIPlatform::Dawn) return nullptr;
    return pass;
}
}

EDITOR_INTERFACE u32 GIGetProbeDebugMeta(u32* out_counts_xyz, u32* out_total,
    f32* out_spacing, f32* out_origin_xyz, u32* out_frame_slot) {
    auto* ddgi = InspectableProbePass();
    if (!ddgi || !out_counts_xyz || !out_total ||
        !out_spacing || !out_origin_xyz || !out_frame_slot) return 0;
    const auto& vol = ddgi->GetVolumeData();
    out_counts_xyz[0] = ddgi->GetParams().probe_count_x;
    out_counts_xyz[1] = ddgi->GetParams().probe_count_y;
    out_counts_xyz[2] = ddgi->GetParams().probe_count_z;
    *out_total = vol.ProbeCountTotal;
    *out_spacing = ddgi->GetParams().probe_spacing;
    out_origin_xyz[0] = vol.ProbeOrigin.x;
    out_origin_xyz[1] = vol.ProbeOrigin.y;
    out_origin_xyz[2] = vol.ProbeOrigin.z;
    *out_frame_slot = lumen::DDGISlotsForFrame(vol.FrameIndex).currentIndex;
    return 1;
}

EDITOR_INTERFACE u32 GIProbeConfidenceReadback(f32* out, u32 cap_floats, u32* out_written) {
    if (!out_written) return 0;
    *out_written = 0;
    auto* ddgi = InspectableProbePass();
    if (!ddgi) return 0;
    auto* device = ddgi->GetDevice();
    auto buf = ddgi->GetConfidenceBuffer();
    if (buf == rhi::handles::INVALID_RESOURCE || !out || cap_floats == 0) return 0;
    if (auto* mapped = static_cast<const f32*>(device->MapBuffer(buf))) {
        // probeCount × 4 floats; the total comes from the volume data.
        const u32 total4 = ddgi->GetVolumeData().ProbeCountTotal * 4u;
        const u32 n = (cap_floats < total4) ? cap_floats : total4;
        std::memcpy(out, mapped, n * sizeof(f32));
        *out_written = n;
        device->UnmapBuffer(buf);
        return 1;
    }
    return 0;
}

EDITOR_INTERFACE u32 GIProbeIrradianceReadback(f32* out, u32 cap_floats, u32* out_written) {
    if (!out_written) return 0;
    *out_written = 0;
    auto* ddgi = InspectableProbePass();
    if (!ddgi) return 0;
    auto* device = ddgi->GetDevice();
    const auto& volume = ddgi->GetVolumeData();
    auto buf = ddgi->GetIrradianceBuffer(volume.FrameIndex);
    if (buf == rhi::handles::INVALID_RESOURCE || !out || cap_floats == 0) return 0;
    if (auto* mapped = static_cast<const f32*>(device->MapBuffer(buf))) {
        const u32 n = std::min(cap_floats, volume.ProbeCountTotal * 9u * 4u);
        std::memcpy(out, mapped, n * sizeof(f32));
        *out_written = n;
        device->UnmapBuffer(buf);
        return 1;
    }
    return 0;
}

// ============================================================================
// Editor Entity World AABB (plan §6.1 A1)
// ============================================================================
// Per-entity world-space bounds for editor picking / selection outline.
// Mesh-bearing entities read RenderProxy::worldAABB (kept current by
// UpdateTransform). Entities without a render proxy (lights, empties, cameras)
// fall back to a half-meter cube around the transform position so they stay
// clickable — this replaces the editor's previous fixed 1m cube approximation.
EDITOR_INTERFACE u32 EntityGetWorldAABB(id::id_type id, f32* out_min, f32* out_max) {
    if (!id::is_valid(id) || !out_min || !out_max) return 0;

    auto* p = GetStdPipeline();
    if (p) {
        if (RenderScene* scene = p->GetCurrentScene()) {
            for (const RenderProxy& proxy : scene->GetProxies()) {
                if (proxy.entityId == id) {
                    // Skip proxies whose AABB was never computed (default
                    // min/max are +FLT_MAX / -FLT_MAX sentinels).
                    if (proxy.worldAABB.min.x <= proxy.worldAABB.max.x) {
                        out_min[0] = proxy.worldAABB.min.x;
                        out_min[1] = proxy.worldAABB.min.y;
                        out_min[2] = proxy.worldAABB.min.z;
                        out_max[0] = proxy.worldAABB.max.x;
                        out_max[1] = proxy.worldAABB.max.y;
                        out_max[2] = proxy.worldAABB.max.z;
                        return 1;
                    }
                    break;
                }
            }
        }
    }

    // No proxy (or invalid bounds): small cube around the entity position.
    game_entity::entity entity{ game_entity::entity_id{id} };
    if (!entity.is_valid()) return 0;
    const prism::math::v3 pos{ entity.position() };
    out_min[0] = pos.x - 0.5f; out_min[1] = pos.y - 0.5f; out_min[2] = pos.z - 0.5f;
    out_max[0] = pos.x + 0.5f; out_max[1] = pos.y + 0.5f; out_max[2] = pos.z + 0.5f;
    return 1;
}

// ============================================================================
// Pipeline Lifecycle (Phase 9.3b unblock)
// ============================================================================
// Headless integration tests need a StandardRenderPipeline owned by the dylib
// (not the test binary) so that Pipeline* C ABIs resolve through the dylib's
// RenderPipeline::s_instance. Mixing a test-binary pipeline with dylib C ABI
// calls hits the same ODR issue as CommandBufferManager (see
// GlobalSDF.cpp DebugFill comment).

namespace {
StandardRenderPipeline* g_owned_pipeline = nullptr;
// The editor synchronizes its live ECS and submits captures on the same UI
// thread. A generation is scoped to this engine process, not the scene GUID.
u64 g_editor_world_generation = 0;

// The offscreen World GI player is synchronous in both graph entries. Only
// the opt-in smoke test borrows this fence, always after the previous ticket
// completed. The editor, asynchronous fluid host and other pipelines keep
// their existing submission contracts.
struct PlayerResourceTracking {
    rhi::SyncHandle fence{rhi::handles::INVALID_SYNC};
    bool failed{};
    const char* entry{"none"};
    using Cycle = primal::graphics::diagnostics::ResourceLifetimeCycle;
    Cycle script;
    u32 cycles{};
    static constexpr u32 maxCycles = 20;
    bool pressureEnabled{};
    prism::graphics::nanite::NanitePoolPressure pressure;
    bool observePressure{};
    rhi::PoolBudget sampledBudget{};
    u32 sampledGeneration{};
    u64 sampleTicket{};
    prism::graphics::vt::MemoryPressure observedLimit{2};
#if defined(PRIMAL_P8C_TEST_PROBE) && PRIMAL_P8C_TEST_PROBE
    bool pressureReplay{};
    u64 testCeiling{};
#else
    static constexpr bool pressureReplay = false;
#endif

    rhi::PoolBudget SamplePressure(nanite::NaniteStreamingManager& manager, u64 ticket) {
        if (!sampleTicket || ticket - sampleTicket >= 30) {
            sampledBudget = pressure.Read(manager);
            sampledGeneration = manager.GetPagePoolGeneration();
            sampleTicket = ticket;
        }
        // A replacement allocation can have different backing. Wait for
        // its own heap and dedicated-block measurement before acting on it.
        if (manager.GetPagePoolGeneration() != sampledGeneration) return {};
        return sampledBudget;
    }

    // Finish supplies one new, completed ticket at a time. This path never
    // calls Apply, including when a low-water interval grants recovery.
    void ObservePressure(StandardRenderPipeline& pipeline, u64 ticket) {
        auto* manager = pipeline.GetStreamingManager();
        if (!manager) return;
        const auto sample = SamplePressure(*manager, ticket);
        const bool live = manager->IsPagePoolAllocated();
        const bool manual = manager->IsOnDemandPagePoolEnabled();
        const bool eligible = sample.block && !manual;
        const auto decision = observedLimit.step(sample.used, eligible ? sample.budget : 0,
                                                 sample.block, 1u + unsigned(live));
        const auto& stats = manager->GetStats();
        const auto candidate = decision.expected && manager->CanWithdrawPagePool() ? decision.expected : 0;
        const auto& pages = pipeline.GetResourceLedger().GetOwnerStats(rhi::ResourceOwner::Nanite);
        PRIMAL_LOG_STREAM(Info, "Render") << "[P8CObserve] completed=" << ticket << " sampled=" << sampleTicket
            << " source=" << (sample.budget ? "vulkan" : "unknown") << " heap=" << sample.heap
            << " used=" << sample.used << " budget=" << sample.budget << " block=" << sample.block
            << " logical_bytes=" << pages.liveBytes << " resident=" << stats.current_resident_clusters
            << " uploads=" << stats.total_clusters_streamed << " fallback=" << stats.page_fallback_count
            << " draws=" << stats.submitted_page_draws
            << " live=" << int(live) << " generation=" << manager->GetPagePoolGeneration()
            << " manual=" << int(manual) << " limit=" << decision.limit
            << " candidate=" << candidate << " returned=0" << std::endl;
    }

    void UpdatePressure(StandardRenderPipeline& pipeline, u64 ticket) {
        auto* manager = pipeline.GetStreamingManager();
        if (!manager) return;
        auto sample = SamplePressure(*manager, ticket);
        const u64 nativeBudget = sample.budget;
        const u64 frame = ticket - 1;
#if defined(PRIMAL_P8C_TEST_PROBE) && PRIMAL_P8C_TEST_PROBE
        // Explicit Player probe. Only the policy ceiling is injected. Keep
        // the real usage, production draw path and allocator untouched.
        if (pressureReplay && nativeBudget) {
            if (frame == 16 && sample.used > sample.block / 2)
                testCeiling = (sample.used - sample.block / 2) * 100 / 85;
            if ((frame >= 12 && frame < 16) || (frame >= 143 && frame < 147)) sample.budget = 0;
            else if (frame >= 16 && frame < 140) sample.budget = testCeiling;
            else if (frame >= 140 && frame < 143) sample.budget = 64ull << 20;
        }
#endif
        const bool wasLive = manager->IsPagePoolAllocated();
        const auto result = pressure.Apply(*manager, ticket, sample);
        // Only a verified same-heap release can change the cached usage.
        if (result.returned && result.returned <= sampledBudget.used)
            sampledBudget.used -= result.returned;
        if (!pressureReplay && frame % 30 && wasLive == manager->IsPagePoolAllocated() &&
            std::strcmp(result.action, "restore_failed")) return;
        const auto& stats = manager->GetStats();
        const u64 gap = sample.budget && sample.used > sample.budget ? sample.used - sample.budget : 0;
        PRIMAL_LOG_STREAM(Info, "Render") << "[P8C] frame=" << frame << " completed=" << ticket
            << " sampled=" << sampleTicket
            << " heap=" << sample.heap << " used=" << sample.used << " native=" << nativeBudget
            << " budget=" << sample.budget << " gap=" << gap << " limit=" << result.limit
            << " block=" << sample.block << " expected=" << result.expected << " returned=" << result.returned
            << " before=" << result.before << " after=" << result.after << " last=" << result.lastUse
            << " action=" << result.action << " live=" << int(manager->IsPagePoolAllocated())
            << " generation=" << manager->GetPagePoolGeneration() << " draws=" << stats.submitted_page_draws
            << " fallback=" << stats.page_fallback_count << " uploads=" << stats.total_clusters_streamed;
    }

    static bool Enabled(const char* key) {
        const char* value = std::getenv(key);
        return value && !std::strcmp(value, "1");
    }

    bool Active(const StandardRenderPipeline* pipeline) const {
        return pipeline == g_owned_pipeline && fence != rhi::handles::INVALID_SYNC;
    }

    void Observe(const StandardRenderPipeline& pipeline, const char* event) const {
        const auto& timeline = pipeline.ResourceSubmissions();
        const auto& receipt = pipeline.GetP1SwitchReceipt();
        const auto& ledger = pipeline.GetResourceLedger();
        const auto& sc = ledger.GetOwnerStats(rhi::ResourceOwner::SurfaceCache);
        const auto& pages = ledger.GetOwnerStats(rhi::ResourceOwner::Nanite);
        const auto* manager = cycles ? pipeline.GetStreamingManager() : nullptr;
        PRIMAL_LOG_STREAM(Info, "Render") << "[P1Player] event=" << event << " entry=" << entry
            << " frame=" << pipeline.GetFrameCount() << " submitted=" << timeline.Submitted()
            << " debug_view=" << pipeline.GetPassDebugView()
            << " scale_ppm=" << u32(pipeline.GetSettings().quality.render_scale * 1000000.f + 0.5f)
            << " completed=" << timeline.Completed() << " failed=" << int(failed)
            << " sc_requested=" << int(receipt.requestedOnDemandSurfaceCache)
            << " sc_effective=" << int(receipt.effectiveOnDemandSurfaceCache)
            << " sc_live=" << sc.liveHandles << " sc_bytes=" << sc.liveBytes
            << " sc_retiring=" << sc.retiringHandles << " sc_retiring_bytes=" << sc.retiringBytes
            << " sc_peak_bytes=" << sc.peakInFlightBytes << " sc_failures=" << sc.createFailureCount
            << " nanite_requested=" << int(receipt.requestedOnDemandNanite)
            << " nanite_effective=" << int(receipt.effectiveOnDemandNanite)
            << " nanite_live=" << pages.liveHandles << " nanite_bytes=" << pages.liveBytes
            << " nanite_retiring=" << pages.retiringHandles << " nanite_retiring_bytes=" << pages.retiringBytes
            << " nanite_peak_bytes=" << pages.peakInFlightBytes << " nanite_failures=" << pages.createFailureCount
            << (manager ? " pool_generation=" + std::to_string(manager->GetPagePoolGeneration()) : std::string{})
            << std::endl;
    }

    bool Begin(StandardRenderPipeline& pipeline, const char* graphEntry) {
        entry = graphEntry;
        const auto& timeline = pipeline.ResourceSubmissions();
        if (failed || timeline.Pending() || timeline.Submitted() != pipeline.GetFrameCount() ||
            pipeline.IsEditorMode()) {
            failed = true;
            Observe(pipeline, "record_refused");
            return false;
        }
        if (cycles && timeline.Submitted() >= Cycle::warmup) {
            const u64 offset = timeline.Submitted() - Cycle::warmup;
            if (offset < cycles * Cycle::steps)
                script.Apply(pipeline, u32(offset % Cycle::steps));
        }
        return true;
    }

    bool Finish(StandardRenderPipeline& pipeline, u64 previous, bool ok = true) {
        const auto& timeline = pipeline.ResourceSubmissions();
        if (!ok || pipeline.GetFrameCount() != previous + 1 || timeline.Submitted() != previous + 1 ||
            !pipeline.DrainResourceSubmissions() || timeline.Completed() != previous + 1) {
            // A failed wait must never reset the shared fence on a later call.
            failed = true;
            Observe(pipeline, "submission_failed");
            return false;
        }
        if (observePressure) ObservePressure(pipeline, timeline.Completed());
        else if (pressureEnabled) UpdatePressure(pipeline, timeline.Completed());
        if (!previous) Observe(pipeline, "first_completed");
        if (cycles && previous >= Cycle::warmup && previous < Cycle::warmup + cycles * Cycle::steps)
            Observe(pipeline, "switch_completed");
        return true;
    }
};
PlayerResourceTracking g_player_tracking;

// This offscreen entry waits for each submitted command before releasing it. Keep
// the proof slot-specific when switching between editor and runtime frames.
// Fresh slots 0..2 have zero in-flight GPU work (matching RenderSystem's pre-signaled fences).
std::array<bool, 3> g_editor_slot_completed{true, true, true};

// Called only at the successful tail of offscreen submissions without a
// device EndFrame. Switching debug views must not rewind the retirement queue.
void collect_offscreen_frame(rhi::RHIDeviceBase& device) {
    auto& gc = device.GetGarbageCollector();
    const u64 frame = gc.AdvanceFrame();
    gc.Update(frame > g_editor_slot_completed.size() ? frame - g_editor_slot_completed.size() : 0);
}

bool begin_offscreen_frame(rhi::RHIDeviceBase* device, u32 index, bool advanceDevice) {
    if (!device) return false;
    device->FrameSlotCompletions().Invalidate();
    // Keep the previous submission's proof for a retry if any device pool
    // is still in flight. No EndFrame is owed on a rejected attempt.
    if (advanceDevice && !device->TryBeginFrame()) return false;
    if (g_editor_slot_completed[index]) {
        device->FrameSlotCompletions().Publish(index);
        g_editor_slot_completed[index] = false;
    }
    return true;
}

class PlayerGraphCapture {
public:
    explicit PlayerGraphCapture(StandardRenderPipeline* pipeline) : pipeline_(pipeline) {
        if (pipeline_ && std::getenv("LUMEN_COMPARE_DIR")) {
            lumencompare::Begin(static_cast<u32>(pipeline_->GetFrameCount()) + 1);
            active_ = lumencompare::enabled;
        }
    }
    // Only after the command has been destroyed and pending GPU use ruled out.
    void Discard() const {
        if (active_) lumencompare::DiscardPending(pipeline_->GetDevice());
    }
    bool Finish() const {
        if (!active_) return true;
        const auto count = pipeline_->GetFrameCount();
        return lumencompare::Drain(pipeline_->GetDevice(), count ? count - 1 : 0,
                                   pipeline_->GetGIFrameIndex());
    }
private:
    StandardRenderPipeline* pipeline_;
    bool active_{false};
};
std::unique_ptr<prism::fluid::FluidSession> g_fluid_session;
u64 g_fluid_observation_generation = 0;
std::unique_ptr<prism::fluid::PointCachePlayback> g_point_cache_playback;
double g_point_cache_elapsed_seconds = 0.0;
std::unique_ptr<graphics::fluid::OceanMesh> g_fluid_ocean_mesh;
std::unique_ptr<graphics::fluid::LiquidMesh> g_fluid_liquid_mesh;
prism::fluid::LiquidSurfaceMeshData g_fluid_liquid_surface;
bool g_fluid_restore_physics_paused = false;
std::string g_fluid_backend_status;
bool g_fluid_restore_pass_flags = false;
bool g_previous_fluid_pass_enabled = false;
bool g_previous_froxel_pass_enabled = false;
bool g_fluid_smoke_source_logged = false;
std::array<std::uint64_t, 3> g_fluid_volume_slot_generation{};
std::array<std::uint64_t, 3> g_fluid_volume_pending_generation{};
std::array<bool, 3> g_fluid_volume_pending{};
bool g_fluid_restore_froxel_config = false;
volume::FroxelGridConfig g_previous_froxel_config{};
size_t g_fluid_uncertain_slot = SIZE_MAX;
std::array<rhi::CommandBufferHandle,3> g_fluid_commands{
    rhi::handles::INVALID_COMMAND_BUFFER,rhi::handles::INVALID_COMMAND_BUFFER,
    rhi::handles::INVALID_COMMAND_BUFFER};
std::array<rhi::SyncHandle,3> g_fluid_fences{
    rhi::handles::INVALID_SYNC,rhi::handles::INVALID_SYNC,rhi::handles::INVALID_SYNC};
constexpr u64 kInvalidFloatSphereId = static_cast<u64>(id::invalid_id);
u64 g_float_sphere_geometry_id = kInvalidFloatSphereId;
u64 g_float_sphere_entity_id = kInvalidFloatSphereId;

void unregister_float_sphere_entity() {
    if (g_float_sphere_entity_id == kInvalidFloatSphereId) return;
    PipelineUnregisterMeshEntity(g_float_sphere_entity_id);
    g_float_sphere_entity_id = kInvalidFloatSphereId;
}

void destroy_float_sphere_mesh_cache() {
    unregister_float_sphere_entity();
    if (g_float_sphere_geometry_id != kInvalidFloatSphereId) {
        ProceduralMeshDestroy(g_float_sphere_geometry_id);
        g_float_sphere_geometry_id = kInvalidFloatSphereId;
    }
}

bool publish_float_sphere_pose(StandardRenderPipeline* pipeline,
                               const prism::fluid::SessionSnapshot& snapshot) {
    if (!pipeline || snapshot.positions.empty()) return true;
    // Defer registration until the Player has created its scene. The following
    // update republishes the live body pose and creates the opaque entity.
    if (!pipeline->GetCurrentScene()) return true;
    if (g_float_sphere_geometry_id == kInvalidFloatSphereId) {
        const f32 params[] = {1.0f, 32.0f, 24.0f};
        const u64 meshId = ProceduralMeshCreate(0, params, 3);
        if (meshId == kInvalidFloatSphereId) return false;
        g_float_sphere_geometry_id = meshId;
    }
    if (g_float_sphere_entity_id == kInvalidFloatSphereId) {
        const u64 entityId = PipelineRegisterMeshEntity(g_float_sphere_geometry_id, nullptr, 0);
        if (entityId == kInvalidFloatSphereId) return false;
        g_float_sphere_entity_id = entityId;
    }
    const auto& p = snapshot.coupledBody ? snapshot.coupledBody->spherePositionMeters : snapshot.positions.front();
    const auto orientation = snapshot.orientations.empty()
        ? prism::fluid::Vec3{0.0f, 0.0f, 0.0f}
        : snapshot.orientations.front();
    const f32 position[] = {p[0], p[1], p[2]};
    const f32 rotation[] = {orientation[0], orientation[1], orientation[2]};
    const f32 radius = snapshot.coupledBody ? snapshot.coupledBody->sphereRadiusMeters : 0.15f;
    const f32 scale[] = {radius, radius, radius};
    SetEntityTransform(static_cast<id::id_type>(g_float_sphere_entity_id),
                       position, rotation, scale);
    return true;
}

void destroy_fluid_commands(rhi::RHIDeviceBase* device) {
    if (!device) return;
    g_fluid_uncertain_slot = SIZE_MAX;
    for (size_t i=0;i<g_fluid_commands.size();++i) {
        if (g_fluid_commands[i] != rhi::handles::INVALID_COMMAND_BUFFER)
            device->DestroyCommandBuffer(g_fluid_commands[i]);
        if (g_fluid_fences[i] != rhi::handles::INVALID_SYNC)
            device->DestroySync(g_fluid_fences[i]);
        g_fluid_commands[i] = rhi::handles::INVALID_COMMAND_BUFFER;
        g_fluid_fences[i] = rhi::handles::INVALID_SYNC;
    }
}

void stop_fluid_session() {
    auto* pipeline = GetStdPipeline();
    if (pipeline && g_point_cache_playback)
        pipeline->SetFluidParticles({});
    if (pipeline && g_fluid_session) {
        if (g_fluid_session->smokeVolume()) {
            pipeline->ClearFluidVolumeGrid();
            pipeline->SetFluidParticles({});
        }
        if (prism::fluid::HasLiquidSurface(g_fluid_session->preset()))
            pipeline->SetFluidParticles({});
        if (g_fluid_session->preset() == prism::fluid::SessionPreset::floating_sphere ||
            g_fluid_session->preset() == prism::fluid::SessionPreset::coupled)
            unregister_float_sphere_entity();
        if (g_fluid_session->preset() == prism::fluid::SessionPreset::smoke) {
            pipeline->SetFluidParticles({});
            if (auto* pass = pipeline->GetFroxelFogPass()) {
                volume::SparseVolumeConfig emptyConfig;
                pass->SetVolumeParticles({}, emptyConfig);
            }
        }
    }
    if ((g_fluid_session || g_point_cache_playback) && pipeline && pipeline->GetDevice()) {
        if (!pipeline->RecoverPendingSubmission() || !pipeline->GetDevice()->WaitIdleConfirmed()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "Fluid shutdown blocked by unconfirmed graphics work";
            return;
        }
        destroy_fluid_commands(pipeline->GetDevice());
    }
    if (g_fluid_ocean_mesh) {
        auto* device = pipeline ? pipeline->GetDevice() : nullptr;
        auto* scene = pipeline ? pipeline->GetCurrentScene() : nullptr;
        auto* renderer = pipeline ? pipeline->GetForwardRenderer() : nullptr;
        if (renderer) renderer->SetOceanMesh(nullptr);
        if (device && scene) {
            g_fluid_ocean_mesh->Shutdown(device, scene);
        }
        g_fluid_ocean_mesh.reset();
    }
    if (g_fluid_liquid_mesh) {
        auto* device = pipeline ? pipeline->GetDevice() : nullptr;
        auto* renderer = pipeline ? pipeline->GetForwardRenderer() : nullptr;
        if (renderer) renderer->SetLiquidMesh(nullptr);
        if (device) g_fluid_liquid_mesh->Shutdown(device);
        g_fluid_liquid_mesh.reset();
    }
    g_fluid_liquid_surface = {};
    if (pipeline) pipeline->SetFluidPreviewStudio(false);
    if (pipeline && g_fluid_restore_froxel_config) {
        auto settings = pipeline->GetSettings();
        settings.froxel = g_previous_froxel_config;
        pipeline->UpdateSettings(settings);
    }
    g_fluid_restore_froxel_config = false;
    if (pipeline && g_fluid_restore_pass_flags) {
        pipeline->SetPassEnabled(RenderPassID::FluidRender, g_previous_fluid_pass_enabled);
        pipeline->SetPassEnabled(RenderPassID::FroxelFog, g_previous_froxel_pass_enabled);
    }
    g_fluid_restore_pass_flags = false;
    if (g_fluid_restore_physics_paused && prism::simulation::is_initialized())
        prism::simulation::set_running(false);
    g_fluid_restore_physics_paused = false;
    g_fluid_session.reset();
    g_fluid_backend_status.clear();
    g_fluid_smoke_source_logged = false;
    g_fluid_volume_slot_generation.fill(0);
    g_fluid_volume_pending_generation.fill(0);
    g_fluid_volume_pending.fill(false);
    g_point_cache_playback.reset();
    g_point_cache_elapsed_seconds = 0.0;
}

bool publish_fluid_ocean(StandardRenderPipeline* pipeline, RenderScene* scene,
                         rhi::RHICommandBuffer* command, u32 frameIndex) {
    if (!g_fluid_ocean_mesh || !pipeline || !scene) return true;
    auto* device = pipeline->GetDevice();
    return device && command && g_fluid_ocean_mesh->PublishFrame(
        device, scene, command, frameIndex, g_fluid_session->simulationSeconds(), g_fluid_session->oceanSurface());
}

bool publish_fluid_liquid(StandardRenderPipeline* pipeline,
                          rhi::RHICommandBuffer* command, u32 frameIndex) {
    if (!g_fluid_liquid_mesh || !pipeline) return true;
    auto* device = pipeline->GetDevice();
    return device && command && !g_fluid_liquid_surface.indices.empty() &&
        g_fluid_liquid_mesh->PublishFrame(
            device, command, frameIndex, g_fluid_liquid_surface,
            g_fluid_session ? g_fluid_session->simulationSeconds() : 0.0);
}

bool publish_fluid_volume(StandardRenderPipeline* pipeline, u32 frameIndex) {
    if (!pipeline || !g_fluid_session) return true;
    const auto* field = g_fluid_session->smokeVolume();
    if (!field) return true;
    if (pipeline->PrepareFluidVolumeFrame()) {
        g_fluid_volume_slot_generation.fill(0);
        g_fluid_volume_pending.fill(false);
    }
    const u32 slot = frameIndex % static_cast<u32>(g_fluid_volume_slot_generation.size());
    const std::uint64_t generation = g_fluid_session->smokeVolumeGeneration();
    if (g_fluid_volume_slot_generation[slot] == generation) return true;
    const size_t cellCount = size_t(field->resolutionX) * field->resolutionY * field->resolutionZ;
    const auto& density = field->opticalDensity();
    if (density.size() != cellCount || field->temperatureKelvin.size() != cellCount) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] explosion volume field has inconsistent dimensions" << std::endl;
        return false;
    }
    std::vector<graphics::fluid::FluidVolumeCell> cells(cellCount);
    for (size_t i = 0; i < cellCount; ++i)
        cells[i] = {density[i], field->temperatureKelvin[i]};
    graphics::fluid::FluidVolumeGrid volume;
    volume.dimensions = {field->resolutionX, field->resolutionY, field->resolutionZ};
    volume.originMeters = {field->originMeters[0], field->originMeters[1], field->originMeters[2]};
    volume.extentMeters = {field->extentMeters[0], field->extentMeters[1], field->extentMeters[2]};
    volume.cells = cells;
    volume.materialOffsetMeters = field->materialOffsetMeters;
    volume.extinctionSquareMetersPerKg = g_fluid_session->smokeExtinctionM2PerKg();
    volume.heatEmissionScale = 2.8f;
    if (!pipeline->SetFluidVolumeGrid(volume, frameIndex)) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] explosion volume upload rejected" << std::endl;
        return false;
    }
    g_fluid_volume_pending_generation[slot] = generation;
    g_fluid_volume_pending[slot] = true;
    return true;
}

bool set_fluid_snapshot() {
    auto* pipeline = GetStdPipeline();
    if (!pipeline || !g_fluid_session) return false;
    prism::fluid::SessionSnapshot snapshot;
    std::string error;
    if (!g_fluid_session->Sample(snapshot, error)) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] sample failed: " << error << std::endl;
        return false;
    }
    const std::string backendStatus = snapshot.solverBackend +
        (snapshot.solverDeviceName.empty() ? std::string{} : " on " + snapshot.solverDeviceName) +
        (snapshot.solverFallbackReason.empty() ? std::string{} : ": " + snapshot.solverFallbackReason);
    if (backendStatus != g_fluid_backend_status) {
        g_fluid_backend_status = backendStatus;
        PRIMAL_LOG_STREAM(Info, "Engine") << "[FluidSession] solver backend " << backendStatus << std::endl;
    }
    if (g_fluid_session->smokeVolume()) return true;
    if (prism::fluid::HasLiquidSurface(g_fluid_session->preset())) {
        prism::fluid::LiquidSurfaceMeshData surface;
        std::string surfaceError;
        if (!prism::fluid::BuildLiquidSurfaceMesh(
                g_fluid_session->liquidParticles(), snapshot.liquidSurfaceMesh,
                surface, &surfaceError)) {
            PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] liquid mesh build failed: "
                << surfaceError << std::endl;
            return false;
        }
        if (snapshot.coupledBody && !publish_float_sphere_pose(pipeline, snapshot)) return false;
        g_fluid_liquid_surface = std::move(surface);
        return pipeline->SetFluidParticles({});
    }
    if (g_fluid_session->preset() == prism::fluid::SessionPreset::smoke) {
        auto* device = pipeline->GetDevice();
        if (device && device->GetPlatform() == graphics::rhi::RHIPlatform::Dawn) {
            std::vector<graphics::fluid::FluidParticle> particles;
            particles.reserve(snapshot.positions.size());
            const float extinctionAreaM2PerKg = g_fluid_session->smokeExtinctionM2PerKg();
            bool hasExtinction = false;
            for (size_t i = 0; i < snapshot.positions.size(); ++i) {
                const auto& p = snapshot.positions[i];
                const float rho = i < snapshot.densityKgPerM3.size() ? snapshot.densityKgPerM3[i] : 0.0f;
                const float extinction = std::max(0.0f, rho) * extinctionAreaM2PerKg;
                hasExtinction = hasExtinction || extinction > 0.0f;
                particles.push_back({prism::math::v3{p[0], p[1], p[2]}, 0.18f,
                                     extinction});
            }
            if (!hasExtinction) particles.clear();
            if (!pipeline->SetFluidParticles(particles)) {
                PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] Dawn smoke fallback rejected snapshot" << std::endl;
                return false;
            }
            return true;
        }
        auto* pass = pipeline->GetFroxelFogPass();
        // The pass is created lazily by the first render. Keep the session
        // alive; the next Player update republishes this same native snapshot.
        if (!pass) {
            static bool deferredLogged = false;
            if (!deferredLogged) {
                PRIMAL_LOG_STREAM(Info, "Engine") << "[FluidSession] smoke snapshot deferred until FroxelFogPass initialization" << std::endl;
                deferredLogged = true;
            }
            return true;
        }
        std::vector<volume::VolumeParticle> particles;
        particles.reserve(snapshot.positions.size());
        // Convert the smoke material's mass-specific extinction (m^2/kg) to
        // the Froxel particle extinction coefficient (1/m): rho * kappa.
        const float extinctionAreaM2PerKg = g_fluid_session->smokeExtinctionM2PerKg();
        for (size_t i=0;i<snapshot.positions.size();++i) {
            const auto& p = snapshot.positions[i];
            const float rho = i < snapshot.densityKgPerM3.size() ? snapshot.densityKgPerM3[i] : 0.0f;
            // SI map: density kg/m^3 times mass-specific extinction m^2/kg gives 1/m.
            // Slightly wider reconstruction blobs avoid undersampling 8 cm solver
            // particles on the default 8 cm sparse-volume voxel grid.
            particles.push_back({p[0],p[1],p[2],0.18f,std::max(0.0f,rho)*extinctionAreaM2PerKg});
        }
        volume::SparseVolumeConfig config;
        config.voxel_size = 0.08f;
        if (!g_fluid_smoke_source_logged) {
            float maxSourceDensity = 0.0f;
            for (const auto& particle : particles) maxSourceDensity = std::max(maxSourceDensity, particle.density);
            PRIMAL_LOG_STREAM(Info, "Engine") << "[FluidSession] smoke Froxel source particles=" << particles.size()
                << " smokeExtinctionM2PerKg=" << extinctionAreaM2PerKg
                << " maxExtinctionSource=" << maxSourceDensity << " 1/m"
                << " radius=0.18m voxel=0.08m" << std::endl;
            g_fluid_smoke_source_logged = true;
        }
        std::string volumeError;
        if (!pass->SetVolumeParticles(particles, config, &volumeError)) {
            PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] smoke Froxel source rejected: " << volumeError << std::endl;
            return false;
        }
        return true;
    }
    if (g_fluid_session->preset() == prism::fluid::SessionPreset::floating_sphere) {
        return publish_float_sphere_pose(pipeline, snapshot);
    }
    return true;
}

bool set_point_cache_snapshot(double seconds) {
    auto* pipeline = GetStdPipeline();
    if (!pipeline || !g_point_cache_playback) return false;
    prism::fluid::PointCacheFrame frame;
    std::string error;
    if (!g_point_cache_playback->Sample(seconds, frame, error)) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[PointCachePlayback] sample failed: " << error << std::endl;
        return false;
    }
    if (!frame.hasFrame) return pipeline->SetFluidParticles({});
    std::vector<graphics::fluid::FluidParticle> particles;
    particles.reserve(frame.positions.size());
    for (const auto& p : frame.positions)
        particles.push_back({prism::math::v3{p[0],p[1],p[2]},0.08f});
    if (!pipeline->SetFluidParticles(particles)) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[PointCachePlayback] particle upload rejected at frame "
            << frame.frameId << " (" << particles.size() << " points)" << std::endl;
        return false;
    }
    return true;
}
// Forward declaration for PipelineRenderFrameInternal, defined later
// in the file. Both extern "C" entry points (PipelineRenderFrame and
// PipelineRenderFrameForEditorCamera) need to reach it; the full
// definition sits next to the entry points so the helper and its
// callers live in the same TU section.
u32 PipelineRenderFrameInternal(u64 target_handle, u32 camera_id_in, u32 surface_id,
                                bool is_editor_camera, u32 scene_camera_entity_id);
} // anonymous namespace

// Create + Initialize a StandardRenderPipeline owned by the dylib. Idempotent
// (safe to call when already created). device_handle must come from
// GetEngineDeviceHandle. Triggers InitializeSubsystems via SetLumenConfig(Low)
// so forward_renderer_ exists for PipelineRegisterMeshEntity. Returns 1 on
// success (including the "already created" case), 0 on failure.
static u32 CreateOwnedPipeline(u64 device_handle, bool world_gi, bool editor_world_lights = false) {
    if (g_owned_pipeline) return !world_gi || g_owned_pipeline->WorldGIReady(/*allowPendingFit=*/true);
    if (device_handle == 0) return 0;
    auto* device = reinterpret_cast<rhi::RHIDeviceBase*>(device_handle);
    if (!device) return 0;

    if (world_gi && device->GetPlatform() != rhi::RHIPlatform::Vulkan &&
        device->GetPlatform() != rhi::RHIPlatform::Metal &&
        device->GetPlatform() != rhi::RHIPlatform::D3D12) return 0;
    // The Vulkan Player ships the world material shader together with its
    // world lights. Select both for a runtime view even without the GI preset.
    const bool worldMaterials = editor_world_lights ||
        (device->GetPlatform() == rhi::RHIPlatform::Vulkan && WantsWorldLights(device->GetPlatform()));
    auto* pipeline = new StandardRenderPipeline(world_gi, worldMaterials);
    const bool observePressure = world_gi && PlayerResourceTracking::Enabled("PRIMAL_P8C_OBSERVE");
    const bool pressureRequested = !observePressure && world_gi && device->GetPlatform() == rhi::RHIPlatform::Vulkan &&
        PlayerResourceTracking::Enabled("PRIMAL_P8C");
    const bool pressure = pressureRequested && !PlayerResourceTracking::Enabled("PRIMAL_P1_NANITE");
    const bool drawPages = world_gi && PlayerResourceTracking::Enabled("PRIMAL_P1_PAGE_DRAW");
    const bool track = drawPages || observePressure || pressureRequested ||
        (world_gi && PlayerResourceTracking::Enabled("PRIMAL_P1_PLAYER"));
    if (track) {
        const auto& info = device->GetDeviceInfo();
        PRIMAL_LOG_STREAM(Info, "Render") << "[P1PlayerDevice] hardware="
            << u32(info.adapterKind == rhi::AdapterKind::Hardware)
            << " adapter=" << info.deviceName << std::endl;
        pipeline->EnableResourceSubmissions(drawPages);
        pipeline->SetP1CandidateConfig({PlayerResourceTracking::Enabled("PRIMAL_P1_SC"),
                                        PlayerResourceTracking::Enabled("PRIMAL_P1_NANITE")});
    }
    if (!pipeline->Initialize(device)) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[CreateStandardRenderPipeline] Initialize failed" << std::endl;
        delete pipeline;
        return 0;
    }
    if (g_pending_viewport_width != 0 && g_pending_viewport_height != 0) {
        pipeline->SetViewportSize(g_pending_viewport_width,
                                  g_pending_viewport_height);
    }
    // InitializeSubsystems is lazy-triggered from SetLumenConfig. Low preset
    // keeps memory + startup cost down for tests.
    lumen::LumenConfig config{};
    config.quality = world_gi ? lumen::LumenQualityPreset::High : lumen::LumenQualityPreset::Low;
    if (world_gi) {
        config.axes.use_surface_cache = true;
        config.axes.use_ddgi_volume = true;
        config.axes.use_screen_probes = true;
        pipeline->SetEditorMode(false);
    }
    pipeline->SetLumenConfig(config);
    if (world_gi && !pipeline->WorldGIReady(/*allowPendingFit=*/true)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[WorldLights] Vulkan world GI modules failed to initialize";
        delete pipeline;
        return 0;
    }

    if (track) {
        g_player_tracking.fence = device->CreateSync();
        if (g_player_tracking.fence == rhi::handles::INVALID_SYNC) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[P1Player] Failed to create graphics fence";
            delete pipeline;
            return 0;
        }
        if (const char* rounds = std::getenv("PRIMAL_P1_PLAYER_ROOM_CYCLES");
            rounds && !std::strcmp(rounds, "20") &&
            pipeline->GetP1CandidateConfigRequested().onDemandSurfaceCache &&
            pipeline->GetP1CandidateConfigRequested().onDemandNanite)
            g_player_tracking.cycles = PlayerResourceTracking::maxCycles;
        g_player_tracking.pressureEnabled = pressure;
        g_player_tracking.observePressure = observePressure;
#if defined(PRIMAL_P8C_TEST_PROBE) && PRIMAL_P8C_TEST_PROBE
        g_player_tracking.pressureReplay = pressure && PlayerResourceTracking::Enabled("PRIMAL_P8C_TEST_CEILING");
#endif
        g_player_tracking.Observe(*pipeline, "initialized");
    }
    g_owned_pipeline = pipeline;
    return 1;
}

EDITOR_INTERFACE u32 CreateStandardRenderPipeline(u64 device_handle) {
    return CreateOwnedPipeline(device_handle, false);
}

EDITOR_INTERFACE u32 CreateEditorRenderPipeline(u64 device_handle) {
    return CreateOwnedPipeline(device_handle, false, true);
}

EDITOR_INTERFACE u32 CreateVulkanWorldGIPipeline(u64 device_handle) {
    return CreateOwnedPipeline(device_handle, true);
}

// Player replaces the contents of one RenderScene in place. Its object
// identity cannot distinguish the replacement from an incremental edit.
EDITOR_INTERFACE u32 PipelinePublishPlayerWorld() {
    return g_owned_pipeline && g_owned_pipeline->PublishPlayerWorld() ? 1u : 0u;
}

// Publish only after a full scene sync. Incremental edits keep their world.
EDITOR_INTERFACE u64 PipelinePublishEditorWorld(const u32* entities, u32 count) {
    static u64 next_generation = 0;
    completed_probe_frame_count = 0;
    g_editor_world_generation = 0;
    if (!g_owned_pipeline || (count && !entities)) return 0;
    for (u32 i = 0; i < count; ++i) {
        const game_entity::entity_id entity{entities[i]};
        if (!game_entity::entity_exists(entity)) return 0;
    }
    g_owned_pipeline->InvalidateSceneBinding();
    g_owned_pipeline->SetJitterSampleOffset(0);
    g_editor_world_generation = ++next_generation;
    return g_editor_world_generation;
}

EDITOR_INTERFACE void PipelineReleaseEditorWorld(u64 generation) {
    if (g_editor_world_generation == generation) {
        completed_probe_frame_count = 0;
        if (g_owned_pipeline) g_owned_pipeline->SetJitterSampleOffset(0);
        g_editor_world_generation = 0;
    }
}

// Viewport render lock held. UINT32_MAX queries the next sample. Replaying
// a pose rebases this world's sequence, including intervening captures.
EDITOR_INTERFACE u32 PipelineEditorRasterSample(u64 expected_world, u32 sample) {
    if (!g_owned_pipeline || !expected_world || expected_world != g_editor_world_generation)
        return UINT32_MAX;
    constexpr u32 count = prism::graphics::utils::JitterSampleCount;
    const u32 current = static_cast<u32>(g_owned_pipeline->GetFrameCount() % count);
    if (sample == UINT32_MAX)
        return (current + g_owned_pipeline->GetJitterSampleOffset()) % count;
    if (sample >= count) return UINT32_MAX;
    g_owned_pipeline->SetJitterSampleOffset((sample + count - current) % count);
    return sample;
}

// The editor owns the document and the mesh <-> ECS mapping. It may tear
// those down only after we confirm the old pipeline has no outstanding use.
EDITOR_INTERFACE u32 PipelinePrepareEditorRebuild(u64 expected_world) {
    auto* p = g_owned_pipeline;
    if (!p || !expected_world || expected_world != g_editor_world_generation ||
        p->CanRecordFrame() || g_fluid_session || g_point_cache_playback || g_player_tracking.Active(p))
        return 0;
    return p->DrainResourceSubmissions() ? 1u : 0u;
}

#if defined(PRIMAL_EDITOR_RECOVERY_TEST_PROBE)
static u64 discard_editor_world = 0;
EDITOR_INTERFACE u32 PipelineTestDiscardNextEditorFrame(u64 expected_world) {
    if (!expected_world || expected_world != g_editor_world_generation ||
        !g_owned_pipeline || !g_owned_pipeline->CanRecordFrame()) return 0;
    discard_editor_world = expected_world;
    return 1;
}
#endif

EDITOR_INTERFACE void DestroyStandardRenderPipeline() {
    simulation::clear_play_shape_cache();
    completed_probe_frame_count = 0;
    g_editor_world_generation = 0;
    stop_fluid_session();
    destroy_float_sphere_mesh_cache();
    if (g_owned_pipeline) {
        const bool tracked = g_player_tracking.Active(g_owned_pipeline);
        if (tracked) {
            auto* device = g_owned_pipeline->GetDevice();
            g_player_tracking.Observe(*g_owned_pipeline, "before_shutdown");
            // This void ABI is immediately followed by target/device teardown.
            // Match the pipeline destructor's fail-stop on unconfirmed use.
            if ((g_player_tracking.failed && !device->WaitIdleConfirmed()) ||
                !g_owned_pipeline->TryShutdown()) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[P1Player] Shutdown blocked by unconfirmed graphics work";
                std::terminate();
            }
            device->DestroySync(g_player_tracking.fence);
            g_player_tracking.Observe(*g_owned_pipeline, "drained");
            std::fflush(stderr);
            g_player_tracking = {};
            PRIMAL_LOG_STREAM(Info, "Render") << "[P1PlayerExit] completed=tracking_reset" << std::endl;
            std::fflush(stderr);
        } else {
            g_owned_pipeline->Shutdown();
        }
        g_editor_slot_completed = {true, true, true};
        delete g_owned_pipeline;
        g_owned_pipeline = nullptr;
        if (tracked) {
            PRIMAL_LOG_STREAM(Info, "Render") << "[P1PlayerExit] completed=pipeline_delete" << std::endl;
            std::fflush(stderr);
        }
    }
}

EDITOR_INTERFACE u32 FluidSessionStartCase(const char* case_file) {
    auto* pipeline = GetStdPipeline();
    if (!pipeline || !case_file || !*case_file) return 0;
    prism::fluid::SessionConfig config;
    std::string error;
    if (!prism::fluid::ParseFluidSessionCase(case_file, config, error)) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] invalid case: " << error << std::endl;
        return 0;
    }
    if (config.preset == prism::fluid::SessionPreset::grid) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] grid caches are viewed in the Fluid Workbench" << std::endl;
        return 0;
    }
    if (config.preset == prism::fluid::SessionPreset::points) {
        auto playback = std::make_unique<prism::fluid::PointCachePlayback>();
        std::filesystem::path cachePath = std::filesystem::u8path(config.cachePath);
        if (cachePath.is_relative())
            cachePath = std::filesystem::u8path(case_file).parent_path() / cachePath;
        if (!playback->Load(prism::pfx::cache_file::utf8(cachePath).c_str(), config.fps, config.metersPerUnit,
                            config.upAxis.c_str(), error)) {
            PRIMAL_LOG_STREAM(Error, "Engine") << "[PointCachePlayback] load failed: " << error << std::endl;
            return 0;
        }
        const auto frameCount = playback->frameCount();
        const auto pointCount = playback->pointCount();
        const auto firstFrame = playback->firstFrameId();
        const auto lastFrame = playback->lastFrameId();
        stop_fluid_session();
        pipeline = GetStdPipeline();
        if (!pipeline) return 0;
        g_previous_fluid_pass_enabled = pipeline->IsPassEnabled(RenderPassID::FluidRender);
        g_previous_froxel_pass_enabled = pipeline->IsPassEnabled(RenderPassID::FroxelFog);
        g_fluid_restore_pass_flags = true;
        pipeline->SetPassEnabled(RenderPassID::FluidRender, true);
        g_point_cache_playback = std::move(playback);
        g_point_cache_elapsed_seconds = 0.0;
        if (!set_point_cache_snapshot(0.0)) {
            stop_fluid_session();
            return 0;
        }
        PRIMAL_LOG_STREAM(Info, "Engine") << "[PointCachePlayback] loaded " << cachePath.string()
            << " frames=" << frameCount << " points=" << pointCount
            << " timeline=" << firstFrame << ".." << lastFrame
            << " fps=" << config.fps << " metersPerUnit=" << config.metersPerUnit
            << " upAxis=" << config.upAxis << std::endl;
        return 1;
    }
    stop_fluid_session();
    pipeline = GetStdPipeline();
    if (!pipeline) return 0;
    g_previous_fluid_pass_enabled = pipeline->IsPassEnabled(RenderPassID::FluidRender);
    g_previous_froxel_pass_enabled = pipeline->IsPassEnabled(RenderPassID::FroxelFog);
    g_fluid_restore_pass_flags = true;
    if (config.preset == prism::fluid::SessionPreset::smoke) {
        // Native smoke owns a temporary visible Froxel medium. A standalone
        // Player scene commonly has fog disabled and zero fog RGB; the scene
        // environment bridge maps those values to extinction/albedo zero,
        // which leaves the gas source with no scattered radiance.
        const auto& current = pipeline->GetSettings();
        g_previous_froxel_config = current.froxel;
        g_fluid_restore_froxel_config = true;
        auto settings = current;
        settings.froxel.extinction_scale = std::max(settings.froxel.extinction_scale, 0.1f);
        settings.froxel.scattering_albedo = std::max(settings.froxel.scattering_albedo, 0.85f);
        settings.froxel.ambient_intensity = std::max(settings.froxel.ambient_intensity, 0.3f);
        settings.froxel.density_threshold = std::min(settings.froxel.density_threshold, 0.01f);
        settings.froxel.density_fade_range = std::max(settings.froxel.density_fade_range, 10.0f);
        pipeline->UpdateSettings(settings);
        PRIMAL_LOG_STREAM(Info, "Engine") << "[FluidSession] smoke Froxel optics enabled (extinction="
            << settings.froxel.extinction_scale << " albedo=" << settings.froxel.scattering_albedo
            << " ambient=" << settings.froxel.ambient_intensity << ")" << std::endl;
    }
    const bool worldWasInitialized = prism::simulation::is_initialized();
    const bool wasRunning = worldWasInitialized && prism::simulation::running();
    auto session = std::make_unique<prism::fluid::FluidSession>();
    const bool initializeWorld = config.preset == prism::fluid::SessionPreset::floating_sphere &&
                                 !worldWasInitialized;
    if (!session->Configure(config, initializeWorld, error, pipeline->GetDevice(), true)) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] configure failed: " << error << std::endl;
        stop_fluid_session();
        return 0;
    }
    if (config.preset == prism::fluid::SessionPreset::ocean ||
        config.preset == prism::fluid::SessionPreset::floating_sphere) {
        auto* scene = pipeline->GetCurrentScene();
        auto* device = pipeline->GetDevice();
        auto mesh = std::make_unique<graphics::fluid::OceanMesh>();
        graphics::fluid::OceanGridDesc desc;
        const float extent = prism::fluid::FluidSession::OceanPatchHalfWidth;
        desc.minX = -extent; desc.maxX = extent; desc.minZ = -extent; desc.maxZ = extent;
        desc.baseY = config.preset == prism::fluid::SessionPreset::floating_sphere ? 0.4f : 0.0f;
        desc.depthMeters = 3.0f; desc.flowX = config.flowMetersPerSecond; desc.resolution = prism::fluid::FluidSession::OceanPatchCells;
        if (config.preset == prism::fluid::SessionPreset::ocean) {
            const auto& waves = prism::fluid::kOceanPresetWaves;
            desc.waves.assign(waves.begin(), waves.end());
            desc.flowMap = config.flowMap;
        }
        if (!scene || !device || !mesh->Initialize(device, scene, desc)) {
            if (scene && device) mesh->Shutdown(device, scene);
            PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] OceanMesh initialization failed" << std::endl;
            stop_fluid_session();
            return 0;
        }
        g_fluid_ocean_mesh = std::move(mesh);
        if (auto* renderer = pipeline->GetForwardRenderer())
            renderer->SetOceanMesh(g_fluid_ocean_mesh.get());
    }
    if (prism::fluid::HasLiquidSurface(config.preset)) {
        auto* device = pipeline->GetDevice();
        auto mesh = std::make_unique<graphics::fluid::LiquidMesh>();
        if (!device || !mesh->Initialize(device)) {
            PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] LiquidMesh initialization failed" << std::endl;
            stop_fluid_session();
            return 0;
        }
        g_fluid_liquid_mesh = std::move(mesh);
        if (auto* renderer = pipeline->GetForwardRenderer())
            renderer->SetLiquidMesh(g_fluid_liquid_mesh.get());
        pipeline->SetPassEnabled(RenderPassID::FluidRender, false);
    } else if (config.preset == prism::fluid::SessionPreset::explosion) {
        pipeline->SetPassEnabled(RenderPassID::FluidRender, true);
    } else if (config.preset == prism::fluid::SessionPreset::smoke)
        pipeline->SetPassEnabled(RenderPassID::FroxelFog, true);
    if (config.preset == prism::fluid::SessionPreset::floating_sphere && !wasRunning) {
        prism::simulation::set_running(true);
        g_fluid_restore_physics_paused = worldWasInitialized;
    }
    g_fluid_session = std::move(session);
    ++g_fluid_observation_generation;
    if (!set_fluid_snapshot()) { stop_fluid_session(); return 0; }
    return 1;
}

EDITOR_INTERFACE u32 FluidSessionAdvanceLogic(double elapsed_seconds) {
    if (g_point_cache_playback) {
        if (!std::isfinite(elapsed_seconds) || elapsed_seconds < 0.0f) {
            PRIMAL_LOG_STREAM(Error, "Engine") << "[PointCachePlayback] invalid elapsed time" << std::endl;
            return 0;
        }
        const double next = g_point_cache_elapsed_seconds + static_cast<double>(elapsed_seconds);
        if (!std::isfinite(next)) return 0;
        g_point_cache_elapsed_seconds = next;
        return 1;
    }
    if (!g_fluid_session) return 0;
    std::string error;
    if (!g_fluid_session->Advance(elapsed_seconds, error)) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] advance failed: " << error << std::endl;
        return 0;
    }
    return 1;
}

EDITOR_INTERFACE u32 FluidSessionPublish() {
    if (g_point_cache_playback) return set_point_cache_snapshot(g_point_cache_elapsed_seconds);
    return set_fluid_snapshot();
}

EDITOR_INTERFACE u32 FluidSessionSetTimeScales(f32 smoke, f32 water) {
    if (!g_fluid_session) return 0;
    std::string error;
    if (g_fluid_session->SetTimeScales(smoke, water, error)) return 1;
    PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] " << error << std::endl;
    return 0;
}

EDITOR_INTERFACE u32 FluidSessionUpdate(f32 elapsed_seconds) {
    const double previousCacheTime = g_point_cache_elapsed_seconds;
    if (!FluidSessionAdvanceLogic(elapsed_seconds)) return 0;
    if (FluidSessionPublish()) return 1;
    g_point_cache_elapsed_seconds = previousCacheTime;
    return 0;
}

EDITOR_INTERFACE u32 FluidSessionReadClockSample(FluidClockSample* sample) {
    if (!sample || (!g_fluid_session && !g_point_cache_playback)) return 0;
    FluidClockSample result{};
    // FNV-1a over the actual fields, excluding time and object padding. Only
    // the explicit observation path reads back or hashes simulation state.
    result.state_hash = 14695981039346656037ull;
    auto hashValues = [&](const auto& values) {
        for (auto byte : std::as_bytes(std::span(values))) {
            result.state_hash ^= std::to_integer<std::uint8_t>(byte);
            result.state_hash *= 1099511628211ull;
        }
    };
    std::string error;
    if (g_point_cache_playback) {
        prism::fluid::PointCacheFrame frame;
        if (!g_point_cache_playback->Sample(g_point_cache_elapsed_seconds, frame, error)) return 0;
        result.seconds = g_point_cache_elapsed_seconds;
        result.count = static_cast<u32>(frame.positions.size());
        if (result.count) std::copy_n(frame.positions.front().data(), 3, result.position);
        hashValues(frame.positions);
    } else if (const auto* volume = g_fluid_session->smokeVolume()) {
        result.seconds = volume->timeSeconds;
        result.count = static_cast<u32>(volume->densityKgPerM3.size());
        hashValues(volume->densityKgPerM3);
        hashValues(volume->temperatureKelvin);
        hashValues(volume->velocityMetersPerSecond);
    } else {
        prism::fluid::SessionSnapshot state;
        if (!g_fluid_session->Sample(state, error)) return 0;
        result.seconds = state.seconds;
        result.count = static_cast<u32>(state.positions.size());
        if (result.count) {
            std::copy_n(state.positions.front().data(), 3, result.position);
            std::copy_n(state.velocities.front().data(), 3, result.velocity);
        }
        hashValues(state.positions);
        hashValues(state.velocities);
        hashValues(state.orientations);
        hashValues(state.densityKgPerM3);
        hashValues(std::array{state.totalMassKg, state.maxDensityError.value_or(0.0f), state.submergedFraction});
    }
    *sample = result;
    return 1;
}

EDITOR_INTERFACE void FluidSessionStop() { stop_fluid_session(); }

EDITOR_INTERFACE u32 NeuralReadFluidObservationV1(NeuralFluidObservationV1* out) {
    if (!out || !g_fluid_session) return 0;
    const auto& session = *g_fluid_session;
    NeuralFluidObservationV1 result{};
    result.generation = g_fluid_observation_generation;
    result.gpu = session.lastStepUsedGpu();
    if (const auto* smoke = session.smokeVolume()) {
        result.kind = 2;
        result.seconds = smoke->timeSeconds;
        result.completed_step = static_cast<u64>(std::llround(result.seconds * 30));
        result.topology = (u64{smoke->resolutionX} << 32) | (u64{smoke->resolutionY} << 16) | smoke->resolutionZ;
        for (u32 i = 0; i < 8; ++i) {
            const u32 x = smoke->resolutionX * (3 + 2 * (i & 1)) / 8;
            const u32 y = smoke->resolutionY * (3 + 2 * ((i >> 1) & 1)) / 8;
            const u32 z = smoke->resolutionZ * (3 + 2 * ((i >> 2) & 1)) / 8;
            const auto index = (static_cast<std::size_t>(z) * smoke->resolutionY + y) * smoke->resolutionX + x;
            result.values[i] = smoke->densityKgPerM3[index];
        }
    } else if (prism::fluid::HasLiquidSurface(session.preset())) {
        const auto& particles = session.liquidParticles();
        if (particles.empty()) return 0;
        result.kind = 1;
        result.seconds = session.simulationSeconds();
        result.completed_step = static_cast<u64>(std::llround(result.seconds / session.FixedTimeStepSeconds()));
        result.topology = particles.size();
        result.values[0] = std::max_element(particles.begin(), particles.end(), [](const auto& a, const auto& b) {
            return a.position[1] < b.position[1];
        })->position[1];
    } else {
        return 0;
    }
    *out = result;
    return 1;
}

EDITOR_INTERFACE u32 FluidSessionSetPreviewStudio(u32 enabled) {
    auto* pipeline = GetStdPipeline();
    return g_fluid_session && pipeline && pipeline->SetFluidPreviewStudio(enabled != 0);
}

EDITOR_INTERFACE u32 FluidSessionGetPreviewBounds(f32* minimum, f32* maximum) {
    if (!minimum || !maximum || !g_fluid_session) return 0;
    if (const auto* field = g_fluid_session->smokeVolume()) {
        for (size_t axis = 0; axis < 3; ++axis) {
            minimum[axis] = field->originMeters[axis];
            maximum[axis] = minimum[axis] + field->extentMeters[axis];
        }
        // Frame the visible plume. Empty headroom in the solver domain is kept
        // for advection and should not shrink the initial flash in the preview.
        const std::array<u32,3> dimensions{field->resolutionX, field->resolutionY, field->resolutionZ};
        std::array<std::vector<double>,3> massByAxis;
        for (size_t axis = 0; axis < 3; ++axis) massByAxis[axis].resize(dimensions[axis], 0.0);
        const float* density = field->opticalDensity().data();
        double total = 0.0;
        for (u32 z = 0; z < field->resolutionZ; ++z) {
            double slab = 0.0;
            for (u32 y = 0; y < field->resolutionY; ++y) {
                double row = 0.0;
                for (double& column : massByAxis[0]) {
                    column += *density;
                    row += *density++;
                }
                massByAxis[1][y] += row;
                slab += row;
            }
            massByAxis[2][z] = slab;
            total += slab;
        }
        if (total > 1e-6) {
            for (size_t axis = 0; axis < 3; ++axis) {
                const auto& weights = massByAxis[axis];
                u32 lo = 0, hi = dimensions[axis] - 1;
                const double tail = total * 0.003;
                for (double sum = 0; lo < hi && sum + weights[lo] < tail; ++lo) sum += weights[lo];
                for (double sum = 0; hi > lo && sum + weights[hi] < tail; --hi) sum += weights[hi];
                const float cell = field->extentMeters[axis] / dimensions[axis];
                const float center = field->originMeters[axis] + cell * (lo + hi + 1) * 0.5f;
                const float halfSpan = std::max(axis == 1 ? 0.82f : 1.05f, cell * (hi - lo + 1) * 0.5f + 0.32f);
                minimum[axis] = center - halfSpan;
                maximum[axis] = center + halfSpan;
            }
        }
        return 2;
    }
    if (!prism::fluid::HasLiquidSurface(g_fluid_session->preset())) return 0;
    // Includes the initial block, landing area and subsequent spread across the basin.
    const float halfWidth = g_fluid_session->liquidBasinHalfWidthMeters() + 0.10f;
    const std::array<f32,3> low{-halfWidth,0.0f,-halfWidth},
        high{halfWidth,g_fluid_session->liquidPreviewHeightMeters(),halfWidth};
    std::copy(low.begin(), low.end(), minimum);
    std::copy(high.begin(), high.end(), maximum);
    return 1;
}

// ============================================================================
// Light Entity Registration (Path B)
// ============================================================================
//
// C ABI wrappers for StandardRenderPipeline's light entity methods (Task 2).
// PipelineLightDesc translates to engine light_init_info + Transform
// position/rotation. The pipeline creates an ECS entity internally
// (info.entity_id is ignored by RegisterLightEntity); the returned u64 is the
// new entity ID. Use PipelineUpdateLightEntity to mutate it,
// PipelineUnregisterLightEntity to destroy it. Note: 0 is a VALID entity id
// (first slot allocated by ECS); only ~0ull (id::invalid_id) is null.

EDITOR_INTERFACE u64 PipelineRegisterLightEntity(const PipelineLightDesc* desc) {
    constexpr u64 kInvalid = static_cast<u64>(~0ull);
    if (!desc) return kInvalid;
    if (desc->type > 2) return kInvalid;
    if (!light_desc_floats_ok(desc)) return kInvalid;

    auto* p = GetStdPipeline();
    if (!p) return kInvalid;

    // Translate PipelineLightDesc → light_init_info
    light_init_info li{};
    li.entity_id = id::invalid_id;  // pipeline creates entity internally
    li.type = static_cast<graphics::light::type>(desc->type);
    li.color = prism::math::v3{desc->color[0], desc->color[1], desc->color[2]};
    li.intensity = desc->intensity;
    li.is_enabled = desc->is_enabled != 0;
    if (desc->type == 1) {  // point
        li.point_param.range = desc->range;
        li.point_param.attenuation = prism::math::v3{1.f, 0.f, 0.f};
    } else if (desc->type == 2) {  // spot
        li.spot_param.range = desc->range;
        li.spot_param.umbra = desc->umbra;
        li.spot_param.penumbra = desc->penumbra;
        li.spot_param.attenuation = prism::math::v3{1.f, 0.f, 0.f};
    }

    id::id_type eid = p->RegisterLightEntity(li);
    if (eid == id::invalid_id) return kInvalid;

    // Apply transform: position + rotation (from forward direction)
    prism::math::v3 pos{desc->position[0], desc->position[1], desc->position[2]};
    if (desc->type == 0 || desc->type == 2) {
        prism::math::v3 fwd{desc->direction[0], desc->direction[1], desc->direction[2]};
        apply_light_transform(eid, pos, &fwd);
    } else {
        apply_light_transform(eid, pos, nullptr);
    }

    return static_cast<u64>(eid);
}

EDITOR_INTERFACE u32 PipelineUpdateLightEntity(u64 entity_id, const PipelineLightDesc* desc) {
    constexpr u64 kInvalid = static_cast<u64>(~0ull);
    if (!desc || entity_id == kInvalid) return 0;
    if (desc->type > 2) return 0;
    if (!light_desc_floats_ok(desc)) return 0;

    auto* p = GetStdPipeline();
    if (!p) return 0;

    light_init_info li{};
    li.entity_id = id::invalid_id;
    li.type = static_cast<graphics::light::type>(desc->type);
    li.color = prism::math::v3{desc->color[0], desc->color[1], desc->color[2]};
    li.intensity = desc->intensity;
    li.is_enabled = desc->is_enabled != 0;
    if (desc->type == 1) {
        li.point_param.range = desc->range;
        li.point_param.attenuation = prism::math::v3{1.f, 0.f, 0.f};
    } else if (desc->type == 2) {
        li.spot_param.range = desc->range;
        li.spot_param.umbra = desc->umbra;
        li.spot_param.penumbra = desc->penumbra;
        li.spot_param.attenuation = prism::math::v3{1.f, 0.f, 0.f};
    }

    const id::id_type eid = static_cast<id::id_type>(entity_id);
    if (!p->UpdateLightEntity(eid, li)) return 0;

    // Update transform
    prism::math::v3 pos{desc->position[0], desc->position[1], desc->position[2]};
    if (desc->type == 0 || desc->type == 2) {
        prism::math::v3 fwd{desc->direction[0], desc->direction[1], desc->direction[2]};
        apply_light_transform(eid, pos, &fwd);
    } else {
        apply_light_transform(eid, pos, nullptr);
    }
    return 1;
}

EDITOR_INTERFACE void PipelineUnregisterLightEntity(u64 entity_id) {
    constexpr u64 kInvalid = static_cast<u64>(~0ull);
    if (entity_id == kInvalid) return;
    auto* p = GetStdPipeline();
    if (!p) return;
    p->UnregisterLightEntity(static_cast<id::id_type>(entity_id));
}

// ============================================================================
// Pipeline Render Frame (Path B trigger)
// ============================================================================
//
// Central render entry for offscreen / headless rendering. Validates target /
// pipeline / scene, builds a RenderView from camera_id + viewport derived from
// the target texture, syncs ECS lights into the RenderScene, and invokes
// pipeline->Render. surface_id is optional — pass u32(-1) to skip the
// surface-size sanity check (headless tests with no drawable).

// Only an unsubmitted frame with a known preparation failure can be retried.
// Query the result on the same thread before the next render call.
using FrameRetryReason = StandardRenderPipeline::RetryReason;
static thread_local FrameRetryReason frame_retry_reason = FrameRetryReason::None;
EDITOR_INTERFACE u32 PipelineCardBudgetDeferred() {
    return frame_retry_reason == FrameRetryReason::CardBudget ? 1u : 0u;
}

EDITOR_INTERFACE u32 PipelineFrameRetryable() {
    return frame_retry_reason != FrameRetryReason::None ? 1u : 0u;
}

EDITOR_INTERFACE u32 PipelineRenderFrame(u64 target_handle, u32 camera_id_in, u32 surface_id) {
    prism::engine_dll::diag::AdvanceFrameCounter();
    return PipelineRenderFrameInternal(target_handle, camera_id_in, surface_id, false, id::invalid_id);
}

EDITOR_INTERFACE u32 PipelineRenderFrameForEditorCamera(u64 target_handle, u32 camera_id_in, u32 surface_id) {
    return PipelineRenderFrameInternal(target_handle, camera_id_in, surface_id, true, id::invalid_id);
}

EDITOR_INTERFACE u32 PipelineRenderFrameForSceneCamera(u64 target_handle, u32 camera_id_in,
                                                       u32 surface_id, u32 scene_camera_entity_id) {
    frame_retry_reason = FrameRetryReason::None;
    if (!id::is_valid(scene_camera_entity_id)) return 0;
    prism::engine_dll::diag::AdvanceFrameCounter();
    return PipelineRenderFrameInternal(target_handle, camera_id_in, surface_id, false, scene_camera_entity_id);
}

// Out-of-line definition below. The helper is file-static (no namespace)
// so the extern "C" wrappers above can reach it; declaring it inside an
// anonymous namespace would hide it from C-linkage callers.
u32 PipelineRenderFrameInternal(u64 target_handle, u32 camera_id_in, u32 surface_id,
                                bool is_editor_camera, u32 scene_camera_entity_id) {
    frame_retry_reason = FrameRetryReason::None;
    // Spec §4.1 step 2: invalid camera_id → return 0. BuildRenderViewFromCameraId
    // silently returns a default view for invalid ids, so check upfront.
    constexpr u32 kInvalidCameraId = static_cast<u32>(~0u);
    if (camera_id_in == kInvalidCameraId) {
        std::fprintf(stderr, "[PipelineRenderFrame] invalid camera_id %u\n", camera_id_in);
        return 0;
    }

    auto* entry = engine_dll::GetRenderTarget(target_handle);
    if (!entry || !entry->texture) {
        std::fprintf(stderr, "[PipelineRenderFrame] invalid target_handle %llu\n",
                     static_cast<unsigned long long>(target_handle));
        return 0;
    }

    auto* p = GetStdPipeline();
    if (!p) {
        std::fprintf(stderr, "[PipelineRenderFrame] no pipeline\n");
        return 0;
    }
    if (!p->CanRecordFrame() || !p->RecoverPendingSubmission() || !p->PrepareViewportResources()) return 0;
    // Spec §4.1 step 3: GetCurrentScene is non-null after Initialize
    // (StandardRenderPipeline owns default_scene_). Null here is a real
    // engine bug, not a "first frame" condition — return 0 per the error matrix.
    RenderScene* scene = p->GetCurrentScene();
    if (!scene) {
        std::fprintf(stderr, "[PipelineRenderFrame] no scene\n");
        return 0;
    }

    const auto& desc = entry->texture->GetDesc();
    if (desc.size.x == 0 || desc.size.y == 0) {
        std::fprintf(stderr, "[PipelineRenderFrame] zero-sized target\n");
        return 0;
    }

    // Optional surface size sanity check. surface_id == ~0u means headless / skip.
    if (surface_id != static_cast<u32>(~0u)) {
        auto* rs = engine_dll::GetSurface(surface_id);
        if (rs && rs->surface.is_valid()) {
            if (rs->surface.width() != desc.size.x ||
                rs->surface.height() != desc.size.y) {
                std::fprintf(stderr,
                    "[PipelineRenderFrame] target %ux%u vs surface %ux%u (warn, continue)\n",
                    desc.size.x, desc.size.y,
                    rs->surface.width(), rs->surface.height());
            }
        }
    }

    rhi::ViewportDesc viewport{};
    viewport.topLeft.x = 0.f;
    viewport.topLeft.y = 0.f;
    viewport.size.x = static_cast<f32>(desc.size.x);
    viewport.size.y = static_cast<f32>(desc.size.y);
    viewport.minDepth = 0.f;
    viewport.maxDepth = 1.f;

    RenderView view = BuildRenderViewFromCameraId(camera_id{camera_id_in}, viewport);
    view.SetIsEditorCamera(is_editor_camera);
    view.SetSceneCameraEntityId(scene_camera_entity_id);

    const bool track = g_player_tracking.Active(p);
    if (track && (g_fluid_session || g_point_cache_playback || !g_player_tracking.Begin(*p, "internal")))
        return 0;

    // RecoverPendingSubmission must retire any previous copies before Begin.
    PlayerGraphCapture capture(is_editor_camera ? nullptr : p);
    // Sync ECS lights to RenderScene (Path B lights source). Idempotent per-frame.
    scene_sync::SyncLightsFromECS(*scene);

    if (g_fluid_session || g_point_cache_playback) {
        auto* device = p->GetDevice();
        if (!device) return 0;
        const u32 frameIndex = static_cast<u32>(p->GetFrameCount());
        const size_t slot = frameIndex % g_fluid_commands.size();
        if (g_fluid_fences[slot] != rhi::handles::INVALID_SYNC) {
            if (g_fluid_uncertain_slot != slot && !device->WaitForSync(g_fluid_fences[slot], 10000)) {
                PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] previous frame did not complete" << std::endl;
                return 0;
            }
            if (g_fluid_uncertain_slot == slot) g_fluid_uncertain_slot = SIZE_MAX;
            g_editor_slot_completed[slot] = true;
            device->DestroyCommandBuffer(g_fluid_commands[slot]);
            device->DestroySync(g_fluid_fences[slot]);
            g_fluid_commands[slot] = rhi::handles::INVALID_COMMAND_BUFFER;
            g_fluid_fences[slot] = rhi::handles::INVALID_SYNC;
        }
        // Rotate the device upload arenas and tag transient framebuffer and
        // image-view destruction before recording. The slot fence above proves
        // completion of the submission that EndFrame is about to retire.
        const bool deviceFrame = device->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                                 device->GetPlatform() == rhi::RHIPlatform::D3D12;
        const bool wasComplete = g_editor_slot_completed[slot];
        if (!begin_offscreen_frame(device, static_cast<u32>(slot), deviceFrame)) return 0;
        const auto abortFrame = [&](bool attemptedSubmit = false) -> u32 {
            capture.Discard();
            if (!attemptedSubmit) g_editor_slot_completed[slot] = wasComplete;
            if (deviceFrame) {
                // A failed recording has no new slot fence. Finish older work
                // before the caller can retry and rotate this slot again.
                if (device->WaitIdleConfirmed()) device->EndFrame();
            }
            return 0;
        };
        if (!publish_fluid_volume(p, frameIndex)) return abortFrame();
        const auto commandHandle = device->CreateCommandBuffer(rhi::CommandQueueType::Graphics);
        if (commandHandle == rhi::handles::INVALID_COMMAND_BUFFER) return abortFrame();
        auto* command = rhi::GetCommandBuffer(commandHandle);
        if (!command || !command->Initialize() || !command->Begin()) {
            device->DestroyCommandBuffer(commandHandle);
            return abortFrame();
        }
        if (!publish_fluid_ocean(p, scene, command, frameIndex) ||
            !publish_fluid_liquid(p, command, frameIndex)) {
            command->End();
            device->DestroyCommandBuffer(commandHandle);
            PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidSession] water mesh frame publication failed" << std::endl;
            return abortFrame();
        }
        p->RenderWithCommandBuffer(*scene, view, entry->texture->GetHandle(), desc,
                                   command, frameIndex % 3u, commandHandle,
                                   rhi::handles::INVALID_SYNC);
        if (!command->End() || p->GetFrameCount() != u64(frameIndex) + 1) {
            p->DiscardResourceRecording(static_cast<u32>(slot));
            device->DestroyCommandBuffer(commandHandle);
            return abortFrame();
        }
        const auto fence = device->CreateSync();
        if (fence == rhi::handles::INVALID_SYNC) {
            p->DiscardResourceRecording(static_cast<u32>(slot));
            device->DestroyCommandBuffer(commandHandle);
            return abortFrame();
        }
        rhi::QueueSubmitInfo submit{};
        submit.cmdBuffer = commandHandle;
        submit.signalFence = fence;
        const bool submitted = device->Submit(submit);
        if (!p->CommitResourceSubmission(static_cast<u32>(slot), fence, submitted)) {
            if (!p->RecoverPendingSubmission()) {
                // A failed D3D12 signal may have followed ExecuteCommandLists.
                // Keep both objects for the confirmed idle path. This sync may
                // never signal, so do not wait on it during a retry.
                g_fluid_commands[slot] = commandHandle;
                g_fluid_fences[slot] = fence;
                g_fluid_uncertain_slot = slot;
                return 0;
            }
            device->DestroySync(fence);
            device->DestroyCommandBuffer(commandHandle);
            return abortFrame(true);
        }
        if (g_fluid_volume_pending[slot]) {
            g_fluid_volume_slot_generation[slot] = g_fluid_volume_pending_generation[slot];
            g_fluid_volume_pending_generation[slot] = 0;
            g_fluid_volume_pending[slot] = false;
        }
        g_fluid_commands[slot] = commandHandle;
        g_fluid_fences[slot] = fence;
        if (deviceFrame) {
            device->EndFrame();
            return capture.Finish();
        }
    } else {
        auto* device = p->GetDevice();
        const u32 slot = static_cast<u32>(p->GetFrameCount() % 3);
        const bool d3d12Frame = device && device->GetPlatform() == rhi::RHIPlatform::D3D12;
        const bool wasComplete = g_editor_slot_completed[slot];
        if (!begin_offscreen_frame(device, slot, d3d12Frame)) return 0;
        const auto before = p->GetFrameCount();
        p->Render(*scene, view, entry->texture->GetHandle(), desc,
                  track ? g_player_tracking.fence : rhi::handles::INVALID_SYNC);
        // Render records its own submission. Never commit it a second time.
        if (p->GeometryFrameDeferred()) {
            g_editor_slot_completed[slot] = wasComplete;
            if (d3d12Frame) device->EndFrame();
            frame_retry_reason = p->GetRetryReason();
            return 0;
        }
        if (track && !g_player_tracking.Finish(*p, before)) {
            if (p->GetFrameCount() == before + 1) capture.Discard();
            return 0;
        }
        if (p->GetFrameCount() != before + 1) return 0;
        // StandardRenderPipeline::Render waits on cmd->WaitForCompletion() before returning.
        g_editor_slot_completed[slot] = true;
        if (g_editor_world_generation) PublishEditorCompletion(p->GetFrameCount());
        if (d3d12Frame) {
            device->EndFrame();
            return capture.Finish();
        }
    }

    // Drain the RHI garbage collector. The default RenderSystem path
    // calls device->BeginFrame()/EndFrame() which set currentFrame_ and
    // run gc_.Update() to release deferred-destroy callbacks. The
    // PipelineRenderFrame path bypasses RenderSystem, so without this
    // the GC queue accumulates mtlCommandBuffer / mtlBuffer /
    // mtlTexture release callbacks indefinitely — a slow leak that
    // eventually starves the allocator and can cascade into crashes
    // when the same memory is reused.
    collect_offscreen_frame(*p->GetDevice());
    return capture.Finish();
}

// ============================================================================
// PipelineRenderFrameRWCB — 编辑器 PassDebugView 激活期的渲染入口。
// ============================================================================
// 与 PipelineRenderFrame 相同的目标/相机语义，但走 RenderWithCommandBuffer
// 路径（caller-command-buffer 双胞胎，与 TestModularPipeline/TestSponzaVT 的
// 成熟用法同构）。为什么存在：编辑器 Render() 路径（自建 cmd）在离屏
// RGBA16F RT 上的 RG 输出链（含 FinalBlit）无法落盘——PassDebugView 功能
// 首次暴露该组合（2026-09-20 GUI 冒烟），RWCB 路径经测试壳验证全绿，故
// pass 视图激活期由编辑器视口改走本入口。参数与失败语义同 PipelineRenderFrame。

EDITOR_INTERFACE u32 PipelineRenderFrameRWCB(u64 target_handle, u32 camera_id_in,
                                             u32 surface_id) {
    frame_retry_reason = FrameRetryReason::None;
    constexpr u32 kInvalidCameraId = static_cast<u32>(~0u);
    if (camera_id_in == kInvalidCameraId) return 0;
    auto* entry = engine_dll::GetRenderTarget(target_handle);
    if (!entry || !entry->texture) return 0;
    auto* p = GetStdPipeline();
    if (!p || !p->CanRecordFrame() || !p->RecoverPendingSubmission() || !p->PrepareViewportResources()) return 0;
    RenderScene* scene = p->GetCurrentScene();
    if (!scene) return 0;
    const auto& desc = entry->texture->GetDesc();
    if (desc.size.x == 0 || desc.size.y == 0) return 0;

    rhi::ViewportDesc viewport{};
    viewport.topLeft.x = 0.f;
    viewport.topLeft.y = 0.f;
    viewport.size.x = static_cast<f32>(desc.size.x);
    viewport.size.y = static_cast<f32>(desc.size.y);
    viewport.minDepth = 0.f;
    viewport.maxDepth = 1.f;

    RenderView view = BuildRenderViewFromCameraId(camera_id{camera_id_in}, viewport);
    view.SetIsEditorCamera(true);

    auto* device = p->GetDevice();
    const bool trackCompletion = device && (device->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                                            device->GetPlatform() == rhi::RHIPlatform::Metal ||
                                            device->GetPlatform() == rhi::RHIPlatform::D3D12);
    const bool d3d12Frame = device && device->GetPlatform() == rhi::RHIPlatform::D3D12;
    const u32 bufferIndex = static_cast<u32>(p->GetFrameCount() % 3);
    const bool track = g_player_tracking.Active(p);
    if (track && !g_player_tracking.Begin(*p, "external")) return 0;
    prism::graphics::cpu_stall_audit::RunGuard cpuAudit(p->GetFrameCount());
    const bool wasComplete = g_editor_slot_completed[bufferIndex];
    if (!begin_offscreen_frame(device, bufferIndex, d3d12Frame)) return 0;
    const auto finishD3D12Frame = [&]() {
        if (d3d12Frame) device->EndFrame();
    };
    PlayerGraphCapture capture(p);
    scene_sync::SyncLightsFromECS(*scene);

    // 命令缓冲生命周期由本入口管理（编辑器无 RenderSystem 宿主）。
    CommandBufferHandle cmdHandle = get_rhi_device()->CreateCommandBuffer(CommandQueueType::Graphics);
    if (cmdHandle == handles::INVALID_COMMAND_BUFFER) {
        g_editor_slot_completed[bufferIndex] = wasComplete;
        finishD3D12Frame();
        return 0;
    }
    RHICommandBuffer* cmd = rhi::GetCommandBuffer(cmdHandle);
    const bool initialized = cmd && cmd->Initialize();
    const bool completedWorld = g_editor_world_generation && completed_probe_frame_count &&
        completed_probe_frame_count == p->GetFrameCount() && !g_fluid_session && !g_point_cache_playback && !track;
    std::optional<StandardRenderPipeline::EditorRecording> recording;
    if (completedWorld && initialized) recording.emplace(*p, *cmd);
    if (!initialized || !cmd->Begin()) {
        g_editor_slot_completed[bufferIndex] = wasComplete;
        get_rhi_device()->DestroyCommandBuffer(cmdHandle);
        finishD3D12Frame();
        return 0;
    }

    cpuAudit.BeginResult(true);
    prism::graphics::cpu_stall_audit::BindSlot(bufferIndex, 0, false, false);
    const auto before = p->GetFrameCount();
    const auto fence = track ? g_player_tracking.fence : rhi::handles::INVALID_SYNC;
    p->RenderWithCommandBuffer(*scene, view, entry->texture->GetHandle(), desc,
                               cmd, bufferIndex, cmdHandle, fence, true);

    if (p->GeometryFrameDeferred()) {
        // No Submit call, so there is no in-flight list or uncertain fence.
        g_editor_slot_completed[bufferIndex] = wasComplete;
        const bool ended = cmd->End();
        device->DestroyCommandBuffer(cmdHandle);
        capture.Discard();
        finishD3D12Frame();
        if (ended) frame_retry_reason = p->GetRetryReason();
        return 0;
    }

    QueueSubmitInfo submitInfo{};
    submitInfo.cmdBuffer = cmdHandle;
    submitInfo.signalFence = fence;
    bool submitted = false;
    {
        prism::graphics::cpu_stall_audit::Scope phase("render.end_submit");
        bool ready = cmd->End() && p->GetFrameCount() == before + 1;
        // A strict capture cannot publish a fallback blit. With a retry
        // checkpoint, reject it before it contaminates the next frame.
        if (ready && recording && recording->MissingRequestedView()) ready = false;
#if defined(PRIMAL_EDITOR_RECOVERY_TEST_PROBE)
        if (ready && discard_editor_world && discard_editor_world == g_editor_world_generation) {
            PRIMAL_LOG_STREAM(Info, "Render") << "[EditorRecovery] discard after End world=" << discard_editor_world;
            discard_editor_world = 0;
            ready = false;
        }
#endif
        if (!ready) {
            // This list never reached Submit. A failed queue signal, in
            // contrast, can still leave a command executing on D3D12.
            if (recording && recording->TryCancel()) {
                editor_frame_discarded = true;
                PRIMAL_LOG_STREAM(Info, "Render") << "[EditorRecovery] retained world=" << g_editor_world_generation
                                                  << " next frame=" << before;
            } else {
                p->DiscardResourceRecording(bufferIndex);
            }
            g_editor_slot_completed[bufferIndex] = wasComplete;
            device->DestroyCommandBuffer(cmdHandle);
            capture.Discard();
            finishD3D12Frame();
            return 0;
        }
        submitted = device->Submit(submitInfo);
        cpuAudit.SubmitResult(submitted);
    }
    bool completed;
    {
        // Includes the existing completion wait and resource retirement.
        prism::graphics::cpu_stall_audit::Scope phase("render.finish_submission");
        completed = p->FinishOffscreenSubmission(bufferIndex, fence, cmdHandle, submitted);
    }
    const bool tracked = !track || g_player_tracking.Finish(*p, before, completed);
    if (!completed) return 0; // retained or destroyed by FinishOffscreenSubmission
    device->DestroyCommandBuffer(cmdHandle);
    if (!tracked) {
        capture.Discard();
        return 0;
    }
    if (trackCompletion) g_editor_slot_completed[bufferIndex] = true;
    if (g_editor_world_generation) PublishEditorCompletion(p->GetFrameCount());
    finishD3D12Frame();

    // GC drain（同 PipelineRenderFrameInternal，防 deferred-destroy 积压；
    // D3D12 已在上方 BeginFrame/EndFrame 中驱动设备级 GC，避免双时钟竞争）。
    if (!d3d12Frame) collect_offscreen_frame(*device);
    cpuAudit.ReachedFrameTail();
    return capture.Finish();
}

// Capture a completed offscreen frame without UI, probe or geometry debug overlays.
// The caller sets the requested view first and restores it after this call.
// Off accepts the regular scene path. A non-Off view requires its draw to have
// been recorded in this very submission. A failed call leaves out_frame zero.
EDITOR_INTERFACE u32 PipelineRenderDebugFrameStrict(u64 target_handle, u32 camera_id,
                                                    u32 surface_id, u32 view, u64* out_frame) {
    if (!out_frame) return 0;
    *out_frame = 0;
    auto* pipeline = GetStdPipeline();
    if (!pipeline || view >= static_cast<u32>(graphics::PassDebugView::Count) ||
        pipeline->GetPassDebugView() != view) return 0;
    const u64 frame = pipeline->GetFrameCount();
    struct StrictCaptureScope {
        StandardRenderPipeline* pipeline;
        explicit StrictCaptureScope(StandardRenderPipeline* p) : pipeline(p) {
            pipeline->SetStrictDebugCapture(true);
        }
        ~StrictCaptureScope() { pipeline->SetStrictDebugCapture(false); }
    } scope(pipeline);
    if (!PipelineRenderFrameRWCB(target_handle, camera_id, surface_id) ||
        pipeline->GetFrameCount() != frame + 1 ||
        !pipeline->WasDebugViewDrawn()) return 0;
    if (view == static_cast<u32>(graphics::PassDebugView::SCEmissive)) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[StrictCapture] sc_emissive frame=" << frame
            << " world=" << g_editor_world_generation << " source=" << pipeline->GetSurfaceCachePass()->EmissiveSource();
    }
    *out_frame = frame;
    return 1;
}

// Mirrors NativeEngineBridge.DebugFrameReceipt. Both matrices are column-major.
struct DebugFrameReceipt {
    u64 world_generation;
    u64 source_frame;
    u64 geometry_revision;
    u32 camera_id;
    u32 debug_view;
    f32 view[16];
    f32 projection[16];
};
static_assert(sizeof(DebugFrameReceipt) == 160);

EDITOR_INTERFACE u32 PipelineRenderDebugFrameWithReceipt(u64 target, u32 camera_id, u32 surface_id,
                                                         u32 view, u64 expected_world,
                                                         DebugFrameReceipt* out) {
    if (!out) return 0;
    *out = {};
    auto* pipeline = g_owned_pipeline;
    if (!pipeline || !expected_world || expected_world != g_editor_world_generation) return 0;
    u64 frame{};
    if (!PipelineRenderDebugFrameStrict(target, camera_id, surface_id, view, &frame) ||
        expected_world != g_editor_world_generation || pipeline->GetPassDebugView() != view) return 0;

    // The strict entry has confirmed the graphics submission and command wait.
    out->world_generation = g_editor_world_generation;
    out->source_frame = frame;
    out->geometry_revision = pipeline->GetCurrentScene()->GeometryRevision();
    out->camera_id = camera_id;
    out->debug_view = pipeline->GetPassDebugView();
    for (u32 col = 0; col < 4; ++col) {
        for (u32 row = 0; row < 4; ++row) {
            out->view[4 * col + row] = prism::math::elem(pipeline->FrameViewMatrix(), col, row);
            out->projection[4 * col + row] = prism::math::elem(pipeline->FrameProjectionMatrix(), col, row);
        }
    }
    return 1;
}

// ============================================================================
// BlitRenderTargetToSurface (Path B present step)
// ============================================================================
//
// After PipelineRenderFrame has rendered offscreen into `target_handle`,
// the Editor calls BlitRenderTargetToSurface to copy the render target's
// texture into the MTKView drawable and present it. Because drawables are
// framebufferOnly (per memory: Material Preview Fragment Blit), this is
// implemented as a fullscreen-triangle fragment shader that samples `src`,
// not an MTLBlitCommandEncoder copy.
//
// Returns 1 on success, 0 on failure (invalid target / invalid surface /
// pipeline not initialized / etc.).

EDITOR_INTERFACE u32 BlitRenderTargetToSurface(u64 target_handle, u32 surface_id) {
    auto* entry = engine_dll::GetRenderTarget(target_handle);
    if (!entry || !entry->texture) {
        std::fprintf(stderr, "[BlitRenderTargetToSurface] invalid target_handle %llu\n",
                     static_cast<unsigned long long>(target_handle));
        return 0;
    }

    auto* rs = engine_dll::GetSurface(surface_id);
    if (!rs || !rs->surface.is_valid()) {
        std::fprintf(stderr, "[BlitRenderTargetToSurface] invalid surface_id %u\n",
                     surface_id);
        return 0;
    }

    // Spec §4.2 step 3 (revised 2026-06-30): the fullscreen-triangle blit
    // path (MetalBlitToDrawable::Blit) draws a triangle covering NDC
    // [-1,+1]² and samples the source texture with UV coordinates, so
    // it inherently scales between source and destination sizes. The
    // original "hard-fail on size mismatch" check assumed the blit was
    // a direct copy that required exact dimensions, which is wrong for
    // a fullscreen-triangle fragment-shader blit. The "warn, continue"
    // behaviour was emitting a stderr line every frame but still
    // returning 0, so the surface never received the new frame.
    //
    // We now (a) emit a single warning the first time a mismatch is
    // observed for a given surface, (b) allow the blit to proceed.
    // The fragment shader handles arbitrary size scaling correctly.
    const auto& target_desc = entry->texture->GetDesc();
    const u32 target_w = static_cast<u32>(target_desc.size.x);
    const u32 target_h = static_cast<u32>(target_desc.size.y);
    const u32 surf_w   = rs->surface.width();
    const u32 surf_h   = rs->surface.height();
    if (target_w != surf_w || target_h != surf_h) {
        static thread_local std::unordered_map<u32, bool> warned;
        if (warned.find(surface_id) == warned.end()) {
            std::fprintf(stderr,
                "[BlitRenderTargetToSurface] size mismatch (allowed, will resample): target %ux%u vs surface %ux%u\n",
                target_w, target_h, surf_w, surf_h);
            warned[surface_id] = true;
        }
        // Continue — the blit scales.
    }

    // Delegate to surface::blit_and_present, which dispatches through
    // platform_interface → metal::core::blit_surface_and_present. That
    // resolves the RHI ResourceHandle → MTL::Texture*, lazy-inits the
    // blit PSO, acquires the currentDrawable, renders the fullscreen
    // triangle, and presents.
    return rs->surface.blit_and_present(entry->texture->GetHandle());
}

// ============================================================================
// GI Editor Panel (M6/T6.1)
// ============================================================================
//
// GI 面板数据面的 C ABI 投影。UI 宿主（PrimalEditor / WASM shell / 测试）
// 消费方式：
//   - 控件：GetPipelineParamDescriptors（含 "GI Axes" 五轴分组，base =
//     RenderPipelineSettings）+ GetGIDebugParamDescriptors（base =
//     GIDebugParams 进程单例，写后即时生效）+ GetGIVolumeParamDescriptors
//     （base = LumenVolumeConfig，配 volume 列表 CRUD 使用）；
//   - axes 提交：改 GI Axes 控件后调 GIApplyAxesConfig（SetLumenConfig 热重
//     载，轴1 覆写 pass 开关），不要只 UpdateRenderPipelineSettings；
//   - volume 提交：Set/Append/Remove VolumeOverride 内部已置
//     settings_dirty_ —— 下一渲染帧 ApplyConfigChanges 自动重建 Lumen
//     passes（counts/spacing 变更必须重建，即"改后自动触发重初始化"）；
//   - Bake 按钮：GIBakeStaticProbes（grid 取当前 volume 0 配置；CPU 几何
//     由宿主传入；须在渲染帧之外调用）；
//   - 按钮通用机制：GIRegisterPanelAction / GIGetPanelAction / GIInvokePanelAction。
//
// 默认零开销：所有函数被动调用，无每帧轮询；面板不打开 = 无人调用。

EDITOR_INTERFACE const ParamDescriptor* GetGIDebugParamDescriptors(u32* out_count) {
    if (!out_count) return nullptr;
    return gi_panel::GetDebugParamDescriptors(*out_count);
}

EDITOR_INTERFACE const ParamDescriptor* GetGIVolumeParamDescriptors(u32* out_count) {
    if (!out_count) return nullptr;
    return gi_panel::GetVolumeParamDescriptors(*out_count);
}

// --- GIDebugParams 运行时旋钮（进程单例，写后即时生效；三端 AddPass 读取） ---

EDITOR_INTERFACE void GIGetDebugParams(lumen::GIDebugParams* out) {
    if (!out) return;
    *out = lumen::GIDebug();
}

EDITOR_INTERFACE void GISetDebugParams(const lumen::GIDebugParams* params) {
    if (!params) return;
    lumen::GIDebug() = *params;
}

// Editor "static scene" toggle (plan §2 A10): freeze DDGI probe updates so
// a static scene skips the per-frame trace/update chain after convergence.
// Bake (warm-start quality) stays on the GIEditorPanel side.
EDITOR_INTERFACE void GISetProbeFreeze(u32 enabled) {
    lumen::GIDebug().freeze_probe_updates = enabled != 0;
}

// Probe debug visualization mode (plan §6.2 B1 L1): 0=Off, 1=IrradianceAtlas,
// 2=DepthAtlas, 3=Confidence, 4=ProbePositions. Data path currently wired on
// Vulkan GIGather only (GIDebugParams.h:52 note) — other backends accept and
// hold the value.
EDITOR_INTERFACE void GISetProbeVisMode(u32 mode) {
    lumen::GIDebug().probe_vis = static_cast<lumen::GIDebugParams::ProbeVisMode>(mode);
}

// --- 五轴热重载（SetLumenConfig 路径，勿绕行 UpdateRenderPipelineSettings） ---

EDITOR_INTERFACE u32 GIApplyAxesConfig(const lumen::GIFiveAxisConfig* axes) {
    if (!axes) return 0;
    auto* p = GetStdPipeline();
    if (!p) return 0;
    return gi_panel::ApplyAxesConfig(p, *axes) ? 1u : 0u;
}

// --- volume 列表 CRUD（cap 4；提交自动置 settings_dirty_ 触发下帧重建） ---

EDITOR_INTERFACE u32 GIGetVolumeOverrideCount() {
    auto* p = GetStdPipeline();
    return p ? gi_panel::GetVolumeOverrideCount(p) : 0u;
}

EDITOR_INTERFACE u32 GIGetVolumeOverride(u32 index, lumen::LumenVolumeConfig* out) {
    if (!out) return 0;
    auto* p = GetStdPipeline();
    return (p && gi_panel::GetVolumeOverride(p, index, out)) ? 1u : 0u;
}

EDITOR_INTERFACE u32 GISetVolumeOverride(u32 index, const lumen::LumenVolumeConfig* v) {
    if (!v) return 0;
    auto* p = GetStdPipeline();
    return (p && gi_panel::SetVolumeOverride(p, index, *v)) ? 1u : 0u;
}

EDITOR_INTERFACE u32 GIAppendVolumeOverride() {
    auto* p = GetStdPipeline();
    return (p && gi_panel::AppendVolumeOverride(p)) ? 1u : 0u;
}

EDITOR_INTERFACE u32 GIRemoveVolumeOverride(u32 index) {
    auto* p = GetStdPipeline();
    return (p && gi_panel::RemoveVolumeOverride(p, index)) ? 1u : 0u;
}

EDITOR_INTERFACE u32 GIMaterializeDerivedVolumes() {
    auto* p = GetStdPipeline();
    return (p && gi_panel::MaterializeDerivedVolumes(p)) ? 1u : 0u;
}

EDITOR_INTERFACE u32 GIGetEffectiveVolumeConfig(u32 index, lumen::LumenVolumeConfig* out) {
    if (!out) return 0;
    auto* p = GetStdPipeline();
    return (p && gi_panel::GetEffectiveVolumeConfig(p, index, out)) ? 1u : 0u;
}

// --- Bake（grid 取当前生效 volume 0 配置；CPU 几何宿主提供；渲染帧外调用） ---
// vertices: vertex_count * 3 个 float（xyz 三元组）；indices: index_count 个
// u32。light_dir/light_color/sky_color 可为 null（用 ProbeBakingScene 默认）。
// rays_per_probe=0 / bounce_count=0 → ProbeBakingParams 默认。

EDITOR_INTERFACE u32 GIBakeStaticProbes(const f32* vertices, u32 vertex_count,
                                         const u32* indices, u32 index_count,
                                         const f32* light_dir, const f32* light_color,
                                         f32 light_intensity, const f32* sky_color,
                                         u32 rays_per_probe, u32 bounce_count,
                                         char* out_status, u32 status_cap) {
    auto* p = GetStdPipeline();
    if (!p) {
        if (out_status && status_cap)
            std::snprintf(out_status, status_cap, "Bake failed: no pipeline");
        return 0;
    }
    if ((!vertices && vertex_count) || (!indices && index_count) ||
        (vertex_count && index_count % 3)) {
        if (out_status && status_cap)
            std::snprintf(out_status, status_cap, "Bake failed: bad geometry args");
        return 0;
    }

    // f32 三元组 → prism::math::v3（保持 ProbeBakingScene 的 v3 指针布局）
    std::vector<prism::math::v3> verts;
    std::vector<u32> idx;
    if (vertex_count) {
        verts.reserve(vertex_count);
        for (u32 i = 0; i < vertex_count; ++i)
            verts.push_back(prism::math::v3{vertices[i * 3], vertices[i * 3 + 1], vertices[i * 3 + 2]});
        idx.assign(indices, indices + index_count);
    }

    lumen::ProbeBakingScene scene{};
    if (!verts.empty()) {
        scene.vertices = verts.data();
        scene.indices = idx.data();
        scene.vertex_count = vertex_count;
        scene.index_count = index_count;
    }
    if (light_dir)   scene.light_direction = prism::math::v3{light_dir[0], light_dir[1], light_dir[2]};
    if (light_color) scene.light_color = prism::math::v3{light_color[0], light_color[1], light_color[2]};
    scene.light_intensity = light_intensity;
    if (sky_color)   scene.sky_color = prism::math::v3{sky_color[0], sky_color[1], sky_color[2]};

    lumen::ProbeBakingParams params{};
    if (rays_per_probe) params.rays_per_probe = rays_per_probe;
    if (bounce_count)   params.bounce_count = bounce_count;

    return gi_panel::BakeStaticProbes(p, scene, params, out_status, status_cap) ? 1u : 0u;
}

// --- 面板动作（按钮）通用注册机制（被动容器；不注册 = 零开销） ---

EDITOR_INTERFACE void GIRegisterPanelAction(const char* id, const char* label,
                                            const char* tooltip,
                                            gi_panel::PanelActionFn fn, void* user_data) {
    if (!id || !fn) return;
    gi_panel::PanelAction a{};
    a.id = id;
    a.label = label ? label : id;
    a.tooltip = tooltip ? tooltip : "";
    a.fn = fn;
    a.user_data = user_data;
    gi_panel::RegisterAction(a);
}

EDITOR_INTERFACE void GIUnregisterPanelAction(const char* id) {
    gi_panel::UnregisterAction(id);
}

EDITOR_INTERFACE void GIClearPanelActions() {
    gi_panel::ClearActions();
}

EDITOR_INTERFACE u32 GIGetPanelActionCount() {
    return gi_panel::GetActionCount();
}

EDITOR_INTERFACE u32 GIGetPanelAction(u32 index, const char** out_id,
                                      const char** out_label, const char** out_tooltip) {
    const gi_panel::PanelAction* a = gi_panel::GetActionByIndex(index);
    if (!a) return 0;
    if (out_id)       *out_id = a->id;
    if (out_label)    *out_label = a->label;
    if (out_tooltip)  *out_tooltip = a->tooltip;
    return 1;
}

EDITOR_INTERFACE u32 GIInvokePanelAction(const char* id) {
    if (!id) return 0;
    return gi_panel::InvokeAction(id) ? 1u : 0u;
}

// ============================================================================
// GI Volume Gizmo (M6/T6.2)
// ============================================================================
//
// world volume 的 viewport 拾取/平移/缩放（引擎侧纯数学/数据层
// Engine/Graphics/RenderPipeline/GIVolumeGizmo.h 的 C ABI 投影）。UI 宿主
// 消费方式（典型帧内交互，均在渲染帧之外或帧间隙调用写路径）：
//   - 模式按钮：GIGizmoSetMode（或经 GIRegisterPanelAction + 引擎内
//     gi_gizmo::RegisterDefaultActions 注册的 gizmo.mode.* 四个内置动作）；
//   - 点击拾取：GIGizmoPick —— Select 模式下命中自动 SetSelectedVolume +
//     记录 tMin 为拖拽参考距离，未命中自动取消选中；Translate/Scale 模式
//     下只返回命中信息不动选中态（宿主自行驱动）；
//   - 拖拽平移：宿主用两次 ScreenRay（或自算射线）在引擎侧 DragDelta 换
//     世界位移后调 GIGizmoTranslate（写 origin_override + use_origin_override）；
//   - 拖拽缩放：GIGizmoScale（factor 乘 probe_count[axis]，clamp 4..128；
//     axis 0/1/2 = x/y/z，3 = 三轴同缩）；
//   - 视口画盒：GIGizmoGetWireframe（24 端点 × 3 float 经输出缓冲区返回，
//     计数经 outCount 返回；容量不足返回 0 且 *outCount = 需要的端点数）。
// 拾取/编辑对象 = settings.lumen.volume_overrides（overrides 为空时 Pick 恒
// 未命中 —— 宿主先 GIMaterializeDerivedVolumes 物化）。写路径均 copy →
// UpdateSettings 置 settings_dirty_，下一渲染帧自动重建 Lumen passes。

EDITOR_INTERFACE void GIGizmoSetMode(u32 mode) {
    if (mode > static_cast<u32>(gi_gizmo::GizmoMode::Scale)) return;
    gi_gizmo::SetMode(static_cast<gi_gizmo::GizmoMode>(mode));
}

EDITOR_INTERFACE u32 GIGizmoGetMode() {
    return static_cast<u32>(gi_gizmo::GetMode());
}

EDITOR_INTERFACE u32 GIGizmoGetSelectedVolume() {
    const u32 sel = gi_gizmo::GetSelectedVolume();
    return (sel == gi_gizmo::kNoVolumeSelected) ? 0xFFFFFFFFu : sel;
}

// invViewProj: 16 个 float，列主序（math::column(m, c) = 第 c 列）。
// viewOrigin: 3 个 float。outVolumeIndex/outTMin 可为 null。
EDITOR_INTERFACE u32 GIGizmoPick(f32 screenX, f32 screenY,
                                 u32 viewportW, u32 viewportH,
                                 const f32* invViewProj, const f32* viewOrigin,
                                 u32* outVolumeIndex, f32* outTMin) {
    if (!invViewProj || !viewOrigin) return 0;
    prism::math::m4x4 m{};
    for (u32 c = 0; c < 4; ++c)
        prism::math::set_column(m, c, prism::math::v4{invViewProj[c * 4 + 0], invViewProj[c * 4 + 1],
                                invViewProj[c * 4 + 2], invViewProj[c * 4 + 3]});
    const prism::math::v3 origin{viewOrigin[0], viewOrigin[1], viewOrigin[2]};

    auto* p = GetStdPipeline();
    const gi_gizmo::GIVolumeHit h =
        p ? gi_gizmo::PickPipelineVolumes(p, screenX, screenY, viewportW,
                                          viewportH, m, origin)
          : gi_gizmo::GIVolumeHit{};
    if (!h.hit) {
        // Select 模式点击空白 = 取消选中（典型 gizmo UX）
        if (gi_gizmo::GetMode() == gi_gizmo::GizmoMode::Select)
            gi_gizmo::SetSelectedVolume(gi_gizmo::kNoVolumeSelected);
        return 0;
    }
    if (outVolumeIndex) *outVolumeIndex = h.volumeIndex;
    if (outTMin)        *outTMin        = h.tMin;
    if (gi_gizmo::GetMode() == gi_gizmo::GizmoMode::Select) {
        gi_gizmo::SetSelectedVolume(h.volumeIndex);
        gi_gizmo::SetDragReferenceDistance(h.tMin);
    }
    return 1;
}

// delta: 3 个 float（世界位移，典型来自 gi_gizmo::DragDelta）。
EDITOR_INTERFACE u32 GIGizmoTranslate(u32 index, const f32* delta) {
    if (!delta) return 0;
    auto* p = GetStdPipeline();
    if (!p) return 0;
    const prism::math::v3 d{delta[0], delta[1], delta[2]};
    return gi_gizmo::TranslateVolume(p, index, d) ? 1u : 0u;
}

EDITOR_INTERFACE u32 GIGizmoScale(u32 index, f32 factor, u32 axis) {
    auto* p = GetStdPipeline();
    if (!p) return 0;
    return gi_gizmo::ScaleVolume(p, index, factor, axis) ? 1u : 0u;
}

// outEndpoints: 调用方缓冲区（float 数）；capacity = 缓冲区 float 容量。
// 成功写入 24 端点 × 3 = 72 float，*outCount = 24 并返回 1。
// 容量不足/无管线/越界 → 返回 0（容量不足时 *outCount = 24 供重试分配）。
EDITOR_INTERFACE u32 GIGizmoGetWireframe(u32 index, f32* outEndpoints,
                                         u32 capacity, u32* outCount) {
    const u32 requiredFloats = gi_gizmo::kWireframeEndpointCount * 3;
    if (outCount) *outCount = 0;
    if (!outCount) return 0;
    if (!outEndpoints || capacity < requiredFloats) {
        *outCount = gi_gizmo::kWireframeEndpointCount;   // 供宿主重试分配
        return 0;
    }
    auto* p = GetStdPipeline();
    if (!p) return 0;
    prism::math::v3 endpoints[gi_gizmo::kWireframeEndpointCount];
    if (!gi_gizmo::GetPipelineVolumeWireframe(p, index, endpoints)) return 0;
    for (u32 i = 0; i < gi_gizmo::kWireframeEndpointCount; ++i) {
        outEndpoints[i * 3 + 0] = endpoints[i].x;
        outEndpoints[i * 3 + 1] = endpoints[i].y;
        outEndpoints[i * 3 + 2] = endpoints[i].z;
    }
    *outCount = gi_gizmo::kWireframeEndpointCount;
    return 1;
}

// Scene-level environment parameters pushed from the editor inspector.
// 24 floats laid out as:
//   0..3   Ambient R/G/B/Intensity
//   4..6   Fog R/G/B
//   7..9   Fog Near/Far/Density
//  10      Fog Enabled (0/1)
//  11..13  Sky R/G/B
//  14      Sky Enabled (0/1)
//  15      Tone-mapping mode (0=None, 1=Reinhard, 2=ACES, 3=ExposureOnly)
//  16      Exposure
//  17..23  reserved (must be 0)
EDITOR_INTERFACE u32 UpdateSceneEnvironment(const f32* params)
{
    if (!params) return 0;
    auto* p = GetStdPipeline();
    auto* fwd = p ? p->GetForwardRenderer() : nullptr;
    if (!fwd) return 0;
    const prism::math::v3 ambient{params[0], params[1], params[2]};
    fwd->SetAmbientLight(ambient, params[3]);
    p->SetSceneAmbient(ambient, params[3]);

    // B2（plan §6.2）：消费 24-float 布局的雾段——p[4..6] Fog RGB、p[7..9]
    // Near/Far/Density、p[10] FogEnabled——映射到 Froxel 体积雾（完整系统，
    // 默认关闭；FroxelTypes.h FroxelGridConfig）。映射刻意最小化：
    //   Density → extinction_scale（×10 进入可感知区间）
    //   Fog RGB → scattering_albedo（亮度）
    //   Far-Near → density_fade_range（过渡带）
    const bool fog_enabled = params[10] != 0.f;
    const float albedo = std::clamp((params[4] + params[5] + params[6]) / 3.f, 0.f, 1.f);
    const float extinction = std::clamp(params[9] * 10.f, 0.f, 10.f);
    const float fade = std::clamp(params[8] - params[7], 1.f, 500.f);

    p->SetSceneFog(fog_enabled, albedo, extinction, fade);
    return 1;
}

// ============================================================================
// HDR Environment / Skybox
// ============================================================================

// Linear RGB radiance used by the forward preview when the scene has no sun.
EDITOR_INTERFACE void PipelineSetFallbackDirectionalRadiance(f32 r, f32 g, f32 b) {
    auto* pipeline = GetStdPipeline();
    if (pipeline && pipeline->GetForwardRenderer())
        pipeline->GetForwardRenderer()->SetLightColor({r,g,b,1.f});
}

// Load an equirectangular .hdr as the viewport environment: visible skybox
// plus baked IBL (irradiance / prefilter / BRDF LUT). The bake runs
// synchronously once per unique path; later calls with the same path are
// cached no-ops. Returns 1 on success.
EDITOR_INTERFACE u32 PipelineSetEnvironmentMaps(const char* display_path, const char* diffuse_path) {
    auto* p = GetStdPipeline();
    if (!p || !display_path || !diffuse_path) return 0;
    auto* fwd = p->GetForwardRenderer();
    if (!fwd || !fwd->SetEnvironmentMaps(display_path, diffuse_path)) return 0;
    p->SetDiffuseSkyCube(fwd->GetDiffuseEnvironmentCube());
    p->SetIBLResources(fwd->GetIrradianceMap(),fwd->GetPrefilteredMap(),fwd->GetBrdfLut());
    p->SetDisplayedSky(fwd->GetEnvironmentCube(), fwd->IsSkyboxEnabled());
    return 1;
}

EDITOR_INTERFACE u32 PipelineSetEnvironmentMap(const char* path) {
    return path && *path ? PipelineSetEnvironmentMaps(path, "") : 0;
}

// Remove both the visible environment cube and its baked IBL resources.
// Merely disabling the skybox must not leave stale HDR lighting active.
EDITOR_INTERFACE void PipelineClearEnvironmentMap() {
    auto* p = GetStdPipeline();
    if (!p) return;
    auto* fwd = p->GetForwardRenderer();
    if (!fwd) return;
    p->SetDiffuseSkyCube(rhi::handles::INVALID_RESOURCE);
    p->SetDisplayedSky(rhi::handles::INVALID_RESOURCE,false);
    p->SetIBLResources(rhi::handles::INVALID_RESOURCE,rhi::handles::INVALID_RESOURCE,rhi::handles::INVALID_RESOURCE);
    fwd->ClearEnvironmentMap();
}

// Toggle the visible skybox pass. IBL ambient from a previously baked
// environment stays active regardless of this flag.
EDITOR_INTERFACE void PipelineSetSkyboxEnabled(u32 enable) {
    auto* p = GetStdPipeline();
    if (!p) return;
    auto* fwd = p->GetForwardRenderer();
    if (!fwd) return;
    fwd->SetSkyboxEnabled(enable != 0);
    p->SetDisplayedSky(fwd->GetEnvironmentCube(),enable != 0);
}

// ============================================================================
// Pass Debug View（视口实时 pass 可视化，编辑器 PASS 下拉 / CLI 共用）
// ============================================================================
// view 取 PassDebugView 枚举值（0=Off，上限 PipelineGetPassDebugViewCount-1）。
// 前置条件：需要完整渲染图路径——设为非 Off 会自动 SetEditorMode(false)；
// Off 恢复当前基础模式。失败语义：越界值被拒绝并保持原视图（stderr 告警）；
// 目标 pass 本帧未产出时引擎回退正常输出（日志提示一次），不报错。

EDITOR_INTERFACE void PipelineSetPassDebugView(u32 view) {
    auto* p = GetStdPipeline();
    if (!p) return;
    p->SetPassDebugView(view);
}

EDITOR_INTERFACE u32 PipelineGetPassDebugView() {
    auto* p = GetStdPipeline();
    if (!p) return 0;
    return p->GetPassDebugView();
}

// 视图总数（含 Off）。UI/CLI 据此遍历，0 = 管线未初始化。
EDITOR_INTERFACE u32 PipelineGetPassDebugViewCount() {
    return static_cast<u32>(PassDebugView::Count);
}

// 视图名（小写，如 "off"/"albedo"/"gi_indirect"）。out_name 置于静态存储，
// 调用方不需释放；越界返回 0 且 *out_name 置 nullptr。
EDITOR_INTERFACE u32 PipelineGetPassDebugViewName(u32 view, const char** out_name) {
    if (out_name) *out_name = nullptr;
    const char* name = GetPassDebugViewName(view);
    if (!name) return 0;
    if (out_name) *out_name = name;
    return 1;
}

// ============================================================================
// WRC 探针球 overlay（world space radiance probe 可视化）
// ============================================================================
// 前置条件：PRIMAL_WRC_ENABLE 场景存在 WRC volume（wrc_volumes_[0] 初始化）
// 且探针球着色器可用。无 WRC volume 时开关保持但帧内静默跳过。

EDITOR_INTERFACE void PipelineSetWRCProbeDebug(u32 enable) {
    auto* p = GetStdPipeline();
    if (!p) return;
    p->SetWRCProbeDebug(enable != 0);
}

EDITOR_INTERFACE u32 PipelineGetWRCProbeDebug() {
    auto* p = GetStdPipeline();
    if (!p) return 0;
    return p->IsWRCProbeDebugEnabled() ? 1u : 0u;
}

} // extern "C"
